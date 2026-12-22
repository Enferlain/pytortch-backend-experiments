//! The cooperative reduction emitter: one builder for every reduction
//! strategy, plus the offline codegen probes selected by `CodegenOptions`.
use super::analysis::{bind_coordinate, closure, dependencies, operand_ids, validate_description};
use super::combiner::{AccType, Combiner, CombinerKind, broadcast, compensated_add};
use super::vector::{reduction_coefficient, reduction_vector_values, validate_line};
use crate::ir::{branch, constant, elem, pointer, vector_pointer, vector_type};
use crate::semantic::{emit, index};
use cubecl_core::{
    compute::KernelBuilder,
    ir::{
        AddressType, Builtin, OpInserter, Scope,
        dialect::{
            branch::{IfOp, RangeLoopOp, ReturnOp},
            cmp::{IEqualOp, SLessThanOp},
            general::{CastOp, ReadBuiltinOp, ReadScalarOp},
            math::{FAddOp, IAddOp, IMulOp, SDivOp, SRemOp},
            memory::{LoadOp, StoreOp},
            synchronization::{SyncOp, SyncScope, SyncScopeAttr},
            vector::CompositeConstructOp,
        },
        pliron::{r#type::TypeHandle, value::Value as IrValue},
        settings::{Dim3, ExecutionMode, KernelSettings},
        types::{ArrayType, scalar::IndexType},
    },
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
type Error = Box<dyn std::error::Error>;

fn sync(s: &Scope) {
    s.register(&SyncOp::new(
        s.ctx_mut(),
        SyncScopeAttr::new(SyncScope::Cube),
    ));
}

fn load_all(s: &Scope, locals: &[IrValue]) -> Vec<IrValue> {
    locals
        .iter()
        .map(|l| s.register_with_result(&LoadOp::new(s.ctx_mut(), *l)))
        .collect()
}

fn store_all(s: &Scope, locals: &[IrValue], values: &[IrValue]) {
    for (l, v) in locals.iter().zip(values) {
        s.register(&StoreOp::new(s.ctx_mut(), *l, *v));
    }
}

/// The per-element pass of a vector plan stores vectors when each of its
/// stores is a vector-eligible dtype along the row; otherwise it runs scalar
/// (a mask, bool, or a permuted output), as Python legality's
/// `vector_element_stores`.
fn vector_stores(body: &[Value], slot: usize) -> bool {
    body.iter().filter(|op| op["op"] == "store").all(|op| {
        matches!(
            op["dtype"].as_str(),
            Some(
                "float32"
                    | "float64"
                    | "float16"
                    | "bfloat16"
                    | "int8"
                    | "int16"
                    | "int32"
                    | "int64"
                    | "uint8"
            )
        ) && reduction_coefficient(&op["index"], Some(slot)) == Some(1)
    })
}

/// Marks the reduction pass's loads of buffers the per-element pass reads
/// again as retained (Triton's `evict_last` first loop). Without it a long row
/// leaves L1 before its second pass: float32 LayerNorm 2048x8192 read 88 MB
/// from DRAM against Triton's 67 (wide-reduction-workgroups 6.3).
fn retain_reread(mut ops: Vec<Value>) -> Vec<Value> {
    let reductions: HashSet<String> = ops
        .iter()
        .filter(|op| matches!(op["op"].as_str(), Some("reduction" | "reduction_component")))
        .filter_map(|op| op["id"].as_str().map(String::from))
        .collect();
    // What the per-element pass reads itself, stopping at the reductions.
    let mut direct = HashSet::new();
    for op in ops
        .iter()
        .filter(|op| op["op"] == "store" && op["iteration_scope"] != "outer")
    {
        for id in operand_ids(op) {
            dependencies(id, &ops, &reductions, &mut direct);
        }
    }
    let reread: HashSet<u64> = ops
        .iter()
        .filter(|op| op["op"] == "load" && op["id"].as_str().is_some_and(|id| direct.contains(id)))
        .filter_map(|op| op["buffer"].as_u64())
        .collect();
    let mut reduced = HashSet::new();
    for op in ops.iter().filter(|op| op["op"] == "reduction") {
        for id in operand_ids(op) {
            dependencies(id, &ops, &HashSet::new(), &mut reduced);
        }
    }
    for op in ops.iter_mut().filter(|op| {
        op["op"] == "load"
            && op["id"].as_str().is_some_and(|id| reduced.contains(id))
            && op["buffer"].as_u64().is_some_and(|b| reread.contains(&b))
    }) {
        op["retained"] = json!(true);
    }
    ops
}

/// `validate_reads` (tests only): every load and store reports an index past
/// its buffer, inside mask regions too.
fn validate_accesses(v: &mut Value) {
    match v {
        Value::Array(values) => values.iter_mut().for_each(validate_accesses),
        Value::Object(fields) => {
            if matches!(
                fields.get("op").and_then(Value::as_str),
                Some("load" | "store")
            ) {
                fields.insert("validate".into(), json!(true));
            }
            fields.values_mut().for_each(validate_accesses);
        }
        _ => {}
    }
}

pub fn build(d: &Value) -> Result<cubecl_runtime::kernel::KernelDefinition, Error> {
    if d["schema"] != 3 || d["index_dtype"] != "int64" {
        return Err("unsupported reduction schema".into());
    }
    let expected = json!({"iteration_mapping":"one_workgroup_per_outer", "workgroup":[256,1,1],
        "elements_per_unit":"strided_loop_step_workgroup", "local_vector_width":1,
        "reduction_mapping":"shared_binary_tree", "accumulator_dtype":"float32", "shared_elements":256,
        "barriers":"uniform_after_publish_and_each_tree_level", "result_owner":"unit_zero_store_all_units_read",
        "bounds_strategy":"loop_reduction_coordinate_less_than_extent", "phases":1});
    if d["physical_plan"] != expected {
        return Err(
            "unsupported physical reduction topology (including divergent barriers)".into(),
        );
    }
    let entry = d["entrypoint"].as_str().ok_or("entry missing")?;
    if !entry.starts_with("cubecl3_")
        || !entry.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err("entry invalid".into());
    }
    validate_description(d)?;
    build_physical(d, [256, 1, 1], "shared_tree", 1, 1, "halving")
}

pub(crate) fn build_physical(
    d: &Value,
    workgroup: [u32; 3],
    strategy: &str,
    vector_width: usize,
    private_accumulators: usize,
    private_merge: &str,
) -> Result<cubecl_runtime::kernel::KernelDefinition, Error> {
    build_physical_codegen(
        d,
        workgroup,
        strategy,
        vector_width,
        private_accumulators,
        private_merge,
        CodegenOptions {
            uniform_loop: strategy == "plane_shared_reference512",
            ..Default::default()
        },
    )
}

#[derive(Clone, Copy, Default)]
pub(crate) struct CodegenOptions {
    pub uniform_loop: bool,
    pub owner_result: bool,
    pub narrow_loop: bool,
    pub final_plane: bool,
    pub final_load_batch: bool,
}

/// Per-accumulator-dtype shared scratch arities (0 when unused, keeping
/// single-type kernels free of extra shared arrays).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct SharedArities([usize; 8]);

impl SharedArities {
    pub(crate) fn record(&mut self, combiner: Combiner) {
        let mut counts = [0usize; 8];
        for comp_ty in combiner.component_types() {
            counts[comp_ty.index()] += 1;
        }
        for (slot, &count) in self.0.iter_mut().zip(counts.iter()) {
            *slot = (*slot).max(count);
        }
    }

    pub(crate) fn get(&self, acc: AccType) -> usize {
        self.0[acc.index()]
    }

    /// Total dynamic shared memory bytes for `shared_size` elements per scratch
    /// array (already accounting for `compensated` doubling `shared_size`).
    #[cfg(test)]
    pub(crate) fn total_bytes(&self, shared_size: usize) -> usize {
        AccType::ALL
            .iter()
            .map(|&acc| self.get(acc) * acc.bytes() * shared_size)
            .sum()
    }
}

/// The plan's legality for this emitter, checked before any IR is built.
/// Returns per-accumulator-dtype shared arities (0 when unused, keeping
/// float32-only and float32+float64 kernels bit-identical).
fn check_plan(
    d: &Value,
    workgroup: [u32; 3],
    strategy: &str,
    vector_width: usize,
    private_accumulators: usize,
    private_merge: &str,
    codegen: CodegenOptions,
) -> Result<SharedArities, Error> {
    let CodegenOptions {
        uniform_loop,
        owner_result,
        narrow_loop,
        final_plane,
        final_load_batch,
    } = codegen;
    if (uniform_loop || owner_result || narrow_loop) && strategy != "plane_shared_reference512" {
        return Err("codegen probe requires the frozen reference512 plan".into());
    }
    if final_load_batch && !final_plane {
        return Err("final load batching requires the final-plane probe".into());
    }
    if final_plane
        && (strategy != "independent_planes"
            || workgroup != [32, 4, 1]
            || vector_width != 1
            || private_accumulators != 1
            || d["reduction_extent"]["op"] != "constant"
            || d["reduction_extent"]["value"]
                .as_u64()
                .is_none_or(|extent| !(1..=32).contains(&extent))
            || d["ops"].as_array().is_none_or(|ops| {
                ops.iter().filter(|op| op["op"] == "reduction").count() != 1
                    || ops
                        .iter()
                        .any(|op| op["op"] == "store" && op["iteration_scope"] != "outer")
            }))
    {
        return Err(
            "final-plane probe requires the small owner-only independent-plane plan (extent 1..32)"
                .into(),
        );
    }
    if private_merge == "adjacent" && private_accumulators != 4 {
        return Err("adjacent private merge requires four accumulators".into());
    }
    if private_merge == "lanes"
        && !(strategy == "plane_shared"
            && vector_width > 1
            && private_accumulators == 1
            && d["ops"].as_array().is_some_and(|ops| {
                ops.iter().filter(|op| op["op"] == "reduction").all(|op| {
                    op["reduction_type"]
                        .as_str()
                        .is_some_and(|t| t.starts_with("welford"))
                })
            }))
    {
        return Err("lane accumulators require a Welford vector plane plan".into());
    }
    validate_description(d)?;
    let ops = d["ops"].as_array().unwrap();
    let mut shared_arities = SharedArities::default();
    for op in ops.iter().filter(|op| op["op"] == "reduction") {
        let combiner = Combiner::from_descriptor(op)?;
        if !combiner.supports(strategy, final_plane) {
            return Err(format!(
                "strategy {} does not support reduction type {} ({})",
                if final_plane {
                    "independent_planes_final9"
                } else {
                    strategy
                },
                combiner.name(),
                combiner.acc.name()
            )
            .into());
        }
        shared_arities.record(combiner);
    }
    if owner_result
        && (ops.iter().filter(|op| op["op"] == "reduction").count() != 1
            || ops
                .iter()
                .any(|op| op["op"] == "store" && op["iteration_scope"] != "outer"))
    {
        return Err("owner-result probe requires one reduction and only owner stores".into());
    }
    if vector_width > 1 && private_accumulators > 1 {
        // plan.rs admits vector chains only here; keep the emitter honest.
        let welford_only = d["ops"].as_array().is_some_and(|ops| {
            ops.iter().filter(|op| op["op"] == "reduction").all(|op| {
                op["reduction_type"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("welford"))
            })
        });
        if strategy != "independent_planes"
            || !welford_only
            || !private_accumulators.is_power_of_two()
        {
            return Err(
                "vector chains require Welford independent planes and a power-of-two count".into(),
            );
        }
    }
    Ok(shared_arities)
}

/// The qualified reference512 path translates CubeK's uniform chunk loop.
/// Other options are offline probes, never selected by the physical planner.
/// No chain coordinate, protected body, or accumulator-update order changes.
pub(crate) fn build_physical_codegen(
    d: &Value,
    workgroup: [u32; 3],
    strategy: &str,
    vector_width: usize,
    private_accumulators: usize,
    private_merge: &str,
    codegen: CodegenOptions,
) -> Result<cubecl_runtime::kernel::KernelDefinition, Error> {
    let shared_arities = check_plan(
        d,
        workgroup,
        strategy,
        vector_width,
        private_accumulators,
        private_merge,
        codegen,
    )?;
    let entry = d["entrypoint"].as_str().ok_or("entry missing")?;
    let buffers = d["buffers"].as_array().unwrap();
    let defs = d["scalars"].as_array().unwrap();
    let ops = d["ops"].as_array().unwrap();
    let mut b = KernelBuilder::new(
        KernelSettings::new(
            Dim3::new_3d(workgroup[0], workgroup[1], workgroup[2]),
            ExecutionMode::Unchecked,
            AddressType::U64,
        )
        .kernel_name(entry)
        .no_contraction(),
    );
    let arrays: Vec<_> = buffers
        .iter()
        .map(|v| b.buffer(elem(v["dtype"].as_str().unwrap()).unwrap().to_type(b.ctx())))
        .collect();
    let ity = elem("int64")?.to_type(b.ctx());
    let acc_types: [TypeHandle; 8] =
        AccType::ALL.map(|acc| elem(acc.name()).unwrap().to_type(b.ctx()));
    let scalars: Vec<_> = (0..=defs.len())
        .map(|_| {
            let id = b.scalar(elem("int64").unwrap());
            b.register_with_result(&ReadScalarOp::new(b.ctx_mut(), ity, id))
        })
        .collect();
    let builtin = |kind| {
        let x = b.register_with_result(&ReadBuiltinOp::new(
            b.ctx_mut(),
            IndexType::get(b.ctx()).to_handle(),
            kind,
        ));
        b.register_with_result(&CastOp::new(b.ctx_mut(), ity, x))
    };
    let cube = builtin(Builtin::CubePosX);
    let lane = builtin(Builtin::UnitPosX);
    let column = strategy == "coalesced_columns";
    let planes = strategy == "independent_planes";
    // Vector chains: Welford independent planes with several whole-vector
    // accumulators per lane (plan.rs admits them only there).
    let chained = planes && vector_width > 1 && private_accumulators > 1;
    let unit = if column {
        builtin(Builtin::UnitPosY)
    } else {
        lane
    };
    let outputs = if column {
        workgroup[0]
    } else if planes {
        workgroup[1]
    } else {
        1
    };
    let lane_outer = if column {
        lane
    } else if planes {
        builtin(Builtin::UnitPosY)
    } else {
        constant(&b, &json!(0), "int64")?
    };
    let scale = constant(&b, &json!(outputs), "int64")?;
    let outer = b.register_with_result(&IMulOp::new(b.ctx_mut(), cube, scale));
    let outer = b.register_with_result(&IAddOp::new(b.ctx_mut(), outer, lane_outer));
    let cooperation = if column { workgroup[1] } else { workgroup[0] };
    let zero = constant(&b, &json!(0), "int64")?;
    let step = constant(&b, &json!(cooperation), "int64")?;
    let outer_extent = index(&b, &d["outer"], zero, &scalars[1..])?;
    let reduction_extent = index(&b, &d["reduction_extent"], zero, &scalars[1..])?;
    let reference512 = strategy == "plane_shared_reference512";
    let batched_loads = strategy == "plane_shared_load_batch" || reference512;
    let plane_shared = strategy == "plane_shared" || batched_loads;
    let compensated = strategy == "shared_tree_compensated";
    let shared_size = if plane_shared {
        workgroup[0] / 32
    } else {
        workgroup[0] * workgroup[1] * if compensated { 2 } else { 1 }
    };
    // One scratch array per accumulator component per present accumulator type.
    // Allocating in `AccType::ALL` order (`F32`, `F64`, then descending
    // alignment `I64`, `I32`, `I16`, `I8`, `U8`, `Bool`) keeps existing
    // float32/float64 kernels bit-identical and avoids inter-array padding.
    let shared_pools: [Vec<IrValue>; 8] = AccType::ALL.map(|acc| {
        if planes {
            Vec::new()
        } else {
            // CubeCL's shared-memory allocator requires a sized element type
            // (`BoolType` has no fixed byte size in IR), so `Bool` scratch uses
            // `uint8` storage with `bool <-> uint8` casts at shared load/store.
            let ty = if acc == AccType::Bool {
                acc_types[AccType::U8.index()]
            } else {
                acc_types[acc.index()]
            };
            (0..shared_arities.get(acc))
                .map(|_| b.create_shared(ArrayType::get(b.ctx(), ty, shared_size as usize), None))
                .collect()
        }
    });
    let valid = b.register_with_result(&SLessThanOp::new(b.ctx_mut(), outer, outer_extent));
    // CubePosX and runtime extents are workgroup-uniform; no unit predicate
    // encloses a barrier. Reduction loops and masked bodies contain no barriers.
    let collective_guard = if column {
        constant(&b, &json!(true), "bool")?
    } else {
        valid
    };
    let kernel = Kernel {
        vector_width,
        // Chains beyond the first read past their loop coordinate, so only
        // one-chain plans know every vector lies inside the row.
        exact_vectors: private_accumulators == 1
            && d["reduction_extent"]["op"] == "constant"
            && d["reduction_extent"]["value"]
                .as_u64()
                .is_some_and(|n| n % vector_width as u64 == 0),
        extent_constant: if d["reduction_extent"]["op"] == "constant" {
            d["reduction_extent"]["value"].as_u64().unwrap_or(0)
        } else {
            0
        },
        private_accumulators,
        private_merge,
        codegen,
        column,
        planes,
        chained,
        reference512,
        batched_loads,
        plane_shared,
        compensated,
        outputs,
        cooperation,
        shared_size,
        ops: {
            let ops = bind_coordinate(&Value::Array(ops.clone()), defs.len())
                .as_array()
                .unwrap()
                .clone();
            // Measured on row plans; column plans read with another pattern.
            let mut ops = if column { ops } else { retain_reread(ops) };
            if d["validate_reads"] == true {
                ops.iter_mut().for_each(validate_accesses);
            }
            ops
        },
        slot: defs.len(),
        arrays,
        scalars,
        shared_pools,
        acc_types,
        ity,
        unit,
        lane_outer,
        outer,
        zero,
        step,
        reduction_extent,
        valid,
    };
    branch(&b, collective_guard, |s| {
        let mut ready = HashMap::new();
        let reductions: Vec<_> = kernel
            .ops
            .iter()
            .filter(|op| op["op"] == "reduction")
            .collect();
        for (reduction_index, op) in reductions.iter().enumerate() {
            let combiner = Combiner::from_descriptor(op)?;
            let acc_ty = kernel.acc_ty(combiner.acc);
            let correction = compensated.then(|| s.create_local_mut(acc_ty, None));
            if let Some(c) = correction {
                s.register(&StoreOp::new(
                    s.ctx_mut(),
                    c,
                    constant(s, &json!(0.0), combiner.acc.name())?,
                ));
            }
            let partial = if private_accumulators > 1 && vector_width == 1 {
                kernel.private_chains(s, combiner, op, &ready)?
            } else {
                kernel.strided_chains(s, combiner, op, &ready, correction)?
            };
            let sum = kernel.cross_unit(s, combiner, partial, correction)?;
            let id = op["id"].as_str().unwrap();
            for component in kernel
                .ops
                .iter()
                .filter(|c| c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id))
            {
                let index = component["index"].as_u64().unwrap() as usize;
                ready.insert(component["id"].as_str().unwrap().into(), sum[index]);
            }
            ready.insert(id.into(), combiner.output(&sum));
            // All units must finish reading before a later reduction overwrites
            // scratch. The last reduction has no subsequent scratch writer:
            // epilogues only read the reduced SSA values and store to globals.
            if !planes && reduction_index + 1 < reductions.len() {
                sync(s);
            }
        }
        kernel.stores(s, &ready)
    })?;
    b.register(&ReturnOp::new(b.ctx_mut()));
    Ok(b.build())
}

/// What the per-reduction phases share: the physical plan, and the IR values
/// fixed before the reduction loop (unit mapping, extents, scratch).
struct Kernel<'a> {
    vector_width: usize,
    /// One chain and an extent that is a constant multiple of the vector
    /// width: every vector lies inside the row, and no ragged tail is emitted.
    exact_vectors: bool,
    /// The constant reduction extent, or 0 when it is a runtime value.
    extent_constant: u64,
    private_accumulators: usize,
    private_merge: &'a str,
    codegen: CodegenOptions,
    /// `coalesced_columns`: units along y cooperate on one of 32 columns.
    column: bool,
    /// `independent_planes`: one plane per output row, no shared scratch.
    planes: bool,
    /// Welford independent planes with several whole-vector chains per lane.
    chained: bool,
    /// `plane_shared_reference512`: CubeK's uniform chunk loop and fixed butterflies.
    reference512: bool,
    /// Load-batch plans: collect every chain's value, then update the accumulators.
    batched_loads: bool,
    /// Plane collectives with one shared slot per plane (all `plane_shared*`).
    plane_shared: bool,
    /// `shared_tree_compensated`: TwoSum residuals beside the shared tree.
    compensated: bool,
    /// Outer rows per workgroup.
    outputs: u32,
    /// Units cooperating on one row: the reduction loop's stride.
    cooperation: u32,
    shared_size: u32,
    /// Semantic ops with the reduction coordinate bound to emitter slot `slot`.
    ops: Vec<Value>,
    /// The coordinate's position in `args`: the runtime symbol count.
    slot: usize,
    arrays: Vec<IrValue>,
    /// Slot 0 (launch units), then the runtime symbols.
    scalars: Vec<IrValue>,
    /// Scratch arrays per accumulator component, partitioned by accumulator type.
    shared_pools: [Vec<IrValue>; 8],
    acc_types: [TypeHandle; 8],
    ity: TypeHandle,
    unit: IrValue,
    lane_outer: IrValue,
    outer: IrValue,
    zero: IrValue,
    step: IrValue,
    reduction_extent: IrValue,
    valid: IrValue,
}

impl Kernel<'_> {
    fn acc_ty(&self, acc: AccType) -> TypeHandle {
        self.acc_types[acc.index()]
    }

    fn shared_slots(&self, combiner: Combiner) -> Vec<(AccType, IrValue)> {
        let mut used = [0usize; 8];
        combiner
            .component_types()
            .into_iter()
            .map(|ty| {
                let idx = ty.index();
                let array = self.shared_pools[idx][used[idx]];
                used[idx] += 1;
                (ty, array)
            })
            .collect()
    }

    fn shared_store(&self, s: &Scope, acc: AccType, ptr: IrValue, value: IrValue) {
        let value = if acc == AccType::Bool {
            s.register_with_result(&CastOp::new(
                s.ctx_mut(),
                self.acc_types[AccType::U8.index()],
                value,
            ))
        } else {
            value
        };
        s.register(&StoreOp::new(s.ctx_mut(), ptr, value));
    }

    fn shared_load(&self, s: &Scope, acc: AccType, ptr: IrValue) -> IrValue {
        let value = s.register_with_result(&LoadOp::new(s.ctx_mut(), ptr));
        if acc == AccType::Bool {
            s.register_with_result(&CastOp::new(
                s.ctx_mut(),
                self.acc_types[AccType::Bool.index()],
                value,
            ))
        } else {
            value
        }
    }
    /// The emitter's scalars: the runtime symbols, then the reduction coordinate.
    fn args(&self, coordinate: IrValue) -> Vec<IrValue> {
        let mut args = self.scalars[1..].to_vec();
        args.push(coordinate);
        args
    }

    fn shared_index(&self, s: &Scope, r: IrValue) -> IrValue {
        let stride = constant(s, &json!(self.outputs), "int64").unwrap();
        let scaled = s.register_with_result(&IMulOp::new(s.ctx_mut(), r, stride));
        s.register_with_result(&IAddOp::new(s.ctx_mut(), scaled, self.lane_outer))
    }

    /// ATen's independent strided chains, scalar loads, followed by a
    /// balanced private merge. This is a physical choice only; logical replay
    /// and all semantic/storage barriers are reused.
    fn private_chains(
        &self,
        s: &Scope,
        combiner: Combiner,
        op: &Value,
        ready: &HashMap<String, IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            private_accumulators,
            private_merge,
            codegen:
                CodegenOptions {
                    uniform_loop,
                    narrow_loop,
                    ..
                },
            batched_loads,
            cooperation,
            ity,
            unit,
            outer,
            zero,
            step,
            reduction_extent,
            ref arrays,
            ..
        } = self;
        let accumulators = (0..private_accumulators)
            .map(|_| {
                combiner
                    .identity_locals(s, &self.acc_types)
                    .map(|(locals, _)| locals)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let count = constant(s, &json!(private_accumulators), "int64")?;
        let advance = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, count));
        let (loop_start, loop_end, loop_step) = if narrow_loop {
            // Runtime launch validation proves 0 <= E <= 2^20.
            // t <= 511, step=2048, and the final increment is <2^21.
            // Only this physical induction variable narrows. Semantic
            // coordinates and every pointer expression remain signed i64.
            let ty =
                cubecl_core::ir::ElemType::UInt(cubecl_core::ir::UIntKind::U32).to_type(s.ctx());
            let cast = |v| s.register_with_result(&CastOp::new(s.ctx_mut(), ty, v));
            (
                cast(if uniform_loop { zero } else { unit }),
                cast(reduction_extent),
                cast(advance),
            )
        } else {
            (
                if uniform_loop { zero } else { unit },
                reduction_extent,
                advance,
            )
        };
        let loop_op = RangeLoopOp::new(s.ctx_mut(), loop_start, loop_end, loop_step);
        let iteration = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let iteration = if narrow_loop {
            child.register_with_result(&CastOp::new(child.ctx_mut(), ity, iteration))
        } else {
            iteration
        };
        let base = if uniform_loop {
            child.register_with_result(&IAddOp::new(child.ctx_mut(), iteration, unit))
        } else {
            iteration
        };
        let value_ids = operand_ids(op);
        let body = closure(&value_ids, &self.ops, ready);
        // Reference-derived mechanism experiment: protect/collect all
        // scalar values before updating independent accumulators. The
        // semantic lazy bodies are unchanged and remain inside guards.
        // Inactive values combine the identity into accumulators that
        // start at the identity (+0 added to +0 for sum). For sum, keep
        // the RN/no-FTZ policy: the neutral additions rely on it (NaN
        // payloads are not a sum contract).
        let mut batch = Vec::new();
        for (i, accumulator) in accumulators.iter().enumerate() {
            let offset = constant(&child, &json!(i as u32 * cooperation), "int64")?;
            let coordinate =
                child.register_with_result(&IAddOp::new(child.ctx_mut(), base, offset));
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                coordinate,
                reduction_extent,
            ));
            // Inactive pending values stay at the identity, so the
            // unconditional batch update leaves the accumulator as is.
            let pending = batched_loads
                .then(|| {
                    combiner
                        .identity_locals(&child, &self.acc_types)
                        .map(|(locals, _)| locals)
                })
                .transpose()?;
            // Guard the access itself, not a later select of its value.
            branch(&child, live, |c| {
                let args = self.args(coordinate);
                let mut values = ready.clone();
                emit(c, &body, arrays, outer, &args, &mut values)?;
                let operands: Vec<_> = value_ids.iter().map(|id| values[*id]).collect();
                if let Some(ptr) = &pending {
                    let lifted = combiner.lift(c, &operands, Some(coordinate))?;
                    for (p, v) in ptr.iter().zip(&lifted) {
                        c.register(&StoreOp::new(c.ctx_mut(), *p, *v));
                    }
                    return Ok(());
                }
                let old = load_all(c, accumulator);
                let new = combiner.accumulate(c, &old, &operands, Some(coordinate))?;
                store_all(c, accumulator, &new);
                Ok(())
            })?;
            if let Some(ptr) = pending {
                batch.push((accumulator.clone(), ptr));
            }
        }
        let update = |c: &Scope| -> Result<(), Error> {
            for (accumulator, ptr) in &batch {
                let value = load_all(c, ptr);
                let old = load_all(c, accumulator);
                let new = combiner.combine(c, &old, &value);
                store_all(c, accumulator, &new);
            }
            Ok(())
        };
        if uniform_loop {
            // Preserve even the frozen plan's inactive-update set.
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                base,
                reduction_extent,
            ));
            branch(&child, live, update)?;
        } else {
            update(&child)?;
        }
        child.terminate_yield();
        s.register(&loop_op);
        let mut values: Vec<_> = accumulators.iter().map(|a| load_all(s, a)).collect();
        // Both orders are balanced combines (ordinary FP32 adds for
        // sum). The explicit adjacent plan changes only this physical
        // merge, not semantic replay, chain assignment, collective order
        // or FP permissions.
        if private_merge == "adjacent" {
            let left = combiner.combine(s, &values[0], &values[1]);
            let right = combiner.combine(s, &values[2], &values[3]);
            values[0] = combiner.combine(s, &left, &right);
        } else {
            let mut stride = private_accumulators / 2;
            while stride != 0 {
                for i in 0..stride {
                    values[i] = combiner.combine(s, &values[i], &values[i + stride]);
                }
                stride /= 2;
            }
        }
        Ok(values.swap_remove(0))
    }

    /// One accumulator per unit, strided by the cooperation width; or, for
    /// Welford independent planes, several vector chains per lane reading
    /// chain i at offset i * cooperation * width. Compensation applies here.
    fn strided_chains(
        &self,
        s: &Scope,
        combiner: Combiner,
        op: &Value,
        ready: &HashMap<String, IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            vector_width,
            private_accumulators,
            private_merge,
            codegen: CodegenOptions {
                final_load_batch, ..
            },
            column,
            chained,
            unit,
            outer,
            zero,
            step,
            reduction_extent,
            valid,
            ref arrays,
            ..
        } = self;
        let fty = self.acc_ty(combiner.acc);
        let (accumulator, neutral) = combiner.identity_locals(s, &self.acc_types)?;
        // Welford "lanes": one accumulator per vector lane across the loop,
        // merged in lane order after it (Triton's R0_BLOCK accumulators;
        // CubeK keeps one per vector lane too).
        let mut lane_accumulators = Vec::new();
        if private_merge == "lanes" {
            lane_accumulators.push(accumulator.clone());
            for _ in 1..vector_width {
                lane_accumulators.push(combiner.identity_locals(s, &self.acc_types)?.0);
            }
        }
        let mut chains = vec![accumulator.clone()];
        for _ in 1..private_accumulators {
            chains.push(combiner.identity_locals(s, &self.acc_types)?.0);
        }
        let width = constant(s, &json!(vector_width), "int64")?;
        let begin = s.register_with_result(&IMulOp::new(s.ctx_mut(), unit, width));
        let chunk = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, width));
        let reduction_step = if private_accumulators > 1 {
            let count = constant(s, &json!(private_accumulators), "int64")?;
            s.register_with_result(&IMulOp::new(s.ctx_mut(), chunk, count))
        } else {
            chunk
        };
        // Triton's first Welford element per accumulator (`welford_reduce`
        // with `is_first`): mean = x, m2 = 0, weight = 1, without the
        // division the update from the empty accumulator costs. When every
        // unit's first vector lies inside the row (a constant extent of at
        // least one vector per unit), it initializes the lane accumulators
        // and the loop starts one step later.
        let peeled = !lane_accumulators.is_empty()
            && combiner.kind == CombinerKind::WelfordReduce
            && self.cooperation as u64 * vector_width as u64 <= self.extent_constant;
        let start = if peeled {
            let value_ids = operand_ids(op);
            let body = closure(&value_ids, &self.ops, ready);
            let lanes = reduction_vector_values(
                s,
                &body,
                arrays,
                outer,
                &self.args(begin),
                ready,
                (&value_ids, vector_width),
            )?;
            for (value, accumulator) in lanes.into_iter().zip(&lane_accumulators) {
                store_all(s, accumulator, &combiner.lift(s, &value, None)?);
            }
            s.register_with_result(&IAddOp::new(s.ctx_mut(), begin, chunk))
        } else if final_load_batch {
            zero
        } else {
            begin
        };
        let loop_op = RangeLoopOp::new(s.ctx_mut(), start, reduction_extent, reduction_step);
        let coordinate = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let coordinate = if final_load_batch {
            child.register_with_result(&IAddOp::new(child.ctx_mut(), coordinate, unit))
        } else {
            coordinate
        };
        let args = self.args(coordinate);
        let value_ids = operand_ids(op);
        let body = closure(&value_ids, &self.ops, ready);
        let operands = |values: &HashMap<String, IrValue>| -> Vec<IrValue> {
            value_ids.iter().map(|id| values[*id]).collect()
        };
        let mut local = ready.clone();
        // `value` holds one element's operand values; the final-load
        // probe (sum only) passes its lifted pending value, the same
        // single component.
        let accumulate = |c: &Scope,
                          accumulator: &[IrValue],
                          value: Vec<IrValue>,
                          coord: Option<IrValue>|
         -> Result<(), Error> {
            let old = load_all(c, accumulator);
            let new = if let Some(ptr) = correction {
                // Compensation is sum-only (one component).
                let low = c.register_with_result(&LoadOp::new(c.ctx_mut(), ptr));
                let (sum, low) = compensated_add(c, combiner.acc, old[0], low, value[0])?;
                c.register(&StoreOp::new(c.ctx_mut(), ptr, low));
                vec![sum]
            } else {
                combiner.accumulate(c, &old, &value, coord)?
            };
            store_all(c, accumulator, &new);
            Ok(())
        };
        if final_load_batch {
            // The already-established uniform-loop/grouped-load
            // expression, isolated to this one-chain final probe.
            let pending: Vec<_> = neutral
                .iter()
                .map(|n| {
                    let p = child.create_local_mut(fty, None);
                    child.register(&StoreOp::new(child.ctx_mut(), p, *n));
                    p
                })
                .collect();
            let live = child.register_with_result(&SLessThanOp::new(
                child.ctx_mut(),
                coordinate,
                reduction_extent,
            ));
            branch(&child, live, |c| {
                emit(c, &body, arrays, outer, &args, &mut local)?;
                let lifted = combiner.lift(c, &operands(&local), None)?;
                store_all(c, &pending, &lifted);
                Ok(())
            })?;
            let value = load_all(&child, &pending);
            accumulate(&child, &accumulator, value, None)?;
        } else if column {
            branch(&child, valid, |c| {
                emit(c, &body, arrays, outer, &args, &mut local)?;
                accumulate(c, &accumulator, operands(&local), Some(coordinate))?;
                Ok(())
            })?;
        } else if vector_width == 1 {
            emit(&child, &body, arrays, outer, &args, &mut local)?;
            accumulate(&child, &accumulator, operands(&local), Some(coordinate))?;
        } else if !lane_accumulators.is_empty() {
            self.lane_step(
                &child,
                (&body, &value_ids, ready),
                &lane_accumulators,
                coordinate,
                &accumulate,
            )?;
        } else {
            for (chain, accumulator) in chains.iter().enumerate() {
                let coordinate = if chain == 0 {
                    coordinate
                } else {
                    let offset = constant(&child, &json!(chain), "int64")?;
                    let offset =
                        child.register_with_result(&IMulOp::new(child.ctx_mut(), chunk, offset));
                    child.register_with_result(&IAddOp::new(child.ctx_mut(), coordinate, offset))
                };
                self.vector_step(
                    &child,
                    combiner,
                    (&body, &value_ids, ready),
                    accumulator,
                    coordinate,
                    &accumulate,
                )?;
            }
        }
        child.terminate_yield();
        s.register(&loop_op);
        if !lane_accumulators.is_empty() {
            let mut merged = load_all(s, &lane_accumulators[0]);
            for lane in &lane_accumulators[1..] {
                merged = combiner.combine(s, &merged, &load_all(s, lane));
            }
            return Ok(merged);
        }
        let mut values: Vec<_> = chains.iter().map(|a| load_all(s, a)).collect();
        if chained {
            // Triton's order: each chain (Triton's warp) reduces
            // across the plane first, then the chains merge.
            for value in &mut values {
                *value = combiner.butterfly(s, value.clone(), &[16, 8, 4, 2, 1])?;
            }
        }
        let mut stride = private_accumulators / 2;
        while stride != 0 {
            for i in 0..stride {
                values[i] = combiner.combine(s, &values[i], &values[i + stride]);
            }
            stride /= 2;
        }
        Ok(values.swap_remove(0))
    }

    /// Whether the vector at `coordinate` lies wholly inside the extent: a
    /// constant when the extent is a constant multiple of the width, so the
    /// compiler drops the ragged tail (Triton unrolls and predicates instead;
    /// a branch per vector cost 12 times its branch instructions, 6.1).
    fn full_vector(&self, s: &Scope, coordinate: IrValue) -> Result<IrValue, Error> {
        if self.exact_vectors {
            return constant(s, &json!(true), "bool");
        }
        let offset = constant(s, &json!(self.vector_width - 1), "int64")?;
        let last = s.register_with_result(&IAddOp::new(s.ctx_mut(), coordinate, offset));
        Ok(s.register_with_result(&SLessThanOp::new(s.ctx_mut(), last, self.reduction_extent)))
    }

    /// One vector at `coordinate`, each lane into its own accumulator when the
    /// vector lies wholly inside the extent; the guarded scalar tail, element
    /// by element into its lane's accumulator, otherwise.
    fn lane_step(
        &self,
        child: &Scope,
        (body, value_ids, ready): (&[Value], &[&str], &HashMap<String, IrValue>),
        accumulators: &[Vec<IrValue>],
        coordinate: IrValue,
        accumulate: &impl Fn(&Scope, &[IrValue], Vec<IrValue>, Option<IrValue>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let args = self.args(coordinate);
        let full = self.full_vector(child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            body,
            arrays,
            outer,
            &args,
            ready,
            (value_ids, vector_width),
        )?;
        for (value, accumulator) in lanes.into_iter().zip(accumulators) {
            accumulate(&vector, accumulator, value, None)?;
        }
        vector.terminate_yield();
        let tail = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.else_block(child.ctx()),
        ));
        for (lane, accumulator) in accumulators.iter().enumerate() {
            let offset = constant(&tail, &json!(lane), "int64")?;
            let r = tail.register_with_result(&IAddOp::new(tail.ctx_mut(), coordinate, offset));
            let valid =
                tail.register_with_result(&SLessThanOp::new(tail.ctx_mut(), r, reduction_extent));
            branch(&tail, valid, |c| {
                let mut args = args.clone();
                args[slot] = r;
                let mut values = ready.clone();
                emit(c, body, arrays, outer, &args, &mut values)?;
                accumulate(
                    c,
                    accumulator,
                    value_ids.iter().map(|id| values[*id]).collect(),
                    Some(r),
                )
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        Ok(())
    }

    /// One vector of `vector_width` elements at `coordinate` into one chain's
    /// accumulator when it lies wholly inside the extent; the guarded scalar
    /// tail otherwise.
    fn vector_step(
        &self,
        child: &Scope,
        combiner: Combiner,
        (body, value_ids, ready): (&[Value], &[&str], &HashMap<String, IrValue>),
        accumulator: &[IrValue],
        coordinate: IrValue,
        accumulate: &impl Fn(&Scope, &[IrValue], Vec<IrValue>, Option<IrValue>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let args = self.args(coordinate);
        let full = self.full_vector(child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            body,
            arrays,
            outer,
            &args,
            ready,
            (value_ids, vector_width),
        )?;
        if !combiner.is_welford() {
            for (lane, value) in lanes.into_iter().enumerate() {
                let coord = if combiner.is_arg() {
                    if lane == 0 {
                        Some(coordinate)
                    } else {
                        let off = constant(&vector, &json!(lane), "int64")?;
                        Some(vector.register_with_result(&IAddOp::new(
                            vector.ctx_mut(),
                            coordinate,
                            off,
                        )))
                    }
                } else {
                    None
                };
                accumulate(&vector, accumulator, value, coord)?;
            }
        } else {
            // Welford: the contiguous lanes combine as a balanced
            // pair tree (Triton's per-thread lanes), so equal
            // weights meet with ratio exactly 1/2; then one
            // combine into the accumulator.
            let mut level = lanes
                .iter()
                .map(|v| combiner.lift(&vector, v, None))
                .collect::<Result<Vec<_>, _>>()?;
            while level.len() > 1 {
                level = level
                    .chunks(2)
                    .map(|pair| match pair {
                        [a, b] => combiner.combine(&vector, a, b),
                        [a] => a.clone(),
                        _ => unreachable!(),
                    })
                    .collect();
            }
            let old = load_all(&vector, accumulator);
            let new = combiner.combine(&vector, &old, &level[0]);
            store_all(&vector, accumulator, &new);
        }
        vector.terminate_yield();
        let tail = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.else_block(child.ctx()),
        ));
        for lane in 0..vector_width {
            let offset = constant(&tail, &json!(lane), "int64")?;
            let r = tail.register_with_result(&IAddOp::new(tail.ctx_mut(), coordinate, offset));
            let valid =
                tail.register_with_result(&SLessThanOp::new(tail.ctx_mut(), r, reduction_extent));
            branch(&tail, valid, |c| {
                let mut args = args.clone();
                args[slot] = r;
                let mut values = ready.clone();
                emit(c, body, arrays, outer, &args, &mut values)?;
                accumulate(
                    c,
                    accumulator,
                    value_ids.iter().map(|id| values[*id]).collect(),
                    Some(r),
                )?;
                Ok(())
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        Ok(())
    }

    /// Combine every unit's partial into the reduced value all units read.
    fn cross_unit(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        if self.planes {
            Ok(if self.chained {
                // The chains already reduced across the plane.
                broadcast(s, &partial)
            } else if self.codegen.final_plane {
                // CubeK's independent Plane body and lane-zero writer,
                // using the retained Triton/ATen descending merge order.
                // Generic FSum uses a different order on the CUDA target.
                combiner.butterfly(s, partial, &[16, 8, 4, 2, 1])?
            } else {
                combiner.plane(s, &partial)?
            })
        } else if self.plane_shared {
            self.plane_shared(s, combiner, partial)
        } else {
            self.shared_tree(s, combiner, partial, correction)
        }
    }

    /// Plane collectives, one shared slot per plane, then plane 0 combines
    /// the slots and its leader publishes the result.
    fn plane_shared(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            codegen: CodegenOptions { owner_result, .. },
            reference512,
            shared_size,
            unit,
            zero,
            ..
        } = self;
        let shared = self.shared_slots(combiner);
        let owner_value = owner_result
            .then(|| {
                combiner
                    .identity_locals(s, &self.acc_types)
                    .map(|(locals, _)| locals)
            })
            .transpose()?;
        // The reference-derived plan fixes the complete butterfly
        // order as well as private work assignment. Existing plans
        // retain the generic plane polyfill unchanged.
        let plane_value = if reference512 {
            combiner.butterfly(s, partial, &[16, 8, 4, 2, 1])?
        } else {
            combiner.plane(s, &partial)?
        };
        let divisor = constant(s, &json!(32), "int64")?;
        let plane_id = s.register_with_result(&SDivOp::new(s.ctx_mut(), unit, divisor));
        let plane_lane = s.register_with_result(&SRemOp::new(s.ctx_mut(), unit, divisor));
        let leader = s.register_with_result(&IEqualOp::new(s.ctx_mut(), plane_lane, zero));
        branch(s, leader, |c| {
            for (&(comp_ty, array), value) in shared.iter().zip(&plane_value) {
                self.shared_store(c, comp_ty, pointer(c, array, plane_id), *value);
            }
            Ok(())
        })?;
        sync(s);
        let first_plane = s.register_with_result(&IEqualOp::new(s.ctx_mut(), plane_id, zero));
        branch(s, first_plane, |c| {
            // Lanes beyond the plane count keep the identity.
            let (local, _) = combiner.identity_locals(c, &self.acc_types)?;
            let count = constant(c, &json!(shared_size), "int64")?;
            let live = c.register_with_result(&SLessThanOp::new(c.ctx_mut(), plane_lane, count));
            branch(c, live, |a| {
                for (&(comp_ty, array), l) in shared.iter().zip(&local) {
                    let value = self.shared_load(a, comp_ty, pointer(a, array, plane_lane));
                    a.register(&StoreOp::new(a.ctx_mut(), *l, value));
                }
                Ok(())
            })?;
            let value = load_all(c, &local);
            let final_value = if reference512 {
                // Only the first half-warp is read by the output
                // owner; distances <=8 never mix it with identity lanes.
                combiner.butterfly(c, value, &[8, 4, 2, 1])?
            } else {
                combiner.plane(c, &value)?
            };
            if let Some(local) = &owner_value {
                // Every lane in plane 0 keeps its own result; only unit
                // zero consumes it under the existing outer-store guard.
                store_all(c, local, &final_value);
            } else {
                branch(c, leader, |a| {
                    for (&(comp_ty, array), value) in shared.iter().zip(&final_value) {
                        self.shared_store(a, comp_ty, pointer(a, array, zero), *value);
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        Ok(if let Some(local) = &owner_value {
            load_all(s, local)
        } else {
            sync(s);
            shared
                .iter()
                .map(|&(comp_ty, array)| self.shared_load(s, comp_ty, pointer(s, array, zero)))
                .collect()
        })
    }

    /// Every unit publishes its partial, then a halving tree over shared
    /// scratch with a barrier per level; compensated residuals ride along.
    fn shared_tree(
        &self,
        s: &Scope,
        combiner: Combiner,
        partial: Vec<IrValue>,
        correction: Option<IrValue>,
    ) -> Result<Vec<IrValue>, Error> {
        let &Kernel {
            compensated,
            cooperation,
            unit,
            lane_outer,
            zero,
            ..
        } = self;
        let shared = self.shared_slots(combiner);
        for (&(comp_ty, array), value) in shared.iter().zip(&partial) {
            let target = pointer(s, array, self.shared_index(s, unit));
            self.shared_store(s, comp_ty, target, *value);
        }
        // Compensation is sum-only: its residuals share component 0's
        // array, offset by the cooperation width.
        let correction_ptr = |c: &Scope, r: IrValue| {
            let delta = constant(c, &json!(cooperation), "int64").unwrap();
            let index = c.register_with_result(&IAddOp::new(c.ctx_mut(), r, delta));
            pointer(c, shared[0].1, index)
        };
        if let Some(c) = correction {
            let low = s.register_with_result(&LoadOp::new(s.ctx_mut(), c));
            s.register(&StoreOp::new(s.ctx_mut(), correction_ptr(s, unit), low));
        }
        sync(s);
        let levels = cooperation.ilog2();
        for stride in (0..levels).rev().map(|i| 1 << i) {
            let width = constant(s, &json!(stride), "int64")?;
            let active = s.register_with_result(&SLessThanOp::new(s.ctx_mut(), unit, width));
            branch(s, active, |child| {
                let rhs_unit =
                    child.register_with_result(&IAddOp::new(child.ctx_mut(), unit, width));
                let mut lhs_ptr = Vec::new();
                let mut rhs_ptr = Vec::new();
                for &(comp_ty, array) in &shared {
                    lhs_ptr.push((
                        comp_ty,
                        pointer(child, array, self.shared_index(child, unit)),
                    ));
                    rhs_ptr.push((
                        comp_ty,
                        pointer(child, array, self.shared_index(child, rhs_unit)),
                    ));
                }
                let lhs: Vec<_> = lhs_ptr
                    .iter()
                    .map(|&(comp_ty, p)| self.shared_load(child, comp_ty, p))
                    .collect();
                let rhs: Vec<_> = rhs_ptr
                    .iter()
                    .map(|&(comp_ty, p)| self.shared_load(child, comp_ty, p))
                    .collect();
                let new = if compensated {
                    let lhs_low_ptr = correction_ptr(child, unit);
                    let lhs_low =
                        child.register_with_result(&LoadOp::new(child.ctx_mut(), lhs_low_ptr));
                    let rhs_low = child.register_with_result(&LoadOp::new(
                        child.ctx_mut(),
                        correction_ptr(child, rhs_unit),
                    ));
                    let (sum, low) = compensated_add(child, combiner.acc, lhs[0], lhs_low, rhs[0])?;
                    let low =
                        child.register_with_result(&FAddOp::new(child.ctx_mut(), low, rhs_low));
                    child.register(&StoreOp::new(child.ctx_mut(), lhs_low_ptr, low));
                    vec![sum]
                } else {
                    combiner.combine(child, &lhs, &rhs)
                };
                for (&(comp_ty, p), v) in lhs_ptr.iter().zip(&new) {
                    self.shared_store(child, comp_ty, p, *v);
                }
                Ok(())
            })?;
            sync(s);
        }
        let high: Vec<_> = shared
            .iter()
            .map(|&(comp_ty, array)| {
                let root = pointer(s, array, lane_outer);
                self.shared_load(s, comp_ty, root)
            })
            .collect();
        Ok(if compensated {
            let low = s.register_with_result(&LoadOp::new(s.ctx_mut(), correction_ptr(s, zero)));
            vec![s.register_with_result(&FAddOp::new(s.ctx_mut(), high[0], low))]
        } else {
            high
        })
    }

    /// Outer-scope (per-row) stores together under unit zero, then
    /// reduction-scope (per-element) stores together in one strided loop over
    /// the extent; each group replays the union of its stores' dependency
    /// closures once (Triton's single second loop; CubeK's paired writers).
    /// A group of one store emits exactly that store's former body.
    fn stores(&self, s: &Scope, ready: &HashMap<String, IrValue>) -> Result<(), Error> {
        let &Kernel {
            column,
            unit,
            outer,
            zero,
            step,
            reduction_extent,
            valid,
            ref arrays,
            ..
        } = self;
        let group = |per_row: bool| -> Option<Vec<Value>> {
            let stores: Vec<&Value> = self
                .ops
                .iter()
                .filter(|op| op["op"] == "store" && (op["iteration_scope"] == "outer") == per_row)
                .collect();
            if stores.is_empty() {
                return None;
            }
            let ids: Vec<&str> = stores.iter().flat_map(|op| operand_ids(op)).collect();
            let mut body = closure(&ids, &self.ops, ready);
            body.extend(stores.into_iter().cloned());
            Some(body)
        };
        if let Some(body) = group(true) {
            let leader = s.register_with_result(&IEqualOp::new(s.ctx_mut(), unit, zero));
            branch(s, leader, |child| {
                let args = self.args(zero);
                if column {
                    branch(child, valid, |c| {
                        emit(c, &body, arrays, outer, &args, &mut ready.clone())
                    })
                } else {
                    emit(child, &body, arrays, outer, &args, &mut ready.clone())
                }
            })?;
        }
        if let Some(mut body) = group(false) {
            // The per-element pass re-reads what the reduction pass read: its
            // last use, loaded as streaming (Triton's evict_first second loop;
            // without it L1 drops part of the row first, bead 4z8.33).
            let reductions: Vec<&str> = self
                .ops
                .iter()
                .filter(|op| op["op"] == "reduction")
                .flat_map(operand_ids)
                .collect();
            let reduced: HashSet<u64> = closure(&reductions, &self.ops, &HashMap::new())
                .iter()
                .filter(|op| op["op"] == "load")
                .filter_map(|op| op["buffer"].as_u64())
                .collect();
            for op in body.iter_mut().filter(|op| {
                op["op"] == "load" && op["buffer"].as_u64().is_some_and(|b| reduced.contains(&b))
            }) {
                op["streaming"] = json!(true);
            }
            if self.vector_width > 1 && !column && vector_stores(&body, self.slot) {
                return self.vector_elements(s, &body, ready);
            }
            let loop_op = RangeLoopOp::new(s.ctx_mut(), unit, reduction_extent, step);
            let coordinate = loop_op.iter_var(s.ctx());
            let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
            let args = self.args(coordinate);
            if column {
                branch(&child, valid, |c| {
                    emit(c, &body, arrays, outer, &args, &mut ready.clone())
                })?;
            } else {
                emit(&child, &body, arrays, outer, &args, &mut ready.clone())?;
            }
            child.terminate_yield();
            s.register(&loop_op);
        }
        Ok(())
    }

    /// The per-element pass of a vector row plan, with the reduction pass's
    /// vectors: one vector load per buffer and one vector store per output
    /// (Triton's 128-bit second loop; scalar elements issued four times the
    /// memory instructions, wide-reduction-workgroups 6.1). A vector that does
    /// not lie wholly inside the extent runs as guarded scalar elements.
    fn vector_elements(
        &self,
        s: &Scope,
        body: &[Value],
        ready: &HashMap<String, IrValue>,
    ) -> Result<(), Error> {
        let &Kernel {
            vector_width,
            unit,
            step,
            outer,
            reduction_extent,
            slot,
            ref arrays,
            ..
        } = self;
        let (stores, compute): (Vec<&Value>, Vec<&Value>) =
            body.iter().partition(|op| op["op"] == "store");
        let compute: Vec<Value> = compute.into_iter().cloned().collect();
        let stored: Vec<&str> = stores
            .iter()
            .map(|op| op["args"][0].as_str().ok_or("store operand"))
            .collect::<Result<_, _>>()?;
        if stores
            .iter()
            .any(|op| reduction_coefficient(&op["index"], Some(slot)) != Some(1))
        {
            return Err(
                "vector per-element store requires a unit reduction-axis coefficient".into(),
            );
        }
        let width = constant(s, &json!(vector_width), "int64")?;
        let begin = s.register_with_result(&IMulOp::new(s.ctx_mut(), unit, width));
        let chunk = s.register_with_result(&IMulOp::new(s.ctx_mut(), step, width));
        let loop_op = RangeLoopOp::new(s.ctx_mut(), begin, reduction_extent, chunk);
        let coordinate = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let args = self.args(coordinate);
        let full = self.full_vector(&child, coordinate)?;
        let vector_branch = IfOp::new(child.ctx_mut(), full);
        let vector = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.then_block(child.ctx()),
        ));
        let lanes = reduction_vector_values(
            &vector,
            &compute,
            arrays,
            outer,
            &args,
            ready,
            (&stored, vector_width),
        )?;
        for (position, op) in stores.iter().enumerate() {
            let dtype = op["dtype"].as_str().ok_or("store dtype")?;
            let base = index(&vector, &op["index"], outer, &args)?;
            let array = arrays[op["buffer"].as_u64().ok_or("store buffer")? as usize];
            // 16-byte transactions: a float32 store of eight lanes (a 16-bit
            // row upcast, as under autocast) is two of four; a float64 store
            // of four/eight lanes is two/four of two (16-byte double2).
            let size = crate::ir::elem_bytes(dtype)?;
            let per = vector_width.min(16 / size);
            for chunk in 0..vector_width / per {
                let offset = constant(&vector, &json!(chunk * per), "int64")?;
                let coordinate =
                    vector.register_with_result(&IAddOp::new(vector.ctx_mut(), base, offset));
                if op["validate"] == true {
                    validate_line(&vector, op, coordinate, per)?;
                }
                let ptr = vector_pointer(&vector, pointer(&vector, array, coordinate), dtype, per)?;
                let value = vector.register_with_result(&CompositeConstructOp::new(
                    vector.ctx_mut(),
                    vector_type(&vector, dtype, per)?,
                    lanes[chunk * per..(chunk + 1) * per]
                        .iter()
                        .map(|lane| lane[position])
                        .collect(),
                ));
                vector.register(&StoreOp::new(vector.ctx_mut(), ptr, value));
            }
        }
        vector.terminate_yield();
        let tail = child.branch_child(OpInserter::new_at_block_end(
            vector_branch.else_block(child.ctx()),
        ));
        for lane in 0..vector_width {
            let offset = constant(&tail, &json!(lane), "int64")?;
            let r = tail.register_with_result(&IAddOp::new(tail.ctx_mut(), coordinate, offset));
            let valid =
                tail.register_with_result(&SLessThanOp::new(tail.ctx_mut(), r, reduction_extent));
            branch(&tail, valid, |c| {
                let mut args = args.clone();
                args[slot] = r;
                emit(c, body, arrays, outer, &args, &mut ready.clone())
            })?;
        }
        tail.terminate_yield();
        child.register(&vector_branch);
        child.terminate_yield();
        s.register(&loop_op);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_merge_rejects_invalid_chain_count_before_ir_construction() {
        for count in [0, 1, 2, 3, 5] {
            let error = build_physical(
                &json!({}),
                [256, 1, 1],
                "plane_shared_load_batch",
                1,
                count,
                "adjacent",
            )
            .err()
            .expect("invalid adjacent chain count must fail locally");
            assert_eq!(
                error.to_string(),
                "adjacent private merge requires four accumulators"
            );
        }
    }

    fn f64_reduction_descriptor(rtype: &str, with_component: bool) -> Value {
        let mut ops = vec![
            json!({"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": "float64",
                   "semantic_dtype": "float64",
                   "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}}),
            json!({"op": "reduction", "id": "r", "args": ["x"], "dtype": "float64",
                   "semantic_dtype": "float64", "source_dtype": "float64",
                   "accumulator_dtype": "float64", "reduction_type": rtype}),
        ];
        if with_component {
            ops.push(
                json!({"op": "reduction_component", "id": "m2", "args": ["r"],
                            "index": 1, "dtype": "float64", "semantic_dtype": "float64"}),
            );
            ops.push(
                json!({"op": "store", "args": ["m2"], "buffer": 1, "dtype": "float64",
                            "semantic_dtype": "float64", "index": {"op": "linear"},
                            "iteration_scope": "outer"}),
            );
        } else {
            ops.push(
                json!({"op": "store", "args": ["r"], "buffer": 1, "dtype": "float64",
                            "semantic_dtype": "float64", "index": {"op": "linear"},
                            "iteration_scope": "outer"}),
            );
        }
        json!({
            "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_f64_red_test",
            "buffers": [
                {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ],
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true}
            ],
            "ops": ops
        })
    }

    #[test]
    fn float64_reductions_build_across_native_plans_and_reject_frozen_f32_templates() {
        let sum = f64_reduction_descriptor("sum", false);
        build_physical(&sum, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
        build_physical(
            &sum,
            [256, 1, 1],
            "shared_tree_compensated",
            1,
            1,
            "halving",
        )
        .unwrap();
        build_physical(&sum, [256, 1, 1], "plane_shared", 2, 1, "halving").unwrap();
        build_physical(&sum, [32, 4, 1], "independent_planes", 1, 1, "halving").unwrap();
        build_physical(&sum, [32, 4, 1], "coalesced_columns", 1, 1, "halving").unwrap();

        // Frozen f32 templates reject float64.
        assert!(
            build_physical(
                &sum,
                [512, 1, 1],
                "plane_shared_reference512",
                1,
                4,
                "adjacent"
            )
            .is_err()
        );
        let mut small_sum = sum.clone();
        small_sum["reduction_extent"] = json!({"op": "constant", "value": 9});
        assert!(
            build_physical_codegen(
                &small_sum,
                [32, 4, 1],
                "independent_planes",
                1,
                1,
                "halving",
                CodegenOptions {
                    final_plane: true,
                    ..Default::default()
                },
            )
            .is_err()
        );

        for rtype in ["max", "min"] {
            let d = f64_reduction_descriptor(rtype, false);
            build_physical(&d, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
            build_physical(&d, [256, 1, 1], "plane_shared", 2, 1, "halving").unwrap();
        }
        let welf = f64_reduction_descriptor("welford_reduce", true);
        build_physical(&welf, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
        build_physical(&welf, [256, 1, 1], "plane_shared", 2, 1, "lanes").unwrap();

        // Mixed float32 + float64 multi-reduction builds cleanly on native cooperative plans.
        let mixed = json!({
            "schema": 3, "index_dtype": "int64", "entrypoint": "cubecl5_mixed_f32_f64",
            "buffers": [
                {"access": "read", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "read", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                 "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "float32", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]},
                {"access": "write", "dtype": "float64", "offset": {"op": "constant", "value": 0},
                 "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
            ],
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true}
            ],
            "ops": [
                {"op": "load", "id": "a", "args": [], "buffer": 0, "dtype": "float32",
                 "semantic_dtype": "float32",
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
                {"op": "load", "id": "b", "args": [], "buffer": 1, "dtype": "float64",
                 "semantic_dtype": "float64",
                 "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
                {"op": "reduction", "id": "ra", "args": ["a"], "dtype": "float32",
                 "semantic_dtype": "float32", "source_dtype": "float32",
                 "accumulator_dtype": "float32", "reduction_type": "sum"},
                {"op": "reduction", "id": "rb", "args": ["b"], "dtype": "float64",
                 "semantic_dtype": "float64", "source_dtype": "float64",
                 "accumulator_dtype": "float64", "reduction_type": "sum"},
                {"op": "store", "args": ["ra"], "buffer": 2, "dtype": "float32",
                 "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "args": ["rb"], "buffer": 3, "dtype": "float64",
                 "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        build_physical(&mixed, [256, 1, 1], "shared_tree", 1, 1, "halving").unwrap();
        build_physical(&mixed, [256, 1, 1], "plane_shared", 1, 1, "halving").unwrap();
    }

    #[test]
    fn integer_bool_prod_any_xor_build_and_compile_to_cuda_and_check_shared_accounting() {
        use cubecl_cpp::{
            shared::{CompilationOptions, CppCompiler},
            target::Cuda,
        };
        use cubecl_runtime::compiler::Compiler;

        let make = |rtype: &str, ty: &str| {
            json!({
                "schema": 3, "index_dtype": "int64",
                "entrypoint": format!("cubecl5_{rtype}_{ty}_test"),
                "buffers": [
                    {"access": "read", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                     "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]},
                    {"access": "write", "dtype": ty, "offset": {"op": "constant", "value": 0},
                     "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}
                ],
                "numel": {"op": "scalar", "slot": 0},
                "outer": {"op": "scalar", "slot": 0},
                "reduction_extent": {"op": "scalar", "slot": 1},
                "scalars": [
                    {"dtype": "int64", "id": 0, "positive": true},
                    {"dtype": "int64", "id": 1, "positive": true}
                ],
                "ops": [
                    {"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": ty,
                     "semantic_dtype": ty,
                     "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}},
                    {"op": "reduction", "id": "r", "args": ["x"], "dtype": ty,
                     "semantic_dtype": ty, "source_dtype": ty,
                     "accumulator_dtype": ty, "reduction_type": rtype},
                    {"op": "store", "args": ["r"], "buffer": 1, "dtype": ty,
                     "semantic_dtype": ty, "index": {"op": "linear"},
                     "iteration_scope": "outer"}
                ]
            })
        };

        let mut compiler = CppCompiler::<Cuda>::default();
        let opts = CompilationOptions::default();

        for (rtype, ty) in [
            ("sum", "int8"),
            ("sum", "int16"),
            ("sum", "int32"),
            ("sum", "int64"),
            ("sum", "uint8"),
            ("sum", "bool"),
            ("prod", "float32"),
            ("prod", "float64"),
            ("prod", "int8"),
            ("prod", "int32"),
            ("prod", "int64"),
            ("prod", "uint8"),
            ("prod", "bool"),
            ("max", "int8"),
            ("max", "int64"),
            ("max", "uint8"),
            ("max", "bool"),
            ("min", "int16"),
            ("min", "int32"),
            ("min", "uint8"),
            ("min", "bool"),
            ("any", "bool"),
            ("xor_sum", "int8"),
            ("xor_sum", "int32"),
            ("xor_sum", "int64"),
            ("xor_sum", "uint8"),
            ("xor_sum", "bool"),
        ] {
            let d = make(rtype, ty);
            for (wg, strat) in [
                ([256, 1, 1], "shared_tree"),
                ([256, 1, 1], "plane_shared"),
                ([32, 4, 1], "independent_planes"),
                ([32, 4, 1], "coalesced_columns"),
            ] {
                let def = build_physical(&d, wg, strat, 1, 1, "halving")
                    .unwrap_or_else(|e| panic!("build {rtype}/{ty} {strat}: {e}"));
                let compiled = compiler
                    .compile(def, &opts)
                    .unwrap_or_else(|e| panic!("compile {rtype}/{ty} {strat}: {e}"));
                // Signed integer sum/prod must never emit UB-prone signed add/mul
                // directly on the signed accumulator type without unsigned wrap.
                if matches!(rtype, "sum" | "prod")
                    && matches!(ty, "int8" | "int16" | "int32" | "int64")
                {
                    assert!(
                        compiled.source.contains("uint"),
                        "expected unsigned wrapping reinterpretation in {rtype}/{ty} {strat}:\n{}",
                        compiled.source
                    );
                }
                if strat == "independent_planes" {
                    assert_eq!(compiled.shared_memory_size, 0);
                }
            }
            // Float-sum-only compensated plan must reject integer/bool sum and all non-sum combiners.
            assert!(
                build_physical(&d, [256, 1, 1], "shared_tree_compensated", 1, 1, "halving")
                    .is_err(),
                "shared_tree_compensated must reject {rtype}/{ty}"
            );
        }

        // Verify shared-memory byte accounting against launcher.c's 56 B/unit guard.
        let mut worst_case = SharedArities::default();
        worst_case.record(Combiner {
            kind: CombinerKind::WelfordReduce,
            acc: AccType::F64,
        });
        worst_case.record(Combiner {
            kind: CombinerKind::WelfordReduce,
            acc: AccType::F32,
        });
        worst_case.record(Combiner {
            kind: CombinerKind::Sum,
            acc: AccType::I64,
        });
        worst_case.record(Combiner {
            kind: CombinerKind::Sum,
            acc: AccType::I32,
        });
        // 3*8 (f64) + 3*4 (f32) + 1*8 (i64) + 1*4 (i32) = 48 B/unit (plus 1 more i64 slot for
        // argmax(i64) in Checkpoint 3 -> 56 B/unit <= launcher.c 56 * units, 28672 <= 49152).
        assert_eq!(worst_case.total_bytes(1), 48);
        assert_eq!(worst_case.total_bytes(512), 48 * 512);
        assert!(worst_case.total_bytes(512) + 8 * 512 <= 56 * 512);
        assert!(worst_case.total_bytes(512) + 8 * 512 <= 49152);
    }

    #[test]
    fn arg_reductions_compile_to_cuda_and_verify_worst_case_56b_shared_accounting() {
        use cubecl_cpp::{
            shared::{CompilationOptions, CppCompiler},
            target::Cuda,
        };
        use cubecl_runtime::compiler::Compiler;

        let mut compiler = CppCompiler::<Cuda>::default();
        let opts = CompilationOptions::default();

        for (rtype, val_ty) in [
            ("argmax", "float32"),
            ("argmin", "float64"),
            ("argmax", "int8"),
            ("argmin", "int64"),
            ("argmax", "uint8"),
            ("argmin", "bool"),
            ("argmax_value", "float32"),
            ("argmin_value", "int32"),
            ("argmax_with_value", "float32"),
            ("argmin_with_value", "int64"),
        ] {
            let is_with_val = matches!(rtype, "argmax_with_value" | "argmin_with_value");
            let out_ty = if matches!(rtype, "argmax" | "argmin") {
                "int64"
            } else {
                val_ty
            };
            let mut buffers = vec![
                json!({"access": "read", "dtype": val_ty, "offset": {"op": "constant", "value": 0},
                       "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                       "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}]}),
                json!({"access": "write", "dtype": out_ty, "offset": {"op": "constant", "value": 0},
                       "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}),
            ];
            let mut ops = vec![
                json!({"op": "load", "id": "x", "args": [], "buffer": 0, "dtype": val_ty,
                       "semantic_dtype": val_ty,
                       "index": {"op": "add", "args": [{"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]}, {"op": "reduction"}]}}),
                json!({"op": "reduction", "id": "r", "args": ["x"], "dtype": out_ty,
                       "semantic_dtype": out_ty, "source_dtype": val_ty,
                       "accumulator_dtype": val_ty, "reduction_type": rtype}),
            ];
            if is_with_val {
                buffers.push(json!({"access": "write", "dtype": "int64", "offset": {"op": "constant", "value": 0},
                       "size": [{"op": "scalar", "slot": 0}], "stride": [{"op": "constant", "value": 1}]}));
                ops.push(
                    json!({"op": "reduction_component", "id": "v", "args": ["r"], "index": 0,
                       "dtype": val_ty, "semantic_dtype": val_ty}),
                );
                ops.push(
                    json!({"op": "reduction_component", "id": "idx", "args": ["r"], "index": 1,
                       "dtype": "int64", "semantic_dtype": "int64"}),
                );
                ops.push(json!({"op": "store", "args": ["v"], "buffer": 1, "dtype": val_ty,
                       "semantic_dtype": val_ty, "index": {"op": "linear"}, "iteration_scope": "outer"}));
                ops.push(json!({"op": "store", "args": ["idx"], "buffer": 2, "dtype": "int64",
                       "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}));
            } else {
                ops.push(json!({"op": "store", "args": ["r"], "buffer": 1, "dtype": out_ty,
                       "semantic_dtype": out_ty, "index": {"op": "linear"}, "iteration_scope": "outer"}));
            }
            let d = json!({
                "schema": 3, "index_dtype": "int64",
                "entrypoint": format!("cubecl5_{rtype}_{val_ty}_test"),
                "buffers": buffers,
                "numel": {"op": "scalar", "slot": 0},
                "outer": {"op": "scalar", "slot": 0},
                "reduction_extent": {"op": "scalar", "slot": 1},
                "scalars": [
                    {"dtype": "int64", "id": 0, "positive": true},
                    {"dtype": "int64", "id": 1, "positive": true}
                ],
                "ops": ops
            });
            for (wg, strat, vw) in [
                ([256, 1, 1], "shared_tree", 1),
                ([256, 1, 1], "plane_shared", 1),
                ([32, 4, 1], "independent_planes", 1),
                ([32, 4, 1], "coalesced_columns", 1),
            ] {
                let def = build_physical(&d, wg, strat, vw, 1, "halving")
                    .unwrap_or_else(|e| panic!("build {rtype}/{val_ty} {strat}: {e}"));
                let compiled = compiler
                    .compile(def, &opts)
                    .unwrap_or_else(|e| panic!("compile {rtype}/{val_ty} {strat}: {e}"));
                if strat == "independent_planes" {
                    assert_eq!(compiled.shared_memory_size, 0);
                }
            }
            if val_ty == "float32" {
                let def = build_physical(&d, [256, 1, 1], "plane_shared", 4, 1, "halving")
                    .unwrap_or_else(|e| panic!("vec4 {rtype}/{val_ty}: {e}"));
                compiler.compile(def, &opts).unwrap();
            }
            assert!(
                build_physical(&d, [256, 1, 1], "shared_tree_compensated", 1, 1, "halving")
                    .is_err()
            );
        }

        // Exact worst-case 4-reduction shared-memory accounting against launcher.c (56 B/unit <= 49152 B).
        let mut worst = SharedArities::default();
        worst.record(Combiner {
            kind: CombinerKind::WelfordReduce,
            acc: AccType::F64,
        });
        worst.record(Combiner {
            kind: CombinerKind::ArgMaxWithValue,
            acc: AccType::I64,
        });
        worst.record(Combiner {
            kind: CombinerKind::WelfordReduce,
            acc: AccType::F32,
        });
        worst.record(Combiner {
            kind: CombinerKind::Sum,
            acc: AccType::I32,
        });
        assert_eq!(worst.total_bytes(1), 56);
        assert_eq!(worst.total_bytes(512), 56 * 512);
        assert!(worst.total_bytes(512) <= 49152);
    }
}
