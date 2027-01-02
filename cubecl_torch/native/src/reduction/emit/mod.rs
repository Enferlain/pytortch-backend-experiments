//! The cooperative reduction emitter: one builder for every reduction
//! strategy, plus the offline codegen probes selected by `CodegenOptions`.
mod chains;
mod combine;
#[cfg(test)]
mod tests;

use super::analysis::{
    bind_coordinate, dependencies, index_value_ids, operand_ids, validate_description,
};
use super::combiner::{AccType, Combiner, compensated_add};
use super::vector::reduction_coefficient;
use crate::ir::{branch, constant, elem};
use crate::semantic::index;
use cubecl_core::{
    compute::KernelBuilder,
    ir::{
        AddressType, Builtin, OpInserter, Scope,
        dialect::{
            branch::{RangeLoopOp, ReturnOp},
            cmp::SLessThanOp,
            general::{CastOp, ReadBuiltinOp, ReadScalarOp},
            math::{IAddOp, IMulOp},
            memory::{LoadOp, StoreOp},
            synchronization::{SyncOp, SyncScope, SyncScopeAttr},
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

fn sync_plane(s: &Scope) {
    s.register(&SyncOp::new(
        s.ctx_mut(),
        SyncScopeAttr::new(SyncScope::Plane),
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

fn ops_have_indirect(ops: &[Value]) -> bool {
    ops.iter().any(|op| {
        op["op"] == "indirect"
            || op["body"]
                .as_array()
                .is_some_and(|body| ops_have_indirect(body))
    })
}

fn ops_have_atomic(ops: &[Value]) -> bool {
    ops.iter().any(|op| {
        op["op"] == "atomic_add"
            || op["body"]
                .as_array()
                .is_some_and(|body| ops_have_atomic(body))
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
        for id in index_value_ids(&op["index"]) {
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
    if vector_width > 1 && ops_have_indirect(ops) {
        return Err("reduction vector indirect addressing unsupported".into());
    }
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
    let column = matches!(
        strategy,
        "coalesced_columns" | "coalesced_columns_compensated"
    );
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
    let compensated = matches!(
        strategy,
        "shared_tree_compensated" | "coalesced_columns_compensated"
    );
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
    let has_indirect = ops_have_indirect(ops);
    let kernel = Kernel {
        vector_width,
        has_indirect,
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
    let has_read_write = buffers.iter().any(|b| b["access"] == "read_write");
    let can_fuse_pre_stores =
        column && !has_indirect && !has_read_write && !ops_have_atomic(&kernel.ops);
    branch(&b, collective_guard, |s| {
        let mut ready = HashMap::new();
        let reductions: Vec<_> = kernel
            .ops
            .iter()
            .filter(|op| op["op"] == "reduction")
            .collect();
        let mut fused_store_indices: HashSet<usize> = HashSet::new();
        if column {
            // Identify reduction-independent reduction-scope stores (e.g. GEGLU/activation
            // backward gradients written alongside a column bias sum) so they fuse into
            // Layer 0's single coalesced DRAM pass instead of triggering a second pass.
            let pre_stores: Vec<usize> = if can_fuse_pre_stores {
                let red_and_comp_ids: HashSet<&str> = kernel
                    .ops
                    .iter()
                    .filter(|op| {
                        matches!(op["op"].as_str(), Some("reduction" | "reduction_component"))
                    })
                    .filter_map(|op| op["id"].as_str())
                    .collect();
                let empty_ready = HashSet::new();
                kernel
                    .ops
                    .iter()
                    .enumerate()
                    .filter(|(_, op)| op["op"] == "store" && op["iteration_scope"] == "reduction")
                    .filter(|(_, op)| {
                        let mut needed = HashSet::new();
                        for a in operand_ids(op)
                            .into_iter()
                            .chain(index_value_ids(&op["index"]))
                        {
                            dependencies(a, &kernel.ops, &empty_ready, &mut needed);
                        }
                        !needed
                            .iter()
                            .any(|id| red_and_comp_ids.contains(id.as_str()))
                    })
                    .map(|(idx, _)| idx)
                    .collect()
            } else {
                Vec::new()
            };
            // Group independent reductions into dependency layers so multi-output column
            // reductions (e.g. 2-10 norm/modulation weight & bias grads) share ONE
            // coalesced pass over DRAM per barrier layer.
            let mut remaining: Vec<&Value> = reductions.clone();
            let mut resolved_ids: HashSet<String> = HashSet::new();
            let mut layers: Vec<Vec<&Value>> = Vec::new();
            while !remaining.is_empty() {
                let mut unresolved_ids: HashSet<&str> = HashSet::new();
                for &op in &remaining {
                    let id = op["id"].as_str().unwrap();
                    unresolved_ids.insert(id);
                    for comp in kernel.ops.iter().filter(|c| {
                        c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id)
                    }) {
                        unresolved_ids.insert(comp["id"].as_str().unwrap());
                    }
                }
                let mut layer = Vec::new();
                let mut next_remaining = Vec::new();
                for &op in &remaining {
                    let mut needed = HashSet::new();
                    for a in operand_ids(op) {
                        dependencies(a, &kernel.ops, &resolved_ids, &mut needed);
                    }
                    if needed.iter().any(|id| unresolved_ids.contains(id.as_str())) {
                        next_remaining.push(op);
                    } else {
                        layer.push(op);
                    }
                }
                if layer.is_empty() {
                    return Err("cyclic reduction dependencies".into());
                }
                for &op in &layer {
                    let id = op["id"].as_str().unwrap();
                    resolved_ids.insert(id.to_string());
                    for comp in kernel.ops.iter().filter(|c| {
                        c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id)
                    }) {
                        resolved_ids.insert(comp["id"].as_str().unwrap().to_string());
                    }
                }
                layers.push(layer);
                remaining = next_remaining;
            }
            let total_reductions = reductions.len();
            let mut emitted_reductions = 0usize;
            for (layer_idx, layer) in layers.iter().enumerate() {
                let layer_stores: &[usize] = if layer_idx == 0 { &pre_stores } else { &[] };
                if layer.len() == 1 && layer_stores.is_empty() {
                    let op = layer[0];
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
                    let partial = kernel.strided_chains(s, combiner, op, &ready, correction)?;
                    let sum = kernel.cross_unit(s, combiner, partial, correction)?;
                    let id = op["id"].as_str().unwrap();
                    for component in kernel.ops.iter().filter(|c| {
                        c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id)
                    }) {
                        let index = component["index"].as_u64().unwrap() as usize;
                        ready.insert(component["id"].as_str().unwrap().into(), sum[index]);
                    }
                    ready.insert(id.into(), combiner.output(&sum));
                    emitted_reductions += 1;
                    if emitted_reductions < total_reductions {
                        sync(s);
                    }
                } else {
                    kernel.fused_column_layer(
                        s,
                        layer,
                        layer_stores,
                        &mut ready,
                        &mut emitted_reductions,
                        total_reductions,
                    )?;
                    fused_store_indices.extend(layer_stores.iter().copied());
                }
            }
        } else {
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
                for component in kernel.ops.iter().filter(|c| {
                    c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id)
                }) {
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
        }
        // Ensure all reduction-pass loads of any read_write buffer complete
        // before epilogue stores mutate that buffer (zero diff on pure kernels).
        if has_read_write {
            if planes {
                sync_plane(s);
            } else {
                sync(s);
            }
        }
        kernel.stores(s, &ready, &fused_store_indices)
    })?;
    b.register(&ReturnOp::new(b.ctx_mut()));
    Ok(b.build())
}

/// What the per-reduction phases share: the physical plan, and the IR values
/// fixed before the reduction loop (unit mapping, extents, scratch).
struct Kernel<'a> {
    vector_width: usize,
    /// True when the descriptor contains any `"indirect"` op (top-level or inside `masked`).
    has_indirect: bool,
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

    pub(super) fn emit_ops(
        &self,
        s: &Scope,
        ops: &[Value],
        args: &[IrValue],
        values: &mut HashMap<String, IrValue>,
    ) -> Result<(), Error> {
        if self.has_indirect {
            crate::effects::emit(s, ops, &self.arrays, self.outer, args, values)
        } else {
            crate::semantic::emit(s, ops, &self.arrays, self.outer, args, values)
        }
    }

    fn shared_index(&self, s: &Scope, r: IrValue) -> IrValue {
        let stride = constant(s, &json!(self.outputs), "int64").unwrap();
        let scaled = s.register_with_result(&IMulOp::new(s.ctx_mut(), r, stride));
        s.register_with_result(&IAddOp::new(s.ctx_mut(), scaled, self.lane_outer))
    }

    /// Single-pass coalesced-column reduction for a dependency layer of one or more
    /// independent reductions plus optional reduction-independent `reduction`-scope stores.
    fn fused_column_layer(
        &self,
        s: &Scope,
        layer: &[&Value],
        layer_stores: &[usize],
        ready: &mut HashMap<String, IrValue>,
        emitted_reductions: &mut usize,
        total_reductions: usize,
    ) -> Result<(), Error> {
        let mut states = Vec::with_capacity(layer.len());
        for &op in layer {
            let combiner = Combiner::from_descriptor(op)?;
            let (accumulator, _) = combiner.identity_locals(s, &self.acc_types)?;
            let acc_ty = self.acc_ty(combiner.acc);
            let correction = self.compensated.then(|| s.create_local_mut(acc_ty, None));
            if let Some(c) = correction {
                s.register(&StoreOp::new(
                    s.ctx_mut(),
                    c,
                    constant(s, &json!(0.0), combiner.acc.name())?,
                ));
            }
            states.push((op, combiner, accumulator, correction));
        }

        let store_set: HashSet<usize> = layer_stores.iter().copied().collect();
        let ready_keys: HashSet<String> = ready.keys().cloned().collect();
        let mut needed: HashSet<String> = HashSet::new();
        for &op in layer {
            for a in operand_ids(op) {
                dependencies(a, &self.ops, &ready_keys, &mut needed);
            }
        }
        for &idx in layer_stores {
            let op = &self.ops[idx];
            for a in operand_ids(op)
                .into_iter()
                .chain(index_value_ids(&op["index"]))
            {
                dependencies(a, &self.ops, &ready_keys, &mut needed);
            }
        }
        let body: Vec<Value> = self
            .ops
            .iter()
            .enumerate()
            .filter(|(idx, op)| {
                store_set.contains(idx)
                    || (!matches!(
                        op["op"].as_str(),
                        Some("reduction" | "reduction_component" | "store")
                    ) && op["id"].as_str().is_some_and(|id| needed.contains(id)))
            })
            .map(|(_, op)| op.clone())
            .collect();

        let loop_op = RangeLoopOp::new(s.ctx_mut(), self.unit, self.reduction_extent, self.step);
        let coordinate = loop_op.iter_var(s.ctx());
        let child = s.branch_child(OpInserter::new_at_block_end(loop_op.loop_body(s.ctx())));
        let args = self.args(coordinate);
        branch(&child, self.valid, |c| {
            let mut local = ready.clone();
            self.emit_ops(c, &body, &args, &mut local)?;
            for (op, combiner, accumulator, correction) in &states {
                let value: Vec<IrValue> = operand_ids(op).iter().map(|id| local[*id]).collect();
                let old = load_all(c, accumulator);
                let new = if let Some(ptr) = *correction {
                    let low = c.register_with_result(&LoadOp::new(c.ctx_mut(), ptr));
                    let (sum, low) = compensated_add(c, combiner.acc, old[0], low, value[0])?;
                    c.register(&StoreOp::new(c.ctx_mut(), ptr, low));
                    vec![sum]
                } else {
                    combiner.accumulate(c, &old, &value, Some(coordinate))?
                };
                store_all(c, accumulator, &new);
            }
            Ok(())
        })?;
        child.terminate_yield();
        s.register(&loop_op);

        for (op, combiner, accumulator, correction) in states {
            let partial = load_all(s, &accumulator);
            let sum = self.cross_unit(s, combiner, partial, correction)?;
            let id = op["id"].as_str().unwrap();
            for component in self
                .ops
                .iter()
                .filter(|c| c["op"] == "reduction_component" && c["args"][0].as_str() == Some(id))
            {
                let index = component["index"].as_u64().unwrap() as usize;
                ready.insert(component["id"].as_str().unwrap().into(), sum[index]);
            }
            ready.insert(id.into(), combiner.output(&sum));
            *emitted_reductions += 1;
            if *emitted_reductions < total_reductions {
                sync(s);
            }
        }
        Ok(())
    }
}
