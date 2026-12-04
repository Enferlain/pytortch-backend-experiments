//! Generic composed-reduction lowering over `cubek-reduce::compose`.
//!
//! Architecture intentionally separates two layers:
//! 1. **Layer 1 — Semantic Stage-DAG & Liveness ([`SemanticStageDag`])**: pure
//!    dataflow analysis over Inductor schema-3 SSA ops inferring `Outer` vs
//!    `Element` domains, topological reduction barrier depths, region partitions
//!    (`PerElement`, `Barrier`, `PerOuter`), and exact semantic cross-stage live
//!    cuts (`ElementLive`, `OuterLive`) with defining sub-DAGs. Contains zero
//!    physical retention or kernel-mapping choices.
//! 2. **Layer 2 — Transitional Physical Retention Policy ([`RetentionPlan`])**:
//!    consumes `&SemanticStageDag` purely as read-only semantic input and
//!    decides how each semantic live value is realized in `HeldRow` mode
//!    (`Retain`, `RetainNarrowed`, `Reload`, `Recompute`) versus `Streaming`
//!    mode, producing minimal dead-op-free op slices per stage. These bridge-local
//!    heuristics are intentionally transitional physical policy kept behind a
//!    strict boundary from [`SemanticStageDag`] so CubeK can later own alternative
//!    retention, reloading, and recomputation strategies without touching
//!    semantic analysis.
//!
//! Reuses [`crate::fusion`] (`RecordedBuffer`, `build_array_table`,
//! `gather_lanes`, `int64`, `to_int64`, `lane_offset`) and
//! [`cubecl_stage0::replay::emit_with_seeds`] for multi-stage IR emission over
//! CubeK's [`ComposeStage0`], [`ComposeOuterStage`], [`ComposeStage1`], and
//! [`HeldLineFamily`] extension traits.

use crate::fusion::{RecordedBuffer, build_array_table, int64, to_int64};
use cubecl::frontend::assign;
use cubecl::ir::{
    ElemType, ExpandValue, FloatKind, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        general::{CastOp, ReinterpretCastOp},
        math::IMulOp,
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    pliron::{r#type::Typed, value::Value as IrValue},
    types::VectorType,
};
use cubecl::prelude::*;
use cubecl::tile::Geometry;
use cubecl::unexpanded;
use cubecl_stage0::replay;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::{
    ComposeCandidate, ComposeOuterStage, ComposePrepared, ComposeRoutineProblem, ComposeStage0,
    ComposeStage1, HeldLineFamily, Stage0Output, Stage0OutputExpand,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

type Error = Box<dyn std::error::Error>;

/// Maximum 32-bit words allowed in the `PerOuter -> Stage1` broadcast cut.
pub const MAX_OUTER_LIVE_WORDS: usize = 16;

// ===========================================================================
// Layer 1: Pure Semantic Stage-DAG & Liveness Analysis
// ===========================================================================

/// Iteration domain of a recorded schema-3 SSA op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    Outer,
    Element,
}

/// One reduction op inside a barrier layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BarrierReduction {
    pub op_index: usize,
    pub id: String,
    pub operand_id: String,
    pub reduction_type: String,
    pub accumulator_dtype: String,
    pub dtype: String,
}

/// One semantic cross-stage live SSA value and its minimal defining sub-DAG
/// inside its producer region.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct LiveValue {
    pub id: String,
    pub dtype: String,
    pub domain: Domain,
    /// Descriptor op indices (sorted in program order) forming the minimal
    /// defining sub-DAG of `id` inside its producer stage.
    pub defining_ops: Vec<usize>,
}

/// Pure semantic stage-DAG derived deterministically from a schema-3 descriptor.
/// Contains zero physical retention or kernel-mapping decisions.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SemanticStageDag {
    pub op_domains: Vec<Domain>,
    pub op_depths: Vec<usize>,
    /// Number of sequential reduction barrier layers (`K`).
    pub barrier_count: usize,
    /// `PerElement(k)` op indices for `k in 0..=K`.
    pub per_element_ops: Vec<Vec<usize>>,
    /// `Barrier(k)` reductions at depth `k + 1` for `k in 0..K`.
    pub barriers: Vec<Vec<BarrierReduction>>,
    /// `PerOuter(k)` op indices at depth `k + 1` (plus depth-0 `Outer` stores).
    pub per_outer_ops: Vec<Vec<usize>>,
    /// Reduction-scope store op indices (in descriptor order).
    pub reduction_stores: Vec<usize>,
    /// Outer-scope store op indices (in descriptor order).
    pub outer_stores: Vec<usize>,
    /// Semantic `ElementLive(0 -> 1)`: `Element`-domain SSA ops at depth 0
    /// consumed by any op in `PerElement(1)` (or depth-0 reduction stores).
    pub element_live: Vec<LiveValue>,
    /// Semantic `OuterLive(0 -> 1)`: non-constant `Outer`-domain SSA ops
    /// (depth 0 or depth 1) consumed by any op in `PerElement(1)`.
    pub outer_live: Vec<LiveValue>,
}

/// Recursively checks whether an Inductor index expression references `{"op": "reduction"}`.
pub(crate) fn index_uses_reduction(index: &Value) -> bool {
    if index["op"].as_str() == Some("reduction") {
        return true;
    }
    index["args"]
        .as_array()
        .is_some_and(|args| args.iter().any(index_uses_reduction))
}

/// Recursively checks whether an Inductor index expression references `{"op": "linear"}`.
pub(crate) fn index_uses_linear(index: &Value) -> bool {
    if index["op"].as_str() == Some("linear") {
        return true;
    }
    index["args"]
        .as_array()
        .is_some_and(|args| args.iter().any(index_uses_linear))
}

fn op_args(op: &Value) -> Vec<&str> {
    op["args"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

/// Computes the sorted op indices forming the minimal backward closure of
/// `roots` within `ops`, stopping at (and excluding) any op whose `id` is in
/// `stop_ids`.
fn backward_closure(
    ops: &[Value],
    index_by_id: &HashMap<&str, usize>,
    roots: &[usize],
    stop_ids: &HashSet<&str>,
) -> Vec<usize> {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = Vec::new();
    for &r in roots {
        if let Some(id) = ops[r]["id"].as_str()
            && stop_ids.contains(id)
        {
            continue;
        }
        if visited.insert(r) {
            stack.push(r);
        }
    }
    while let Some(idx) = stack.pop() {
        for arg in op_args(&ops[idx]) {
            if stop_ids.contains(arg) {
                continue;
            }
            if let Some(&arg_idx) = index_by_id.get(arg)
                && visited.insert(arg_idx)
            {
                stack.push(arg_idx);
            }
        }
    }
    let mut sorted: Vec<usize> = visited.into_iter().collect();
    sorted.sort_unstable();
    sorted
}

/// Computes the sorted op indices forming the backward closure of `root_ids`,
/// stopping at (and excluding) `stop_ids`.
fn backward_closure_ids(
    ops: &[Value],
    index_by_id: &HashMap<&str, usize>,
    root_ids: &[&str],
    stop_ids: &HashSet<&str>,
) -> Vec<usize> {
    let roots: Vec<usize> = root_ids
        .iter()
        .filter(|id| !stop_ids.contains(**id))
        .filter_map(|id| index_by_id.get(id).copied())
        .collect();
    backward_closure(ops, index_by_id, &roots, stop_ids)
}

impl SemanticStageDag {
    /// Performs pure semantic domain inference, barrier layering, and cross-stage
    /// liveness analysis on a validated schema-3 descriptor.
    pub fn analyze(descriptor: &Value) -> Result<Self, Error> {
        replay::validate(descriptor)?;
        let ops = descriptor["ops"].as_array().ok_or("operations missing")?;
        for op in ops {
            let name = op["op"].as_str().unwrap_or("");
            if matches!(
                name,
                "masked"
                    | "indirect"
                    | "reduction_component"
                    | "atomic_add"
                    | "rand"
                    | "randn"
                    | "load_seed"
            ) {
                return Err(format!("composed reduce: {name} is not covered").into());
            }
        }

        let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            if let Some(id) = op["id"].as_str() {
                index_by_id.insert(id, i);
            }
        }

        // 1. Domain inference (`Outer` vs `Element`) and topological reduction depth `d(op)`.
        let mut op_domains = Vec::with_capacity(ops.len());
        let mut op_depths = Vec::with_capacity(ops.len());
        let mut max_depth = 0usize;

        for op in ops {
            let name = op["op"].as_str().ok_or("op name missing")?;
            let args = op_args(op);
            let mut max_arg_depth = 0usize;
            let mut any_elem_arg = false;
            for a in &args {
                let &arg_idx = index_by_id
                    .get(a)
                    .ok_or_else(|| Error::from(format!("op argument {a:?} undefined")))?;
                max_arg_depth = max_arg_depth.max(op_depths[arg_idx]);
                if op_domains[arg_idx] == Domain::Element {
                    any_elem_arg = true;
                }
            }
            let (domain, depth) = match name {
                "constant" | "scalar_value" => (Domain::Outer, 0),
                "load" | "index" => {
                    let dom = if index_uses_reduction(&op["index"]) {
                        Domain::Element
                    } else {
                        Domain::Outer
                    };
                    (dom, 0)
                }
                "reduction" => (Domain::Outer, max_arg_depth + 1),
                "store" => {
                    let scope = op["iteration_scope"]
                        .as_str()
                        .ok_or("store iteration_scope missing")?;
                    match scope {
                        "outer" => (Domain::Outer, max_arg_depth),
                        "reduction" => (Domain::Element, max_arg_depth),
                        other => {
                            return Err(format!(
                                "composed reduce: unknown store iteration_scope {other:?}"
                            )
                            .into());
                        }
                    }
                }
                _ => (
                    if any_elem_arg {
                        Domain::Element
                    } else {
                        Domain::Outer
                    },
                    max_arg_depth,
                ),
            };
            max_depth = max_depth.max(depth);
            op_domains.push(domain);
            op_depths.push(depth);
        }

        // 2. Group ops into regions: PerElement(k), Barrier(k), PerOuter(k).
        let barrier_count = max_depth;
        let mut per_element_ops = vec![Vec::new(); barrier_count + 1];
        let mut barriers = vec![Vec::new(); barrier_count];
        let mut per_outer_ops = vec![Vec::new(); barrier_count];
        let mut reduction_stores = Vec::new();
        let mut outer_stores = Vec::new();

        for (i, op) in ops.iter().enumerate() {
            let name = op["op"].as_str().unwrap_or("");
            let depth = op_depths[i];
            let domain = op_domains[i];
            match name {
                "reduction" => {
                    let id = op["id"].as_str().ok_or("reduction id missing")?.to_string();
                    let operand_id = op["args"][0]
                        .as_str()
                        .ok_or("reduction operand missing")?
                        .to_string();
                    let reduction_type = op["reduction_type"]
                        .as_str()
                        .ok_or("reduction_type missing")?
                        .to_string();
                    let accumulator_dtype = op["accumulator_dtype"]
                        .as_str()
                        .ok_or("accumulator_dtype missing")?
                        .to_string();
                    let dtype = op["dtype"]
                        .as_str()
                        .ok_or("reduction dtype missing")?
                        .to_string();
                    barriers[depth - 1].push(BarrierReduction {
                        op_index: i,
                        id,
                        operand_id,
                        reduction_type,
                        accumulator_dtype,
                        dtype,
                    });
                }
                "store" => {
                    if domain == Domain::Outer {
                        outer_stores.push(i);
                        if barrier_count > 0 {
                            let layer = depth.saturating_sub(1);
                            per_outer_ops[layer].push(i);
                        }
                    } else {
                        reduction_stores.push(i);
                        // Place all reduction-scope stores in the post-barrier consumer
                        // region when a barrier exists so Stage 0 remains read-only.
                        let layer = if barrier_count > 0 {
                            depth.max(1)
                        } else {
                            depth
                        };
                        per_element_ops[layer].push(i);
                    }
                }
                _ => {
                    if domain == Domain::Element {
                        per_element_ops[depth].push(i);
                    } else if depth > 0 {
                        per_outer_ops[depth - 1].push(i);
                    }
                }
            }
        }

        // 3. Semantic cross-stage live cuts for K >= 1 (`PerElement(0)` / `PerOuter(0)` -> `PerElement(1)`).
        let mut element_live = Vec::new();
        let mut outer_live = Vec::new();
        if barrier_count >= 1 {
            // Ops actually evaluated in Stage 0 (backward closure of Barrier(0) reduction operands).
            // Depth-0 `Element` ops outside this set (e.g. post-barrier weights `w[r]` or Stage-1-only
            // inputs like `gate[x, r]`) are scheduled lazily in Stage 1 rather than bloating `ElementLive`.
            let empty_stop: HashSet<&str> = HashSet::new();
            let barrier0_operands: Vec<&str> =
                barriers[0].iter().map(|r| r.operand_id.as_str()).collect();
            let stage0_computed: HashSet<usize> =
                backward_closure_ids(ops, &index_by_id, &barrier0_operands, &empty_stop)
                    .into_iter()
                    .collect();

            // Find every op needed to evaluate `PerElement(1)` stores.
            let stage1_stores: Vec<usize> = reduction_stores
                .iter()
                .copied()
                .filter(|&i| op_depths[i] <= 1)
                .collect();
            // Walk backward from `stage1_stores`, stopping at:
            //   - any `Element`-domain op in `stage0_computed` (enters `element_live`)
            //   - any non-constant `Outer`-domain op at depth <= 1 (enters `outer_live`)
            let mut visited_s1: HashSet<usize> = HashSet::new();
            let mut stack: Vec<usize> = Vec::new();
            let mut elem_live_indices: HashSet<usize> = HashSet::new();
            let mut outer_live_indices: HashSet<usize> = HashSet::new();

            for &s in &stage1_stores {
                if visited_s1.insert(s) {
                    stack.push(s);
                }
            }
            while let Some(idx) = stack.pop() {
                for arg in op_args(&ops[idx]) {
                    let arg_idx = index_by_id[arg];
                    let arg_op = &ops[arg_idx];
                    let arg_name = arg_op["op"].as_str().unwrap_or("");
                    if matches!(arg_name, "constant" | "scalar_value") {
                        // Constants and runtime scalar values are re-emitted locally with zero cross-stage cost.
                        continue;
                    }
                    match (op_domains[arg_idx], op_depths[arg_idx]) {
                        (Domain::Element, 0) if stage0_computed.contains(&arg_idx) => {
                            elem_live_indices.insert(arg_idx);
                        }
                        (Domain::Outer, d) if d <= 1 => {
                            outer_live_indices.insert(arg_idx);
                        }
                        _ => {
                            if visited_s1.insert(arg_idx) {
                                stack.push(arg_idx);
                            }
                        }
                    }
                }
            }

            let mut elem_sorted: Vec<usize> = elem_live_indices.into_iter().collect();
            elem_sorted.sort_unstable();
            for idx in elem_sorted {
                let op = &ops[idx];
                let id = op["id"].as_str().ok_or("live op id missing")?.to_string();
                let dtype = op["dtype"]
                    .as_str()
                    .ok_or("live op dtype missing")?
                    .to_string();
                let defining_ops = backward_closure(ops, &index_by_id, &[idx], &empty_stop);
                element_live.push(LiveValue {
                    id,
                    dtype,
                    domain: Domain::Element,
                    defining_ops,
                });
            }

            let red_stop: HashSet<&str> = barriers[0].iter().map(|r| r.id.as_str()).collect();
            let mut outer_sorted: Vec<usize> = outer_live_indices.into_iter().collect();
            outer_sorted.sort_unstable();
            for idx in outer_sorted {
                let op = &ops[idx];
                let id = op["id"].as_str().ok_or("live op id missing")?.to_string();
                let dtype = op["dtype"]
                    .as_str()
                    .ok_or("live op dtype missing")?
                    .to_string();
                let defining_ops = backward_closure(ops, &index_by_id, &[idx], &red_stop);
                outer_live.push(LiveValue {
                    id,
                    dtype,
                    domain: Domain::Outer,
                    defining_ops,
                });
            }
        }

        Ok(Self {
            op_domains,
            op_depths,
            barrier_count,
            per_element_ops,
            barriers,
            per_outer_ops,
            reduction_stores,
            outer_stores,
            element_live,
            outer_live,
        })
    }

    /// Validates Milestone-1 admission rules on the analyzed semantic stage DAG.
    pub fn check_milestone1(&self) -> Result<&BarrierReduction, Error> {
        if self.barrier_count == 0 {
            return Err("composed reduce: kernel contains no reduction".into());
        }
        if self.barrier_count > 1 {
            return Err(format!(
                "composed reduce: Milestone 1 covers 1 reduction barrier, found {} sequential barriers",
                self.barrier_count
            )
            .into());
        }
        let barrier = &self.barriers[0];
        if barrier.len() != 1 {
            return Err(format!(
                "composed reduce: Milestone 1 covers 1 reduction, found {} reductions",
                barrier.len()
            )
            .into());
        }
        let red = &barrier[0];
        if red.reduction_type != "sum" {
            return Err(format!(
                "composed reduce: Milestone 1 covers sum reductions, found {}",
                red.reduction_type
            )
            .into());
        }
        if red.accumulator_dtype != "float32" {
            return Err(format!(
                "composed reduce: Milestone 1 covers float32-accumulated sum, found {}",
                red.accumulator_dtype
            )
            .into());
        }
        if self.reduction_stores.is_empty() {
            return Err(
                "composed reduce: no reduction-scope stores (handled by fused_reduce)".into(),
            );
        }
        Ok(red)
    }
}

// ===========================================================================
// Layer 2: Physical Retention Policy (Separate from Semantic Liveness)
// ===========================================================================

/// Physical realization decision for one semantic `ElementLive(0 -> 1)` value
/// under `HeldRow` mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RetentionChoice {
    /// Retain the SSA value directly in `HeldRow`.
    Retain { id: String, dtype: String },
    /// Retain a strictly narrower source `load` in `HeldRow` and replay the
    /// widening cast in Stage 1 bit-identically.
    RetainNarrowed {
        source_id: String,
        source_dtype: String,
    },
    /// Reload an outer-broadcast load (e.g. `w[r]`) in Stage 1 instead of
    /// consuming per-element registers.
    Reload,
    /// Recompute a cheap unary/cast op in Stage 1 from an already-retained or
    /// reloaded input.
    Recompute,
}

/// One register-held live slot carried from `Stage0` to `Stage1` in `HeldRow` mode.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RetainedSlot {
    pub id: String,
    pub elem: ElemType,
}

/// One broadcast `OuterLive` scalar carried from `OuterStage` to `Stage1` in
/// `word_offset .. word_offset + word_count` of `Sequence<u32>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OuterLiveSlot {
    pub id: String,
    pub elem: ElemType,
    pub word_offset: usize,
    pub word_count: usize,
}

/// Number of 32-bit words needed to pack a scalar of `elem` into `Sequence<u32>`.
pub(crate) fn outer_words_for_elem(elem: ElemType) -> Result<usize, Error> {
    match elem {
        ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
        | ElemType::Int(IntKind::I32 | IntKind::I16 | IntKind::I8)
        | ElemType::UInt(UIntKind::U32 | UIntKind::U16 | UIntKind::U8)
        | ElemType::Bool => Ok(1),
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64) => Ok(2),
        other => Err(format!("composed reduce: unsupported outer_live dtype {other:?}").into()),
    }
}

/// Transitional bridge-local physical retention plan derived strictly from
/// `&SemanticStageDag` without mutating or coupling back into semantic analysis.
///
/// The initial `HeldRow`/`Streaming` heuristics (`Retain`, `RetainNarrowed`,
/// `Reload`, `Recompute`) live behind this boundary so future CubeK policies
/// can choose among alternative retained representations or recomputation
/// strategies cleanly.
#[derive(Clone, Debug)]
pub struct RetentionPlan {
    /// Per-semantic-live-value decision (`(semantic_id, choice)`).
    #[allow(dead_code)]
    pub choices: Vec<(String, RetentionChoice)>,
    /// Deduplicated register-held slots for `HeldRow` mode.
    pub retained_slots: Vec<RetainedSlot>,
    /// Broadcast `OuterLive` slots with 32-bit word layout.
    pub outer_live_slots: Vec<OuterLiveSlot>,
    /// Total 32-bit words broadcast from `OuterStage` to `Stage1`.
    pub outer_live_words: usize,
    /// Sum of byte sizes per element across `retained_slots`.
    pub live_bytes_per_elem: usize,
    /// Minimal bound op lists (with reduction coord bound to scalar slot 0).
    pub stage0_held_ops: Vec<Value>,
    pub stage0_streaming_ops: Vec<Value>,
    pub outer_ops: Vec<Value>,
    pub stage1_held_ops: Vec<Value>,
    pub stage1_streaming_ops: Vec<Value>,
}

fn is_outer_broadcast_load(op: &Value, has_outer_rows: bool) -> bool {
    has_outer_rows
        && op["op"].as_str() == Some("load")
        && index_uses_reduction(&op["index"])
        && !index_uses_linear(&op["index"])
}

fn is_cheap_unary_recompute(op: &Value) -> bool {
    matches!(op["op"].as_str(), Some("cast" | "neg" | "abs"))
}

fn is_finite_nonzero_float_const(op: &Value) -> bool {
    op["op"].as_str() == Some("constant")
        && op["dtype"]
            .as_str()
            .is_some_and(|d| matches!(d, "float32" | "float16" | "bfloat16" | "float64"))
        && op["value"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v != 0.0)
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn largest_pow2_dividing(v: usize, cap: usize) -> usize {
    if cap <= 1 {
        return 1;
    }
    if v == 0 {
        return 1usize << cap.ilog2();
    }
    let g = gcd_usize(v, cap);
    let p2 = g.isolate_lowest_one();
    p2.max(1)
}

/// Largest power of two dividing `lane_count` that is guaranteed to divide
/// `index(linear, runtime_scalars, r_base)` for every `linear >= 0` and every
/// `r_base = line * lane_count`.
fn index_vec_alignment(
    index: &Value,
    reduction_slot: usize,
    runtime_scalars: &[i64],
    lane_count: usize,
) -> usize {
    if lane_count <= 1 {
        return 1;
    }
    fn expr_div(
        node: &Value,
        reduction_slot: usize,
        runtime_scalars: &[i64],
        lane_count: usize,
    ) -> usize {
        match node["op"].as_str() {
            Some("constant") => node["value"].as_i64().map_or(1, |c| {
                largest_pow2_dividing(c.unsigned_abs() as usize, lane_count)
            }),
            Some("scalar") => {
                let Some(slot) = node["slot"].as_u64().map(|v| v as usize) else {
                    return 1;
                };
                if slot == reduction_slot {
                    lane_count
                } else {
                    runtime_scalars.get(slot).map_or(1, |&v| {
                        largest_pow2_dividing(v.unsigned_abs() as usize, lane_count)
                    })
                }
            }
            Some("linear") => 1,
            Some("add") => node["args"].as_array().map_or(1, |args| {
                args.iter().fold(lane_count, |acc, a| {
                    gcd_usize(
                        acc,
                        expr_div(a, reduction_slot, runtime_scalars, lane_count),
                    )
                })
            }),
            Some("mul") => node["args"].as_array().map_or(1, |args| {
                args.iter().fold(1usize, |acc, a| {
                    acc.saturating_mul(expr_div(a, reduction_slot, runtime_scalars, lane_count))
                        .min(lane_count)
                })
            }),
            _ => 1,
        }
    }
    largest_pow2_dividing(
        expr_div(index, reduction_slot, runtime_scalars, lane_count),
        lane_count,
    )
}

/// Computes per-buffer safe vectorization width (a power of two dividing
/// `lane_count` and fitting within 16-byte transactions and runtime pointer
/// alignment) for all unit-stride loads/stores in `ops`.
fn compute_stage_vec_widths(
    ops: &[Value],
    total_buffers: usize,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    buf_aligns: &[usize],
    reduction_slot: usize,
    runtime_scalars: &[i64],
    lane_count: usize,
) -> Vec<usize> {
    if lane_count <= 1 {
        return vec![1; total_buffers];
    }
    let mut widths = vec![1usize; total_buffers];
    for b in 0..total_buffers {
        let elem_bytes = buffers[b].1.size();
        let align = buf_aligns.get(b).copied().unwrap_or(1).min(16);
        if elem_bytes > 0 && align >= elem_bytes {
            let max_elems = (align / elem_bytes).min(lane_count);
            widths[b] = largest_pow2_dividing(lane_count, max_elems);
        }
    }
    for op in ops {
        let kind = op["op"].as_str().unwrap_or("");
        if !matches!(kind, "load" | "store") || op["validate"] == true {
            continue;
        }
        let Some(b) = op["buffer"].as_u64().map(|v| v as usize) else {
            continue;
        };
        if b >= total_buffers {
            continue;
        }
        if replay::reduction_coefficient(&op["index"], Some(reduction_slot)) == Some(1) {
            let idx_align =
                index_vec_alignment(&op["index"], reduction_slot, runtime_scalars, lane_count);
            widths[b] = largest_pow2_dividing(gcd_usize(widths[b], idx_align), widths[b]);
        }
    }
    widths
}

impl RetentionPlan {
    /// Derives a physical retention plan from `dag` and `descriptor["ops"]`.
    ///
    /// `has_outer_rows` indicates whether the agreed layout has a non-trivial
    /// outer domain (`row_count > 1`): only then does a reduction-only load
    /// (`!index_uses_linear`) represent an outer-broadcast vector (`w[r]`)
    /// rather than a 1D full-domain input.
    pub fn from_semantic(
        dag: &SemanticStageDag,
        ops: &[Value],
        reduction: &BarrierReduction,
        has_outer_rows: bool,
        reduction_slot: usize,
    ) -> Result<Self, Error> {
        let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            if let Some(id) = op["id"].as_str() {
                index_by_id.insert(id, i);
            }
        }

        // Collect Stage-1 `add`/`sub` input IDs so physical retention does not
        // sever `fma(a, b, c)` contraction across Stage0->Stage1 or Outer->Stage1
        // boundaries when recomputing the multiply/constant-div in Stage 1 costs
        // no extra registers or DRAM traffic.
        let mut stage1_add_sub_inputs: HashSet<&str> = HashSet::new();
        for (i, op) in ops.iter().enumerate() {
            if dag.op_domains[i] == Domain::Element
                && dag.op_depths[i] >= 1
                && matches!(op["op"].as_str(), Some("add" | "sub"))
            {
                for arg in op_args(op) {
                    stage1_add_sub_inputs.insert(arg);
                }
            }
        }

        // 1. Decide `RetentionChoice` for each semantic `ElementLive` value.
        let mut choices: Vec<(String, RetentionChoice)> =
            Vec::with_capacity(dag.element_live.len());
        let mut retained_slots: Vec<RetainedSlot> = Vec::new();
        let mut retained_ids: HashSet<String> = HashSet::new();

        // Helper: inspect one operand of a `mul` feeding a Stage-1 `add`/`sub`
        // to see whether peeling the `mul` into Stage 1 needs 0 extra held bytes
        // (`Ok(None)`) or one leaf load slot (`Ok(Some((id, elem)))`).
        let classify_mul_operand = |arg_id: &str,
                                    retained_ids: &HashSet<String>|
         -> Result<Option<Option<(String, ElemType)>>, Error> {
            let Some(&arg_idx) = index_by_id.get(arg_id) else {
                return Ok(None);
            };
            let arg_op = &ops[arg_idx];
            let kind = arg_op["op"].as_str().unwrap_or("");
            if matches!(kind, "constant" | "scalar_value" | "index")
                || is_outer_broadcast_load(arg_op, has_outer_rows)
                || retained_ids.contains(arg_id)
            {
                return Ok(Some(None));
            }
            if kind == "load" {
                let dtype = arg_op["dtype"].as_str().ok_or("load dtype missing")?;
                return Ok(Some(Some((arg_id.to_string(), replay::elem(dtype)?))));
            }
            if kind == "cast"
                && let Some(src_id) = arg_op["args"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                && let Some(&src_idx) = index_by_id.get(src_id)
            {
                let src_op = &ops[src_idx];
                if src_op["op"].as_str() == Some("index")
                    || is_outer_broadcast_load(src_op, has_outer_rows)
                    || retained_ids.contains(src_id)
                {
                    return Ok(Some(None));
                }
                if src_op["op"].as_str() == Some("load") {
                    let arg_elem =
                        replay::elem(arg_op["dtype"].as_str().ok_or("cast dtype missing")?)?;
                    let src_elem =
                        replay::elem(src_op["dtype"].as_str().ok_or("cast src dtype missing")?)?;
                    if src_elem.size() <= arg_elem.size() {
                        return Ok(Some(Some((src_id.to_string(), src_elem))));
                    }
                }
            }
            Ok(None)
        };

        // First pass: handle coordinate index recomputes, outer-broadcast reloads,
        // widening-cast narrowing, FMA-preserving `mul` peeling, cheap unary
        // recomputes, and multi-input intermediates.
        for lv in &dag.element_live {
            let op = &ops[index_by_id[lv.id.as_str()]];
            if op["op"].as_str() == Some("index") {
                // Recomputing a coordinate expression from `(linear, r_lane)` costs no memory I/O.
                choices.push((lv.id.clone(), RetentionChoice::Recompute));
                continue;
            }
            if is_outer_broadcast_load(op, has_outer_rows) {
                choices.push((lv.id.clone(), RetentionChoice::Reload));
                continue;
            }
            // Check for pure cast of an index op, outer-broadcast load, or narrower load.
            if op["op"].as_str() == Some("cast")
                && let Some(src_id) = op["args"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                && let Some(&src_idx) = index_by_id.get(src_id)
            {
                let src_op = &ops[src_idx];
                if src_op["op"].as_str() == Some("index") {
                    choices.push((lv.id.clone(), RetentionChoice::Recompute));
                    continue;
                }
                if src_op["op"].as_str() == Some("load") {
                    if is_outer_broadcast_load(src_op, has_outer_rows) {
                        // Cast of an outer-broadcast load (`w[r]`): reload & recast in Stage 1.
                        choices.push((lv.id.clone(), RetentionChoice::Reload));
                        continue;
                    }
                    let lv_elem = replay::elem(&lv.dtype)?;
                    let src_dtype = src_op["dtype"]
                        .as_str()
                        .ok_or("cast source dtype missing")?;
                    let src_elem = replay::elem(src_dtype)?;
                    if src_elem.size() < lv_elem.size() {
                        choices.push((
                            lv.id.clone(),
                            RetentionChoice::RetainNarrowed {
                                source_id: src_id.to_string(),
                                source_dtype: src_dtype.to_string(),
                            },
                        ));
                        if retained_ids.insert(src_id.to_string()) {
                            retained_slots.push(RetainedSlot {
                                id: src_id.to_string(),
                                elem: src_elem,
                            });
                        }
                        continue;
                    }
                }
            }
            // FMA-preserving peel: when `mul(a, b)` feeds a Stage-1 `add`/`sub`,
            // retaining the pre-rounded product would sever `fma(a, b, ...)` contraction.
            // Peel into `Recompute` when its leaf operands fit within the `mul`'s own byte size.
            if op["op"].as_str() == Some("mul")
                && stage1_add_sub_inputs.contains(lv.id.as_str())
                && let Some(args) = op["args"].as_array()
                && args.len() == 2
                && let (Some(a_id), Some(b_id)) = (args[0].as_str(), args[1].as_str())
                && let (Some(a_need), Some(b_need)) = (
                    classify_mul_operand(a_id, &retained_ids)?,
                    classify_mul_operand(b_id, &retained_ids)?,
                )
            {
                let mut new_slots: Vec<(String, ElemType)> = Vec::new();
                for need in [a_need, b_need].into_iter().flatten() {
                    if !retained_ids.contains(&need.0)
                        && !new_slots.iter().any(|(id, _)| id == &need.0)
                    {
                        new_slots.push(need);
                    }
                }
                let extra_bytes: usize = new_slots.iter().map(|(_, e)| e.size()).sum();
                let lv_elem = replay::elem(&lv.dtype)?;
                if extra_bytes <= lv_elem.size() {
                    choices.push((lv.id.clone(), RetentionChoice::Recompute));
                    for (id, elem) in new_slots {
                        if retained_ids.insert(id.clone()) {
                            retained_slots.push(RetainedSlot { id, elem });
                        }
                    }
                    continue;
                }
            }
            // Check for a cheap unary/cast op whose single input is already retained.
            if is_cheap_unary_recompute(op)
                && let Some(src_id) = op["args"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                && retained_ids.contains(src_id)
            {
                choices.push((lv.id.clone(), RetentionChoice::Recompute));
                continue;
            }
            let elem = replay::elem(&lv.dtype)?;
            choices.push((
                lv.id.clone(),
                RetentionChoice::Retain {
                    id: lv.id.clone(),
                    dtype: lv.dtype.clone(),
                },
            ));
            if retained_ids.insert(lv.id.clone()) {
                retained_slots.push(RetainedSlot {
                    id: lv.id.clone(),
                    elem,
                });
            }
        }

        let live_bytes_per_elem: usize = retained_slots.iter().map(|s| s.elem.size()).sum();

        // 2. Build `OuterLive` 32-bit word layout, preserving FMA contraction on
        //    `truediv(outer_val, const)` / `mul(outer_val, const)` feeding Stage-1
        //    `add`/`sub` by broadcasting `outer_val` and replaying the constant scale
        //    in Stage 1 (zero extra broadcast words).
        let mut outer_live_slots: Vec<OuterLiveSlot> = Vec::with_capacity(dag.outer_live.len());
        let mut seen_outer_ids: HashSet<String> = HashSet::new();
        let mut word_offset = 0usize;
        for lv in &dag.outer_live {
            let lv_elem = replay::elem(&lv.dtype)?;
            let lv_words = outer_words_for_elem(lv_elem)?;
            let mut broadcast_id = lv.id.clone();
            let mut broadcast_elem = lv_elem;
            let mut broadcast_words = lv_words;

            if stage1_add_sub_inputs.contains(lv.id.as_str())
                && let Some(&lv_idx) = index_by_id.get(lv.id.as_str())
            {
                let op = &ops[lv_idx];
                let kind = op["op"].as_str().unwrap_or("");
                if matches!(kind, "truediv" | "mul")
                    && let Some(args) = op["args"].as_array()
                    && args.len() == 2
                    && let (Some(a_id), Some(b_id)) = (args[0].as_str(), args[1].as_str())
                {
                    let a_idx = index_by_id[a_id];
                    let b_idx = index_by_id[b_id];
                    let peeled_src = if is_finite_nonzero_float_const(&ops[b_idx]) {
                        Some((a_id, a_idx))
                    } else if kind == "mul" && is_finite_nonzero_float_const(&ops[a_idx]) {
                        Some((b_id, b_idx))
                    } else {
                        None
                    };
                    if let Some((src_id, src_idx)) = peeled_src
                        && dag.op_domains[src_idx] == Domain::Outer
                        && let Some(src_dtype) = ops[src_idx]["dtype"].as_str()
                    {
                        let src_elem = replay::elem(src_dtype)?;
                        let src_words = outer_words_for_elem(src_elem)?;
                        if src_words <= lv_words {
                            broadcast_id = src_id.to_string();
                            broadcast_elem = src_elem;
                            broadcast_words = src_words;
                        }
                    }
                }
            }

            if seen_outer_ids.insert(broadcast_id.clone()) {
                outer_live_slots.push(OuterLiveSlot {
                    id: broadcast_id,
                    elem: broadcast_elem,
                    word_offset,
                    word_count: broadcast_words,
                });
                word_offset += broadcast_words;
            }
        }
        if word_offset > MAX_OUTER_LIVE_WORDS {
            return Err(format!(
                "composed reduce: outer_live broadcast requires {word_offset} words (limit {MAX_OUTER_LIVE_WORDS})"
            )
            .into());
        }

        // 3. Build minimal dead-op-free per-stage op slices (binding reduction coord
        //    to scalar slot `reduction_slot`, right after the descriptor's runtime scalars).
        let empty_stop: HashSet<&str> = HashSet::new();

        // Helper: annotate load cache eviction hints BEFORE `bind_reduction`
        // (while `{"op": "reduction"}` nodes are still present) matching
        // Triton's `evict_last` (retained in L1/L2 for reuse across passes or
        // rows) vs `evict_first` (streaming single-use full-domain read).
        let tag_load_hints = |ops: &mut [Value], full_domain_retained: bool| {
            for op in ops.iter_mut() {
                if op["op"].as_str() != Some("load") || op["validate"] == true {
                    continue;
                }
                let is_bcast = is_outer_broadcast_load(op, has_outer_rows)
                    || !index_uses_reduction(&op["index"]);
                if is_bcast || full_domain_retained {
                    op["retained"] = Value::Bool(true);
                    op["streaming"] = Value::Bool(false);
                } else {
                    op["streaming"] = Value::Bool(true);
                    op["retained"] = Value::Bool(false);
                }
            }
        };

        // Stage 0 (HeldRow): closure of {reduction.operand_id} U {retained_slots}.
        let mut s0_held_roots: Vec<&str> = vec![reduction.operand_id.as_str()];
        for slot in &retained_slots {
            s0_held_roots.push(slot.id.as_str());
        }
        let s0_held_indices = backward_closure_ids(ops, &index_by_id, &s0_held_roots, &empty_stop);
        let mut s0_held_raw: Vec<Value> = s0_held_indices.iter().map(|&i| ops[i].clone()).collect();
        tag_load_hints(&mut s0_held_raw, false);
        let stage0_held_ops = replay::bind_reduction(&s0_held_raw, reduction_slot);

        // Stage 0 (Streaming): closure of {reduction.operand_id} only.
        let s0_stream_indices = backward_closure_ids(
            ops,
            &index_by_id,
            &[reduction.operand_id.as_str()],
            &empty_stop,
        );
        let mut s0_stream_raw: Vec<Value> =
            s0_stream_indices.iter().map(|&i| ops[i].clone()).collect();
        tag_load_hints(&mut s0_stream_raw, true);
        let stage0_streaming_ops = replay::bind_reduction(&s0_stream_raw, reduction_slot);

        // OuterStage: closure of {outer_stores} U {outer_live_slots}, stopping at {reduction.id}.
        let red_stop: HashSet<&str> = HashSet::from([reduction.id.as_str()]);
        let mut outer_roots: Vec<usize> = dag.outer_stores.clone();
        for slot in &outer_live_slots {
            if slot.id != reduction.id {
                outer_roots.push(index_by_id[slot.id.as_str()]);
            }
        }
        let outer_indices = backward_closure(ops, &index_by_id, &outer_roots, &red_stop);
        let outer_ops = replay::bind_reduction(
            &outer_indices
                .iter()
                .map(|&i| ops[i].clone())
                .collect::<Vec<_>>(),
            reduction_slot,
        );

        // Stage 1 (HeldRow): closure of {reduction_stores}, stopping at {outer_live} U {retained_slots}.
        let mut s1_held_stop: HashSet<&str> = HashSet::new();
        for slot in &outer_live_slots {
            s1_held_stop.insert(slot.id.as_str());
        }
        for slot in &retained_slots {
            s1_held_stop.insert(slot.id.as_str());
        }
        let s1_held_indices =
            backward_closure(ops, &index_by_id, &dag.reduction_stores, &s1_held_stop);
        let mut s1_held_raw: Vec<Value> = s1_held_indices.iter().map(|&i| ops[i].clone()).collect();
        tag_load_hints(&mut s1_held_raw, false);
        let stage1_held_ops = replay::bind_reduction(&s1_held_raw, reduction_slot);

        // Stage 1 (Streaming): closure of {reduction_stores}, stopping only at {outer_live}.
        let s1_stream_stop: HashSet<&str> =
            outer_live_slots.iter().map(|s| s.id.as_str()).collect();
        let s1_stream_indices =
            backward_closure(ops, &index_by_id, &dag.reduction_stores, &s1_stream_stop);
        let mut s1_stream_raw: Vec<Value> =
            s1_stream_indices.iter().map(|&i| ops[i].clone()).collect();
        tag_load_hints(&mut s1_stream_raw, false);
        let stage1_streaming_ops = replay::bind_reduction(&s1_stream_raw, reduction_slot);

        Ok(Self {
            choices,
            retained_slots,
            outer_live_slots,
            outer_live_words: word_offset,
            live_bytes_per_elem,
            stage0_held_ops,
            stage0_streaming_ops,
            outer_ops,
            stage1_held_ops,
            stage1_streaming_ops,
        })
    }
}

// ===========================================================================
// ComposedBody: Parsed Descriptor + Layout + CubeK Problem
// ===========================================================================

/// Collects unique `(buffer_index, writable)` pairs referenced by `ops`,
/// preserving first-seen order and marking writable if any `store` targets it.
fn referenced_buffers(ops: &[Value]) -> Vec<(usize, bool)> {
    let mut order: Vec<usize> = Vec::new();
    let mut writable: HashMap<usize, bool> = HashMap::new();
    for op in ops {
        if let Some(buf) = op.get("buffer").and_then(Value::as_u64).map(|v| v as usize) {
            let is_store = op["op"].as_str() == Some("store");
            let entry = writable.entry(buf).or_insert_with(|| {
                order.push(buf);
                false
            });
            *entry |= is_store;
        }
    }
    order.into_iter().map(|b| (b, writable[&b])).collect()
}

/// Evaluates a schema-3 scalar index expression (`outer`, `reduction_extent`, ...)
/// against runtime `scalars` (in signed i64 arithmetic, matching `compiler/indexing.py`).
pub(crate) fn eval_index_expr(expr: &Value, scalars: &[i64]) -> Result<i64, String> {
    let op = expr["op"]
        .as_str()
        .ok_or_else(|| "index expression missing op".to_string())?;
    match op {
        "constant" => expr["value"]
            .as_i64()
            .ok_or_else(|| "constant index value missing".to_string()),
        "scalar" => {
            let slot = expr["slot"]
                .as_u64()
                .ok_or_else(|| "scalar slot missing".to_string())? as usize;
            scalars
                .get(slot)
                .copied()
                .ok_or_else(|| format!("runtime scalar slot {slot} out of range"))
        }
        "add" | "mul" | "floor_div" | "mod" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| format!("{op} missing args"))?;
            let args: Vec<i64> = raw_args
                .iter()
                .map(|a| eval_index_expr(a, scalars))
                .collect::<Result<_, _>>()?;
            match op {
                "add" => args
                    .into_iter()
                    .try_fold(0i64, |acc, v| acc.checked_add(v))
                    .ok_or_else(|| "index add overflow".to_string()),
                "mul" => args
                    .into_iter()
                    .try_fold(1i64, |acc, v| acc.checked_mul(v))
                    .ok_or_else(|| "index mul overflow".to_string()),
                "floor_div" => {
                    let [a, b] = args.as_slice() else {
                        return Err("floor_div expects 2 args".into());
                    };
                    if *b <= 0 {
                        return Err(format!("floor_div non-positive divisor {b}"));
                    }
                    a.checked_div_euclid(*b)
                        .ok_or_else(|| "index floor_div overflow".to_string())
                }
                "mod" => {
                    let [a, b] = args.as_slice() else {
                        return Err("mod expects 2 args".into());
                    };
                    if *b <= 0 {
                        return Err(format!("mod non-positive divisor {b}"));
                    }
                    a.checked_rem_euclid(*b)
                        .ok_or_else(|| "index mod overflow".to_string())
                }
                _ => unreachable!(),
            }
        }
        other => Err(format!(
            "unsupported index op {other:?} in extent expression"
        )),
    }
}

/// Complete analyzed composed-reduction descriptor paired with its agreed
/// full-domain layout and physical retention plan.
#[derive(Clone, Debug)]
pub struct ComposedBody {
    #[allow(dead_code)]
    pub dag: SemanticStageDag,
    pub retention: RetentionPlan,
    pub reduction_id: String,
    pub operand_id: String,
    pub operand_elem: ElemType,
    pub accumulator_elem: ElemType,
    pub reduction_elem: ElemType,
    pub storage_elem: ElemType,
    pub read_bytes_per_elem: usize,
    pub write_bytes_per_elem: usize,
    pub total_buffers: usize,
    pub num_scalars: usize,
    pub scalar_positive: Vec<bool>,
    pub outer_expr: Value,
    pub reduction_extent_expr: Value,
    pub stage0_held_buffers: Vec<(usize, bool)>,
    pub stage0_streaming_buffers: Vec<(usize, bool)>,
    pub outer_buffers: Vec<(usize, bool)>,
    pub stage1_held_buffers: Vec<(usize, bool)>,
    pub stage1_streaming_buffers: Vec<(usize, bool)>,
    /// Physical input geometry passed to CubeK (`outer` axes + `reduction` axis).
    pub input_shape: Vec<usize>,
    pub input_strides: Vec<usize>,
    pub reduce_axis: usize,
}

impl ComposedBody {
    /// Analyzes a schema-3 `descriptor` and agreed full-domain `layout` JSON into
    /// a [`ComposedBody`].
    pub fn new(descriptor: &Value, layout: &Value) -> Result<Self, Error> {
        let dag = SemanticStageDag::analyze(descriptor)?;
        let red = dag.check_milestone1()?.clone();
        let ops = descriptor["ops"].as_array().ok_or("operations missing")?;
        let buffers = descriptor["buffers"].as_array().ok_or("buffers missing")?;
        let total_buffers = buffers.len();
        let scalar_defs = descriptor["scalars"].as_array().ok_or("scalars missing")?;
        let num_scalars = scalar_defs.len();
        let scalar_positive: Vec<bool> = scalar_defs
            .iter()
            .map(|s| s["positive"].as_bool().unwrap_or(false))
            .collect();
        let outer_expr = descriptor["outer"].clone();
        let reduction_extent_expr = descriptor["reduction_extent"].clone();

        // Validate agreed layout first so `has_outer_rows` (`row_count > 1`) is
        // known for distinguishing outer-broadcast loads `w[r]` from 1D inputs.
        let dims = |part: &str, key: &str| -> Result<Vec<usize>, Error> {
            layout[part][key]
                .as_array()
                .ok_or("layout missing")?
                .iter()
                .map(|v| v.as_u64().map(|v| v as usize).ok_or("layout entry".into()))
                .collect()
        };
        let outer = dims("outer", "dims")?;
        let outer_strides = dims("outer", "strides")?;
        if outer.len() != outer_strides.len() {
            return Err("composed reduce: outer dims and strides length mismatch".into());
        }
        let (reduction_dims, reduction_strides) =
            (dims("reduction", "dims")?, dims("reduction", "strides")?);
        let ([extent], [step]) = (&reduction_dims[..], &reduction_strides[..]) else {
            return Err("composed reduce: one reduction dimension".into());
        };
        let outer_product: usize = outer.iter().product();
        // Explicitly check logical-domain agreement when descriptor extents are constant.
        if let Ok(desc_outer) = eval_index_expr(&outer_expr, &[])
            && desc_outer as usize != outer_product
        {
            return Err(format!(
                "composed reduce: layout outer extent {outer_product} disagrees with descriptor outer {desc_outer}"
            )
            .into());
        }
        if let Ok(desc_red) = eval_index_expr(&reduction_extent_expr, &[])
            && desc_red as usize != *extent
        {
            return Err(format!(
                "composed reduce: layout reduction extent {extent} disagrees with descriptor reduction_extent {desc_red}"
            )
            .into());
        }
        let input_shape: Vec<usize> = outer.iter().copied().chain([*extent]).collect();
        let input_strides: Vec<usize> = outer_strides.iter().copied().chain([*step]).collect();
        // Verify non-overlapping dimensions (excluding broadcast stride-0 axes if any, though
        // agreed full-domain layouts have positive strides on non-unit dims).
        let mut asc: Vec<usize> = (0..input_shape.len()).collect();
        asc.sort_by_key(|&a| input_strides[a]);
        let mut span = 1usize;
        for &a in &asc {
            if input_shape[a] > 1 && input_strides[a] < span {
                return Err("composed reduce: the layout's dimensions overlap".into());
            }
            span = span.max(input_strides[a].saturating_mul(input_shape[a]));
        }
        let reduce_axis = outer.len();
        let has_outer_rows = outer_product > 1;

        let retention = RetentionPlan::from_semantic(&dag, ops, &red, has_outer_rows, num_scalars)?;

        let stage0_held_buffers = referenced_buffers(&retention.stage0_held_ops);
        let stage0_streaming_buffers = referenced_buffers(&retention.stage0_streaming_ops);
        if stage0_held_buffers.iter().any(|&(_, w)| w)
            || stage0_streaming_buffers.iter().any(|&(_, w)| w)
        {
            return Err("composed reduce: store in Stage 0 is not supported".into());
        }
        let outer_buffers = referenced_buffers(&retention.outer_ops);
        let stage1_held_buffers = referenced_buffers(&retention.stage1_held_ops);
        let stage1_streaming_buffers = referenced_buffers(&retention.stage1_streaming_ops);

        // Determine operand, accumulator, reduction, and primary full-domain storage dtypes.
        let operand_op = ops
            .iter()
            .find(|op| op["id"].as_str() == Some(red.operand_id.as_str()))
            .ok_or("reduction operand op missing")?;
        let operand_elem = replay::elem(operand_op["dtype"].as_str().ok_or("operand dtype")?)?;
        let accumulator_elem = replay::elem(&red.accumulator_dtype)?;
        let reduction_elem = replay::elem(&red.dtype)?;

        // Inspect all Element-domain loads (`uses_reduction`) and reduction-scope stores to pick
        // the widest storage dtype (governs vector width ceiling so mixed-dtype bodies never
        // exceed 128-bit vector transactions on any per-lane operand or output), while counting
        // only full-domain buffers (all Element loads on 1D layouts, or `uses_linear` loads when
        // `has_outer_rows`) in per-row I/O byte estimates.
        let mut full_read_bufs: HashSet<usize> = HashSet::new();
        let mut elem_bufs: HashSet<usize> = HashSet::new();
        let mut full_write_bufs: HashSet<usize> = HashSet::new();
        let mut element_domain_elems: Vec<ElemType> = Vec::new();
        for op in ops {
            let name = op["op"].as_str().unwrap_or("");
            if name == "load"
                && index_uses_reduction(&op["index"])
                && let Some(b) = op["buffer"].as_u64().map(|v| v as usize)
            {
                let e = replay::elem(buffers[b]["dtype"].as_str().ok_or("buffer dtype")?)?;
                if elem_bufs.insert(b) {
                    element_domain_elems.push(e);
                }
                if !has_outer_rows || index_uses_linear(&op["index"]) {
                    full_read_bufs.insert(b);
                }
            } else if name == "store"
                && op["iteration_scope"].as_str() == Some("reduction")
                && let Some(b) = op["buffer"].as_u64().map(|v| v as usize)
            {
                let e = replay::elem(buffers[b]["dtype"].as_str().ok_or("buffer dtype")?)?;
                if full_write_bufs.insert(b) {
                    element_domain_elems.push(e);
                }
            }
        }
        let storage_elem = element_domain_elems
            .iter()
            .copied()
            .max_by_key(|e| e.size())
            .unwrap_or(operand_elem);
        let read_bytes_per_elem: usize = full_read_bufs
            .iter()
            .map(|&b| {
                replay::elem(buffers[b]["dtype"].as_str().unwrap_or("float32"))
                    .map_or(4, |e| e.size())
            })
            .sum::<usize>()
            .max(storage_elem.size());
        let write_bytes_per_elem: usize = full_write_bufs
            .iter()
            .map(|&b| {
                replay::elem(buffers[b]["dtype"].as_str().unwrap_or("float32"))
                    .map_or(4, |e| e.size())
            })
            .sum::<usize>()
            .max(storage_elem.size());

        Ok(Self {
            dag,
            retention,
            reduction_id: red.id,
            operand_id: red.operand_id,
            operand_elem,
            accumulator_elem,
            reduction_elem,
            storage_elem,
            read_bytes_per_elem,
            write_bytes_per_elem,
            total_buffers,
            num_scalars,
            scalar_positive,
            outer_expr,
            reduction_extent_expr,
            stage0_held_buffers,
            stage0_streaming_buffers,
            outer_buffers,
            stage1_held_buffers,
            stage1_streaming_buffers,
            input_shape,
            input_strides,
            reduce_axis,
        })
    }

    /// Validates runtime scalar count/positivity and exact agreement between
    /// the descriptor's logical `(outer, reduction_extent)` and this body's
    /// physical layout extents.
    pub fn validate_runtime_extents(&self, scalars: &[i64]) -> Result<(), String> {
        if scalars.len() != self.num_scalars {
            return Err(format!(
                "composed reduce: got {} runtime scalars for {} declared",
                scalars.len(),
                self.num_scalars
            ));
        }
        for (i, (&val, &pos)) in scalars.iter().zip(&self.scalar_positive).enumerate() {
            if pos && val <= 0 {
                return Err(format!(
                    "composed reduce: runtime scalar slot {i} = {val} violates positive index domain"
                ));
            }
        }
        let expected_outer = eval_index_expr(&self.outer_expr, scalars)?;
        let expected_red = eval_index_expr(&self.reduction_extent_expr, scalars)?;
        let layout_outer: usize = self.input_shape[..self.reduce_axis].iter().product();
        let layout_red = self.input_shape[self.reduce_axis];
        if expected_outer < 0 || expected_outer as usize != layout_outer {
            return Err(format!(
                "composed reduce: layout outer extent {layout_outer} disagrees with descriptor outer {expected_outer}"
            ));
        }
        if expected_red < 0 || expected_red as usize != layout_red {
            return Err(format!(
                "composed reduce: layout reduction extent {layout_red} disagrees with descriptor reduction_extent {expected_red}"
            ));
        }
        Ok(())
    }

    /// Physical full-domain [`Geometry`] passed to CubeK.
    pub fn input_geometry(&self) -> Geometry {
        let axes: Vec<(usize, usize)> = self
            .input_shape
            .iter()
            .copied()
            .zip(self.input_strides.iter().copied())
            .collect();
        Geometry::new(&axes)
    }

    /// Builds the CubeK [`ComposeRoutineProblem`] for this body.
    pub fn problem(&self) -> ComposeRoutineProblem {
        ComposeRoutineProblem::stated(
            &self.input_geometry(),
            self.reduce_axis,
            ReduceOperation::Sum,
            self.storage_elem,
            self.accumulator_elem,
            self.retention.live_bytes_per_elem,
            self.retention.outer_live_words,
        )
        .with_io_bytes(self.read_bytes_per_elem, self.write_bytes_per_elem)
    }
}

// ===========================================================================
// Task 2.2: Heterogeneous HeldLineFamily & Multi-Stage CubeK Replay Adapters
// ===========================================================================

/// Arbitrary heterogeneous per-line held values carried across Stage 0 -> Stage 1
/// in pure SSA registers (`Vec<ExpandValue>`).
pub struct RecordedHeldLine;

#[derive(Clone)]
pub struct RecordedHeldLineExpand {
    pub slots: Vec<ExpandValue>,
}

impl CubeType for RecordedHeldLine {
    type ExpandType = RecordedHeldLineExpand;
}

impl IntoExpand for RecordedHeldLineExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for RecordedHeldLineExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for RecordedHeldLineExpand {
    fn create_mut_place(self, scope: &Scope) -> Self {
        let slots = self
            .slots
            .into_iter()
            .map(|ev| {
                let val = ev.read_value(scope);
                let ty = val.get_type(scope.ctx());
                let local = scope.create_local_mut(ty, None);
                let out = ExpandValue::from(local);
                assign::expand_element(scope, ExpandValue::from(val), out);
                out
            })
            .collect();
        Self { slots }
    }

    fn read_place(self, scope: &Scope) -> Self {
        let slots = self
            .slots
            .into_iter()
            .map(|ev| ExpandValue::from(ev.read_value(scope)))
            .collect();
        Self { slots }
    }
}

impl Assign for RecordedHeldLineExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        assert_eq!(
            self.slots.len(),
            value.slots.len(),
            "RecordedHeldLine slot count mismatch during assign"
        );
        for (dst, src) in self.slots.iter().zip(value.slots) {
            assign::expand_element(scope, src, *dst);
        }
    }
}

impl CubeDebug for RecordedHeldLineExpand {}

impl AsRefExpand for RecordedHeldLineExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for RecordedHeldLineExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

/// [`HeldLineFamily`] carrying arbitrary heterogeneous SSA values in [`RecordedHeldLine`].
pub struct RecordedHeldFamily;

impl HeldLineFamily for RecordedHeldFamily {
    type Line<N: Size> = RecordedHeldLine;
}

// ---------------------------------------------------------------------------
// Scalar/vector IR helpers for heterogeneous held slots and 32-bit outer words
// ---------------------------------------------------------------------------

fn zero_scalar(scope: &Scope, elem: ElemType) -> IrValue {
    replay::zero(scope, elem_dtype_name(elem)).expect("zero constant for held slot")
}

fn elem_dtype_name(elem: ElemType) -> &'static str {
    match elem {
        ElemType::Float(FloatKind::F32) => "float32",
        ElemType::Float(FloatKind::F16) => "float16",
        ElemType::Float(FloatKind::BF16) => "bfloat16",
        ElemType::Float(FloatKind::F64) => "float64",
        ElemType::Int(IntKind::I8) => "int8",
        ElemType::Int(IntKind::I16) => "int16",
        ElemType::Int(IntKind::I32) => "int32",
        ElemType::Int(IntKind::I64) => "int64",
        ElemType::UInt(UIntKind::U8) => "uint8",
        ElemType::UInt(UIntKind::U16) => "uint16",
        ElemType::UInt(UIntKind::U32) => "uint32",
        ElemType::UInt(UIntKind::U64) => "uint64",
        ElemType::Bool => "bool",
        other => panic!("unsupported elem dtype {other:?}"),
    }
}

fn cast_if_needed(scope: &Scope, val: IrValue, from: ElemType, to: ElemType) -> IrValue {
    if from == to {
        return val;
    }
    let ty = to.to_type(scope.ctx());
    scope.register_with_result(&CastOp::new(scope.ctx_mut(), ty, val))
}

fn construct_vec(scope: &Scope, lanes: usize, elem: ElemType, values: Vec<IrValue>) -> IrValue {
    if lanes == 1 {
        return values[0];
    }
    let ty = VectorType::get(scope.ctx(), elem.to_type(scope.ctx()), lanes).to_handle();
    scope.register_with_result(&CompositeConstructOp::new(scope.ctx_mut(), ty, values))
}

fn extract_lane(scope: &Scope, vec_val: IrValue, lanes: usize, lane: usize) -> IrValue {
    if lanes == 1 {
        vec_val
    } else {
        scope.register_with_result(&CompositeExtractOp::new(scope.ctx_mut(), vec_val, lane))
    }
}

fn line_r_base(scope: &Scope, line: NativeExpand<usize>, lanes: usize) -> IrValue {
    let idx = to_int64(scope, line.read_value(scope));
    if lanes == 1 {
        idx
    } else {
        scope.register_with_result(&IMulOp::new(scope.ctx_mut(), idx, int64(scope, lanes)))
    }
}

/// Bit-exact pack of one scalar `val` of type `elem` into 1 or 2 `u32` IR values.
fn pack_outer_scalar(scope: &Scope, val: IrValue, elem: ElemType) -> Vec<IrValue> {
    let u32_ty = ElemType::UInt(UIntKind::U32).to_type(scope.ctx());
    let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
    let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::UInt(UIntKind::U32) => vec![val],
        ElemType::Float(FloatKind::F32) | ElemType::Int(IntKind::I32) => {
            vec![scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u32_ty, val))]
        }
        ElemType::Float(FloatKind::F16 | FloatKind::BF16) | ElemType::Int(IntKind::I16) => {
            let bits =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u16_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits))]
        }
        ElemType::UInt(UIntKind::U16 | UIntKind::U8) | ElemType::Bool => {
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, val))]
        }
        ElemType::Int(IntKind::I8) => {
            let bits =
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u8_ty, val));
            vec![scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits))]
        }
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64) => {
            let bits = if elem == ElemType::UInt(UIntKind::U64) {
                val
            } else {
                scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), u64_ty, val))
            };
            let lo = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, bits));
            let shift32 = (32u64).into_expand(scope).read_value(scope);
            let hi64 =
                scope.register_with_result(&ShiftRightOp::new(scope.ctx_mut(), bits, shift32));
            let hi = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u32_ty, hi64));
            vec![lo, hi]
        }
        other => panic!("unsupported outer_live pack dtype {other:?}"),
    }
}

/// Bit-exact unpack of 1 or 2 `u32` IR values back into a scalar of type `elem`.
fn unpack_outer_scalar(scope: &Scope, words: &[IrValue], elem: ElemType) -> IrValue {
    let target_ty = elem.to_type(scope.ctx());
    let u16_ty = ElemType::UInt(UIntKind::U16).to_type(scope.ctx());
    let u8_ty = ElemType::UInt(UIntKind::U8).to_type(scope.ctx());
    let u64_ty = ElemType::UInt(UIntKind::U64).to_type(scope.ctx());
    match elem {
        ElemType::UInt(UIntKind::U32) => words[0],
        ElemType::Float(FloatKind::F32) | ElemType::Int(IntKind::I32) => scope
            .register_with_result(&ReinterpretCastOp::new(
                scope.ctx_mut(),
                target_ty,
                words[0],
            )),
        ElemType::Float(FloatKind::F16 | FloatKind::BF16) | ElemType::Int(IntKind::I16) => {
            let bits = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u16_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, bits))
        }
        ElemType::UInt(UIntKind::U16 | UIntKind::U8) | ElemType::Bool => {
            scope.register_with_result(&CastOp::new(scope.ctx_mut(), target_ty, words[0]))
        }
        ElemType::Int(IntKind::I8) => {
            let bits = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u8_ty, words[0]));
            scope.register_with_result(&ReinterpretCastOp::new(scope.ctx_mut(), target_ty, bits))
        }
        ElemType::Float(FloatKind::F64)
        | ElemType::Int(IntKind::I64)
        | ElemType::UInt(UIntKind::U64) => {
            let lo64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[0]));
            let hi64 = scope.register_with_result(&CastOp::new(scope.ctx_mut(), u64_ty, words[1]));
            let shift32 = (32u64).into_expand(scope).read_value(scope);
            let hi_shifted =
                scope.register_with_result(&ShiftLeftOp::new(scope.ctx_mut(), hi64, shift32));
            let bits =
                scope.register_with_result(&BitwiseOrOp::new(scope.ctx_mut(), lo64, hi_shifted));
            if elem == ElemType::UInt(UIntKind::U64) {
                bits
            } else {
                scope.register_with_result(&ReinterpretCastOp::new(
                    scope.ctx_mut(),
                    target_ty,
                    bits,
                ))
            }
        }
        other => panic!("unsupported outer_live unpack dtype {other:?}"),
    }
}

fn unpack_outer_seeds(
    scope: &Scope,
    outer_live: &SequenceExpand<u32>,
    slots: &[OuterLiveSlot],
) -> HashMap<String, IrValue> {
    let mut seeds = HashMap::with_capacity(slots.len());
    for slot in slots {
        let words: Vec<IrValue> = (0..slot.word_count)
            .map(|k| {
                outer_live
                    .__expand_index_method(scope, (slot.word_offset + k).into_expand(scope))
                    .read_value(scope)
            })
            .collect();
        let val = unpack_outer_scalar(scope, &words, slot.elem);
        seeds.insert(slot.id.clone(), val);
    }
    seeds
}

fn runtime_scalar_values(scope: &Scope, runtime_scalars: &SequenceExpand<i64>) -> Vec<IrValue> {
    runtime_scalars
        .iter_cloned()
        .map(|s| s.read_value(scope))
        .collect()
}

// ---------------------------------------------------------------------------
// Stage 0 Adapter (ComposeStage0)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stage0Spec {
    pub ops_json: String,
    pub operand_id: String,
    pub operand_elem: ElemType,
    pub retained_slots: Vec<RetainedSlot>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub lane_count: usize,
    pub buf_vec_widths: Vec<usize>,
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordedStage0Arg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Stage0Spec,
}

pub struct RecordedStage0;

#[cube]
impl ComposeStage0 for RecordedStage0 {
    type Arg = RecordedStage0Arg;
    type Held = RecordedHeldFamily;

    fn empty_held<N: Size>(arg: &Self::Arg) -> RecordedHeldLine {
        recorded_empty_held(comptime!(arg.spec.clone()))
    }

    fn eval_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Stage0Output<Acc, N, RecordedHeldLine> {
        recorded_eval_stage0_held::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            comptime!(arg.spec.clone()),
        )
    }

    fn eval_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
    ) -> Vector<Acc, N> {
        recorded_eval_stage0_streaming::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            comptime!(arg.spec.clone()),
        )
    }
}

fn recorded_empty_held(_spec: Stage0Spec) -> RecordedHeldLine {
    unexpanded!()
}

mod recorded_empty_held {
    use super::*;

    pub fn expand(scope: &Scope, spec: Stage0Spec) -> RecordedHeldLineExpand {
        let lanes = spec.lane_count;
        let slots = spec
            .retained_slots
            .iter()
            .map(|slot| {
                let z = zero_scalar(scope, slot.elem);
                let vec_val = construct_vec(scope, lanes, slot.elem, vec![z; lanes]);
                ExpandValue::from(vec_val)
            })
            .collect();
        RecordedHeldLineExpand { slots }
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn recorded_eval_stage0_held<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _spec: Stage0Spec,
) -> Stage0Output<Acc, N, RecordedHeldLine> {
    unexpanded!()
}

mod recorded_eval_stage0_held {
    use super::*;

    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        spec: Stage0Spec,
    ) -> Stage0OutputExpand<Acc, N, RecordedHeldLine> {
        let ops: Vec<Value> = serde_json::from_str(&spec.ops_json).expect("stage0 ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let mut requested: Vec<String> = Vec::with_capacity(1 + spec.retained_slots.len());
        requested.push(spec.operand_id.clone());
        for slot in &spec.retained_slots {
            requested.push(slot.id.clone());
        }
        let per_lane_seeds = vec![HashMap::new(); lanes];
        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &spec.buf_vec_widths,
            &per_lane_seeds,
            &requested,
        )
        .expect("stage0 held vector replay");

        let reduced_lanes: Vec<IrValue> = collected[0]
            .iter()
            .map(|&v| cast_if_needed(scope, v, spec.operand_elem, acc_elem))
            .collect();
        let reduced_vec = construct_vec(scope, lanes, acc_elem, reduced_lanes);
        let held_slots: Vec<ExpandValue> = spec
            .retained_slots
            .iter()
            .zip(collected.into_iter().skip(1))
            .map(|(slot, vals)| ExpandValue::from(construct_vec(scope, lanes, slot.elem, vals)))
            .collect();

        Stage0OutputExpand {
            reduced: NativeExpand::from(ExpandValue::from(reduced_vec)),
            held: RecordedHeldLineExpand { slots: held_slots },
        }
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn recorded_eval_stage0_streaming<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _spec: Stage0Spec,
) -> Vector<Acc, N> {
    unexpanded!()
}

mod recorded_eval_stage0_streaming {
    use super::*;

    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        spec: Stage0Spec,
    ) -> NativeExpand<Vector<Acc, N>> {
        let ops: Vec<Value> = serde_json::from_str(&spec.ops_json).expect("stage0 streaming JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);
        let requested = [spec.operand_id.clone()];
        let per_lane_seeds = vec![HashMap::new(); lanes];
        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &spec.buf_vec_widths,
            &per_lane_seeds,
            &requested,
        )
        .expect("stage0 streaming vector replay");
        let reduced_lanes: Vec<IrValue> = collected[0]
            .iter()
            .map(|&v| cast_if_needed(scope, v, spec.operand_elem, acc_elem))
            .collect();
        let gathered = construct_vec(scope, lanes, acc_elem, reduced_lanes);
        NativeExpand::from(ExpandValue::from(gathered))
    }
}

// ---------------------------------------------------------------------------
// Outer Stage Adapter (ComposeOuterStage)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OuterSpec {
    pub ops_json: String,
    pub reduction_id: String,
    pub reduction_elem: ElemType,
    pub outer_live_slots: Vec<OuterLiveSlot>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordedOuterArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: OuterSpec,
}

pub struct RecordedOuterStage;

#[cube]
impl ComposeOuterStage for RecordedOuterStage {
    type Arg = RecordedOuterArg;

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced: Acc,
        outer_live: &mut Sequence<u32>,
    ) {
        recorded_eval_outer::<Acc>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            reduced,
            outer_live,
            comptime!(arg.spec.clone()),
        );
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn recorded_eval_outer<Acc: Numeric>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _reduced: Acc,
    _outer_live: &mut Sequence<u32>,
    _spec: OuterSpec,
) {
    unexpanded!()
}

mod recorded_eval_outer {
    use super::*;

    pub fn expand<Acc: Numeric>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        reduced: NativeExpand<Acc>,
        outer_live: &mut SequenceExpand<u32>,
        spec: OuterSpec,
    ) {
        let ops: Vec<Value> = serde_json::from_str(&spec.ops_json).expect("outer ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let mut scalars = runtime_scalar_values(scope, runtime_scalars);
        scalars.push(int64(scope, 0));
        let acc_elem = Acc::elem_type(scope);
        let reduced_val = cast_if_needed(
            scope,
            reduced.read_value(scope),
            acc_elem,
            spec.reduction_elem,
        );
        let seeds = HashMap::from([(spec.reduction_id.clone(), reduced_val)]);
        let requested: Vec<String> = spec.outer_live_slots.iter().map(|s| s.id.clone()).collect();
        let results =
            replay::emit_with_seeds(scope, &ops, &arrays, linear, &scalars, &seeds, &requested)
                .expect("outer stage replay");

        for (slot, val) in spec.outer_live_slots.iter().zip(results) {
            let words = pack_outer_scalar(scope, val, slot.elem);
            assert_eq!(words.len(), slot.word_count);
            for (k, word) in words.into_iter().enumerate() {
                let dst = outer_live
                    .__expand_index_mut_method(scope, (slot.word_offset + k).into_expand(scope));
                assign::expand_element(scope, ExpandValue::from(word), dst.expand);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 Adapter (ComposeStage1)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stage1Spec {
    pub ops_json: String,
    pub retained_slots: Vec<RetainedSlot>,
    pub outer_live_slots: Vec<OuterLiveSlot>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub lane_count: usize,
    pub buf_vec_widths: Vec<usize>,
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordedStage1Arg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Stage1Spec,
}

pub struct RecordedStage1;

#[cube]
impl ComposeStage1 for RecordedStage1 {
    type Arg = RecordedStage1Arg;
    type Held = RecordedHeldFamily;

    fn eval_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &RecordedHeldLine,
        outer_live: &Sequence<u32>,
    ) {
        recorded_eval_stage1_held(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            held,
            outer_live,
            comptime!(arg.spec.clone()),
        );
    }

    fn eval_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_live: &Sequence<u32>,
    ) {
        recorded_eval_stage1_streaming(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            outer_live,
            comptime!(arg.spec.clone()),
        );
    }
}

fn recorded_eval_stage1_held(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _held: &RecordedHeldLine,
    _outer_live: &Sequence<u32>,
    _spec: Stage1Spec,
) {
    unexpanded!()
}

mod recorded_eval_stage1_held {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        held: &RecordedHeldLineExpand,
        outer_live: &SequenceExpand<u32>,
        spec: Stage1Spec,
    ) {
        let ops: Vec<Value> = serde_json::from_str(&spec.ops_json).expect("stage1 held ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_live, &spec.outer_live_slots);
        let held_vecs: Vec<IrValue> = held.slots.iter().map(|ev| ev.read_value(scope)).collect();
        assert_eq!(held_vecs.len(), spec.retained_slots.len());

        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..lanes)
            .map(|lane| {
                let mut seeds = outer_seeds.clone();
                for (slot, &vec_val) in spec.retained_slots.iter().zip(&held_vecs) {
                    let scalar = extract_lane(scope, vec_val, lanes, lane);
                    seeds.insert(slot.id.clone(), scalar);
                }
                seeds
            })
            .collect();
        replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &spec.buf_vec_widths,
            &per_lane_seeds,
            &[],
        )
        .expect("stage1 held vector replay");
    }
}

fn recorded_eval_stage1_streaming(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _outer_live: &Sequence<u32>,
    _spec: Stage1Spec,
) {
    unexpanded!()
}

mod recorded_eval_stage1_streaming {
    use super::*;

    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        outer_live: &SequenceExpand<u32>,
        spec: Stage1Spec,
    ) {
        let ops: Vec<Value> =
            serde_json::from_str(&spec.ops_json).expect("stage1 streaming ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_live, &spec.outer_live_slots);
        let per_lane_seeds = vec![outer_seeds; lanes];
        replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &spec.buf_vec_widths,
            &per_lane_seeds,
            &[],
        )
        .expect("stage1 streaming vector replay");
    }
}

// ===========================================================================
// Launch Driver with 3-Stage Single-Registration Buffer Aliasing
// ===========================================================================

/// Launches a composed reduction `body` over descriptor-ordered `buffers` and
/// runtime `scalars` (empty for static descriptors) using the opaque CubeK
/// `candidate`, assuming 16-byte aligned buffer starts (CubeCL allocations).
#[allow(dead_code)]
pub fn launch(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    runtime_scalars: &[i64],
) -> Result<(), String> {
    let default_aligns = vec![16usize; buffers.len()];
    launch_with_aligns(
        client,
        candidate,
        body,
        buffers,
        &default_aligns,
        runtime_scalars,
    )
}

/// Like [`launch`], taking each buffer's actual runtime pointer alignment (in
/// bytes, up to 16) so vectorized global loads/stores never emit misaligned
/// transactions on sliced/offset external tensors.
pub fn launch_with_aligns(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
) -> Result<(), String> {
    body.validate_runtime_extents(runtime_scalars)?;
    let problem = body.problem();
    let total_buffers = body.total_buffers;
    let reduction_slot = body.num_scalars;

    let build_scalars = || -> SequenceArg<i64> { runtime_scalars.iter().copied().collect() };

    // Shared 3-stage buffer aliasing tracker: each physical buffer is registered
    // once via `BufferArg::from_raw_parts` and aliased in subsequent stages via
    // `BufferArg::alias(first_pos, len)` so CUDA never receives duplicate
    // `__restrict__` pointers.
    let tracker = std::cell::RefCell::new((HashMap::<usize, usize>::new(), 0usize));

    let build_stage_bufs =
        |stage_bufs: &[(usize, bool)]| -> (SequenceArg<RecordedBuffer>, Vec<usize>) {
            let mut state = tracker.borrow_mut();
            let (ref mut first_pos, ref mut next_kernel_pos) = *state;
            let mut seq = SequenceArg::<RecordedBuffer>::new();
            let mut slots = Vec::with_capacity(stage_bufs.len());
            for &(desc_idx, writable) in stage_bufs {
                let (handle, elem, len) = &buffers[desc_idx];
                let arg = match first_pos.get(&desc_idx) {
                    Some(&pos) => BufferArg::alias(pos, *len),
                    None => {
                        let pos = *next_kernel_pos;
                        *next_kernel_pos += 1;
                        first_pos.insert(desc_idx, pos);
                        // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                        unsafe { BufferArg::from_raw_parts(handle.clone(), *len) }
                    }
                };
                seq.push((arg, *elem, writable));
                slots.push(desc_idx);
            }
            (seq, slots)
        };

    candidate
        .launch::<RecordedStage0, RecordedOuterStage, RecordedStage1>(
            client,
            &problem,
            |prep: &ComposePrepared| {
                let is_held = prep.is_held();
                let (s0_bufs, s0_ops) = if is_held {
                    (&body.stage0_held_buffers, &body.retention.stage0_held_ops)
                } else {
                    (
                        &body.stage0_streaming_buffers,
                        &body.retention.stage0_streaming_ops,
                    )
                };
                let (seq, buffer_slots) = build_stage_bufs(s0_bufs);
                let lane_count = prep.lane_count();
                let buf_vec_widths = compute_stage_vec_widths(
                    s0_ops,
                    total_buffers,
                    buffers,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                RecordedStage0ArgLaunch::new(
                    seq,
                    build_scalars(),
                    Stage0Spec {
                        ops_json: Value::Array(s0_ops.clone()).to_string(),
                        operand_id: body.operand_id.clone(),
                        operand_elem: body.operand_elem,
                        retained_slots: if is_held {
                            body.retention.retained_slots.clone()
                        } else {
                            Vec::new()
                        },
                        buffer_slots,
                        total_buffers,
                        lane_count,
                        buf_vec_widths,
                    },
                )
            },
            |_prep| {
                let (seq, buffer_slots) = build_stage_bufs(&body.outer_buffers);
                RecordedOuterArgLaunch::new(
                    seq,
                    build_scalars(),
                    OuterSpec {
                        ops_json: Value::Array(body.retention.outer_ops.clone()).to_string(),
                        reduction_id: body.reduction_id.clone(),
                        reduction_elem: body.reduction_elem,
                        outer_live_slots: body.retention.outer_live_slots.clone(),
                        buffer_slots,
                        total_buffers,
                    },
                )
            },
            |prep| {
                let is_held = prep.is_held();
                let (s1_bufs, s1_ops) = if is_held {
                    (&body.stage1_held_buffers, &body.retention.stage1_held_ops)
                } else {
                    (
                        &body.stage1_streaming_buffers,
                        &body.retention.stage1_streaming_ops,
                    )
                };
                let (seq, buffer_slots) = build_stage_bufs(s1_bufs);
                let lane_count = prep.lane_count();
                let buf_vec_widths = compute_stage_vec_widths(
                    s1_ops,
                    total_buffers,
                    buffers,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                RecordedStage1ArgLaunch::new(
                    seq,
                    build_scalars(),
                    Stage1Spec {
                        ops_json: Value::Array(s1_ops.clone()).to_string(),
                        retained_slots: if is_held {
                            body.retention.retained_slots.clone()
                        } else {
                            Vec::new()
                        },
                        outer_live_slots: body.retention.outer_live_slots.clone(),
                        buffer_slots,
                        total_buffers,
                        lane_count,
                        buf_vec_widths,
                    },
                )
            },
        )
        .map_err(|e| format!("{e}"))
}

// ===========================================================================
// Unit Tests (Task 2.1 Stage-DAG, Liveness, Retention Separation, Rejections)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn idx_2d(cols: usize) -> Value {
        json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "linear"}, {"op": "constant", "value": cols}]},
                {"op": "reduction"}
            ]
        })
    }

    fn buf_2d(rows: usize, cols: usize, dtype: &str, access: &str) -> Value {
        json!({
            "dtype": dtype,
            "access": access,
            "size": [{"op": "constant", "value": rows}, {"op": "constant", "value": cols}],
            "stride": [{"op": "constant", "value": cols}, {"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0}
        })
    }

    fn buf_1d(len: usize, dtype: &str, access: &str) -> Value {
        json!({
            "dtype": dtype,
            "access": access,
            "size": [{"op": "constant", "value": len}],
            "stride": [{"op": "constant", "value": 1}],
            "offset": {"op": "constant", "value": 0}
        })
    }

    fn layout_2d(rows: usize, cols: usize) -> Value {
        json!({
            "outer": {"dims": [rows], "strides": [cols]},
            "reduction": {"dims": [cols], "strides": [1]}
        })
    }

    /// Captured-shape RMSNorm forward descriptor (with optional bf16/fp16 storage cast).
    fn rmsnorm_fwd_desc(rows: usize, cols: usize, storage: &str) -> Value {
        let mut ops = vec![json!({
            "id": "x_raw", "op": "load", "args": [], "buffer": 0,
            "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)
        })];
        let x_f32 = if storage == "float32" {
            "x_raw"
        } else {
            ops.push(json!({"id": "x_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["x_raw"]}));
            "x_f32"
        };
        ops.extend([
            json!({"id": "sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, x_f32]}),
            json!({
                "id": "s", "op": "reduction", "reduction_type": "sum",
                "dtype": "float32", "semantic_dtype": "float32",
                "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["sq"]
            }),
            json!({"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64}),
            json!({"id": "mean_sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "inv_d"]}),
            json!({"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-6}),
            json!({"id": "var_eps", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["mean_sq", "eps"]}),
            json!({"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["var_eps"]}),
            json!({
                "op": "store", "buffer": 2, "args": ["rstd"],
                "dtype": "float32", "semantic_dtype": "float32",
                "index": {"op": "linear"}, "iteration_scope": "outer"
            }),
            json!({
                "id": "w_raw", "op": "load", "args": [], "buffer": 1,
                "dtype": storage, "semantic_dtype": storage,
                "index": {"op": "reduction"}
            }),
        ]);
        let w_f32 = if storage == "float32" {
            "w_raw"
        } else {
            ops.push(json!({"id": "w_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["w_raw"]}));
            "w_f32"
        };
        ops.extend([
            json!({"id": "norm", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, "rstd"]}),
            json!({"id": "scaled", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["norm", w_f32]}),
        ]);
        let out_id = if storage == "float32" {
            "scaled"
        } else {
            ops.push(json!({"id": "out_cast", "op": "cast", "dtype": storage, "semantic_dtype": storage, "args": ["scaled"]}));
            "out_cast"
        };
        ops.push(json!({
            "op": "store", "buffer": 3, "args": [out_id],
            "dtype": storage, "semantic_dtype": storage,
            "index": idx_2d(cols), "iteration_scope": "reduction"
        }));

        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, storage, "read"),
                buf_1d(cols, storage, "read"),
                buf_1d(rows, "float32", "write"),
                buf_2d(rows, cols, storage, "write"),
            ],
            "scalars": [],
            "ops": ops,
        })
    }

    /// Captured-shape RMSNorm backward `dx` descriptor with shared intermediate `dy * w`,
    /// narrowed `x` in bf16, and outer-domain `rstd[x]` load read in both `PerOuter` and `Stage1`.
    fn rmsnorm_dx_desc(rows: usize, cols: usize, storage: &str) -> Value {
        let mut ops = vec![
            json!({"id": "dy_raw", "op": "load", "args": [], "buffer": 0, "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)}),
            json!({"id": "w_raw", "op": "load", "args": [], "buffer": 1, "dtype": storage, "semantic_dtype": storage, "index": {"op": "reduction"}}),
            json!({"id": "x_raw", "op": "load", "args": [], "buffer": 2, "dtype": storage, "semantic_dtype": storage, "index": idx_2d(cols)}),
        ];
        let (dy_f32, w_f32, x_f32) = if storage == "float32" {
            ("dy_raw", "w_raw", "x_raw")
        } else {
            ops.push(json!({"id": "dy_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["dy_raw"]}));
            ops.push(json!({"id": "w_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["w_raw"]}));
            ops.push(json!({"id": "x_f32", "op": "cast", "dtype": "float32", "semantic_dtype": "float32", "args": ["x_raw"]}));
            ("dy_f32", "w_f32", "x_f32")
        };
        ops.extend([
            json!({"id": "tmp2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [dy_f32, w_f32]}),
            json!({"id": "tmp4", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["tmp2", x_f32]}),
            json!({
                "id": "s", "op": "reduction", "reduction_type": "sum",
                "dtype": "float32", "semantic_dtype": "float32",
                "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["tmp4"]
            }),
            json!({"id": "rstd", "op": "load", "args": [], "buffer": 3, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}}),
            json!({"id": "rstd2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["rstd", "rstd"]}),
            json!({"id": "sr2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "rstd2"]}),
            json!({"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64}),
            json!({"id": "c", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["sr2", "inv_d"]}),
            json!({"id": "xc", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": [x_f32, "c"]}),
            json!({"id": "diff", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["tmp2", "xc"]}),
            json!({"id": "dx_f32", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["rstd", "diff"]}),
        ]);
        let dx_id = if storage == "float32" {
            "dx_f32"
        } else {
            ops.push(json!({"id": "dx_cast", "op": "cast", "dtype": storage, "semantic_dtype": storage, "args": ["dx_f32"]}));
            "dx_cast"
        };
        ops.push(json!({
            "op": "store", "buffer": 4, "args": [dx_id],
            "dtype": storage, "semantic_dtype": storage,
            "index": idx_2d(cols), "iteration_scope": "reduction"
        }));

        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, storage, "read"),
                buf_1d(cols, storage, "read"),
                buf_2d(rows, cols, storage, "read"),
                buf_1d(rows, "float32", "read"),
                buf_2d(rows, cols, storage, "write"),
            ],
            "scalars": [],
            "ops": ops,
        })
    }

    /// Non-normalization row-centering descriptor (`y = x - mean(x)`).
    fn row_center_desc(rows: usize, cols: usize) -> Value {
        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
                {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
                {"id": "m", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "inv_d"]},
                {"id": "y", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "m"]},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        })
    }

    /// Non-normalization L2 normalization descriptor (`y = x * rsqrt(sum(x^2) + eps)`).
    fn l2_norm_desc(rows: usize, cols: usize) -> Value {
        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "sq", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "x"]},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["sq"]},
                {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-12},
                {"id": "se", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["s", "eps"]},
                {"id": "inv", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["se"]},
                {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "inv"]},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        })
    }

    /// Softmax (K = 2 sequential barriers: max -> exp/sum -> div), rejected in Milestone 1.
    fn softmax_desc(rows: usize, cols: usize) -> Value {
        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "m", "op": "reduction", "reduction_type": "max", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
                {"id": "d", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "m"]},
                {"id": "e", "op": "exp", "dtype": "float32", "semantic_dtype": "float32", "args": ["d"]},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["e"]},
                {"id": "y", "op": "truediv", "dtype": "float32", "semantic_dtype": "float32", "args": ["e", "s"]},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        })
    }

    /// LayerNorm (K = 2 sequential barriers: sum(x) -> sum((x - mean)^2) -> norm), rejected in M1.
    fn layernorm_desc(rows: usize, cols: usize) -> Value {
        json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "s1", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
                {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
                {"id": "mean", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s1", "inv_d"]},
                {"id": "d", "op": "sub", "dtype": "float32", "semantic_dtype": "float32", "args": ["x", "mean"]},
                {"id": "d2", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["d", "d"]},
                {"id": "s2", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["d2"]},
                {"id": "var", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["s2", "inv_d"]},
                {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-5},
                {"id": "ve", "op": "add", "dtype": "float32", "semantic_dtype": "float32", "args": ["var", "eps"]},
                {"id": "rstd", "op": "rsqrt", "dtype": "float32", "semantic_dtype": "float32", "args": ["ve"]},
                {"id": "y", "op": "mul", "dtype": "float32", "semantic_dtype": "float32", "args": ["d", "rstd"]},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        })
    }

    #[test]
    fn analyzes_rmsnorm_fwd_f32_and_bf16_narrowing() {
        let f32_body =
            ComposedBody::new(&rmsnorm_fwd_desc(64, 4096, "float32"), &layout_2d(64, 4096))
                .expect("rmsnorm_fwd f32");
        assert_eq!(f32_body.dag.barrier_count, 1);
        assert_eq!(f32_body.dag.outer_stores.len(), 1);
        assert_eq!(f32_body.dag.reduction_stores.len(), 1);
        assert_eq!(f32_body.retention.retained_slots.len(), 1);
        assert_eq!(f32_body.retention.retained_slots[0].id, "x_raw");
        assert_eq!(f32_body.retention.live_bytes_per_elem, 4);
        assert_eq!(f32_body.retention.outer_live_words, 1);
        assert_eq!(f32_body.storage_elem, ElemType::Float(FloatKind::F32));

        // bf16 RMSNorm: semantic ElementLive is `x_f32` (f32), while physical RetentionPlan
        // narrows it to `x_raw` (bf16, 2 B/elem), halving HeldRow register footprint!
        let bf16_body = ComposedBody::new(
            &rmsnorm_fwd_desc(64, 4096, "bfloat16"),
            &layout_2d(64, 4096),
        )
        .expect("rmsnorm_fwd bf16");
        assert_eq!(bf16_body.dag.element_live.len(), 1);
        assert_eq!(bf16_body.dag.element_live[0].id, "x_f32");
        assert_eq!(bf16_body.dag.element_live[0].dtype, "float32");
        assert_eq!(
            bf16_body.retention.choices,
            vec![(
                "x_f32".to_string(),
                RetentionChoice::RetainNarrowed {
                    source_id: "x_raw".to_string(),
                    source_dtype: "bfloat16".to_string(),
                }
            )]
        );
        assert_eq!(bf16_body.retention.retained_slots.len(), 1);
        assert_eq!(bf16_body.retention.retained_slots[0].id, "x_raw");
        assert_eq!(
            bf16_body.retention.retained_slots[0].elem,
            ElemType::Float(FloatKind::BF16)
        );
        assert_eq!(bf16_body.retention.live_bytes_per_elem, 2);
        assert_eq!(bf16_body.storage_elem, ElemType::Float(FloatKind::BF16));

        // Verify load cache eviction hints are tagged BEFORE `bind_reduction`:
        // - full-domain x_raw is streaming (`evict_first`) in Stage 0 HeldRow and Stage 1 Streaming,
        //   and retained (`evict_last`) in Stage 0 Streaming (reused in Pass 2);
        // - outer-broadcast w_raw (`index: reduction`) is retained (`evict_last`) in Stage 1.
        let load_hint = |stage_ops: &[Value], id: &str| {
            let op = stage_ops
                .iter()
                .find(|op| op["id"].as_str() == Some(id))
                .expect("expected load op");
            (op["retained"] == true, op["streaming"] == true)
        };
        assert_eq!(
            load_hint(&f32_body.retention.stage0_held_ops, "x_raw"),
            (false, true)
        );
        assert_eq!(
            load_hint(&f32_body.retention.stage0_streaming_ops, "x_raw"),
            (true, false)
        );
        assert_eq!(
            load_hint(&f32_body.retention.stage1_held_ops, "w_raw"),
            (true, false)
        );
        assert_eq!(
            load_hint(&f32_body.retention.stage1_streaming_ops, "x_raw"),
            (false, true)
        );
        assert_eq!(
            load_hint(&f32_body.retention.stage1_streaming_ops, "w_raw"),
            (true, false)
        );
    }

    #[test]
    fn analyzes_rmsnorm_dx_fma_preserving_peel_and_heterogeneous_slots() {
        let bf16_dx =
            ComposedBody::new(&rmsnorm_dx_desc(32, 4096, "bfloat16"), &layout_2d(32, 4096))
                .expect("rmsnorm_dx bf16");
        assert_eq!(bf16_dx.dag.barrier_count, 1);
        assert_eq!(bf16_dx.dag.outer_stores.len(), 0);
        assert_eq!(bf16_dx.dag.reduction_stores.len(), 1);
        // Semantic ElementLive cuts stay pure: `x_f32` and `tmp2 = dy_f32 * w_f32`.
        let sem_ids: Vec<&str> = bf16_dx
            .dag
            .element_live
            .iter()
            .map(|lv| lv.id.as_str())
            .collect();
        assert_eq!(sem_ids, vec!["x_f32", "tmp2"]);
        // FMA-preserving physical RetentionPlan peels `tmp2 = mul(dy_f32, w_f32)`
        // (which feeds Stage-1 `sub`) into narrowed `dy_raw: bf16` (2 B) + L1-reloaded
        // outer-broadcast `w_raw`, preserving `fma(dy, w, -(x * c))` and reducing
        // held footprint to [x_raw: bf16, dy_raw: bf16] = 4 B!
        assert_eq!(bf16_dx.retention.retained_slots.len(), 2);
        assert_eq!(bf16_dx.retention.retained_slots[0].id, "x_raw");
        assert_eq!(
            bf16_dx.retention.retained_slots[0].elem,
            ElemType::Float(FloatKind::BF16)
        );
        assert_eq!(bf16_dx.retention.retained_slots[1].id, "dy_raw");
        assert_eq!(
            bf16_dx.retention.retained_slots[1].elem,
            ElemType::Float(FloatKind::BF16)
        );
        assert_eq!(bf16_dx.retention.live_bytes_per_elem, 4);
        // OuterLive cuts: depth-0 `rstd` load AND depth-1 `c`, both broadcast (2 words).
        let outer_ids: Vec<&str> = bf16_dx
            .retention
            .outer_live_slots
            .iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(outer_ids, vec!["rstd", "c"]);
        assert_eq!(bf16_dx.retention.outer_live_words, 2);
        // HeldRow Stage 1 reloads only L1 outer-broadcast `w` (buffer 1) and writes `dx` (buffer 4).
        assert_eq!(bf16_dx.stage1_held_buffers, vec![(1, false), (4, true)]);
        // Streaming Stage 1 reloads dy(0), w(1), x(2) and writes dx(4).
        assert_eq!(bf16_dx.stage1_streaming_buffers.len(), 4);

        // Non-FMA shared intermediate (e.g. `mul` feeding `mul`, not `add`/`sub`)
        // retains heterogeneous `[x_raw: bf16 (2 B), tmp2: f32 (4 B)] = 6 B`.
        let mut hetero_desc = rmsnorm_dx_desc(32, 4096, "bfloat16");
        for op in hetero_desc["ops"].as_array_mut().unwrap() {
            if op["id"].as_str() == Some("diff") {
                op["op"] = json!("mul");
            }
        }
        let hetero = ComposedBody::new(&hetero_desc, &layout_2d(32, 4096)).expect("hetero");
        assert_eq!(hetero.retention.retained_slots.len(), 2);
        assert_eq!(hetero.retention.retained_slots[0].id, "x_raw");
        assert_eq!(
            hetero.retention.retained_slots[0].elem,
            ElemType::Float(FloatKind::BF16)
        );
        assert_eq!(hetero.retention.retained_slots[1].id, "tmp2");
        assert_eq!(
            hetero.retention.retained_slots[1].elem,
            ElemType::Float(FloatKind::F32)
        );
        assert_eq!(hetero.retention.live_bytes_per_elem, 6);
    }

    #[test]
    fn analyzes_row_center_and_l2_norm() {
        let rc =
            ComposedBody::new(&row_center_desc(16, 773), &layout_2d(16, 773)).expect("row_center");
        assert_eq!(rc.retention.retained_slots.len(), 1);
        assert_eq!(rc.retention.outer_live_words, 1);
        // FMA-preserving OuterLive broadcasts raw `sum` so Stage 1 replays `x - sum / 773.0`.
        assert_eq!(rc.retention.outer_live_slots[0].id, "s");
        assert!(rc.outer_buffers.is_empty());

        let l2 = ComposedBody::new(&l2_norm_desc(16, 1024), &layout_2d(16, 1024)).expect("l2_norm");
        assert_eq!(l2.retention.retained_slots.len(), 1);
        assert_eq!(l2.retention.outer_live_words, 1);
        assert!(l2.outer_buffers.is_empty());

        // Verify `index_vec_alignment` on contiguous, padded, transposed, and odd strides.
        let idx_aligned = idx_2d(4096);
        let idx_bound =
            replay::bind_reduction(&[json!({"index": idx_aligned})], 0)[0]["index"].clone();
        assert_eq!(index_vec_alignment(&idx_bound, 0, &[], 8), 8);
        let idx_pad70 =
            replay::bind_reduction(&[json!({"index": idx_2d(70)})], 0)[0]["index"].clone();
        assert_eq!(index_vec_alignment(&idx_pad70, 0, &[], 8), 2);
        let idx_odd =
            replay::bind_reduction(&[json!({"index": idx_2d(773)})], 0)[0]["index"].clone();
        assert_eq!(index_vec_alignment(&idx_odd, 0, &[], 8), 1);
    }

    #[test]
    fn rejects_softmax_layernorm_and_out_of_scope_descriptors() {
        let sm = ComposedBody::new(&softmax_desc(8, 256), &layout_2d(8, 256));
        let sm_err = sm.unwrap_err().to_string();
        assert!(
            sm_err.contains("2 sequential barriers"),
            "unexpected softmax error: {sm_err}"
        );

        let ln = ComposedBody::new(&layernorm_desc(8, 256), &layout_2d(8, 256));
        let ln_err = ln.unwrap_err().to_string();
        assert!(
            ln_err.contains("2 sequential barriers"),
            "unexpected layernorm error: {ln_err}"
        );

        // Non-sum single reduction rejected.
        let mut max_rc = row_center_desc(8, 64);
        max_rc["ops"][1]["reduction_type"] = json!("max");
        let max_err = ComposedBody::new(&max_rc, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(max_err.contains("max"), "unexpected max error: {max_err}");

        // Pure outer-only reduction (0 reduction-scope stores) rejected.
        let outer_only = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 8},
            "outer": {"op": "constant", "value": 8},
            "reduction_extent": {"op": "constant", "value": 64},
            "buffers": [
                buf_2d(8, 64, "float32", "read"),
                buf_1d(8, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(64)},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32", "args": ["x"]},
                {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let oo_err = ComposedBody::new(&outer_only, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            oo_err.contains("no reduction-scope stores"),
            "unexpected outer-only error: {oo_err}"
        );
    }

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = ((bits >> 16) & 1) + 0x7fff;
        (bits.wrapping_add(round) >> 16) as u16
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    #[test]
    fn gpu_launches_rmsnorm_fwd_dx_row_center_and_l2_held_and_streaming() {
        use cubecl::cuda::CudaDevice;
        use cubek_std::Hardware;

        let client = cubecl::Device::Cuda(CudaDevice::new(0)).client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // 1. bf16 RMSNorm forward (heterogeneous outer f32 rstd + bf16 x/w/out, narrowed HeldRow)
        let rows = 9usize;
        let cols = 128usize;
        let body_fwd = ComposedBody::new(
            &rmsnorm_fwd_desc(rows, cols, "bfloat16"),
            &layout_2d(rows, cols),
        )
        .expect("bf16 rmsnorm_fwd");
        let x_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let w_f32: Vec<f32> = (0..cols)
            .map(|i| 0.5 + ((i * 7) % 11) as f32 * 0.1)
            .collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
        let w_h = client.create_from_slice(u16::as_bytes(&w_bf16));

        let prob_fwd = body_fwd.problem();
        let held_cand = candidates
            .iter()
            .find(|c| c.is_held() && c.try_prepare_problem(&prob_fwd).is_ok())
            .expect("held candidate");
        let stream_cand = candidates
            .iter()
            .find(|c| !c.is_held() && c.try_prepare_problem(&prob_fwd).is_ok())
            .expect("streaming candidate");

        for cand in [held_cand, stream_cand] {
            let rstd_h = client.empty(rows * 4);
            let out_h = client.empty(rows * cols * 2);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                (w_h.clone(), ElemType::Float(FloatKind::BF16), cols),
                (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (out_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
            ];
            launch(&client, cand, &body_fwd, &bufs, &[]).unwrap_or_else(|e| {
                panic!("launch {} on bf16 rmsnorm_fwd failed: {e}", cand.name())
            });
            let rstd_bytes = client.read_one(rstd_h).unwrap();
            let out_bytes = client.read_one(out_h).unwrap();
            let rstd_got = f32::from_bytes(&rstd_bytes);
            let out_got = u16::from_bytes(&out_bytes);
            for r in 0..rows {
                let s: f64 = (0..cols)
                    .map(|c| {
                        let v = bf16_to_f32(x_bf16[r * cols + c]) as f64;
                        v * v
                    })
                    .sum();
                let ref_rstd = 1.0 / (s / cols as f64 + 1e-6).sqrt();
                assert!(
                    (rstd_got[r] as f64 - ref_rstd).abs() < 1e-5,
                    "{} bf16 rmsnorm_fwd rstd[{r}] mismatch: got {} ref {ref_rstd}",
                    cand.name(),
                    rstd_got[r]
                );
                for c in 0..cols {
                    let ref_val = bf16_to_f32(f32_to_bf16(
                        bf16_to_f32(x_bf16[r * cols + c]) * rstd_got[r] * bf16_to_f32(w_bf16[c]),
                    ));
                    let got = bf16_to_f32(out_got[r * cols + c]);
                    assert!(
                        (got - ref_val).abs() <= 1e-2,
                        "{} bf16 rmsnorm_fwd out[{r},{c}] mismatch: got {got} ref {ref_val}",
                        cand.name(),
                    );
                }
            }
        }

        // 2. bf16 RMSNorm dx (heterogeneous HeldLine [bf16, f32] + 2 broadcast OuterLive words!)
        // Use uneven row length D = 773 to exercise scalar tail & uneven bounds!
        let rows_dx = 5usize;
        let cols_dx = 773usize;
        let body_dx = ComposedBody::new(
            &rmsnorm_dx_desc(rows_dx, cols_dx, "bfloat16"),
            &layout_2d(rows_dx, cols_dx),
        )
        .expect("bf16 rmsnorm_dx");
        let dy_bf16: Vec<u16> = (0..rows_dx * cols_dx)
            .map(|i| f32_to_bf16((((i * 11 + 2) % 13) as f32 - 6.0) * 0.125))
            .collect();
        let x_dx_bf16: Vec<u16> = (0..rows_dx * cols_dx)
            .map(|i| f32_to_bf16((((i * 7 + 1) % 15) as f32 - 7.0) * 0.125))
            .collect();
        let w_dx_bf16: Vec<u16> = (0..cols_dx)
            .map(|i| f32_to_bf16(0.75 + ((i * 5) % 9) as f32 * 0.0625))
            .collect();
        let rstd_dx: Vec<f32> = (0..rows_dx).map(|r| 0.5 + r as f32 * 0.1).collect();

        let dy_h = client.create_from_slice(u16::as_bytes(&dy_bf16));
        let w_dx_h = client.create_from_slice(u16::as_bytes(&w_dx_bf16));
        let x_dx_h = client.create_from_slice(u16::as_bytes(&x_dx_bf16));
        let rstd_dx_h = client.create_from_slice(f32::as_bytes(&rstd_dx));

        let prob_dx = body_dx.problem();
        let held_dx = candidates
            .iter()
            .find(|c| c.is_held() && c.try_prepare_problem(&prob_dx).is_ok())
            .expect("held dx candidate");
        let stream_dx = candidates
            .iter()
            .find(|c| !c.is_held() && c.try_prepare_problem(&prob_dx).is_ok())
            .expect("streaming dx candidate");

        for cand in [held_dx, stream_dx] {
            let dx_h = client.empty(rows_dx * cols_dx * 2);
            let bufs = vec![
                (
                    dy_h.clone(),
                    ElemType::Float(FloatKind::BF16),
                    rows_dx * cols_dx,
                ),
                (w_dx_h.clone(), ElemType::Float(FloatKind::BF16), cols_dx),
                (
                    x_dx_h.clone(),
                    ElemType::Float(FloatKind::BF16),
                    rows_dx * cols_dx,
                ),
                (rstd_dx_h.clone(), ElemType::Float(FloatKind::F32), rows_dx),
                (
                    dx_h.clone(),
                    ElemType::Float(FloatKind::BF16),
                    rows_dx * cols_dx,
                ),
            ];
            launch(&client, cand, &body_dx, &bufs, &[]).unwrap_or_else(|e| {
                panic!("launch {} on bf16 rmsnorm_dx failed: {e}", cand.name())
            });
            let dx_bytes = client.read_one(dx_h).unwrap();
            let dx_got = u16::from_bytes(&dx_bytes);
            for (r, &rstd_r) in rstd_dx.iter().enumerate() {
                let mut s = 0.0f64;
                for (c, &w_c) in w_dx_bf16.iter().enumerate() {
                    let idx = r * cols_dx + c;
                    s += (bf16_to_f32(dy_bf16[idx]) as f64)
                        * (bf16_to_f32(w_c) as f64)
                        * (bf16_to_f32(x_dx_bf16[idx]) as f64);
                }
                let rr = rstd_r as f64;
                let coeff = s * rr * rr / cols_dx as f64;
                for (c, &w_c) in w_dx_bf16.iter().enumerate() {
                    let idx = r * cols_dx + c;
                    let ref_dx = rr
                        * ((bf16_to_f32(dy_bf16[idx]) as f64) * (bf16_to_f32(w_c) as f64)
                            - (bf16_to_f32(x_dx_bf16[idx]) as f64) * coeff);
                    let got = bf16_to_f32(dx_got[idx]) as f64;
                    assert!(
                        (got - ref_dx).abs() <= 2e-2,
                        "{} bf16 rmsnorm_dx [{r},{c}] mismatch: got {got} ref {ref_dx}",
                        cand.name()
                    );
                }
            }
        }

        // 3. Non-normalization row-centering (`y = x - mean(x)`) at uneven D = 37 across HeldRow + Streaming
        let rows_rc = 7usize;
        let cols_rc = 37usize;
        let body_rc = ComposedBody::new(
            &row_center_desc(rows_rc, cols_rc),
            &layout_2d(rows_rc, cols_rc),
        )
        .expect("row_center");
        let rc_in: Vec<f32> = (0..rows_rc * cols_rc)
            .map(|i| ((i * 5 + 3) % 19) as f32 - 9.0)
            .collect();
        let rc_in_h = client.create_from_slice(f32::as_bytes(&rc_in));
        let prob_rc = body_rc.problem();
        for want_held in [true, false] {
            let cand = candidates
                .iter()
                .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_rc).is_ok())
                .expect("row_center candidate");
            let rc_out_h = client.empty(rows_rc * cols_rc * 4);
            let bufs = vec![
                (
                    rc_in_h.clone(),
                    ElemType::Float(FloatKind::F32),
                    rows_rc * cols_rc,
                ),
                (
                    rc_out_h.clone(),
                    ElemType::Float(FloatKind::F32),
                    rows_rc * cols_rc,
                ),
            ];
            launch(&client, cand, &body_rc, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(rc_out_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for r in 0..rows_rc {
                let mean: f64 = (0..cols_rc)
                    .map(|c| rc_in[r * cols_rc + c] as f64)
                    .sum::<f64>()
                    / cols_rc as f64;
                for c in 0..cols_rc {
                    let expected = rc_in[r * cols_rc + c] as f64 - mean;
                    let got = out[r * cols_rc + c] as f64;
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "{} row_center[{r},{c}] mismatch: got {got} ref {expected}",
                        cand.name()
                    );
                }
            }
        }

        // 4. Non-normalization L2 norm (`y = x * rsqrt(sum(x^2) + eps)`) at D = 256 across Cube + Plane
        let rows_l2 = 4usize;
        let cols_l2 = 256usize;
        let body_l2 = ComposedBody::new(
            &l2_norm_desc(rows_l2, cols_l2),
            &layout_2d(rows_l2, cols_l2),
        )
        .expect("l2_norm");
        let l2_in: Vec<f32> = (0..rows_l2 * cols_l2)
            .map(|i| (((i * 3 + 1) % 9) as f32 - 4.0) * 0.5)
            .collect();
        let l2_in_h = client.create_from_slice(f32::as_bytes(&l2_in));
        let prob_l2 = body_l2.problem();
        for prefix in ["plane-held", "cube-held", "cube-streaming"] {
            let cand = candidates
                .iter()
                .find(|c| c.name().starts_with(prefix) && c.try_prepare_problem(&prob_l2).is_ok())
                .unwrap_or_else(|| panic!("missing candidate {prefix}"));
            let l2_out_h = client.empty(rows_l2 * cols_l2 * 4);
            let bufs = vec![
                (
                    l2_in_h.clone(),
                    ElemType::Float(FloatKind::F32),
                    rows_l2 * cols_l2,
                ),
                (
                    l2_out_h.clone(),
                    ElemType::Float(FloatKind::F32),
                    rows_l2 * cols_l2,
                ),
            ];
            launch(&client, cand, &body_l2, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(l2_out_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for r in 0..rows_l2 {
                let s: f64 = (0..cols_l2)
                    .map(|c| {
                        let v = l2_in[r * cols_l2 + c] as f64;
                        v * v
                    })
                    .sum();
                let inv = 1.0 / (s + 1e-12).sqrt();
                for c in 0..cols_l2 {
                    let expected = l2_in[r * cols_l2 + c] as f64 * inv;
                    let got = out[r * cols_l2 + c] as f64;
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "{} l2_norm[{r},{c}] mismatch: got {got} ref {expected}",
                        cand.name()
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_launches_gated_zero_live_1d_and_mixed_dtype_outputs() {
        use cubecl::cuda::CudaDevice;
        use cubek_std::Hardware;

        let client = cubecl::Device::Cuda(CudaDevice::new(0)).client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // 1. Gated row scaling (`y = gate * (x * rsqrt(sum(x^2) + eps))`) with bf16 inputs -> f32 output.
        // Verifies:
        // - Stage-1-only input `gate` is NOT put in `element_live` or `retained_slots`
        // - Mixed-dtype (bf16 input, f32 output) selects f32 `storage_elem` ceiling (lane_count <= 4)
        let rows = 6usize;
        let cols = 64usize;
        let gated_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "bfloat16", "read"),
                buf_2d(rows, cols, "bfloat16", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x_raw", "op": "load", "args": [], "buffer": 0, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": idx_2d(cols)},
                {"id": "x_f32", "op": "cast", "args": ["x_raw"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "sq", "op": "mul", "args": ["x_f32", "x_f32"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["sq"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "eps", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1e-6},
                {"id": "se", "op": "add", "args": ["s", "eps"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "inv", "op": "rsqrt", "args": ["se"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "g_raw", "op": "load", "args": [], "buffer": 1, "dtype": "bfloat16", "semantic_dtype": "bfloat16", "index": idx_2d(cols)},
                {"id": "g_f32", "op": "cast", "args": ["g_raw"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "nx", "op": "mul", "args": ["x_f32", "inv"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "y", "op": "mul", "args": ["g_f32", "nx"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 2, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        });
        let body_g = ComposedBody::new(&gated_desc, &layout_2d(rows, cols)).expect("gated");
        assert_eq!(body_g.dag.element_live.len(), 1);
        assert_eq!(body_g.dag.element_live[0].id, "x_f32");
        assert_eq!(body_g.retention.retained_slots.len(), 1);
        assert_eq!(body_g.retention.retained_slots[0].id, "x_raw");
        assert_eq!(body_g.retention.live_bytes_per_elem, 2);
        assert_eq!(body_g.storage_elem, ElemType::Float(FloatKind::F32));

        let x_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16((((i * 7 + 2) % 11) as f32 - 5.0) * 0.25))
            .collect();
        let g_bf16: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_bf16(0.5 + ((i * 3) % 7) as f32 * 0.125))
            .collect();
        let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
        let g_h = client.create_from_slice(u16::as_bytes(&g_bf16));
        let prob_g = body_g.problem();
        for want_held in [true, false] {
            let cand = candidates
                .iter()
                .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_g).is_ok())
                .expect("gated candidate");
            assert!(cand.try_prepare_problem(&prob_g).unwrap().lane_count() <= 4);
            let out_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                (g_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                (out_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body_g, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(out_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for r in 0..rows {
                let s: f64 = (0..cols)
                    .map(|c| {
                        let v = bf16_to_f32(x_bf16[r * cols + c]) as f64;
                        v * v
                    })
                    .sum();
                let inv = 1.0 / (s + 1e-6).sqrt();
                for c in 0..cols {
                    let idx = r * cols + c;
                    let expected =
                        (bf16_to_f32(g_bf16[idx]) as f64) * (bf16_to_f32(x_bf16[idx]) as f64) * inv;
                    assert!(
                        (out[idx] as f64 - expected).abs() < 1e-5,
                        "{} gated[{r},{c}] mismatch: got {} ref {expected}",
                        cand.name(),
                        out[idx]
                    );
                }
            }
        }

        // 2. Zero-ElementLive broadcast store (`y[r] = sum(x)`) on 1D layout (`outer.dims = []`)
        // AND D = 1 edge case!
        for cols_1d in [1usize, 19usize] {
            let desc_1d = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": 1},
                "outer": {"op": "constant", "value": 1},
                "reduction_extent": {"op": "constant", "value": cols_1d},
                "buffers": [
                    buf_1d(cols_1d, "float32", "read"),
                    buf_1d(cols_1d, "float32", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
                    {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}, "iteration_scope": "reduction"}
                ]
            });
            let layout_1d = json!({
                "outer": {"dims": [], "strides": []},
                "reduction": {"dims": [cols_1d], "strides": [1]}
            });
            let body_1d = ComposedBody::new(&desc_1d, &layout_1d).expect("1d zero-live");
            assert_eq!(body_1d.retention.retained_slots.len(), 0);
            assert_eq!(body_1d.retention.live_bytes_per_elem, 0);
            assert_eq!(body_1d.retention.outer_live_words, 1);

            let x_vals: Vec<f32> = (0..cols_1d).map(|i| (i as f32) * 0.5 + 1.0).collect();
            let ref_sum: f32 = x_vals.iter().sum();
            let x_h = client.create_from_slice(f32::as_bytes(&x_vals));
            let prob_1d = body_1d.problem();
            for want_held in [true, false] {
                let cand = candidates
                    .iter()
                    .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_1d).is_ok())
                    .expect("1d candidate");
                let y_h = client.empty(cols_1d * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
                ];
                launch(&client, cand, &body_1d, &bufs, &[]).unwrap();
                let out_bytes = client.read_one(y_h).unwrap();
                let out = f32::from_bytes(&out_bytes);
                for (c, &got) in out.iter().enumerate() {
                    assert!(
                        (got - ref_sum).abs() < 1e-5,
                        "{} 1d(D={cols_1d})[{c}] mismatch: got {got} ref {ref_sum}",
                        cand.name()
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_regression_index_op_reduction_domain_and_1d_held_retention() {
        use cubecl::cuda::CudaDevice;
        use cubek_std::Hardware;

        let client = cubecl::Device::Cuda(CudaDevice::new(0)).client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // Regression 1: `"op": "index"` referencing `{"op": "reduction"}` must be
        // `Domain::Element` (never broadcast from `r = 0` via `OuterStage`), and
        // recomputed rather than occupying a HeldRow register slot.
        // Computes: `s[x] = sum_r(x[x, r] * float(r))`, `y[x, r] = x[x, r] - s[x] / D + float(r)`.
        let rows = 4usize;
        let cols = 32usize;
        let idx_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "r_i64", "op": "index", "args": [], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "reduction"}},
                {"id": "r_f32", "op": "cast", "args": ["r_i64"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "xr", "op": "mul", "args": ["x", "r_f32"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["xr"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols as f64},
                {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "d", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "y", "op": "add", "args": ["d", "r_f32"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols), "iteration_scope": "reduction"}
            ]
        });
        let body_idx = ComposedBody::new(&idx_desc, &layout_2d(rows, cols)).expect("index_op body");
        // `r_i64` and `r_f32` must be Element domain (not Outer!) and recomputed (only `x` held).
        assert_eq!(body_idx.dag.op_domains[1], Domain::Element);
        assert_eq!(body_idx.dag.op_domains[2], Domain::Element);
        assert_eq!(body_idx.retention.outer_live_slots.len(), 1);
        assert_eq!(body_idx.retention.outer_live_slots[0].id, "s");
        assert_eq!(body_idx.retention.retained_slots.len(), 1);
        assert_eq!(body_idx.retention.retained_slots[0].id, "x");
        assert_eq!(body_idx.retention.live_bytes_per_elem, 4);

        let x_in: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let x_h = client.create_from_slice(f32::as_bytes(&x_in));
        let prob_idx = body_idx.problem();
        for want_held in [true, false] {
            let cand = candidates
                .iter()
                .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_idx).is_ok())
                .expect("index_op candidate");
            let y_h = client.empty(rows * cols * 4);
            let bufs = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body_idx, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(y_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for r in 0..rows {
                let s: f64 = (0..cols)
                    .map(|c| (x_in[r * cols + c] as f64) * (c as f64))
                    .sum();
                let m = s / cols as f64;
                for c in 0..cols {
                    let expected = (x_in[r * cols + c] as f64) - m + (c as f64);
                    let got = out[r * cols + c] as f64;
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "{} index_op[{r},{c}] mismatch: got {got} ref {expected}",
                        cand.name()
                    );
                }
            }
        }

        // Regression 2: 1D layout (`outer.dims = []`) full-domain input `x` must be
        // retained in HeldRow (not misclassified as an outer-broadcast reload).
        let cols_1d = 64usize;
        let rc_1d_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": 1},
            "outer": {"op": "constant", "value": 1},
            "reduction_extent": {"op": "constant", "value": cols_1d},
            "buffers": [
                buf_1d(cols_1d, "float32", "read"),
                buf_1d(cols_1d, "float32", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "inv_d", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": 1.0 / cols_1d as f64},
                {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "y", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "reduction"}, "iteration_scope": "reduction"}
            ]
        });
        let layout_1d = json!({
            "outer": {"dims": [], "strides": []},
            "reduction": {"dims": [cols_1d], "strides": [1]}
        });
        let body_1d_rc = ComposedBody::new(&rc_1d_desc, &layout_1d).expect("1d row_center");
        assert_eq!(body_1d_rc.retention.retained_slots.len(), 1);
        assert_eq!(body_1d_rc.retention.retained_slots[0].id, "x");
        assert_eq!(body_1d_rc.retention.live_bytes_per_elem, 4);
        assert_eq!(body_1d_rc.read_bytes_per_elem, 4);
        // HeldRow Stage 1 must NOT reload buffer 0!
        assert_eq!(body_1d_rc.stage1_held_buffers, vec![(1, true)]);

        let x1d: Vec<f32> = (0..cols_1d).map(|c| (c as f32) * 0.5 - 10.0).collect();
        let mean1d: f64 = x1d.iter().map(|&v| v as f64).sum::<f64>() / cols_1d as f64;
        let x1d_h = client.create_from_slice(f32::as_bytes(&x1d));
        let prob_1d_rc = body_1d_rc.problem();
        for want_held in [true, false] {
            let cand = candidates
                .iter()
                .find(|c| c.is_held() == want_held && c.try_prepare_problem(&prob_1d_rc).is_ok())
                .expect("1d row_center candidate");
            let y_h = client.empty(cols_1d * 4);
            let bufs = vec![
                (x1d_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
                (y_h.clone(), ElemType::Float(FloatKind::F32), cols_1d),
            ];
            launch(&client, cand, &body_1d_rc, &bufs, &[]).unwrap();
            let out_bytes = client.read_one(y_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for (c, &got) in out.iter().enumerate() {
                let expected = x1d[c] as f64 - mean1d;
                assert!(
                    (got as f64 - expected).abs() < 1e-5,
                    "{} 1d_row_center[{c}] mismatch: got {got} ref {expected}",
                    cand.name()
                );
            }
        }
    }

    #[test]
    fn rejects_mismatched_logical_and_layout_extents() {
        // Static descriptor outer=16, reduction=64 vs mismatched layouts.
        let desc = row_center_desc(16, 64);
        let bad_outer = ComposedBody::new(&desc, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            bad_outer.contains("layout outer extent 8 disagrees with descriptor outer 16"),
            "unexpected outer mismatch error: {bad_outer}"
        );
        let bad_red = ComposedBody::new(&desc, &layout_2d(16, 32))
            .unwrap_err()
            .to_string();
        assert!(
            bad_red.contains(
                "layout reduction extent 32 disagrees with descriptor reduction_extent 64"
            ),
            "unexpected reduction mismatch error: {bad_red}"
        );
    }

    #[test]
    fn gpu_launches_dynamic_descriptor_across_held_and_streaming() {
        use cubecl::cuda::CudaDevice;
        use cubek_std::Hardware;

        let client = cubecl::Device::Cuda(CudaDevice::new(0)).client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // Dynamic descriptor with runtime scalars:
        //   slot 0: rows (int64, positive)
        //   slot 1: cols (int64, positive)
        //   slot 2: inv_d = 1.0 / cols (float64 scalar_value, passed as i64 bits)
        // Computes: `y[r, c] = x[r, c] - sum_c(x[r, c]) * float32(inv_d)`
        let dyn_idx = json!({
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "linear"}, {"op": "scalar", "slot": 1}]},
                {"op": "reduction"}
            ]
        });
        let dyn_buf = |access: &str| {
            json!({
                "dtype": "float32",
                "access": access,
                "size": [{"op": "scalar", "slot": 0}, {"op": "scalar", "slot": 1}],
                "stride": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 1}],
                "offset": {"op": "constant", "value": 0}
            })
        };
        let dyn_desc = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "scalar", "slot": 0},
            "outer": {"op": "scalar", "slot": 0},
            "reduction_extent": {"op": "scalar", "slot": 1},
            "scalars": [
                {"dtype": "int64", "id": 0, "positive": true},
                {"dtype": "int64", "id": 1, "positive": true},
                {"dtype": "float64", "id": 2, "positive": false},
            ],
            "buffers": [dyn_buf("read"), dyn_buf("write")],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": dyn_idx},
                {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "inv_f64", "op": "scalar_value", "args": [], "slot": 2, "dtype": "float64", "semantic_dtype": "float64"},
                {"id": "inv_d", "op": "cast", "args": ["inv_f64"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "m", "op": "mul", "args": ["s", "inv_d"], "dtype": "float32", "semantic_dtype": "float32"},
                {"id": "y", "op": "sub", "args": ["x", "m"], "dtype": "float32", "semantic_dtype": "float32"},
                {"op": "store", "buffer": 1, "args": ["y"], "dtype": "float32", "semantic_dtype": "float32", "index": dyn_idx, "iteration_scope": "reduction"}
            ]
        });

        // Negative test: runtime scalars disagree with layout.
        let body_check = ComposedBody::new(&dyn_desc, &layout_2d(4, 64)).expect("dyn body");
        let err = body_check
            .validate_runtime_extents(&[4, 128, (1.0f64 / 128.0).to_bits() as i64])
            .unwrap_err();
        assert!(
            err.contains(
                "layout reduction extent 64 disagrees with descriptor reduction_extent 128"
            ),
            "unexpected dynamic mismatch error: {err}"
        );

        // Run the EXACT SAME dynamic descriptor across shapes crossing HeldRow -> Streaming!
        let mut saw_held = false;
        let mut saw_streaming = false;
        for (rows, cols) in [(4usize, 64usize), (2usize, 65536usize)] {
            let body = ComposedBody::new(&dyn_desc, &layout_2d(rows, cols)).expect("dyn body");
            let prob = body.problem();
            let selected_name =
                ComposeCandidate::select_by_rule(&hw, &prob).expect("rule selects candidate");
            let cand = candidates
                .iter()
                .find(|c| c.name() == selected_name)
                .expect("selected candidate listed");
            saw_held |= cand.is_held();
            saw_streaming |= !cand.is_held();

            let x_vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((i * 7 + 3) % 11) as f32 - 5.0)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x_vals));
            let y_h = client.empty(rows * cols * 4);
            let inv_bits = (1.0f64 / cols as f64).to_bits() as i64;
            let runtime_scalars = [rows as i64, cols as i64, inv_bits];
            let bufs = vec![
                (x_h, ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
            ];
            launch(&client, cand, &body, &bufs, &runtime_scalars).unwrap_or_else(|e| {
                panic!(
                    "dynamic launch {} at ({rows}, {cols}) failed: {e}",
                    cand.name()
                )
            });
            let out_bytes = client.read_one(y_h).unwrap();
            let out = f32::from_bytes(&out_bytes);
            for r in 0..rows {
                let mean: f64 =
                    (0..cols).map(|c| x_vals[r * cols + c] as f64).sum::<f64>() / cols as f64;
                for c in [0, 1, cols / 2, cols - 1] {
                    let expected = x_vals[r * cols + c] as f64 - mean;
                    let got = out[r * cols + c] as f64;
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "{} dynamic({rows},{cols})[{r},{c}] mismatch: got {got} ref {expected}",
                        cand.name()
                    );
                }
            }
        }
        assert!(
            saw_held && saw_streaming,
            "expected dynamic transition across HeldRow ({saw_held}) and Streaming ({saw_streaming})"
        );
    }
}
