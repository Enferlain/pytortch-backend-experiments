//! Layer 2: Physical Retention Policy (separate from semantic liveness).

use super::dag::{
    Domain, SemanticStageDag, backward_closure, backward_closure_ids, index_uses_linear,
    index_uses_reduction, op_args,
};
use super::{Error, MAX_OUTER_LIVE_WORDS};
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl_torch_compiler::replay;
use cubek_reduce::compose::HeldSlotSpec;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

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

/// One register-held live value assigned to physical slot `slot_idx` (with dead-slot reuse
/// across barriers when intervals `[def_stage, last_use_stage]` do not overlap).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RetainedSlot {
    pub id: String,
    pub elem: ElemType,
    pub slot_idx: usize,
    pub def_stage: usize,
    pub last_use_stage: usize,
}

/// One broadcast `OuterLive` scalar produced at `barrier` and carried in
/// `word_offset .. word_offset + word_count` of persistent `Sequence<u32>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OuterLiveSlot {
    pub id: String,
    pub elem: ElemType,
    pub barrier: usize,
    pub word_offset: usize,
    pub word_count: usize,
}

/// Per-barrier physical op slices and live-slot read/write bindings for barrier `k in 0..K`.
#[derive(Clone, Debug)]
pub struct BarrierRetentionStage {
    pub held_ops: Vec<Value>,
    pub streaming_ops: Vec<Value>,
    pub outer_ops: Vec<Value>,
    /// Prior retained slots read into `held_ops` (`def_stage < k && last_use_stage >= k`).
    pub held_reads: Vec<RetainedSlot>,
    /// Newly born retained slots written after `held_ops` (`def_stage == k`).
    pub held_writes: Vec<RetainedSlot>,
    /// Persistent outer slots available before barrier `k` (`barrier < k`).
    pub outer_reads_before: Vec<OuterLiveSlot>,
    /// Outer slots written and broadcast by `PerOuter(k)` (`barrier == k`).
    pub outer_writes: Vec<OuterLiveSlot>,
    pub outer_word_offset: usize,
    pub outer_live_words: usize,
}

/// Held vector storage type for a retained slot (`bool` values are held in
/// `Vector<u8, N>` because CUDA has no `bool` vector type).
pub(super) fn held_storage_elem(elem: ElemType) -> ElemType {
    if elem == ElemType::Bool {
        ElemType::UInt(UIntKind::U8)
    } else {
        elem
    }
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

/// Physical retention plan derived strictly from `&SemanticStageDag` with interval-colored
/// dead-slot reuse across barriers `0..K`, `div_rn`-safe FMA peeling, and per-stage minimal op
/// slices. Exposes a structured [`RetentionSummary`] into CubeK's `ComposeRoutineProblem`.
#[derive(Clone, Debug)]
pub struct RetentionPlan {
    /// Per-semantic-live-value decision (`(semantic_id, choice)`).
    #[allow(dead_code)]
    pub choices: Vec<(String, RetentionChoice)>,
    /// Deduplicated logical retained values with physical slot indices and lifetimes.
    #[allow(dead_code)]
    pub retained_slots: Vec<RetainedSlot>,
    /// Physical held slot element types after dead-slot reuse (length = slots in `RecordedHeldLine`).
    pub physical_held_slots: Vec<HeldSlotSpec>,
    /// All persistent `OuterLive` slots across barriers `0..K`.
    pub outer_live_slots: Vec<OuterLiveSlot>,
    /// Total 32-bit words in persistent `outer_words`.
    pub outer_live_words: usize,
    /// Peak bytes per element across `physical_held_slots` (after dead-slot reuse).
    pub live_bytes_per_elem: usize,
    /// Per-barrier op slices & slot bindings (`length = K`).
    pub barriers: Vec<BarrierRetentionStage>,
    /// Optional final `PerElement(K)` stage ops & slot bindings (when `reduction_stores` non-empty).
    pub has_final_element_stage: bool,
    pub final_held_ops: Vec<Value>,
    pub final_streaming_ops: Vec<Value>,
    pub final_held_reads: Vec<RetainedSlot>,
    /// Count of expensive non-trivial ops recomputed in `Streaming` vs `HeldRow`.
    pub streaming_recompute_ops_per_elem: usize,
}

pub(super) fn is_outer_broadcast_load(op: &Value, has_outer_rows: bool) -> bool {
    has_outer_rows
        && op["op"].as_str() == Some("load")
        && index_uses_reduction(&op["index"])
        && !index_uses_linear(&op["index"])
}

pub(super) fn is_cheap_unary_recompute(op: &Value) -> bool {
    matches!(op["op"].as_str(), Some("cast" | "neg" | "abs"))
}

pub(super) fn is_finite_nonzero_float_const(op: &Value) -> bool {
    op["op"].as_str() == Some("constant")
        && op["dtype"]
            .as_str()
            .is_some_and(|d| matches!(d, "float32" | "float16" | "bfloat16" | "float64"))
        && op["value"]
            .as_f64()
            .is_some_and(|v| v.is_finite() && v != 0.0)
}

pub(super) fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

pub(super) fn largest_pow2_dividing(v: usize, cap: usize) -> usize {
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
pub(super) fn index_vec_alignment(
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

/// Computes host-proven per-op [`replay::OpVecPlan`] decisions for `ops`
/// given runtime pointer alignments, runtime index scalars, and the prepared
/// CubeK `lane_count`.
///
/// The resulting `Vec<OpVecPlan>` (`len == ops.len()`) is stored immutably in
/// `ProgramSpec` so compiled cache identity captures exact vectorization plans
/// without specializing on concrete scalar values, and `PreparedComposedReduce::launch`
/// revalidates live compatibility whenever index scalars or rows change.
pub(super) fn compute_stage_op_vec_plans(
    ops: &[Value],
    total_buffers: usize,
    elems: &[ElemType],
    buf_aligns: &[usize],
    reduction_slot: usize,
    runtime_scalars: &[i64],
    lane_count: usize,
) -> Vec<replay::OpVecPlan> {
    if lane_count <= 1 {
        return vec![replay::OpVecPlan::Scalar; ops.len()];
    }
    let mut buf_caps = vec![1usize; total_buffers];
    for (b, elem) in elems.iter().enumerate().take(total_buffers) {
        let elem_bytes = elem.size();
        let align = buf_aligns.get(b).copied().unwrap_or(1).min(16);
        if elem_bytes > 0 && align >= elem_bytes {
            let max_elems = (align / elem_bytes).min(lane_count);
            buf_caps[b] = largest_pow2_dividing(lane_count, max_elems);
        }
    }
    ops.iter()
        .map(|op| {
            let kind = op["op"].as_str().unwrap_or("");
            if !matches!(kind, "load" | "store") || op["validate"] == true {
                return replay::OpVecPlan::Scalar;
            }
            let Some(b) = op["buffer"].as_u64().map(|v| v as usize) else {
                return replay::OpVecPlan::Scalar;
            };
            if b >= total_buffers {
                return replay::OpVecPlan::Scalar;
            }
            let coeff = replay::reduction_coefficient(&op["index"], Some(reduction_slot));
            if kind == "load" && coeff == Some(0) {
                return replay::OpVecPlan::Hoisted;
            }
            let cap = buf_caps[b];
            if cap <= 1 {
                return replay::OpVecPlan::Scalar;
            }
            if coeff == Some(1) {
                let idx_align =
                    index_vec_alignment(&op["index"], reduction_slot, runtime_scalars, cap);
                let width = largest_pow2_dividing(gcd_usize(cap, idx_align), cap);
                if width > 1 {
                    replay::OpVecPlan::AffineVector { width }
                } else {
                    replay::OpVecPlan::Scalar
                }
            } else if let Some(width) = replay::segmented_unit_stride_alignment(
                &op["index"],
                Some(reduction_slot),
                runtime_scalars,
                cap,
            ) && width > 1
            {
                replay::OpVecPlan::SegmentedVector { width }
            } else {
                replay::OpVecPlan::Scalar
            }
        })
        .collect()
}

/// Returns true iff a live host-proven `OpVecPlan` is compatible with a
/// previously compiled `OpVecPlan` inside a cached [`super::program::ProgramSpec`].
pub(super) fn op_vec_plan_compatible(live: replay::OpVecPlan, compiled: replay::OpVecPlan) -> bool {
    match (live, compiled) {
        (_, replay::OpVecPlan::Scalar) => true,
        (replay::OpVecPlan::Hoisted, replay::OpVecPlan::Hoisted) => true,
        (
            replay::OpVecPlan::AffineVector { width: lw },
            replay::OpVecPlan::AffineVector { width: cw },
        ) => lw >= cw && lw.is_multiple_of(cw),
        (
            replay::OpVecPlan::SegmentedVector { width: lw }
            | replay::OpVecPlan::AffineVector { width: lw },
            replay::OpVecPlan::SegmentedVector { width: cw },
        ) => lw >= cw && lw.is_multiple_of(cw),
        _ => false,
    }
}

/// Weighted compute-op cost for comparing `Streaming` recomputation vs `HeldRow`.
pub(super) fn stage_compute_cost(stage_ops: &[Value]) -> usize {
    stage_ops
        .iter()
        .map(|op| match op["op"].as_str().unwrap_or("") {
            "load" | "store" | "constant" | "scalar_value" | "index" | "cast" => 0,
            "exp" | "exp2" | "expm1" | "log" | "log2" | "log10" | "log1p" | "rsqrt" | "sqrt"
            | "sin" | "cos" | "tan" | "tanh" | "sinh" | "cosh" | "asin" | "acos" | "atan"
            | "atan2" | "asinh" | "acosh" | "atanh" | "sigmoid" | "erf" | "erfc" | "erfinv"
            | "lgamma" | "pow" | "hypot" => 4,
            _ => 1,
        })
        .sum()
}

/// Checks that no emitted stage slice still contains a `"reduction"` or `"reduction_component"` op.
pub(super) fn ensure_no_reduction_in_slice(stage_name: &str, slice: &[Value]) -> Result<(), Error> {
    for op in slice {
        if matches!(op["op"].as_str(), Some("reduction" | "reduction_component")) {
            let id = op["id"].as_str().unwrap_or("<unnamed>");
            return Err(format!(
                "composed reduce: stage slice {stage_name} crossed reduction barrier {id}"
            )
            .into());
        }
    }
    Ok(())
}

/// Walks through zero or more same-dtype casts after a widening cast from a narrower `load`
/// (e.g. Inductor's `cast(f32, cast(f32, bf16_load))`) so physical narrowing stays bit-exact.
fn peel_widening_load_cast<'a>(
    op: &'a Value,
    lv_dtype: &str,
    lv_elem: ElemType,
    ops: &'a [Value],
    index_by_id: &HashMap<&str, usize>,
) -> Result<Option<(&'a str, &'a str, ElemType, &'a Value)>, Error> {
    let mut cur = op;
    while cur["op"].as_str() == Some("cast") {
        let Some(src_id) = cur["args"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(Value::as_str)
        else {
            return Ok(None);
        };
        let Some(&src_idx) = index_by_id.get(src_id) else {
            return Ok(None);
        };
        let src_op = &ops[src_idx];
        match src_op["op"].as_str() {
            Some("cast") if src_op["dtype"].as_str() == Some(lv_dtype) => {
                cur = src_op;
            }
            Some("load") => {
                let src_dtype = src_op["dtype"]
                    .as_str()
                    .ok_or("cast source dtype missing")?;
                let src_elem = replay::elem(src_dtype)?;
                if src_elem.size() < lv_elem.size() {
                    return Ok(Some((src_id, src_dtype, src_elem, src_op)));
                }
                return Ok(None);
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

enum MulOperandNeed {
    Free,
    ExistingRetained(String),
    NewRetained(String, ElemType),
}

impl RetentionPlan {
    /// Derives a multi-barrier physical retention plan with dead-slot reuse from `dag` and
    /// `descriptor["ops"]`.
    ///
    /// `has_outer_rows` indicates whether the agreed layout has a non-trivial
    /// outer domain (`row_count > 1`): only then does a reduction-only load
    /// (`!index_uses_linear`) represent an outer-broadcast vector (`w[r]`)
    /// rather than a 1D full-domain input.
    pub fn from_semantic(
        dag: &SemanticStageDag,
        ops: &[Value],
        has_outer_rows: bool,
        reduction_slot: usize,
    ) -> Result<Self, Error> {
        let k_barriers = dag.barrier_count;
        let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            if let Some(id) = op["id"].as_str() {
                index_by_id.insert(id, i);
            }
        }

        // Collect consumer `add`/`sub` input IDs across stages `1..=K` so physical retention
        // preserves `fma(a, b, c)` contraction across barrier boundaries when recomputing a
        // multiply or constant `truediv`/`mul` (never `div_rn`) costs no extra registers or DRAM.
        let mut consumer_add_sub_inputs: HashSet<&str> = HashSet::new();
        for (i, op) in ops.iter().enumerate() {
            if dag.op_domains[i] == Domain::Element
                && dag.op_depths[i] >= 1
                && matches!(op["op"].as_str(), Some("add" | "sub"))
            {
                for arg in op_args(op) {
                    consumer_add_sub_inputs.insert(arg);
                }
            }
        }

        // 1. Decide `RetentionChoice` for each semantic `ElementLive` value and track exact
        //    logical lifetimes `[def_stage, last_use_stage]` for every retained value (extending
        //    existing retained dependencies whenever a consumer is narrowed or recomputed).
        let mut choices: Vec<(String, RetentionChoice)> =
            Vec::with_capacity(dag.element_live.len());
        let mut retained_order: Vec<String> = Vec::new();
        // Map id -> (elem, def_stage, last_use_stage)
        let mut retained_meta: HashMap<String, (ElemType, usize, usize)> = HashMap::new();

        let register_retained =
            |id: String,
             elem: ElemType,
             def_stage: usize,
             last_use_stage: usize,
             order: &mut Vec<String>,
             meta: &mut HashMap<String, (ElemType, usize, usize)>| {
                meta.entry(id.clone())
                    .and_modify(|(_, d, u)| {
                        *d = (*d).min(def_stage);
                        *u = (*u).max(last_use_stage);
                    })
                    .or_insert_with(|| {
                        order.push(id);
                        (elem, def_stage, last_use_stage)
                    });
            };

        let extend_retained =
            |id: &str,
             last_use_stage: usize,
             meta: &mut HashMap<String, (ElemType, usize, usize)>| {
                if let Some((_, _, u)) = meta.get_mut(id) {
                    *u = (*u).max(last_use_stage);
                }
            };

        let classify_mul_operand = |arg_id: &str,
                                    retained_meta: &HashMap<String, (ElemType, usize, usize)>|
         -> Result<Option<MulOperandNeed>, Error> {
            let Some(&arg_idx) = index_by_id.get(arg_id) else {
                return Ok(None);
            };
            let arg_op = &ops[arg_idx];
            let kind = arg_op["op"].as_str().unwrap_or("");
            if matches!(kind, "constant" | "scalar_value" | "index")
                || is_outer_broadcast_load(arg_op, has_outer_rows)
            {
                return Ok(Some(MulOperandNeed::Free));
            }
            if retained_meta.contains_key(arg_id) {
                return Ok(Some(MulOperandNeed::ExistingRetained(arg_id.to_string())));
            }
            if kind == "load" {
                let dtype = arg_op["dtype"].as_str().ok_or("load dtype missing")?;
                return Ok(Some(MulOperandNeed::NewRetained(
                    arg_id.to_string(),
                    replay::elem(dtype)?,
                )));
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
                {
                    return Ok(Some(MulOperandNeed::Free));
                }
                if retained_meta.contains_key(src_id) {
                    return Ok(Some(MulOperandNeed::ExistingRetained(src_id.to_string())));
                }
                if src_op["op"].as_str() == Some("load") {
                    let arg_elem =
                        replay::elem(arg_op["dtype"].as_str().ok_or("cast dtype missing")?)?;
                    let src_elem =
                        replay::elem(src_op["dtype"].as_str().ok_or("cast src dtype missing")?)?;
                    if src_elem.size() <= arg_elem.size() {
                        return Ok(Some(MulOperandNeed::NewRetained(
                            src_id.to_string(),
                            src_elem,
                        )));
                    }
                }
            }
            Ok(None)
        };

        for lv in &dag.element_live {
            let op = &ops[index_by_id[lv.id.as_str()]];
            if op["op"].as_str() == Some("index") {
                choices.push((lv.id.clone(), RetentionChoice::Recompute));
                continue;
            }
            if is_outer_broadcast_load(op, has_outer_rows) {
                choices.push((lv.id.clone(), RetentionChoice::Reload));
                continue;
            }
            if op["op"].as_str() == Some("cast") {
                if let Some(src_id) = op["args"]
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
                    if src_op["op"].as_str() == Some("load")
                        && is_outer_broadcast_load(src_op, has_outer_rows)
                    {
                        choices.push((lv.id.clone(), RetentionChoice::Reload));
                        continue;
                    }
                }
                let lv_elem = replay::elem(&lv.dtype)?;
                if let Some((src_id, src_dtype, src_elem, src_op)) =
                    peel_widening_load_cast(op, &lv.dtype, lv_elem, ops, &index_by_id)?
                {
                    if is_outer_broadcast_load(src_op, has_outer_rows) {
                        choices.push((lv.id.clone(), RetentionChoice::Reload));
                        continue;
                    }
                    choices.push((
                        lv.id.clone(),
                        RetentionChoice::RetainNarrowed {
                            source_id: src_id.to_string(),
                            source_dtype: src_dtype.to_string(),
                        },
                    ));
                    register_retained(
                        src_id.to_string(),
                        src_elem,
                        lv.def_stage,
                        lv.last_use_stage,
                        &mut retained_order,
                        &mut retained_meta,
                    );
                    continue;
                }
            }
            // FMA-preserving peel for `mul(a, b)` feeding a consumer `add`/`sub`.
            if op["op"].as_str() == Some("mul")
                && consumer_add_sub_inputs.contains(lv.id.as_str())
                && let Some(args) = op["args"].as_array()
                && args.len() == 2
                && let (Some(a_id), Some(b_id)) = (args[0].as_str(), args[1].as_str())
                && let (Some(a_need), Some(b_need)) = (
                    classify_mul_operand(a_id, &retained_meta)?,
                    classify_mul_operand(b_id, &retained_meta)?,
                )
            {
                let mut new_slots: Vec<(String, ElemType)> = Vec::new();
                let mut existing_deps: Vec<String> = Vec::new();
                for need in [a_need, b_need] {
                    match need {
                        MulOperandNeed::Free => {}
                        MulOperandNeed::ExistingRetained(id) => existing_deps.push(id),
                        MulOperandNeed::NewRetained(id, elem) => {
                            if !retained_meta.contains_key(&id)
                                && !new_slots.iter().any(|(s, _)| s == &id)
                            {
                                new_slots.push((id, elem));
                            }
                        }
                    }
                }
                let extra_bytes: usize = new_slots.iter().map(|(_, e)| e.size()).sum();
                let lv_elem = replay::elem(&lv.dtype)?;
                if extra_bytes <= lv_elem.size() {
                    choices.push((lv.id.clone(), RetentionChoice::Recompute));
                    for dep in existing_deps {
                        extend_retained(&dep, lv.last_use_stage, &mut retained_meta);
                    }
                    for (id, elem) in new_slots {
                        register_retained(
                            id,
                            elem,
                            lv.def_stage,
                            lv.last_use_stage,
                            &mut retained_order,
                            &mut retained_meta,
                        );
                    }
                    continue;
                }
            }
            // Cheap unary/cast op whose single input is already retained (extending its lifetime).
            if is_cheap_unary_recompute(op)
                && let Some(src_id) = op["args"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(Value::as_str)
                && retained_meta.contains_key(src_id)
            {
                choices.push((lv.id.clone(), RetentionChoice::Recompute));
                extend_retained(src_id, lv.last_use_stage, &mut retained_meta);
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
            register_retained(
                lv.id.clone(),
                elem,
                lv.def_stage,
                lv.last_use_stage,
                &mut retained_order,
                &mut retained_meta,
            );
        }

        // 2. Greedy interval-graph dead-slot coloring over `[def_stage, last_use_stage]`.
        //    Because `eval_barrier_held` reads all prior `held_reads` (`def < k && last_use >= k`)
        //    BEFORE writing any `held_writes` (`def == k`), a slot with `free_at <= def_stage`
        //    and matching `ElemType` can be safely reused in-place with zero hazard.
        let mut color_order: Vec<(usize, String, ElemType, usize, usize)> = retained_order
            .iter()
            .enumerate()
            .map(|(ord, id)| {
                let (elem, def_stage, last_use_stage) = retained_meta[id];
                (ord, id.clone(), elem, def_stage, last_use_stage)
            })
            .collect();
        color_order.sort_by_key(|&(ord, _, _, def_stage, _)| (def_stage, ord));

        let mut physical_slots: Vec<(ElemType, usize)> = Vec::new();
        let mut assigned_by_id: HashMap<String, RetainedSlot> =
            HashMap::with_capacity(color_order.len());
        for (_, id, elem, def_stage, last_use_stage) in color_order {
            let slot_idx = if let Some(idx) = physical_slots
                .iter()
                .position(|&(s_elem, free_at)| s_elem == elem && free_at <= def_stage)
            {
                physical_slots[idx].1 = last_use_stage;
                idx
            } else {
                let idx = physical_slots.len();
                physical_slots.push((elem, last_use_stage));
                idx
            };
            assigned_by_id.insert(
                id.clone(),
                RetainedSlot {
                    id,
                    elem,
                    slot_idx,
                    def_stage,
                    last_use_stage,
                },
            );
        }
        let retained_slots: Vec<RetainedSlot> = retained_order
            .into_iter()
            .map(|id| assigned_by_id.remove(&id).expect("assigned retained slot"))
            .collect();
        let physical_held_slots: Vec<HeldSlotSpec> = physical_slots
            .iter()
            .map(|&(elem, _)| HeldSlotSpec {
                elem: held_storage_elem(elem),
            })
            .collect();
        let live_bytes_per_elem: usize = physical_held_slots.iter().map(|s| s.elem.size()).sum();

        // 3. Build persistent `OuterLive` 32-bit word layout grouped by barrier `k in 0..K`,
        //    preserving FMA contraction on `truediv(outer_val, const)` / `mul(outer_val, const)`
        //    feeding a consumer `add`/`sub` — explicitly NEVER peeling `div_rn`.
        let mut outer_live_slots: Vec<OuterLiveSlot> = Vec::with_capacity(dag.outer_live.len());
        let mut seen_outer_ids: HashSet<String> = HashSet::new();
        let mut barrier_outer_slices: Vec<(usize, usize)> = Vec::with_capacity(k_barriers);
        let mut word_offset = 0usize;

        for k in 0..k_barriers {
            let slice_start = word_offset;
            for lv in dag.outer_live.iter().filter(|lv| lv.def_stage == k) {
                let lv_elem = replay::elem(&lv.dtype)?;
                let lv_words = outer_words_for_elem(lv_elem)?;
                let mut broadcast_id = lv.id.clone();
                let mut broadcast_elem = lv_elem;
                let mut broadcast_words = lv_words;

                if consumer_add_sub_inputs.contains(lv.id.as_str())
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
                            let src_barrier = dag.op_depths[src_idx].saturating_sub(1);
                            let src_elem = replay::elem(src_dtype)?;
                            let src_words = outer_words_for_elem(src_elem)?;
                            let same_or_already_broadcast =
                                src_barrier == k || seen_outer_ids.contains(src_id);
                            if same_or_already_broadcast && src_words <= lv_words {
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
                        barrier: k,
                        word_offset,
                        word_count: broadcast_words,
                    });
                    word_offset += broadcast_words;
                }
            }
            barrier_outer_slices.push((slice_start, word_offset - slice_start));
        }
        if word_offset > MAX_OUTER_LIVE_WORDS {
            return Err(format!(
                "composed reduce: outer_live broadcast requires {word_offset} words (limit {MAX_OUTER_LIVE_WORDS})"
            )
            .into());
        }

        // 4. Build minimal dead-op-free per-barrier and optional final op slices, tagging load
        //    cache eviction hints BEFORE `bind_reduction` while `{"op": "reduction"}` nodes exist.
        let has_final_element_stage = !dag.reduction_stores.is_empty();
        let tag_load_hints = |stage_ops: &mut [Value], full_domain_hint: Option<bool>| {
            for op in stage_ops.iter_mut() {
                if op["op"].as_str() != Some("load") || op["validate"] == true {
                    continue;
                }
                let is_bcast = is_outer_broadcast_load(op, has_outer_rows)
                    || !index_uses_reduction(&op["index"]);
                if is_bcast || full_domain_hint == Some(true) {
                    op["retained"] = Value::Bool(true);
                    op["streaming"] = Value::Bool(false);
                } else if full_domain_hint == Some(false) {
                    op["streaming"] = Value::Bool(true);
                    op["retained"] = Value::Bool(false);
                } else {
                    op["streaming"] = Value::Bool(false);
                    op["retained"] = Value::Bool(false);
                }
            }
        };

        let mut barriers: Vec<BarrierRetentionStage> = Vec::with_capacity(k_barriers);
        let mut streaming_recompute_ops_per_elem = 0usize;

        for (k, &(outer_word_offset, outer_live_words)) in barrier_outer_slices.iter().enumerate() {
            let outer_reads_before: Vec<OuterLiveSlot> = outer_live_slots
                .iter()
                .filter(|s| s.barrier < k)
                .cloned()
                .collect();
            let outer_writes: Vec<OuterLiveSlot> = outer_live_slots
                .iter()
                .filter(|s| s.barrier == k)
                .cloned()
                .collect();
            let live_held_in: Vec<RetainedSlot> = retained_slots
                .iter()
                .filter(|s| s.def_stage < k && s.last_use_stage >= k)
                .cloned()
                .collect();
            let held_writes: Vec<RetainedSlot> = retained_slots
                .iter()
                .filter(|s| s.def_stage == k)
                .cloned()
                .collect();

            let operand_ids: Vec<&str> = dag.barriers[k]
                .iter()
                .flat_map(|r| r.operand_ids.iter().map(String::as_str))
                .collect();

            // PerElement(k) HeldRow slice.
            let mut held_roots: Vec<&str> = operand_ids.clone();
            for slot in &held_writes {
                held_roots.push(slot.id.as_str());
            }
            let mut held_stop: HashSet<&str> = HashSet::new();
            for slot in &live_held_in {
                held_stop.insert(slot.id.as_str());
            }
            for slot in &outer_reads_before {
                held_stop.insert(slot.id.as_str());
            }
            let held_indices = backward_closure_ids(ops, &index_by_id, &held_roots, &held_stop);
            let mut held_raw: Vec<Value> = held_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice(&format!("barrier[{k}].held"), &held_raw)?;
            // Only unpack `held_reads` actually consumed by `held_raw` or direct reduction inputs.
            let mut held_used_ids: HashSet<&str> = held_roots.iter().copied().collect();
            for op in &held_raw {
                for arg in op_args(op) {
                    held_used_ids.insert(arg);
                }
            }
            let held_reads: Vec<RetainedSlot> = live_held_in
                .into_iter()
                .filter(|s| held_used_ids.contains(s.id.as_str()))
                .collect();
            tag_load_hints(&mut held_raw, None);
            let held_ops = replay::bind_reduction(&held_raw, reduction_slot);

            // PerElement(k) Streaming slice.
            let stream_stop: HashSet<&str> =
                outer_reads_before.iter().map(|s| s.id.as_str()).collect();
            let stream_indices =
                backward_closure_ids(ops, &index_by_id, &operand_ids, &stream_stop);
            let mut stream_raw: Vec<Value> =
                stream_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice(&format!("barrier[{k}].streaming"), &stream_raw)?;
            let another_pass_follows = k + 1 < k_barriers || has_final_element_stage;
            tag_load_hints(&mut stream_raw, Some(another_pass_follows));
            let streaming_ops = replay::bind_reduction(&stream_raw, reduction_slot);

            streaming_recompute_ops_per_elem +=
                stage_compute_cost(&streaming_ops).saturating_sub(stage_compute_cost(&held_ops));

            // PerOuter(k) slice: outer stores at barrier k + outer_writes (stopping at barrier k
            // reduction/component IDs and earlier broadcast outer slots).
            let mut outer_stop: HashSet<&str> = HashSet::new();
            for r in &dag.barriers[k] {
                outer_stop.insert(r.id.as_str());
                for (_, cid, _) in &r.components {
                    outer_stop.insert(cid.as_str());
                }
            }
            for slot in &outer_reads_before {
                outer_stop.insert(slot.id.as_str());
            }
            let mut outer_roots: Vec<usize> = dag.outer_stores_by_barrier[k].clone();
            for slot in &outer_writes {
                if !outer_stop.contains(slot.id.as_str()) {
                    outer_roots.push(index_by_id[slot.id.as_str()]);
                }
            }
            let outer_indices = backward_closure(ops, &index_by_id, &outer_roots, &outer_stop);
            let outer_raw: Vec<Value> = outer_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice(&format!("barrier[{k}].outer"), &outer_raw)?;
            let outer_ops = replay::bind_reduction(&outer_raw, reduction_slot);

            barriers.push(BarrierRetentionStage {
                held_ops,
                streaming_ops,
                outer_ops,
                held_reads,
                held_writes,
                outer_reads_before,
                outer_writes,
                outer_word_offset,
                outer_live_words,
            });
        }

        // Optional final PerElement(K) stage slices.
        let (final_held_ops, final_streaming_ops, final_held_reads) = if has_final_element_stage {
            let final_live_in: Vec<RetainedSlot> = retained_slots
                .iter()
                .filter(|s| s.last_use_stage == k_barriers)
                .cloned()
                .collect();
            let mut fh_stop: HashSet<&str> = HashSet::new();
            for slot in &outer_live_slots {
                fh_stop.insert(slot.id.as_str());
            }
            for slot in &final_live_in {
                fh_stop.insert(slot.id.as_str());
            }
            let fh_indices = backward_closure(ops, &index_by_id, &dag.reduction_stores, &fh_stop);
            let mut fh_raw: Vec<Value> = fh_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice("final.held", &fh_raw)?;
            let mut fh_used: HashSet<&str> = HashSet::new();
            for op in &fh_raw {
                for arg in op_args(op) {
                    fh_used.insert(arg);
                }
            }
            let fh_reads: Vec<RetainedSlot> = final_live_in
                .into_iter()
                .filter(|s| fh_used.contains(s.id.as_str()))
                .collect();
            tag_load_hints(&mut fh_raw, None);
            let fh_ops = replay::bind_reduction(&fh_raw, reduction_slot);

            let fs_stop: HashSet<&str> = outer_live_slots.iter().map(|s| s.id.as_str()).collect();
            let fs_indices = backward_closure(ops, &index_by_id, &dag.reduction_stores, &fs_stop);
            let mut fs_raw: Vec<Value> = fs_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice("final.streaming", &fs_raw)?;
            tag_load_hints(&mut fs_raw, Some(false));
            let fs_ops = replay::bind_reduction(&fs_raw, reduction_slot);

            streaming_recompute_ops_per_elem +=
                stage_compute_cost(&fs_ops).saturating_sub(stage_compute_cost(&fh_ops));

            (fh_ops, fs_ops, fh_reads)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            choices,
            retained_slots,
            physical_held_slots,
            outer_live_slots,
            outer_live_words: word_offset,
            live_bytes_per_elem,
            barriers,
            has_final_element_stage,
            final_held_ops,
            final_streaming_ops,
            final_held_reads,
            streaming_recompute_ops_per_elem,
        })
    }
}
