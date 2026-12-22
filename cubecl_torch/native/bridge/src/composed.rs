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
//! `int64`, `to_int64`) and [`cubecl_stage0::replay`] for multi-stage IR
//! emission over CubeK's [`ComposeProgram`] and [`HeldLineFamily`] extension
//! traits.

use crate::fusion::{RecordedBuffer, build_array_table, int64, to_int64};
use cubecl::frontend::assign;
use cubecl::ir::{
    ElemType, ExpandValue, FloatKind, IntKind, Scope, UIntKind,
    dialect::{
        bitwise::{BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        cmp::INotEqualOp,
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
    BarrierSpec, ComposeCandidate, ComposePrepared, ComposeProgram, ComposeRoutineProblem,
    ComposeSpec, HeldLineFamily, HeldSlotSpec, PreparedComposeLaunch, ReduceItemSpec,
    RetentionSummary,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Error = Box<dyn std::error::Error>;

/// Maximum 32-bit words allowed in the persistent `outer_words` broadcast cut across all barriers.
pub const MAX_OUTER_LIVE_WORDS: usize = 24;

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
    pub operand_ids: Vec<String>,
    pub reduction_type: String,
    pub accumulator_dtype: String,
    pub dtype: String,
    /// Projected `(component_index, component_id, component_dtype)` ops referencing this reduction.
    pub components: Vec<(usize, String, String)>,
}

/// One semantic cross-stage live SSA value, its lifetime `[def_stage, last_use_stage]`,
/// and its minimal defining sub-DAG inside its producer region.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct LiveValue {
    pub id: String,
    pub dtype: String,
    pub domain: Domain,
    /// Producer stage (`0..K` for `Element`, producing barrier `0..K` for `Outer`).
    pub def_stage: usize,
    /// Last consuming stage (`1..=K` for `Element`; consuming barrier/final stage `1..=K` for `Outer`).
    pub last_use_stage: usize,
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
    /// Outer-scope stores grouped by executing barrier `0..K`.
    pub outer_stores_by_barrier: Vec<Vec<usize>>,
    /// Semantic `ElementLive` values across all barrier cuts `0..=K` with `[def_stage, last_use_stage]`.
    pub element_live: Vec<LiveValue>,
    /// Semantic `OuterLive` values across all barrier cuts `0..=K` with `[def_stage, last_use_stage]`.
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

/// Recursively collects all runtime scalar slot indices referenced by an index AST.
fn collect_index_scalar_slots(index: &Value, num_scalars: usize, out: &mut HashSet<usize>) {
    if index["op"].as_str() == Some("scalar")
        && let Some(slot) = index["slot"].as_u64().map(|v| v as usize)
        && slot < num_scalars
    {
        out.insert(slot);
    }
    if let Some(args) = index["args"].as_array() {
        for a in args {
            collect_index_scalar_slots(a, num_scalars, out);
        }
    }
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
                "masked" | "indirect" | "atomic_add" | "rand" | "randn" | "load_seed"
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
                "reduction_component" => {
                    if args.len() != 1 {
                        return Err(
                            "composed reduce: reduction_component requires 1 argument".into()
                        );
                    }
                    let parent_idx = index_by_id[args[0]];
                    let parent = &ops[parent_idx];
                    if parent["op"].as_str() != Some("reduction") {
                        return Err(
                            "composed reduce: reduction_component must reference a reduction op"
                                .into(),
                        );
                    }
                    let rt = parent["reduction_type"]
                        .as_str()
                        .ok_or("reduction_type missing")?;
                    let acc = parent["accumulator_dtype"]
                        .as_str()
                        .ok_or("accumulator_dtype missing")?;
                    let _ = parse_reduce_item(rt, acc)?;
                    let comp_idx = op["index"]
                        .as_u64()
                        .ok_or("reduction_component index missing")?
                        as usize;
                    let exposed = match rt {
                        "welford_reduce" | "welford_combine" => 3,
                        "argmax_with_value" | "argmin_with_value" => 2,
                        _ => 0,
                    };
                    if comp_idx >= exposed {
                        return Err(
                            format!("reduction type {rt} has no component {comp_idx}").into()
                        );
                    }
                    (Domain::Outer, max_arg_depth)
                }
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
        let mut outer_stores_by_barrier = vec![Vec::new(); barrier_count];

        for (i, op) in ops.iter().enumerate() {
            let name = op["op"].as_str().unwrap_or("");
            let depth = op_depths[i];
            let domain = op_domains[i];
            match name {
                "reduction" => {
                    let id = op["id"].as_str().ok_or("reduction id missing")?.to_string();
                    let operand_ids: Vec<String> = op["args"]
                        .as_array()
                        .ok_or("reduction operand missing")?
                        .iter()
                        .map(|a| {
                            a.as_str()
                                .ok_or_else(|| Error::from("reduction operand must be string"))
                                .map(str::to_string)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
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
                        operand_ids,
                        reduction_type,
                        accumulator_dtype,
                        dtype,
                        components: Vec::new(),
                    });
                }
                "reduction_component" => {
                    let parent_id = op["args"][0]
                        .as_str()
                        .ok_or("reduction_component parent missing")?;
                    let comp_id = op["id"]
                        .as_str()
                        .ok_or("reduction_component id missing")?
                        .to_string();
                    let comp_idx = op["index"]
                        .as_u64()
                        .ok_or("reduction_component index missing")?
                        as usize;
                    let comp_dtype = op["dtype"]
                        .as_str()
                        .ok_or("reduction_component dtype missing")?
                        .to_string();
                    let parent = barriers[depth - 1]
                        .iter_mut()
                        .find(|r| r.id == parent_id)
                        .ok_or("reduction_component parent not found in barrier")?;
                    parent.components.push((comp_idx, comp_id, comp_dtype));
                }
                "store" => {
                    if domain == Domain::Outer {
                        outer_stores.push(i);
                        if barrier_count > 0 {
                            let layer = depth.saturating_sub(1);
                            per_outer_ops[layer].push(i);
                            outer_stores_by_barrier[layer].push(i);
                        }
                    } else {
                        reduction_stores.push(i);
                        // All reduction-scope stores execute in the final PerElement(K) stage
                        // so every barrier pass 0..K remains strictly read-only.
                        let layer = barrier_count;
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

        // 3. Semantic cross-barrier live cuts across all stages `0..=K`:
        //    - `elem_def[idx]`: earliest stage `s in 0..K` whose backward closure needs `Element` op `idx`.
        //    - `elem_last_use[idx]`: latest stage `s in 1..=K` that reads an earlier-stage `Element` op `idx`.
        //    - `outer_last_use[idx]`: latest stage `s in 1..=K` (`PerElement(s)` or `PerOuter(s)`)
        //      that reads a non-constant `Outer` op defined at an earlier barrier (`def_barrier < s`).
        let mut element_live = Vec::new();
        let mut outer_live = Vec::new();
        if barrier_count >= 1 {
            let mut elem_def: HashMap<usize, usize> = HashMap::new();
            let mut elem_last_use: HashMap<usize, usize> = HashMap::new();
            let mut outer_last_use: HashMap<usize, usize> = HashMap::new();

            // Helper: walk backward from `roots` at consumer `stage`, stopping at constants,
            // outer ops, and earlier-stage Element ops. Newly visited Element ops (when
            // `record_defs`) are assigned `def_stage = stage`.
            let walk_element_stage =
                |roots: &[usize],
                 stage: usize,
                 record_defs: bool,
                 elem_def: &mut HashMap<usize, usize>,
                 elem_last_use: &mut HashMap<usize, usize>,
                 outer_last_use: &mut HashMap<usize, usize>| {
                    let mut visited: HashSet<usize> = HashSet::new();
                    let mut stack: Vec<usize> = Vec::new();
                    for &r in roots {
                        if visited.insert(r) {
                            stack.push(r);
                        }
                    }
                    while let Some(idx) = stack.pop() {
                        let op = &ops[idx];
                        let name = op["op"].as_str().unwrap_or("");
                        if matches!(name, "constant" | "scalar_value") {
                            continue;
                        }
                        if name != "store" {
                            match op_domains[idx] {
                                Domain::Outer => {
                                    if stage >= 1 && op_depths[idx] <= stage {
                                        let entry = outer_last_use.entry(idx).or_insert(stage);
                                        *entry = (*entry).max(stage);
                                    }
                                    continue;
                                }
                                Domain::Element => {
                                    if let Some(&prev) = elem_def.get(&idx) {
                                        if prev < stage {
                                            let entry = elem_last_use.entry(idx).or_insert(stage);
                                            *entry = (*entry).max(stage);
                                            continue;
                                        }
                                    } else if record_defs {
                                        elem_def.insert(idx, stage);
                                    }
                                }
                            }
                        }
                        for arg in op_args(op) {
                            let arg_idx = index_by_id[arg];
                            let arg_name = ops[arg_idx]["op"].as_str().unwrap_or("");
                            if matches!(arg_name, "constant" | "scalar_value") {
                                continue;
                            }
                            match op_domains[arg_idx] {
                                Domain::Outer => {
                                    if stage >= 1 && op_depths[arg_idx] <= stage {
                                        let entry = outer_last_use.entry(arg_idx).or_insert(stage);
                                        *entry = (*entry).max(stage);
                                    }
                                }
                                Domain::Element => {
                                    if let Some(&prev) = elem_def.get(&arg_idx)
                                        && prev < stage
                                    {
                                        let entry = elem_last_use.entry(arg_idx).or_insert(stage);
                                        *entry = (*entry).max(stage);
                                        continue;
                                    }
                                    if visited.insert(arg_idx) {
                                        stack.push(arg_idx);
                                    }
                                }
                            }
                        }
                    }
                };

            // Forward pass across barriers `0..K` and optional final stage `K`.
            for (k, barrier) in barriers.iter().enumerate() {
                let roots: Vec<usize> = barrier
                    .iter()
                    .flat_map(|r| r.operand_ids.iter().map(|id| index_by_id[id.as_str()]))
                    .collect();
                walk_element_stage(
                    &roots,
                    k,
                    true,
                    &mut elem_def,
                    &mut elem_last_use,
                    &mut outer_last_use,
                );
            }
            if !reduction_stores.is_empty() {
                walk_element_stage(
                    &reduction_stores,
                    barrier_count,
                    false,
                    &mut elem_def,
                    &mut elem_last_use,
                    &mut outer_last_use,
                );
            }

            // Reverse pass across `PerOuter(K - 1 .. 0)`: if `PerOuter(k)` consumes an `Outer`
            // value produced at an earlier barrier (`0 < depth <= k`, such as `m` in `logsumexp`'s
            // `m + log(s)`), mark that earlier outer value live into stage `k` so it persists in
            // `outer_words`.
            for k in (1..barrier_count).rev() {
                let mut red_ids_k: HashSet<&str> = HashSet::new();
                for r in &barriers[k] {
                    red_ids_k.insert(r.id.as_str());
                    for (_, cid, _) in &r.components {
                        red_ids_k.insert(cid.as_str());
                    }
                }
                let mut visited: HashSet<usize> = HashSet::new();
                let mut stack: Vec<usize> = Vec::new();
                for &s in &outer_stores_by_barrier[k] {
                    if visited.insert(s) {
                        stack.push(s);
                    }
                }
                let needed_here: Vec<usize> = outer_last_use
                    .keys()
                    .copied()
                    .filter(|&idx| {
                        op_depths[idx] == k + 1
                            && !matches!(
                                ops[idx]["op"].as_str(),
                                Some("reduction" | "reduction_component")
                            )
                    })
                    .collect();
                for idx in needed_here {
                    if visited.insert(idx) {
                        stack.push(idx);
                    }
                }
                while let Some(idx) = stack.pop() {
                    if ops[idx]["id"]
                        .as_str()
                        .is_some_and(|id| red_ids_k.contains(id))
                    {
                        continue;
                    }
                    for arg in op_args(&ops[idx]) {
                        if red_ids_k.contains(arg) {
                            continue;
                        }
                        let arg_idx = index_by_id[arg];
                        let arg_name = ops[arg_idx]["op"].as_str().unwrap_or("");
                        if matches!(arg_name, "constant" | "scalar_value") {
                            continue;
                        }
                        if op_domains[arg_idx] == Domain::Outer
                            && op_depths[arg_idx] >= 1
                            && op_depths[arg_idx] <= k
                        {
                            let entry = outer_last_use.entry(arg_idx).or_insert(k);
                            *entry = (*entry).max(k);
                            continue;
                        }
                        if visited.insert(arg_idx) {
                            stack.push(arg_idx);
                        }
                    }
                }
            }

            let mut elem_sorted: Vec<usize> = elem_last_use.keys().copied().collect();
            elem_sorted.sort_unstable();
            let mut outer_sorted: Vec<usize> = outer_last_use.keys().copied().collect();
            outer_sorted.sort_unstable();

            for &idx in &elem_sorted {
                let op = &ops[idx];
                let id = op["id"].as_str().ok_or("live op id missing")?.to_string();
                let dtype = op["dtype"]
                    .as_str()
                    .ok_or("live op dtype missing")?
                    .to_string();
                let def_stage = elem_def[&idx];
                let last_use_stage = elem_last_use[&idx];
                let mut stop: HashSet<&str> = HashSet::new();
                for prev in barriers.iter().take(def_stage) {
                    for r in prev {
                        stop.insert(r.id.as_str());
                        for (_, cid, _) in &r.components {
                            stop.insert(cid.as_str());
                        }
                    }
                }
                for &other in &elem_sorted {
                    if elem_def[&other] < def_stage
                        && let Some(oid) = ops[other]["id"].as_str()
                    {
                        stop.insert(oid);
                    }
                }
                for &other in &outer_sorted {
                    if op_depths[other].saturating_sub(1) < def_stage
                        && let Some(oid) = ops[other]["id"].as_str()
                    {
                        stop.insert(oid);
                    }
                }
                let defining_ops = backward_closure(ops, &index_by_id, &[idx], &stop);
                element_live.push(LiveValue {
                    id,
                    dtype,
                    domain: Domain::Element,
                    def_stage,
                    last_use_stage,
                    defining_ops,
                });
            }

            for &idx in &outer_sorted {
                let op = &ops[idx];
                let id = op["id"].as_str().ok_or("live op id missing")?.to_string();
                let dtype = op["dtype"]
                    .as_str()
                    .ok_or("live op dtype missing")?
                    .to_string();
                let def_stage = op_depths[idx].saturating_sub(1);
                let last_use_stage = outer_last_use[&idx];
                let mut stop: HashSet<&str> = HashSet::new();
                for prev in barriers.iter().take(def_stage + 1) {
                    for r in prev {
                        stop.insert(r.id.as_str());
                        for (_, cid, _) in &r.components {
                            stop.insert(cid.as_str());
                        }
                    }
                }
                for &other in &outer_sorted {
                    if op_depths[other].saturating_sub(1) < def_stage
                        && let Some(oid) = ops[other]["id"].as_str()
                    {
                        stop.insert(oid);
                    }
                }
                let defining_ops = backward_closure(ops, &index_by_id, &[idx], &stop);
                outer_live.push(LiveValue {
                    id,
                    dtype,
                    domain: Domain::Outer,
                    def_stage,
                    last_use_stage,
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
            outer_stores_by_barrier,
            element_live,
            outer_live,
        })
    }

    /// Validates Milestone-2A/2B admission rules on the analyzed semantic stage DAG:
    /// `K >= 1` barriers, `M_k >= 1` uniform-accumulator (`float32`, `float64`,
    /// `int8`, `int16`, `int32`, `int64`, `uint8`, or `bool`) scalar
    /// (`sum`/`max`/`min`/`prod`/`mean`/`any`/`xor_sum`) or coupled Welford
    /// (`welford_reduce`/`welford_combine`) reductions per barrier, and at
    /// least one output store (reduction-scope or outer-scope).
    pub fn check_milestone2a(&self) -> Result<(), Error> {
        if self.barrier_count == 0 {
            return Err("composed reduce: kernel contains no reduction".into());
        }
        if self.reduction_stores.is_empty() && self.outer_stores.is_empty() {
            return Err("composed reduce: kernel contains no output stores".into());
        }
        let mut expected_acc: Option<&str> = None;
        for (k, barrier) in self.barriers.iter().enumerate() {
            if barrier.is_empty() {
                return Err(format!("composed reduce: barrier {k} contains no reductions").into());
            }
            for red in barrier {
                if !matches!(
                    red.accumulator_dtype.as_str(),
                    "float32" | "float64" | "int8" | "int16" | "int32" | "int64" | "uint8" | "bool"
                ) {
                    return Err(format!(
                        "composed reduce: unsupported accumulator dtype {} for {}",
                        red.accumulator_dtype, red.reduction_type
                    )
                    .into());
                }
                let item = parse_reduce_item(&red.reduction_type, &red.accumulator_dtype)?;
                if red.operand_ids.len() != item.input_arity {
                    return Err(format!(
                        "reduction type {} takes {} operand(s), got {}",
                        red.reduction_type,
                        item.input_arity,
                        red.operand_ids.len()
                    )
                    .into());
                }
                if let Some(prev) = expected_acc {
                    if prev != red.accumulator_dtype {
                        return Err(format!(
                            "composed reduce: uniform accumulator dtype required across reductions, found mixed {prev} and {}",
                            red.accumulator_dtype
                        )
                        .into());
                    }
                } else {
                    expected_acc = Some(red.accumulator_dtype.as_str());
                }
            }
        }
        Ok(())
    }
}

fn parse_reduce_item(
    reduction_type: &str,
    accumulator_dtype: &str,
) -> Result<ReduceItemSpec, Error> {
    match (reduction_type, accumulator_dtype) {
        ("any" | "sum" | "max", "bool") => Ok(ReduceItemSpec::scalar(ReduceOperation::Any)),
        ("prod" | "min", "bool") => Ok(ReduceItemSpec::scalar(ReduceOperation::All)),
        ("xor_sum", "bool") => Ok(ReduceItemSpec::scalar(ReduceOperation::BitXor)),
        ("sum", acc) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Sum)),
        ("max", acc) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Max)),
        ("min", acc) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Min)),
        ("prod", acc) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Prod)),
        ("mean", "float32" | "float64") => Ok(ReduceItemSpec::scalar(ReduceOperation::Mean)),
        ("xor_sum", "int8" | "int16" | "int32" | "int64" | "uint8") => {
            Ok(ReduceItemSpec::scalar(ReduceOperation::BitXor))
        }
        ("welford_reduce", "float32" | "float64") => Ok(ReduceItemSpec::welford_reduce()),
        ("welford_combine", "float32" | "float64") => Ok(ReduceItemSpec::welford_combine()),
        ("argmax" | "argmax_value" | "argmax_with_value", _) => Ok(ReduceItemSpec::arg_max()),
        ("argmin" | "argmin_value" | "argmin_with_value", _) => Ok(ReduceItemSpec::arg_min()),
        _ => Err(format!(
            "composed reduce: unsupported reduction {reduction_type}/{accumulator_dtype}"
        )
        .into()),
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
    elems: &[ElemType],
    buf_aligns: &[usize],
    reduction_slot: usize,
    runtime_scalars: &[i64],
    lane_count: usize,
) -> Vec<usize> {
    if lane_count <= 1 {
        return vec![1; total_buffers];
    }
    let mut widths = vec![1usize; total_buffers];
    for (b, elem) in elems.iter().enumerate().take(total_buffers) {
        let elem_bytes = elem.size();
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

/// Weighted compute-op cost for comparing `Streaming` recomputation vs `HeldRow`.
fn stage_compute_cost(stage_ops: &[Value]) -> usize {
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
fn ensure_no_reduction_in_slice(stage_name: &str, slice: &[Value]) -> Result<(), Error> {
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
        let tag_load_hints = |stage_ops: &mut [Value], full_domain_retained: bool| {
            for op in stage_ops.iter_mut() {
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
            tag_load_hints(&mut held_raw, false);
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
            tag_load_hints(&mut stream_raw, another_pass_follows);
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
            tag_load_hints(&mut fh_raw, false);
            let fh_ops = replay::bind_reduction(&fh_raw, reduction_slot);

            let fs_stop: HashSet<&str> = outer_live_slots.iter().map(|s| s.id.as_str()).collect();
            let fs_indices = backward_closure(ops, &index_by_id, &dag.reduction_stores, &fs_stop);
            let mut fs_raw: Vec<Value> = fs_indices.iter().map(|&i| ops[i].clone()).collect();
            ensure_no_reduction_in_slice("final.streaming", &fs_raw)?;
            tag_load_hints(&mut fs_raw, false);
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

// ===========================================================================
// ComposedBody: Parsed Descriptor + Layout + CubeK Problem
// ===========================================================================

/// Collects unique `(buffer_index, writable)` pairs referenced across all slices in `op_slices`,
/// preserving first-seen order and marking writable if any `store` targets it.
fn referenced_buffers_across<'a>(
    op_slices: impl IntoIterator<Item = &'a [Value]>,
) -> Vec<(usize, bool)> {
    let mut order: Vec<usize> = Vec::new();
    let mut writable: HashMap<usize, bool> = HashMap::new();
    for ops in op_slices {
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

/// Per-item operand and projection metadata for one reduction inside a barrier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BarrierOperandMeta {
    pub operand_ids: Vec<String>,
    pub operand_elems: Vec<ElemType>,
    pub reduction_id: String,
    pub reduction_elem: ElemType,
    pub result_offset: usize,
    pub result_arity: usize,
    /// Offset into `reduced_indices: &Sequence<u32>` for `ArgMax`/`ArgMin` items.
    pub index_offset: Option<usize>,
    /// True for `argmax`/`argmin` whose primary SSA result is the `int64` index.
    pub returns_index: bool,
    pub components: Vec<(usize, String, ElemType)>,
}

/// Pre-serialized stage operation JSON payloads owned once per [`ComposedBody`]
/// so warm launches clone cheap `Arc<str>` handles instead of cloning
/// `serde_json::Value` trees and re-serializing on every call.
#[derive(Clone, Debug)]
pub struct BarrierOpsJson {
    pub held_ops: std::sync::Arc<str>,
    pub streaming_ops: std::sync::Arc<str>,
    pub outer_ops: std::sync::Arc<str>,
}

/// Immutable layout-independent semantic and retention analysis of a schema-3
/// composed-reduction descriptor (depends only on `(descriptor, has_outer_rows)`).
///
/// Separated from [`ComposedBody`]'s physical layout so unseen dynamic shapes
/// reuse semantic analysis, retention planning, and pre-serialized stage ops
/// JSON in O(1) without re-parsing the descriptor.
#[derive(Clone, Debug)]
pub struct ComposedSemantic {
    #[allow(dead_code)]
    pub dag: SemanticStageDag,
    pub retention: RetentionPlan,
    pub compose_spec: ComposeSpec,
    pub retention_summary: RetentionSummary,
    pub barrier_items: Vec<Vec<BarrierOperandMeta>>,
    pub barrier_ops_json: Vec<BarrierOpsJson>,
    pub final_held_ops_json: Option<Arc<str>>,
    pub final_streaming_ops_json: Option<Arc<str>>,
    pub accumulator_elem: ElemType,
    pub storage_elem: ElemType,
    #[allow(dead_code)]
    pub read_bytes_per_elem: usize,
    #[allow(dead_code)]
    pub write_bytes_per_elem: usize,
    pub total_buffers: usize,
    pub declared_elems: Vec<ElemType>,
    /// Per-buffer `(size, stride, offset)` index expressions for runtime minimum
    /// element-span enforcement on direct FFI prepared launches.
    pub buffer_spans: Vec<BufferSpanExpr>,
    pub num_scalars: usize,
    pub scalar_positive: Vec<bool>,
    /// Sorted runtime scalar slots referenced inside any `load`/`store` index
    /// expression or buffer `size`/`stride`/`offset` expression.
    pub index_scalar_slots: Vec<usize>,
    pub outer_expr: Value,
    pub reduction_extent_expr: Value,
    pub const_outer: Option<i64>,
    pub const_reduction_extent: Option<i64>,
    pub has_outer_rows: bool,
    /// Unified deduplicated buffers referenced across all active stages in HeldRow mode.
    pub held_buffers: Vec<(usize, bool)>,
    /// Unified deduplicated buffers referenced across all active stages in Streaming mode.
    pub streaming_buffers: Vec<(usize, bool)>,
}

/// Per-buffer `(size, stride, offset)` index expressions extracted from a
/// schema-3 descriptor for Rust-side minimum element-span verification.
#[derive(Clone, Debug)]
pub struct BufferSpanExpr {
    pub has_size: bool,
    pub size: Vec<Value>,
    pub stride: Vec<Value>,
    pub offset: Option<Value>,
}

fn eval_buffer_min_len(span: &BufferSpanExpr, runtime_scalars: &[i64]) -> Result<usize, String> {
    if !span.has_size || span.size.len() != span.stride.len() {
        return Ok(0);
    }
    let offset = match &span.offset {
        Some(expr) => eval_index_expr(expr, runtime_scalars)?,
        None => 0,
    };
    if offset < 0 {
        return Err(format!(
            "prepared composed reduce: negative buffer offset {offset}"
        ));
    }
    if span.size.is_empty() {
        return (offset as usize)
            .checked_add(1)
            .ok_or_else(|| "prepared composed reduce: buffer span overflow".to_string());
    }
    let mut last: usize = 0;
    for (size_expr, stride_expr) in span.size.iter().zip(&span.stride) {
        let s = eval_index_expr(size_expr, runtime_scalars)?;
        let st = eval_index_expr(stride_expr, runtime_scalars)?;
        if s == 0 {
            return Ok(0);
        }
        if s < 0 || st < 0 {
            return Err(format!(
                "prepared composed reduce: negative buffer size/stride ({s}, {st})"
            ));
        }
        let contrib = ((s - 1) as usize)
            .checked_mul(st as usize)
            .ok_or_else(|| "prepared composed reduce: buffer span overflow".to_string())?;
        last = last
            .checked_add(contrib)
            .ok_or_else(|| "prepared composed reduce: buffer span overflow".to_string())?;
    }
    (offset as usize)
        .checked_add(1)
        .and_then(|v| v.checked_add(last))
        .ok_or_else(|| "prepared composed reduce: buffer span overflow".to_string())
}

fn eval_buffer_min_lens(
    spans: &[BufferSpanExpr],
    runtime_scalars: &[i64],
) -> Result<Vec<usize>, String> {
    spans
        .iter()
        .map(|s| eval_buffer_min_len(s, runtime_scalars))
        .collect()
}

/// Validated layout dimensions extracted from a layout JSON object.
pub struct LayoutParts {
    pub outer: Vec<usize>,
    pub outer_strides: Vec<usize>,
    pub extent: usize,
    pub step: usize,
    pub has_outer_rows: bool,
}

/// Parses and validates a layout JSON into [`LayoutParts`].
pub fn parse_layout_parts(layout: &Value) -> Result<LayoutParts, Error> {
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
    if *step != 1 && *extent > 1 {
        return Err(
            format!("composed reduce: non-contiguous reduction layout (stride {step})").into(),
        );
    }
    let outer_product: usize = outer.iter().product();
    Ok(LayoutParts {
        outer,
        outer_strides,
        extent: *extent,
        step: *step,
        has_outer_rows: outer_product > 1,
    })
}

impl ComposedSemantic {
    /// Analyzes a schema-3 `descriptor` into an immutable [`ComposedSemantic`]
    /// for the given `has_outer_rows` regime (`outer_product > 1`).
    pub fn new(descriptor: &Value, has_outer_rows: bool) -> Result<Self, Error> {
        let dag = SemanticStageDag::analyze(descriptor)?;
        dag.check_milestone2a()?;
        let ops = descriptor["ops"].as_array().ok_or("operations missing")?;
        let buffers = descriptor["buffers"].as_array().ok_or("buffers missing")?;
        let total_buffers = buffers.len();
        let declared_elems: Vec<ElemType> = buffers
            .iter()
            .map(|b| replay::elem(b["dtype"].as_str().unwrap_or_default()))
            .collect::<Result<Vec<_>, _>>()?;
        let scalar_defs = descriptor["scalars"].as_array().ok_or("scalars missing")?;
        let num_scalars = scalar_defs.len();
        let scalar_positive: Vec<bool> = scalar_defs
            .iter()
            .map(|s| s["positive"].as_bool().unwrap_or(false))
            .collect();
        let mut index_slot_set: HashSet<usize> = HashSet::new();
        let buffer_spans: Vec<BufferSpanExpr> = buffers
            .iter()
            .map(|b| {
                let has_size = b.get("size").and_then(Value::as_array).is_some()
                    && b.get("stride").and_then(Value::as_array).is_some();
                let size: Vec<Value> = b
                    .get("size")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let stride: Vec<Value> = b
                    .get("stride")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let offset = b.get("offset").cloned();
                for expr in size.iter().chain(&stride) {
                    collect_index_scalar_slots(expr, num_scalars, &mut index_slot_set);
                }
                if let Some(expr) = &offset {
                    collect_index_scalar_slots(expr, num_scalars, &mut index_slot_set);
                }
                BufferSpanExpr {
                    has_size,
                    size,
                    stride,
                    offset,
                }
            })
            .collect();
        for op in ops {
            if matches!(op["op"].as_str(), Some("load" | "store")) {
                collect_index_scalar_slots(&op["index"], num_scalars, &mut index_slot_set);
            }
        }
        let mut index_scalar_slots: Vec<usize> = index_slot_set.into_iter().collect();
        index_scalar_slots.sort_unstable();
        let outer_expr = descriptor["outer"].clone();
        let reduction_extent_expr = descriptor["reduction_extent"].clone();
        let const_outer = eval_index_expr(&outer_expr, &[]).ok();
        let const_reduction_extent = eval_index_expr(&reduction_extent_expr, &[]).ok();

        let retention = RetentionPlan::from_semantic(&dag, ops, has_outer_rows, num_scalars)?;

        // Every barrier pass `0..K` must remain strictly read-only on full-domain buffers.
        for (k, stage) in retention.barriers.iter().enumerate() {
            let held_bufs = referenced_buffers_across([stage.held_ops.as_slice()]);
            let stream_bufs = referenced_buffers_across([stage.streaming_ops.as_slice()]);
            if held_bufs.iter().any(|&(_, w)| w) || stream_bufs.iter().any(|&(_, w)| w) {
                return Err(format!(
                    "composed reduce: store in barrier {k} element pass is not supported"
                )
                .into());
            }
        }

        let held_buffers = referenced_buffers_across(
            retention
                .barriers
                .iter()
                .flat_map(|b| [b.held_ops.as_slice(), b.outer_ops.as_slice()])
                .chain(std::iter::once(retention.final_held_ops.as_slice())),
        );
        let streaming_buffers = referenced_buffers_across(
            retention
                .barriers
                .iter()
                .flat_map(|b| [b.streaming_ops.as_slice(), b.outer_ops.as_slice()])
                .chain(std::iter::once(retention.final_streaming_ops.as_slice())),
        );

        // Build per-barrier item metadata and `ComposeSpec`.
        let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            if let Some(id) = op["id"].as_str() {
                index_by_id.insert(id, i);
            }
        }
        let mut barrier_items: Vec<Vec<BarrierOperandMeta>> = Vec::with_capacity(dag.barrier_count);
        let mut spec_barriers: Vec<BarrierSpec> = Vec::with_capacity(dag.barrier_count);
        for (k, barrier) in dag.barriers.iter().enumerate() {
            let mut metas = Vec::with_capacity(barrier.len());
            let mut items = Vec::with_capacity(barrier.len());
            let mut res_offset = 0usize;
            let mut idx_offset = 0usize;
            for red in barrier {
                let item_spec = parse_reduce_item(&red.reduction_type, &red.accumulator_dtype)?;
                let mut operand_elems = Vec::with_capacity(red.operand_ids.len());
                for op_id in &red.operand_ids {
                    let operand_op = &ops[*index_by_id
                        .get(op_id.as_str())
                        .ok_or("reduction operand op missing")?];
                    operand_elems.push(replay::elem(
                        operand_op["dtype"].as_str().ok_or("operand dtype")?,
                    )?);
                }
                let reduction_elem = replay::elem(&red.dtype)?;
                let components: Vec<(usize, String, ElemType)> = red
                    .components
                    .iter()
                    .map(|(idx, cid, cdtype)| Ok((*idx, cid.clone(), replay::elem(cdtype)?)))
                    .collect::<Result<Vec<_>, Error>>()?;
                let index_offset = if item_spec.is_indexed() {
                    let off = idx_offset;
                    idx_offset += 1;
                    Some(off)
                } else {
                    None
                };
                let returns_index = matches!(red.reduction_type.as_str(), "argmax" | "argmin");
                metas.push(BarrierOperandMeta {
                    operand_ids: red.operand_ids.clone(),
                    operand_elems,
                    reduction_id: red.id.clone(),
                    reduction_elem,
                    result_offset: res_offset,
                    result_arity: item_spec.result_arity,
                    index_offset,
                    returns_index,
                    components,
                });
                res_offset += item_spec.result_arity;
                items.push(item_spec);
            }
            let stage = &retention.barriers[k];
            spec_barriers.push(BarrierSpec::with_outer_slice(
                items,
                stage.outer_word_offset,
                stage.outer_live_words,
            ));
            barrier_items.push(metas);
        }
        let compose_spec = ComposeSpec {
            barriers: spec_barriers,
            total_outer_live_words: retention.outer_live_words,
            has_final_element_stage: retention.has_final_element_stage,
        };
        // CubeK's `Acc: Numeric` does not include `bool`; back uniform `bool`
        // accumulators with `u32` (`0`/`1`) at the CubeK boundary.
        let acc_name = dag.barriers[0][0].accumulator_dtype.as_str();
        let accumulator_elem = if acc_name == "bool" {
            ElemType::UInt(UIntKind::U32)
        } else {
            replay::elem(acc_name)?
        };
        let first_operand_elem = barrier_items[0][0].operand_elems[0];

        // Inspect all Element-domain loads (`uses_reduction`) and reduction-scope stores to pick
        // the widest storage dtype (governs vector width ceiling so mixed-dtype bodies never
        // exceed 128-bit vector transactions on any per-lane operand or output), while counting
        // only full-domain buffers in per-row I/O byte estimates.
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
                let e = declared_elems[b];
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
                let e = declared_elems[b];
                if full_write_bufs.insert(b) {
                    element_domain_elems.push(e);
                }
            }
        }
        let storage_elem = match element_domain_elems
            .iter()
            .copied()
            .max_by_key(|e| e.size())
            .unwrap_or(first_operand_elem)
        {
            // PyTorch stores `bool` as 1-byte unsigned bytes; expose `u8` to CubeK
            // so `vector_ceiling` and byte-size accounting see a sized 8-bit type.
            ElemType::Bool => ElemType::UInt(UIntKind::U8),
            other => other,
        };
        let read_bytes_per_elem: usize = full_read_bufs
            .iter()
            .map(|&b| declared_elems.get(b).map_or(4, |e| e.size()))
            .sum::<usize>()
            .max(storage_elem.size());
        let write_bytes_per_elem: usize = if full_write_bufs.is_empty() {
            0
        } else {
            full_write_bufs
                .iter()
                .map(|&b| declared_elems.get(b).map_or(4, |e| e.size()))
                .sum::<usize>()
        };

        // Compute exact HeldRow vs Streaming full-domain read bytes across all element stages.
        // Because `stage_ops` already ran `bind_reduction`, match against `full_read_bufs`.
        let stage_bytes = |stage_ops: &[Value]| -> usize {
            let mut seen: HashSet<usize> = HashSet::new();
            let mut total = 0usize;
            for op in stage_ops {
                if op["op"].as_str() == Some("load")
                    && op["validate"] != true
                    && let Some(b) = op["buffer"].as_u64().map(|v| v as usize)
                    && full_read_bufs.contains(&b)
                    && seen.insert(b)
                    && let Some(e) = declared_elems.get(b)
                {
                    total += e.size();
                }
            }
            total
        };
        let held_read_bytes_per_elem: usize = retention
            .barriers
            .iter()
            .map(|b| stage_bytes(&b.held_ops))
            .sum::<usize>()
            + stage_bytes(&retention.final_held_ops);
        let streaming_read_bytes_per_elem: usize = retention
            .barriers
            .iter()
            .map(|b| stage_bytes(&b.streaming_ops))
            .sum::<usize>()
            + stage_bytes(&retention.final_streaming_ops);

        let retention_summary = RetentionSummary {
            held_slots: retention.physical_held_slots.clone(),
            peak_held_bytes_per_elem: retention.live_bytes_per_elem,
            held_read_bytes_per_elem: held_read_bytes_per_elem.max(read_bytes_per_elem),
            streaming_read_bytes_per_elem: streaming_read_bytes_per_elem
                .max(held_read_bytes_per_elem)
                .max(read_bytes_per_elem),
            write_bytes_per_elem,
            streaming_recompute_ops_per_elem: retention.streaming_recompute_ops_per_elem,
        };

        let barrier_ops_json: Vec<BarrierOpsJson> = retention
            .barriers
            .iter()
            .map(|stage| BarrierOpsJson {
                held_ops: Arc::from(
                    serde_json::to_string(&stage.held_ops)
                        .expect("barrier held ops JSON serialization"),
                ),
                streaming_ops: Arc::from(
                    serde_json::to_string(&stage.streaming_ops)
                        .expect("barrier streaming ops JSON serialization"),
                ),
                outer_ops: Arc::from(
                    serde_json::to_string(&stage.outer_ops)
                        .expect("barrier outer ops JSON serialization"),
                ),
            })
            .collect();
        let (final_held_ops_json, final_streaming_ops_json) = if retention.has_final_element_stage {
            (
                Some(Arc::from(
                    serde_json::to_string(&retention.final_held_ops)
                        .expect("final held ops JSON serialization"),
                )),
                Some(Arc::from(
                    serde_json::to_string(&retention.final_streaming_ops)
                        .expect("final streaming ops JSON serialization"),
                )),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            dag,
            retention,
            compose_spec,
            retention_summary,
            barrier_items,
            barrier_ops_json,
            final_held_ops_json,
            final_streaming_ops_json,
            accumulator_elem,
            storage_elem,
            read_bytes_per_elem,
            write_bytes_per_elem,
            total_buffers,
            declared_elems,
            buffer_spans,
            num_scalars,
            scalar_positive,
            index_scalar_slots,
            outer_expr,
            reduction_extent_expr,
            const_outer,
            const_reduction_extent,
            has_outer_rows,
            held_buffers,
            streaming_buffers,
        })
    }
}

/// Complete analyzed composed-reduction descriptor paired with its agreed
/// full-domain layout, [`ComposeSpec`], and physical [`RetentionPlan`].
#[derive(Clone, Debug)]
pub struct ComposedBody {
    pub semantic: Arc<ComposedSemantic>,
    /// Physical input geometry passed to CubeK (`outer` axes + `reduction` axis).
    pub input_shape: Vec<usize>,
    pub input_strides: Vec<usize>,
    pub reduce_axis: usize,
}

impl std::ops::Deref for ComposedBody {
    type Target = ComposedSemantic;

    fn deref(&self) -> &Self::Target {
        &self.semantic
    }
}

impl ComposedBody {
    /// Pairs a pre-analyzed [`ComposedSemantic`] with validated layout parts in O(rank).
    pub fn from_semantic_parts(
        semantic: Arc<ComposedSemantic>,
        outer: Vec<usize>,
        outer_strides: Vec<usize>,
        extent: usize,
        step: usize,
    ) -> Result<Self, Error> {
        let outer_product: usize = outer.iter().product();
        if (outer_product > 1) != semantic.has_outer_rows {
            return Err(
                "composed reduce: layout has_outer_rows disagrees with cached semantic analysis"
                    .into(),
            );
        }
        if let Some(desc_outer) = semantic.const_outer
            && (desc_outer < 0 || desc_outer as usize != outer_product)
        {
            return Err(format!(
                "composed reduce: layout outer extent {outer_product} disagrees with descriptor outer {desc_outer}"
            )
            .into());
        }
        if let Some(desc_red) = semantic.const_reduction_extent
            && (desc_red < 0 || desc_red as usize != extent)
        {
            return Err(format!(
                "composed reduce: layout reduction extent {extent} disagrees with descriptor reduction_extent {desc_red}"
            )
            .into());
        }
        let input_shape: Vec<usize> = outer.iter().copied().chain([extent]).collect();
        let input_strides: Vec<usize> = outer_strides.iter().copied().chain([step]).collect();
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
        Ok(Self {
            semantic,
            input_shape,
            input_strides,
            reduce_axis,
        })
    }

    /// Analyzes a schema-3 `descriptor` and agreed full-domain `layout` JSON into
    /// a [`ComposedBody`].
    #[allow(dead_code)]
    pub fn new(descriptor: &Value, layout: &Value) -> Result<Self, Error> {
        let parts = parse_layout_parts(layout)?;
        let semantic = Arc::new(ComposedSemantic::new(descriptor, parts.has_outer_rows)?);
        Self::from_semantic_parts(
            semantic,
            parts.outer,
            parts.outer_strides,
            parts.extent,
            parts.step,
        )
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
        ComposeRoutineProblem::stated_composed(
            &self.input_geometry(),
            self.reduce_axis,
            self.compose_spec.clone(),
            self.storage_elem,
            self.accumulator_elem,
            self.retention_summary.clone(),
        )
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

/// Held vector storage type for a retained slot (`bool` values are held in
/// `Vector<u8, N>` because CUDA has no `bool` vector type).
fn held_storage_elem(elem: ElemType) -> ElemType {
    if elem == ElemType::Bool {
        ElemType::UInt(UIntKind::U8)
    } else {
        elem
    }
}

fn zero_scalar(scope: &Scope, elem: ElemType) -> IrValue {
    let name = replay::elem_name(elem).expect("supported elem dtype for held slot");
    replay::zero(scope, name).expect("zero constant for held slot")
}

fn cast_if_needed(scope: &Scope, val: IrValue, from: ElemType, to: ElemType) -> IrValue {
    if from == to {
        return val;
    }
    if to == ElemType::Bool {
        let zero = match from {
            ElemType::UInt(UIntKind::U32) => (0u32).into_expand(scope).read_value(scope),
            ElemType::UInt(UIntKind::U8) => (0u8).into_expand(scope).read_value(scope),
            _ => zero_scalar(scope, from),
        };
        return scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), val, zero));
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
// Unified Barrier-Indexed Program Adapter (ComposeProgram)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BarrierProgramSpec {
    pub elem_ops_json: std::sync::Arc<str>,
    pub outer_ops_json: std::sync::Arc<str>,
    pub items: Vec<BarrierOperandMeta>,
    pub held_reads: Vec<RetainedSlot>,
    pub held_writes: Vec<RetainedSlot>,
    pub outer_reads_before: Vec<OuterLiveSlot>,
    pub outer_writes: Vec<OuterLiveSlot>,
    pub elem_buf_vec_widths: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FinalProgramSpec {
    pub ops_json: std::sync::Arc<str>,
    pub held_reads: Vec<RetainedSlot>,
    pub outer_reads: Vec<OuterLiveSlot>,
    pub buf_vec_widths: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramSpec {
    pub physical_held_slots: Vec<HeldSlotSpec>,
    pub barriers: Vec<BarrierProgramSpec>,
    pub final_stage: Option<FinalProgramSpec>,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub lane_count: usize,
}

#[derive(CubeType, CubeLaunch)]
pub struct RecordedProgramArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub runtime_scalars: Sequence<i64>,
    #[cube(comptime)]
    pub spec: Arc<ProgramSpec>,
}

pub struct RecordedComposeProgram;

#[cube]
impl ComposeProgram for RecordedComposeProgram {
    type Arg = RecordedProgramArg;
    type Held = RecordedHeldFamily;

    fn empty_held<N: Size>(arg: &Self::Arg) -> RecordedHeldLine {
        recorded_empty_held(comptime!(Arc::clone(&arg.spec)))
    }

    fn eval_barrier_held<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        held: &mut RecordedHeldLine,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_barrier_held::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            held,
            outer_words,
            reduced_inputs,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_barrier_streaming<Acc: Numeric, N: Size>(
        arg: &Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
        reduced_inputs: &mut Sequence<Vector<Acc, N>>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_barrier_streaming::<Acc, N>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            outer_words,
            reduced_inputs,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_outer<Acc: Numeric>(
        arg: &mut Self::Arg,
        row: usize,
        reduced_results: &Sequence<Acc>,
        reduced_indices: &Sequence<u32>,
        outer_words: &mut Sequence<u32>,
        #[comptime] barrier: usize,
    ) {
        recorded_eval_outer::<Acc>(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            reduced_results,
            reduced_indices,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
            barrier,
        );
    }

    fn eval_final_held<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        held: &RecordedHeldLine,
        outer_words: &Sequence<u32>,
    ) {
        recorded_eval_final_held(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            held,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
        );
    }

    fn eval_final_streaming<N: Size>(
        arg: &mut Self::Arg,
        row: usize,
        line: usize,
        outer_words: &Sequence<u32>,
    ) {
        recorded_eval_final_streaming(
            &arg.buffers,
            &arg.runtime_scalars,
            row,
            line,
            outer_words,
            comptime!(Arc::clone(&arg.spec)),
        );
    }
}

fn recorded_empty_held(_spec: Arc<ProgramSpec>) -> RecordedHeldLine {
    unexpanded!()
}

mod recorded_empty_held {
    use super::*;

    pub fn expand(scope: &Scope, spec: Arc<ProgramSpec>) -> RecordedHeldLineExpand {
        let lanes = spec.lane_count;
        let slots = spec
            .physical_held_slots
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

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_barrier_held<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _held: &mut RecordedHeldLine,
    _outer_words: &Sequence<u32>,
    _reduced_inputs: &mut Sequence<Vector<Acc, N>>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_barrier_held {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        held: &mut RecordedHeldLineExpand,
        outer_words: &SequenceExpand<u32>,
        reduced_inputs: &mut SequenceExpand<Vector<Acc, N>>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> =
            serde_json::from_str(&b_spec.elem_ops_json).expect("barrier held ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        // Read all prior retained slots BEFORE overwriting any dead slots in `held_writes`.
        let outer_seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        let read_vecs: Vec<(String, ElemType, IrValue)> = b_spec
            .held_reads
            .iter()
            .map(|slot| {
                (
                    slot.id.clone(),
                    slot.elem,
                    held.slots[slot.slot_idx].read_value(scope),
                )
            })
            .collect();
        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..lanes)
            .map(|lane| {
                let mut seeds = outer_seeds.clone();
                for (id, elem, vec_val) in &read_vecs {
                    let raw = extract_lane(scope, *vec_val, lanes, lane);
                    let scalar = cast_if_needed(scope, raw, held_storage_elem(*elem), *elem);
                    seeds.insert(id.clone(), scalar);
                }
                seeds
            })
            .collect();

        let mut operand_meta: Vec<(String, ElemType)> = Vec::new();
        for item in &b_spec.items {
            for (op_id, &op_elem) in item.operand_ids.iter().zip(&item.operand_elems) {
                operand_meta.push((op_id.clone(), op_elem));
            }
        }
        let total_inputs = operand_meta.len();
        let mut requested: Vec<String> =
            Vec::with_capacity(total_inputs + b_spec.held_writes.len());
        for (op_id, _) in &operand_meta {
            requested.push(op_id.clone());
        }
        for slot in &b_spec.held_writes {
            requested.push(slot.id.clone());
        }

        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &b_spec.elem_buf_vec_widths,
            &per_lane_seeds,
            &requested,
        )
        .expect("barrier held vector replay");

        for ((_, op_elem), vals) in operand_meta.iter().zip(collected.iter().take(total_inputs)) {
            let reduced_lanes: Vec<IrValue> = vals
                .iter()
                .map(|&v| cast_if_needed(scope, v, *op_elem, acc_elem))
                .collect();
            let reduced_vec = construct_vec(scope, lanes, acc_elem, reduced_lanes);
            reduced_inputs
                .__expand_push_method(scope, NativeExpand::from(ExpandValue::from(reduced_vec)));
        }

        for (slot, vals) in b_spec
            .held_writes
            .iter()
            .zip(collected.into_iter().skip(total_inputs))
        {
            let storage = held_storage_elem(slot.elem);
            let stored: Vec<IrValue> = vals
                .into_iter()
                .map(|v| cast_if_needed(scope, v, slot.elem, storage))
                .collect();
            let new_vec = construct_vec(scope, lanes, storage, stored);
            assign::expand_element(scope, ExpandValue::from(new_vec), held.slots[slot.slot_idx]);
        }
    }
}

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_barrier_streaming<Acc: Numeric, N: Size>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _outer_words: &Sequence<u32>,
    _reduced_inputs: &mut Sequence<Vector<Acc, N>>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_barrier_streaming {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric, N: Size>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        outer_words: &SequenceExpand<u32>,
        reduced_inputs: &mut SequenceExpand<Vector<Acc, N>>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> =
            serde_json::from_str(&b_spec.elem_ops_json).expect("barrier streaming ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let acc_elem = Acc::elem_type(scope);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        let per_lane_seeds = vec![outer_seeds; lanes];
        let mut operand_meta: Vec<(String, ElemType)> = Vec::new();
        for item in &b_spec.items {
            for (op_id, &op_elem) in item.operand_ids.iter().zip(&item.operand_elems) {
                operand_meta.push((op_id.clone(), op_elem));
            }
        }
        let requested: Vec<String> = operand_meta.iter().map(|(id, _)| id.clone()).collect();

        let collected = replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &b_spec.elem_buf_vec_widths,
            &per_lane_seeds,
            &requested,
        )
        .expect("barrier streaming vector replay");

        for ((_, op_elem), vals) in operand_meta.iter().zip(collected) {
            let reduced_lanes: Vec<IrValue> = vals
                .iter()
                .map(|&v| cast_if_needed(scope, v, *op_elem, acc_elem))
                .collect();
            let reduced_vec = construct_vec(scope, lanes, acc_elem, reduced_lanes);
            reduced_inputs
                .__expand_push_method(scope, NativeExpand::from(ExpandValue::from(reduced_vec)));
        }
    }
}

#[allow(clippy::extra_unused_type_parameters, clippy::too_many_arguments)]
fn recorded_eval_outer<Acc: Numeric>(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _reduced_results: &Sequence<Acc>,
    _reduced_indices: &Sequence<u32>,
    _outer_words: &mut Sequence<u32>,
    _spec: Arc<ProgramSpec>,
    _barrier: usize,
) {
    unexpanded!()
}

mod recorded_eval_outer {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<Acc: Numeric>(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        reduced_results: &SequenceExpand<Acc>,
        reduced_indices: &SequenceExpand<u32>,
        outer_words: &mut SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
        barrier: usize,
    ) {
        let b_spec = &spec.barriers[barrier];
        let ops: Vec<Value> = serde_json::from_str(&b_spec.outer_ops_json).expect("outer ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let mut scalars = runtime_scalar_values(scope, runtime_scalars);
        scalars.push(int64(scope, 0));
        let acc_elem = Acc::elem_type(scope);

        let mut seeds = unpack_outer_seeds(scope, outer_words, &b_spec.outer_reads_before);
        for item in &b_spec.items {
            if let Some(idx_off) = item.index_offset {
                let idx_u32 = reduced_indices
                    .__expand_index_method(scope, idx_off.into_expand(scope))
                    .read_value(scope);
                let idx_i64 = cast_if_needed(
                    scope,
                    idx_u32,
                    ElemType::UInt(UIntKind::U32),
                    ElemType::Int(IntKind::I64),
                );
                if item.returns_index {
                    let red_val = cast_if_needed(
                        scope,
                        idx_i64,
                        ElemType::Int(IntKind::I64),
                        item.reduction_elem,
                    );
                    seeds.insert(item.reduction_id.clone(), red_val);
                } else {
                    let primary_val = reduced_results
                        .__expand_index_method(scope, item.result_offset.into_expand(scope))
                        .read_value(scope);
                    let red_val = cast_if_needed(scope, primary_val, acc_elem, item.reduction_elem);
                    seeds.insert(item.reduction_id.clone(), red_val);
                    for (comp_idx, comp_id, comp_elem) in &item.components {
                        let comp_val = if *comp_idx == 0 {
                            cast_if_needed(scope, primary_val, acc_elem, *comp_elem)
                        } else {
                            cast_if_needed(scope, idx_i64, ElemType::Int(IntKind::I64), *comp_elem)
                        };
                        seeds.insert(comp_id.clone(), comp_val);
                    }
                }
            } else {
                let primary_val = reduced_results
                    .__expand_index_method(scope, item.result_offset.into_expand(scope))
                    .read_value(scope);
                let red_val = cast_if_needed(scope, primary_val, acc_elem, item.reduction_elem);
                seeds.insert(item.reduction_id.clone(), red_val);
                for (comp_idx, comp_id, comp_elem) in &item.components {
                    let comp_acc = reduced_results
                        .__expand_index_method(
                            scope,
                            (item.result_offset + *comp_idx).into_expand(scope),
                        )
                        .read_value(scope);
                    let comp_val = cast_if_needed(scope, comp_acc, acc_elem, *comp_elem);
                    seeds.insert(comp_id.clone(), comp_val);
                }
            }
        }
        let requested: Vec<String> = b_spec.outer_writes.iter().map(|s| s.id.clone()).collect();
        let results =
            replay::emit_with_seeds(scope, &ops, &arrays, linear, &scalars, &seeds, &requested)
                .expect("outer stage replay");

        for (slot, val) in b_spec.outer_writes.iter().zip(results) {
            let words = pack_outer_scalar(scope, val, slot.elem);
            assert_eq!(words.len(), slot.word_count);
            for (k, word) in words.into_iter().enumerate() {
                let dst = outer_words
                    .__expand_index_mut_method(scope, (slot.word_offset + k).into_expand(scope));
                assign::expand_element(scope, ExpandValue::from(word), dst.expand);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn recorded_eval_final_held(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _held: &RecordedHeldLine,
    _outer_words: &Sequence<u32>,
    _spec: Arc<ProgramSpec>,
) {
    unexpanded!()
}

mod recorded_eval_final_held {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        held: &RecordedHeldLineExpand,
        outer_words: &SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
    ) {
        let Some(f_spec) = &spec.final_stage else {
            return;
        };
        let ops: Vec<Value> = serde_json::from_str(&f_spec.ops_json).expect("final held ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &f_spec.outer_reads);
        let read_vecs: Vec<(String, ElemType, IrValue)> = f_spec
            .held_reads
            .iter()
            .map(|slot| {
                (
                    slot.id.clone(),
                    slot.elem,
                    held.slots[slot.slot_idx].read_value(scope),
                )
            })
            .collect();
        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..lanes)
            .map(|lane| {
                let mut seeds = outer_seeds.clone();
                for (id, elem, vec_val) in &read_vecs {
                    let raw = extract_lane(scope, *vec_val, lanes, lane);
                    let scalar = cast_if_needed(scope, raw, held_storage_elem(*elem), *elem);
                    seeds.insert(id.clone(), scalar);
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
            &f_spec.buf_vec_widths,
            &per_lane_seeds,
            &[],
        )
        .expect("final held vector replay");
    }
}

fn recorded_eval_final_streaming(
    _buffers: &Sequence<RecordedBuffer>,
    _runtime_scalars: &Sequence<i64>,
    _row: usize,
    _line: usize,
    _outer_words: &Sequence<u32>,
    _spec: Arc<ProgramSpec>,
) {
    unexpanded!()
}

mod recorded_eval_final_streaming {
    use super::*;

    pub fn expand(
        scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        runtime_scalars: &SequenceExpand<i64>,
        row: NativeExpand<usize>,
        line: NativeExpand<usize>,
        outer_words: &SequenceExpand<u32>,
        spec: Arc<ProgramSpec>,
    ) {
        let Some(f_spec) = &spec.final_stage else {
            return;
        };
        let ops: Vec<Value> =
            serde_json::from_str(&f_spec.ops_json).expect("final streaming ops JSON");
        let arrays = build_array_table(buffers, &spec.buffer_slots, spec.total_buffers);
        let linear = to_int64(scope, row.read_value(scope));
        let lanes = spec.lane_count;
        let r_base = line_r_base(scope, line, lanes);
        let base_scalars = runtime_scalar_values(scope, runtime_scalars);

        let outer_seeds = unpack_outer_seeds(scope, outer_words, &f_spec.outer_reads);
        let per_lane_seeds = vec![outer_seeds; lanes];
        replay::emit_vector_line(
            scope,
            &ops,
            &arrays,
            linear,
            &base_scalars,
            r_base,
            lanes,
            &f_spec.buf_vec_widths,
            &per_lane_seeds,
            &[],
        )
        .expect("final streaming vector replay");
    }
}

// ===========================================================================
// Launch Driver (Single-Registration Program Buffers)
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

/// Builds the exact comptime [`ProgramSpec`] for `(semantic, is_held, lane_count)`
/// given buffer pointer alignments and runtime index scalars.
pub fn build_program_spec(
    semantic: &ComposedSemantic,
    is_held: bool,
    lane_count: usize,
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
) -> ProgramSpec {
    let total_buffers = semantic.total_buffers;
    let reduction_slot = semantic.num_scalars;
    let active_bufs = if is_held {
        &semantic.held_buffers
    } else {
        &semantic.streaming_buffers
    };
    let buffer_slots: Vec<usize> = active_bufs.iter().map(|&(desc_idx, _)| desc_idx).collect();

    let barriers: Vec<BarrierProgramSpec> = semantic
        .retention
        .barriers
        .iter()
        .enumerate()
        .map(|(k, stage)| {
            let elem_ops = if is_held {
                &stage.held_ops
            } else {
                &stage.streaming_ops
            };
            let elem_buf_vec_widths = compute_stage_vec_widths(
                elem_ops,
                total_buffers,
                &semantic.declared_elems,
                buf_aligns,
                reduction_slot,
                runtime_scalars,
                lane_count,
            );
            BarrierProgramSpec {
                elem_ops_json: if is_held {
                    Arc::clone(&semantic.barrier_ops_json[k].held_ops)
                } else {
                    Arc::clone(&semantic.barrier_ops_json[k].streaming_ops)
                },
                outer_ops_json: Arc::clone(&semantic.barrier_ops_json[k].outer_ops),
                items: semantic.barrier_items[k].clone(),
                held_reads: if is_held {
                    stage.held_reads.clone()
                } else {
                    Vec::new()
                },
                held_writes: if is_held {
                    stage.held_writes.clone()
                } else {
                    Vec::new()
                },
                outer_reads_before: stage.outer_reads_before.clone(),
                outer_writes: stage.outer_writes.clone(),
                elem_buf_vec_widths,
            }
        })
        .collect();

    let final_stage = if semantic.retention.has_final_element_stage {
        let ops = if is_held {
            &semantic.retention.final_held_ops
        } else {
            &semantic.retention.final_streaming_ops
        };
        let buf_vec_widths = compute_stage_vec_widths(
            ops,
            total_buffers,
            &semantic.declared_elems,
            buf_aligns,
            reduction_slot,
            runtime_scalars,
            lane_count,
        );
        let ops_json = if is_held {
            Arc::clone(
                semantic
                    .final_held_ops_json
                    .as_ref()
                    .expect("precomputed final held ops JSON"),
            )
        } else {
            Arc::clone(
                semantic
                    .final_streaming_ops_json
                    .as_ref()
                    .expect("precomputed final streaming ops JSON"),
            )
        };
        Some(FinalProgramSpec {
            ops_json,
            held_reads: if is_held {
                semantic.retention.final_held_reads.clone()
            } else {
                Vec::new()
            },
            outer_reads: semantic.retention.outer_live_slots.clone(),
            buf_vec_widths,
        })
    } else {
        None
    };

    ProgramSpec {
        physical_held_slots: if is_held {
            semantic.retention.physical_held_slots.clone()
        } else {
            Vec::new()
        },
        barriers,
        final_stage,
        buffer_slots,
        total_buffers,
        lane_count,
    }
}

/// Computes the minimum runtime pointer alignment (in bytes) required for each
/// descriptor buffer by `spec`'s compiled vectorized loads and stores.
fn required_buf_aligns(
    semantic: &ComposedSemantic,
    spec: &ProgramSpec,
    active_bufs: &[(usize, bool)],
) -> Vec<usize> {
    let mut required = vec![1usize; semantic.total_buffers];
    for &(desc_idx, _) in active_bufs {
        if let Some(elem) = semantic.declared_elems.get(desc_idx) {
            required[desc_idx] = elem.size().max(1);
        }
    }
    for barrier in &spec.barriers {
        for (b, &w) in barrier.elem_buf_vec_widths.iter().enumerate() {
            if let Some(elem) = semantic.declared_elems.get(b)
                && w > 1
            {
                required[b] = required[b].max(w.saturating_mul(elem.size()));
            }
        }
    }
    if let Some(final_stage) = &spec.final_stage {
        for (b, &w) in final_stage.buf_vec_widths.iter().enumerate() {
            if let Some(elem) = semantic.declared_elems.get(b)
                && w > 1
            {
                required[b] = required[b].max(w.saturating_mul(elem.size()));
            }
        }
    }
    required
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
    let min_buffer_lens = eval_buffer_min_lens(&body.semantic.buffer_spans, runtime_scalars)?;
    for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&min_buffer_lens).enumerate() {
        if *len < min_len {
            return Err(format!(
                "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
            ));
        }
    }
    let problem = body.problem();

    candidate
        .launch::<RecordedComposeProgram>(client, &problem, |prep: &ComposePrepared| {
            let is_held = prep.is_held();
            let lane_count = prep.lane_count();
            let active_bufs = if is_held {
                &body.held_buffers
            } else {
                &body.streaming_buffers
            };

            let mut seq = SequenceArg::<RecordedBuffer>::new();
            for &(desc_idx, writable) in active_bufs {
                let (handle, elem, len) = &buffers[desc_idx];
                // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
                seq.push((arg, *elem, writable));
            }
            let spec = Arc::new(build_program_spec(
                &body.semantic,
                is_held,
                lane_count,
                buf_aligns,
                runtime_scalars,
            ));
            let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
            RecordedProgramArgLaunch::new(seq, runtime_seq, spec)
        })
        .map_err(|e| format!("{e}"))
}

/// Reusable prepared composed reduction freezing the complete CubeK
/// [`PreparedComposeLaunch`] and [`ProgramSpec`] ABI (active buffers, dtypes,
/// vectorization widths, scalar slot layout, and alignment requirements).
pub struct PreparedComposedReduce {
    launcher: PreparedComposeLaunch<RecordedComposeProgram>,
    semantic: Arc<ComposedSemantic>,
    program_spec: Arc<ProgramSpec>,
    active_buffers: Vec<(usize, ElemType, bool)>,
    required_buf_aligns: Vec<usize>,
    /// Minimum required element span per buffer at prepared `expected_rows` /
    /// `index_scalar_values`; re-evaluated dynamically if either changes.
    min_buffer_lens: Vec<usize>,
    /// `(slot, prepared_value)` for runtime scalars referenced in load/store index expressions.
    index_scalar_values: Vec<(usize, i64)>,
    static_sizes: bool,
    expected_rows: usize,
    expected_reduced_extent: usize,
    is_held: bool,
}

impl PreparedComposedReduce {
    pub fn launcher(&self) -> &PreparedComposeLaunch<RecordedComposeProgram> {
        &self.launcher
    }

    pub fn declared_elems(&self) -> &[ElemType] {
        &self.semantic.declared_elems
    }

    pub fn num_scalars(&self) -> usize {
        self.semantic.num_scalars
    }

    /// Constructs a [`PreparedComposedReduce`] reusing an already-prepared
    /// [`PreparedComposeLaunch`] whose `(ComposeBlueprint, ProgramSpec, fp,
    /// has_outer_rows)` matched on a dynamic (`static_sizes == false`) shape.
    pub fn from_reused_launcher(
        launcher: PreparedComposeLaunch<RecordedComposeProgram>,
        semantic: Arc<ComposedSemantic>,
        program_spec: Arc<ProgramSpec>,
        runtime_scalars: &[i64],
        expected_rows: usize,
        expected_reduced_extent: usize,
        is_held: bool,
    ) -> Result<Self, String> {
        let active_raw = if is_held {
            &semantic.held_buffers
        } else {
            &semantic.streaming_buffers
        };
        let active_buffers: Vec<(usize, ElemType, bool)> = active_raw
            .iter()
            .map(|&(desc_idx, writable)| (desc_idx, semantic.declared_elems[desc_idx], writable))
            .collect();
        let required_buf_aligns = required_buf_aligns(&semantic, &program_spec, active_raw);
        let min_buffer_lens = eval_buffer_min_lens(&semantic.buffer_spans, runtime_scalars)?;
        let index_scalar_values: Vec<(usize, i64)> = semantic
            .index_scalar_slots
            .iter()
            .filter_map(|&slot| runtime_scalars.get(slot).map(|&v| (slot, v)))
            .collect();
        Ok(Self {
            launcher,
            semantic,
            program_spec,
            active_buffers,
            required_buf_aligns,
            min_buffer_lens,
            index_scalar_values,
            static_sizes: false,
            expected_rows,
            expected_reduced_extent,
            is_held,
        })
    }

    pub fn min_buffer_lens(&self) -> &[usize] {
        &self.min_buffer_lens
    }

    /// Launches this prepared composed reduction against fresh runtime `buffers`,
    /// runtime `buf_aligns`, and all canonical packed `runtime_scalars`.
    ///
    /// Enforces exact ABI parity (buffer count, dtypes, alignment ceilings,
    /// scalar count/positivity, `static_sizes` immutability, reduced extent,
    /// `has_outer_rows` regime, and live stage vector-width compatibility when
    /// dynamic rows change) before calling the `unsafe` prepared launcher.
    pub fn launch(
        &self,
        client: &Client,
        buffers: &[(cubecl::server::Handle, ElemType, usize)],
        buf_aligns: &[usize],
        runtime_scalars: &[i64],
    ) -> Result<(), String> {
        if buffers.len() != self.semantic.declared_elems.len() {
            return Err(format!(
                "prepared composed reduce: got {} buffers for {} declared",
                buffers.len(),
                self.semantic.declared_elems.len()
            ));
        }
        if runtime_scalars.len() != self.semantic.num_scalars {
            return Err(format!(
                "prepared composed reduce: got {} runtime scalars for {} declared",
                runtime_scalars.len(),
                self.semantic.num_scalars
            ));
        }
        for (i, (&val, &pos)) in runtime_scalars
            .iter()
            .zip(&self.semantic.scalar_positive)
            .enumerate()
        {
            if pos && val <= 0 {
                return Err(format!(
                    "prepared composed reduce: runtime scalar slot {i} = {val} violates positive index domain"
                ));
            }
        }
        for (i, ((_, elem, _), expected)) in buffers
            .iter()
            .zip(&self.semantic.declared_elems)
            .enumerate()
        {
            if elem != expected {
                return Err(format!(
                    "prepared composed reduce: buffer {i} element {elem:?} != prepared {expected:?}"
                ));
            }
        }
        for (b, &req_align) in self.required_buf_aligns.iter().enumerate() {
            let actual = buf_aligns.get(b).copied().unwrap_or(1);
            if actual < req_align {
                return Err(format!(
                    "prepared composed reduce: buffer {b} alignment {actual} B < required {req_align} B"
                ));
            }
        }

        let rows_i64 = eval_index_expr(&self.semantic.outer_expr, runtime_scalars)?;
        let red_i64 = eval_index_expr(&self.semantic.reduction_extent_expr, runtime_scalars)?;
        if rows_i64 <= 0 || red_i64 <= 0 {
            return Err(format!(
                "prepared composed reduce: invalid extents ({rows_i64}, {red_i64})"
            ));
        }
        let rows = rows_i64 as usize;
        let reduced_extent = red_i64 as usize;
        if (rows > 1) != self.semantic.has_outer_rows {
            return Err(
                "prepared composed reduce: runtime has_outer_rows regime differs from prepared entry"
                    .into(),
            );
        }
        if reduced_extent != self.expected_reduced_extent {
            return Err(format!(
                "prepared composed reduce: runtime reduced_extent {reduced_extent} != prepared {}",
                self.expected_reduced_extent
            ));
        }
        if self.static_sizes && rows != self.expected_rows {
            return Err(format!(
                "prepared composed reduce: static_sizes entry cannot change rows ({rows} != {})",
                self.expected_rows
            ));
        }
        // When dynamic rows or any index-expression scalar changes, confirm that
        // live index-expression vector alignment still admits every compiled stage
        // vector width (changing ordinary computation operand scalars skips this).
        let index_scalars_changed = self
            .index_scalar_values
            .iter()
            .any(|&(slot, expected)| runtime_scalars[slot] != expected);
        if rows != self.expected_rows || index_scalars_changed {
            let live_min_lens = eval_buffer_min_lens(&self.semantic.buffer_spans, runtime_scalars)?;
            for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&live_min_lens).enumerate() {
                if *len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
            let lane_count = self.program_spec.lane_count;
            let total_buffers = self.semantic.total_buffers;
            let reduction_slot = self.semantic.num_scalars;
            for (k, stage) in self.semantic.retention.barriers.iter().enumerate() {
                let elem_ops = if self.is_held {
                    &stage.held_ops
                } else {
                    &stage.streaming_ops
                };
                let live_widths = compute_stage_vec_widths(
                    elem_ops,
                    total_buffers,
                    &self.semantic.declared_elems,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                let compiled_widths = &self.program_spec.barriers[k].elem_buf_vec_widths;
                for (b, (&live, &compiled)) in live_widths.iter().zip(compiled_widths).enumerate() {
                    if live < compiled {
                        return Err(format!(
                            "prepared composed reduce: barrier {k} buffer {b} live vector width {live} < compiled {compiled}"
                        ));
                    }
                }
            }
            if let Some(final_spec) = &self.program_spec.final_stage {
                let ops = if self.is_held {
                    &self.semantic.retention.final_held_ops
                } else {
                    &self.semantic.retention.final_streaming_ops
                };
                let live_widths = compute_stage_vec_widths(
                    ops,
                    total_buffers,
                    &self.semantic.declared_elems,
                    buf_aligns,
                    reduction_slot,
                    runtime_scalars,
                    lane_count,
                );
                for (b, (&live, &compiled)) in live_widths
                    .iter()
                    .zip(&final_spec.buf_vec_widths)
                    .enumerate()
                {
                    if live < compiled {
                        return Err(format!(
                            "prepared composed reduce: final stage buffer {b} live vector width {live} < compiled {compiled}"
                        ));
                    }
                }
            }
        } else {
            for (i, ((_, _, len), &min_len)) in
                buffers.iter().zip(&self.min_buffer_lens).enumerate()
            {
                if *len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
        }

        let mut seq = SequenceArg::<RecordedBuffer>::new();
        for &(desc_idx, elem, writable) in &self.active_buffers {
            let (handle, _, len) = &buffers[desc_idx];
            // SAFETY: caller guarantees `handle` covers `*len` elements of `elem`.
            let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
            seq.push((arg, elem, writable));
        }
        let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
        let arg = RecordedProgramArgLaunch::new(seq, runtime_seq, Arc::clone(&self.program_spec));

        // SAFETY: `arg` preserves the exact frozen `ProgramSpec`, active buffer
        // order/dtypes/writability, scalar count, alignment requirements, and
        // live vectorization widths validated above.
        unsafe { self.launcher.launch_with_rows(client, rows, arg) }.map_err(|e| format!("{e}"))
    }
}

/// Prepares a reusable [`PreparedComposedReduce`] for `body` over `candidate`,
/// initial `buffers`, `buf_aligns`, and `runtime_scalars`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_with_aligns(
    client: &Client,
    candidate: &ComposeCandidate,
    body: &ComposedBody,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    buf_aligns: &[usize],
    runtime_scalars: &[i64],
    static_sizes: bool,
) -> Result<PreparedComposedReduce, String> {
    body.validate_runtime_extents(runtime_scalars)?;
    let min_buffer_lens = eval_buffer_min_lens(&body.semantic.buffer_spans, runtime_scalars)?;
    for (i, ((_, _, len), &min_len)) in buffers.iter().zip(&min_buffer_lens).enumerate() {
        if *len < min_len {
            return Err(format!(
                "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
            ));
        }
    }
    let problem = body.problem();
    let expected_rows = problem.row_count();
    let expected_reduced_extent = problem.reduced_extent();

    let mut captured: Option<(Arc<ProgramSpec>, bool)> = None;
    let mut run_prepare = || {
        candidate.prepare_launch::<RecordedComposeProgram>(client, &problem, |prep| {
            let is_held = prep.is_held();
            let lane_count = prep.lane_count();
            let active_bufs = if is_held {
                &body.held_buffers
            } else {
                &body.streaming_buffers
            };
            let mut seq = SequenceArg::<RecordedBuffer>::new();
            for &(desc_idx, writable) in active_bufs {
                let (handle, elem, len) = &buffers[desc_idx];
                // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
                seq.push((arg, *elem, writable));
            }
            let spec = Arc::new(build_program_spec(
                &body.semantic,
                is_held,
                lane_count,
                buf_aligns,
                runtime_scalars,
            ));
            captured = Some((Arc::clone(&spec), is_held));
            let runtime_seq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
            RecordedProgramArgLaunch::new(seq, runtime_seq, spec)
        })
    };
    let launcher = if static_sizes {
        cubecl::with_static_sizes(run_prepare)
    } else {
        run_prepare()
    }
    .map_err(|e| format!("{e}"))?;

    let (program_spec, is_held) =
        captured.ok_or_else(|| "composed prepare did not capture ProgramSpec".to_string())?;
    let active_raw = if is_held {
        &body.held_buffers
    } else {
        &body.streaming_buffers
    };
    let active_buffers: Vec<(usize, ElemType, bool)> = active_raw
        .iter()
        .map(|&(desc_idx, writable)| (desc_idx, body.declared_elems[desc_idx], writable))
        .collect();
    let required_buf_aligns = required_buf_aligns(&body.semantic, &program_spec, active_raw);
    let index_scalar_values: Vec<(usize, i64)> = body
        .semantic
        .index_scalar_slots
        .iter()
        .filter_map(|&slot| runtime_scalars.get(slot).map(|&v| (slot, v)))
        .collect();

    Ok(PreparedComposedReduce {
        launcher,
        semantic: Arc::clone(&body.semantic),
        program_spec,
        active_buffers,
        required_buf_aligns,
        min_buffer_lens,
        index_scalar_values,
        static_sizes,
        expected_rows,
        expected_reduced_extent,
        is_held,
    })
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
            load_hint(&f32_body.retention.barriers[0].held_ops, "x_raw"),
            (false, true)
        );
        assert_eq!(
            load_hint(&f32_body.retention.barriers[0].streaming_ops, "x_raw"),
            (true, false)
        );
        assert_eq!(
            load_hint(&f32_body.retention.final_held_ops, "w_raw"),
            (true, false)
        );
        assert_eq!(
            load_hint(&f32_body.retention.final_streaming_ops, "x_raw"),
            (false, true)
        );
        assert_eq!(
            load_hint(&f32_body.retention.final_streaming_ops, "w_raw"),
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
        // HeldRow final stage reloads only L1 outer-broadcast `w` (buffer 1) and writes `dx` (buffer 4).
        assert_eq!(
            referenced_buffers_across([bf16_dx.retention.final_held_ops.as_slice()]),
            vec![(1, false), (4, true)]
        );
        // Streaming final stage reloads dy(0), w(1), x(2) and writes dx(4).
        assert_eq!(
            referenced_buffers_across([bf16_dx.retention.final_streaming_ops.as_slice()]).len(),
            4
        );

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
        assert!(
            referenced_buffers_across([rc.retention.barriers[0].outer_ops.as_slice()]).is_empty()
        );

        let l2 = ComposedBody::new(&l2_norm_desc(16, 1024), &layout_2d(16, 1024)).expect("l2_norm");
        assert_eq!(l2.retention.retained_slots.len(), 1);
        assert_eq!(l2.retention.outer_live_words, 1);
        assert!(
            referenced_buffers_across([l2.retention.barriers[0].outer_ops.as_slice()]).is_empty()
        );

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
    fn analyzes_softmax_layernorm_dead_slot_reuse_and_refuses_unsupported() {
        // Softmax (K = 2): x lives [0, 1], e lives [1, 2] -> dead-slot reuse into 1 f32 slot (4 B/elem)!
        let sm_desc = softmax_desc(8, 256);
        let sm = ComposedBody::new(&sm_desc, &layout_2d(8, 256)).expect("softmax");
        assert_eq!(sm.dag.barrier_count, 2);
        assert_eq!(sm.retention.physical_held_slots.len(), 1);
        assert_eq!(sm.retention.live_bytes_per_elem, 4);
        assert_eq!(sm.retention.retained_slots.len(), 2);
        assert_eq!(sm.retention.retained_slots[0].slot_idx, 0);
        assert_eq!(sm.retention.retained_slots[1].slot_idx, 0);
        assert!(sm.retention.has_final_element_stage);
        assert!(sm.retention.streaming_recompute_ops_per_elem >= 4);
        // `LiveValue.defining_ops` stays strictly inside its producer stage (no crossed reductions).
        let sm_ops = sm_desc["ops"].as_array().unwrap();
        for lv in sm.dag.element_live.iter().chain(sm.dag.outer_live.iter()) {
            assert!(
                lv.defining_ops
                    .iter()
                    .all(|&i| sm_ops[i]["op"].as_str() != Some("reduction")),
                "LiveValue {} defining_ops crossed a reduction barrier",
                lv.id
            );
        }

        // LayerNorm (K = 2): x lives [0, 1], d = x - mean lives [1, 2] -> dead-slot reuse (4 B/elem)!
        let ln = ComposedBody::new(&layernorm_desc(8, 256), &layout_2d(8, 256)).expect("layernorm");
        assert_eq!(ln.dag.barrier_count, 2);
        assert_eq!(ln.retention.physical_held_slots.len(), 1);
        assert_eq!(ln.retention.live_bytes_per_elem, 4);

        // Pure outer-only reduction (0 reduction-scope stores) is now admitted with write_bytes = 0.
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
        let oo = ComposedBody::new(&outer_only, &layout_2d(8, 64)).expect("outer_only");
        assert!(!oo.retention.has_final_element_stage);
        assert_eq!(oo.write_bytes_per_elem, 0);
        assert_eq!(oo.retention.live_bytes_per_elem, 0);

        // Non-contiguous reduction stride refused with named error.
        let strided = json!({
            "outer": {"dims": [8], "strides": [1]},
            "reduction": {"dims": [64], "strides": [8]}
        });
        let strided_err = ComposedBody::new(&outer_only, &strided)
            .unwrap_err()
            .to_string();
        assert!(
            strided_err.contains("non-contiguous reduction layout"),
            "unexpected strided error: {strided_err}"
        );

        // Coupled welford_reduce and argmax are admitted, while unsupported reduction types
        // and malformed Welford/arg descriptors are refused with named errors.
        let mut welford = row_center_desc(8, 64);
        welford["ops"][1]["reduction_type"] = json!("welford_reduce");
        assert!(ComposedBody::new(&welford, &layout_2d(8, 64)).is_ok());

        let mut argmax_bad = row_center_desc(8, 64);
        argmax_bad["ops"][1]["reduction_type"] = json!("argmax");
        assert!(ComposedBody::new(&argmax_bad, &layout_2d(8, 64)).is_err());

        let mut bad_rt = row_center_desc(8, 64);
        bad_rt["ops"][1]["reduction_type"] = json!("online_softmax_reduce");
        let bad_rt_err = ComposedBody::new(&bad_rt, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            bad_rt_err.contains("unsupported reduction"),
            "unexpected unsupported reduction error: {bad_rt_err}"
        );

        let mut bad_combine = row_center_desc(8, 64);
        bad_combine["ops"][1]["reduction_type"] = json!("welford_combine");
        let bad_combine_err = ComposedBody::new(&bad_combine, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            bad_combine_err.contains("takes 3 operand(s), got 1"),
            "unexpected bad welford_combine error: {bad_combine_err}"
        );

        let mut bad_comp = row_center_desc(8, 64);
        bad_comp["ops"][1]["reduction_type"] = json!("welford_reduce");
        bad_comp["ops"].as_array_mut().unwrap().insert(
            2,
            json!({
                "id": "bad_c",
                "op": "reduction_component",
                "args": ["s"],
                "index": 3,
                "dtype": "float32",
                "semantic_dtype": "float32"
            }),
        );
        let bad_comp_err = ComposedBody::new(&bad_comp, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            bad_comp_err.contains("has no component 3"),
            "unexpected bad reduction_component error: {bad_comp_err}"
        );

        let mut int_welford = row_center_desc(8, 64);
        int_welford["ops"][1]["reduction_type"] = json!("welford_reduce");
        int_welford["ops"][1]["accumulator_dtype"] = json!("int32");
        int_welford["ops"][1]["dtype"] = json!("int32");
        let int_welford_err = ComposedBody::new(&int_welford, &layout_2d(8, 64))
            .unwrap_err()
            .to_string();
        assert!(
            int_welford_err.contains("floating-point") || int_welford_err.contains("int32"),
            "unexpected int welford error: {int_welford_err}"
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

    fn test_cuda_client() -> Client {
        assert_eq!(crate::bridge_init(0), 0);
        crate::device(0).expect("bridged device 0").client.clone()
    }

    #[test]
    fn gpu_launches_rmsnorm_fwd_dx_row_center_and_l2_held_and_streaming() {
        use cubek_std::Hardware;

        let client = test_cuda_client();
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
        use cubek_std::Hardware;

        let client = test_cuda_client();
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
        use cubek_std::Hardware;

        let client = test_cuda_client();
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
        // HeldRow final stage must NOT reload buffer 0!
        assert_eq!(
            referenced_buffers_across([body_1d_rc.retention.final_held_ops.as_slice()]),
            vec![(1, true)]
        );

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
        use cubek_std::Hardware;

        let client = test_cuda_client();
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

    fn load_captured_fixtures() -> serde_json::Map<String, Value> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testing/data/multi_reduction_fixtures.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let root: Value = serde_json::from_str(&text).expect("parse multi_reduction_fixtures.json");
        root["fixtures"]
            .as_object()
            .expect("fixtures object")
            .clone()
    }

    fn first_fixture_layout(fx: &Value) -> Value {
        let layouts = fx["layouts"].as_object().expect("fixture layouts");
        let (_, first) = layouts.iter().next().expect("at least one layout");
        json!({
            "outer": first["outer"],
            "reduction": first["reduction"],
        })
    }

    #[test]
    fn analyzes_all_captured_multi_reduction_fixtures() {
        let fixtures = load_captured_fixtures();
        assert_eq!(fixtures.len(), 22, "expected 22 captured fixtures");

        for (name, fx) in &fixtures {
            let desc = &fx["descriptor"];
            let layout = first_fixture_layout(fx);
            let expect_admit = fx["expected_admitted_m2b"].as_bool().unwrap();
            let res = ComposedBody::new(desc, &layout);
            if expect_admit {
                let body = res.unwrap_or_else(|e| panic!("fixture {name} should be admitted: {e}"));
                let expected_barriers: Vec<Vec<String>> = fx["expected_barriers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| {
                        b.as_array()
                            .unwrap()
                            .iter()
                            .map(|s| s.as_str().unwrap().to_string())
                            .collect()
                    })
                    .collect();
                let got_barriers: Vec<Vec<String>> = body
                    .dag
                    .barriers
                    .iter()
                    .map(|b| b.iter().map(|r| r.reduction_type.clone()).collect())
                    .collect();
                assert_eq!(
                    got_barriers, expected_barriers,
                    "fixture {name} barrier structure mismatch"
                );
                let expect_has_final = fx["expected_store_scopes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|s| s.as_str() == Some("reduction"));
                assert_eq!(
                    body.retention.has_final_element_stage, expect_has_final,
                    "fixture {name} final-stage mismatch"
                );
                if !expect_has_final {
                    assert_eq!(
                        body.write_bytes_per_elem, 0,
                        "outer-only fixture {name} must report 0 write bytes"
                    );
                }
            } else {
                let err = res
                    .expect_err(&format!("fixture {name} should be refused"))
                    .to_string();
                match name.as_str() {
                    "layernorm_bwd_k1_strided" => assert!(
                        err.contains("non-contiguous reduction layout"),
                        "unexpected refusal for {name}: {err}"
                    ),
                    "group_norm_masked_stage0" => {
                        assert!(
                            err.contains("layout missing") || err.contains("masked"),
                            "unexpected refusal for {name}: {err}"
                        );
                        let sem_err = ComposedSemantic::new(desc, true)
                            .expect_err("masked descriptor must also fail semantic analysis")
                            .to_string();
                        assert!(
                            sem_err.contains("masked"),
                            "unexpected semantic refusal for {name}: {sem_err}"
                        );
                    }
                    other => panic!("unexpected negative fixture {other}: {err}"),
                }
            }
        }

        // Verify dead-slot reuse on captured Softmax (f32: 1 slot = 4 B, bf16: narrowed x_raw bf16 + e f32 = 6 B)
        // and LayerNorm (1 slot = 4 B, and `div_rn` mean broadcast directly without peeling!).
        let sm_f32 = ComposedBody::new(
            &fixtures["softmax_fwd"]["descriptor"],
            &first_fixture_layout(&fixtures["softmax_fwd"]),
        )
        .unwrap();
        assert_eq!(sm_f32.retention.physical_held_slots.len(), 1);
        assert_eq!(sm_f32.retention.live_bytes_per_elem, 4);

        let sm_bf16 = ComposedBody::new(
            &fixtures["softmax_fwd_bf16"]["descriptor"],
            &first_fixture_layout(&fixtures["softmax_fwd_bf16"]),
        )
        .unwrap();
        assert_eq!(sm_bf16.retention.retained_slots[0].id, "tmp0");
        assert_eq!(
            sm_bf16.retention.retained_slots[0].elem,
            ElemType::Float(FloatKind::BF16)
        );
        assert_eq!(sm_bf16.retention.live_bytes_per_elem, 6);

        let ln_fwd = ComposedBody::new(
            &fixtures["layernorm_fwd"]["descriptor"],
            &first_fixture_layout(&fixtures["layernorm_fwd"]),
        )
        .unwrap();
        assert_eq!(ln_fwd.retention.physical_held_slots.len(), 1);
        assert_eq!(ln_fwd.retention.live_bytes_per_elem, 4);
        // `tmp4 = div_rn(tmp1, tmp3)` MUST NOT be peeled into `tmp1`!
        assert_eq!(ln_fwd.retention.outer_live_slots[0].id, "tmp4");
    }

    #[test]
    fn gpu_launches_captured_multi_reduction_vertical_slice() {
        use cubek_std::Hardware;

        let fixtures = load_captured_fixtures();
        let client = test_cuda_client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        let cube_pair = |prob: &ComposeRoutineProblem, label: &str| {
            let held = candidates
                .iter()
                .find(|c| c.name().starts_with("cube-held") && c.try_prepare_problem(prob).is_ok())
                .unwrap_or_else(|| panic!("missing cube-held for {label}"));
            let stream = candidates
                .iter()
                .find(|c| {
                    c.name().starts_with("cube-streaming") && c.try_prepare_problem(prob).is_ok()
                })
                .unwrap_or_else(|| panic!("missing cube-streaming for {label}"));
            [held, stream]
        };

        // 1. softmax_fwd (K = 2 dependent, dead-slot reuse, f32[64, 512])
        {
            let fx = &fixtures["softmax_fwd"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.25)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "softmax_fwd") {
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    for c in 0..cols {
                        let expected = exps[c] / s;
                        assert!(
                            (y[r * cols + c] as f64 - expected).abs() < 1e-6,
                            "{} softmax_fwd[{r},{c}]: got {} ref {expected}",
                            cand.name(),
                            y[r * cols + c]
                        );
                    }
                }
            }
        }

        // 2. softmax_fwd_bf16 (K = 2, narrowed bf16 + f32 exp slot)
        {
            let fx = &fixtures["softmax_fwd_bf16"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let x_bf16: Vec<u16> = (0..rows * cols)
                .map(|i| f32_to_bf16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.25))
                .collect();
            let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
            for cand in cube_pair(&body.problem(), "softmax_fwd_bf16") {
                let y_h = client.empty(rows * cols * 2);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                    (y_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let y = u16::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in 0..rows {
                    let vals: Vec<f64> = (0..cols)
                        .map(|c| bf16_to_f32(x_bf16[r * cols + c]) as f64)
                        .collect();
                    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = vals.iter().map(|&v| (v - m).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    for c in 0..cols {
                        let expected = exps[c] / s;
                        let got = bf16_to_f32(y[r * cols + c]) as f64;
                        assert!(
                            (got - expected).abs() < 1e-2,
                            "{} softmax_fwd_bf16[{r},{c}]: got {got} ref {expected}",
                            cand.name()
                        );
                    }
                }
            }
        }

        // 3. log_softmax_fwd (K = 2 with generic `log` op)
        {
            let fx = &fixtures["log_softmax_fwd"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 11 + 7) % 31) as f32 - 15.0) * 0.2)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "log_softmax_fwd") {
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let s: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
                    let lse = m + s.ln();
                    for c in 0..cols {
                        let expected = (row[c] as f64) - lse;
                        assert!(
                            (y[r * cols + c] as f64 - expected).abs() < 1e-5,
                            "{} log_softmax_fwd[{r},{c}]: got {} ref {expected}",
                            cand.name(),
                            y[r * cols + c]
                        );
                    }
                }
            }
        }

        // 4. logsumexp (K = 2 outer-only, cross-barrier outer reuse + ±inf edge rows)
        {
            let fx = &fixtures["logsumexp"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.25)
                .collect();
            // Row 0: all -inf -> logsumexp = -inf; Row 1: contains +inf -> +inf.
            x[..cols].fill(f32::NEG_INFINITY);
            x[cols + 17] = f32::INFINITY;
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "logsumexp") {
                let y_h = client.empty(rows * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                assert_eq!(
                    y[0],
                    f32::NEG_INFINITY,
                    "{} logsumexp -inf row",
                    cand.name()
                );
                assert_eq!(y[1], f32::INFINITY, "{} logsumexp +inf row", cand.name());
                for r in 2..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let s: f64 = row.iter().map(|&v| ((v as f64) - m).exp()).sum();
                    let expected = m + s.ln();
                    assert!(
                        (y[r] as f64 - expected).abs() < 1e-5,
                        "{} logsumexp[{r}]: got {} ref {expected}",
                        cand.name(),
                        y[r]
                    );
                }
            }
        }

        // 5. layernorm_fwd (K = 2, dual-scope outer + reduction stores, `div_rn` zero-var constant row!)
        {
            let fx = &fixtures["layernorm_fwd"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let prob = body.problem();
            let (rows, cols) = (prob.row_count(), prob.reduced_extent());
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.25)
                .collect();
            // Constant non-power-of-two row (0.3) tests `div_rn` zero-variance preservation!
            x[..cols].fill(0.3f32);
            let w: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 7) as f32 * 0.1).collect();
            let b: Vec<f32> = (0..cols).map(|c| -0.2 + (c % 5) as f32 * 0.05).collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let w_h = client.create_from_slice(f32::as_bytes(&w));
            let b_h = client.create_from_slice(f32::as_bytes(&b));
            for cand in cube_pair(&prob, "layernorm_fwd") {
                let mean_h = client.empty(rows * 4);
                let rstd_h = client.empty(rows * 4);
                let out_h = client.empty(rows * cols * 4);
                // Buffers in fixture: 0=x, 1=weight, 2=bias, 3=mean, 4=rstd, 5=out
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                    (b_h.clone(), ElemType::Float(FloatKind::F32), cols),
                    (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (out_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
                let rstd = f32::from_bytes(&client.read_one(rstd_h).unwrap()).to_vec();
                let out = f32::from_bytes(&client.read_one(out_h).unwrap()).to_vec();
                // Row 0 is constant 0.3 -> exact mean = 0.3, exact var = 0 -> rstd = 1/sqrt(1e-5)!
                assert_eq!(
                    mean[0],
                    0.3f32,
                    "{} layernorm_fwd const row mean",
                    cand.name()
                );
                let expected_const_rstd = 1.0f64 / (1e-5f64).sqrt();
                assert!(
                    (rstd[0] as f64 - expected_const_rstd).abs() < 1e-2,
                    "{} layernorm_fwd const row rstd: got {} ref {expected_const_rstd}",
                    cand.name(),
                    rstd[0]
                );
                for r in [0usize, 1, 17, rows / 2, rows - 1] {
                    let row = &x[r * cols..(r + 1) * cols];
                    let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                    let v: f64 =
                        row.iter().map(|&u| (u as f64 - m).powi(2)).sum::<f64>() / cols as f64;
                    let rs = 1.0 / (v + 1e-5).sqrt();
                    assert!((mean[r] as f64 - m).abs() < 1e-5);
                    assert!((rstd[r] as f64 - rs).abs() < 1e-3);
                    for c in [0, 17, cols / 2, cols - 1] {
                        let expected = ((row[c] as f64) - m) * rs * (w[c] as f64) + (b[c] as f64);
                        assert!(
                            (out[r * cols + c] as f64 - expected).abs() < 1e-4,
                            "{} layernorm_fwd[{r},{c}]: got {} ref {expected}",
                            cand.name(),
                            out[r * cols + c]
                        );
                    }
                }
            }
        }

        // 6. layernorm_bwd_dx (K = 1, M = 2 parallel sums)
        {
            let fx = &fixtures["layernorm_bwd_dx"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let prob = body.problem();
            let (rows, cols) = (prob.row_count(), prob.reduced_extent());
            let dy: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7 + 2) % 13) as f32 - 6.0) * 0.25)
                .collect();
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
                .collect();
            let w: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 9) as f32 * 0.1).collect();
            let mean: Vec<f32> = (0..rows).map(|r| (r % 5) as f32 * 0.1 - 0.2).collect();
            let rstd: Vec<f32> = (0..rows).map(|r| 0.8 + (r % 4) as f32 * 0.1).collect();
            let dy_h = client.create_from_slice(f32::as_bytes(&dy));
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let w_h = client.create_from_slice(f32::as_bytes(&w));
            let mean_h = client.create_from_slice(f32::as_bytes(&mean));
            let rstd_h = client.create_from_slice(f32::as_bytes(&rstd));
            // Inspect descriptor buffer order: 0=dy, 1=w, 2=x, 3=mean, 4=rstd, 5=dx
            // Verify sizes match fixture descriptor before launching.
            let desc_bufs = fx["descriptor"]["buffers"].as_array().unwrap();
            let buf_lens: Vec<usize> = desc_bufs
                .iter()
                .map(|b| {
                    b["size"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|d| d["value"].as_u64().unwrap() as usize)
                        .product()
                })
                .collect();
            assert_eq!(
                buf_lens,
                vec![rows * cols, cols, rows * cols, rows, rows, rows * cols]
            );
            for cand in cube_pair(&prob, "layernorm_bwd_dx") {
                let dx_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (dy_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (rstd_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (dx_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let dx = f32::from_bytes(&client.read_one(dx_h).unwrap()).to_vec();
                for r in [0usize, 1, 17, rows / 2, rows - 1] {
                    let mut s1 = 0.0f64;
                    let mut s2 = 0.0f64;
                    for (c, &w_c) in w.iter().enumerate().take(cols) {
                        let idx = r * cols + c;
                        let dyw = (dy[idx] as f64) * (w_c as f64);
                        let xhat = ((x[idx] as f64) - (mean[r] as f64)) * (rstd[r] as f64);
                        s1 += dyw;
                        s2 += dyw * xhat;
                    }
                    let scale = (rstd[r] as f64) / (cols as f64);
                    for c in [0, 31, cols / 2, cols - 1] {
                        let idx = r * cols + c;
                        let dyw = (dy[idx] as f64) * (w[c] as f64);
                        let xhat = ((x[idx] as f64) - (mean[r] as f64)) * (rstd[r] as f64);
                        let expected = scale * (dyw * (cols as f64) - s1 - xhat * s2);
                        assert!(
                            (dx[idx] as f64 - expected).abs() < 1e-4,
                            "{} layernorm_bwd_dx[{r},{c}]: got {} ref {expected}",
                            cand.name(),
                            dx[idx]
                        );
                    }
                }
            }
        }

        // 7. minmax_norm (K = 1, M = 2 parallel Min + Max, including NaN propagation row!)
        {
            let fx = &fixtures["minmax_norm"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 9 + 1) % 21) as f32 - 10.0) * 0.5)
                .collect();
            x[cols + 73] = f32::NAN;
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "minmax_norm") {
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                // Row 1 had a NaN -> every output element in row 1 must be NaN!
                for c in [0, 73, cols - 1] {
                    assert!(
                        y[cols + c].is_nan(),
                        "{} minmax_norm NaN row[{c}] expected NaN, got {}",
                        cand.name(),
                        y[cols + c]
                    );
                }
                for r in [0usize, 2, 15, rows - 1] {
                    let row = &x[r * cols..(r + 1) * cols];
                    let mn = row.iter().copied().fold(f32::INFINITY, f32::min) as f64;
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    for c in [0, 17, cols - 1] {
                        let expected = ((row[c] as f64) - mn) / (mx - mn + 1e-6);
                        assert!(
                            (y[r * cols + c] as f64 - expected).abs() < 1e-5,
                            "{} minmax_norm[{r},{c}]: got {} ref {expected}",
                            cand.name(),
                            y[r * cols + c]
                        );
                    }
                }
            }
        }

        // 8. cosine_sim (K = 2, M = [2, 1], outer-only!)
        {
            let fx = &fixtures["cosine_sim"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let a: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 5 + 3) % 17) as f32 - 8.0) * 0.25)
                .collect();
            let b: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 11 + 1) % 19) as f32 - 9.0) * 0.25)
                .collect();
            let a_h = client.create_from_slice(f32::as_bytes(&a));
            let b_h = client.create_from_slice(f32::as_bytes(&b));
            for cand in cube_pair(&body.problem(), "cosine_sim") {
                let out_h = client.empty(rows * 4);
                let bufs = vec![
                    (a_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (b_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (out_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let out = f32::from_bytes(&client.read_one(out_h).unwrap()).to_vec();
                for r in 0..rows {
                    let na = a[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&v| (v as f64).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-8);
                    let nb = b[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&v| (v as f64).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        .max(1e-8);
                    let expected: f64 = (0..cols)
                        .map(|c| (a[r * cols + c] as f64 / na) * (b[r * cols + c] as f64 / nb))
                        .sum();
                    assert!(
                        (out[r] as f64 - expected).abs() < 1e-5,
                        "{} cosine_sim[{r}]: got {} ref {expected}",
                        cand.name(),
                        out[r]
                    );
                }
            }
        }

        // 9. two_sum_stats (K = 1, M = 2, outer-only, 0 held bytes!)
        {
            let fx = &fixtures["two_sum_stats"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 3 + 1) % 15) as f32 - 7.0) * 0.25)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "two_sum_stats") {
                let s1_h = client.empty(rows * 4);
                let s2_h = client.empty(rows * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (s1_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (s2_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let s1 = f32::from_bytes(&client.read_one(s1_h).unwrap()).to_vec();
                let s2 = f32::from_bytes(&client.read_one(s2_h).unwrap()).to_vec();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let ref1: f64 = row.iter().map(|&v| v as f64).sum();
                    let ref2: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum();
                    assert!((s1[r] as f64 - ref1).abs() < 1e-4);
                    assert!((s2[r] as f64 - ref2).abs() < 1e-3);
                }
            }
        }

        // 10. var_mean (K = 2, outer-only, `div_rn` zero-variance constant row!)
        {
            let fx = &fixtures["var_mean"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 512usize);
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 13 + 7) % 25) as f32 - 12.0) * 0.25)
                .collect();
            x[..cols].fill(0.7f32);
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "var_mean") {
                let mean_h = client.empty(rows * 4);
                let var_h = client.empty(rows * 4);
                // Inductor var_mean buffer order: 0=x, 1=mean, 2=var
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (var_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
                let var = f32::from_bytes(&client.read_one(var_h).unwrap()).to_vec();
                assert_eq!(mean[0], 0.7f32, "{} var_mean const row mean", cand.name());
                assert_eq!(
                    var[0],
                    0.0f32,
                    "{} var_mean const row exact zero var",
                    cand.name()
                );
                for r in 1..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                    let v: f64 =
                        row.iter().map(|&u| (u as f64 - m).powi(2)).sum::<f64>() / cols as f64;
                    assert!((mean[r] as f64 - m).abs() < 1e-5);
                    assert!((var[r] as f64 - v).abs() < 1e-4);
                }
            }
        }

        // 11. Non-power-of-two D = 300 `div_rn` zero-variance constant row (discriminative against
        //     `mul(sum, 1/300.0)` rounding drift where `(0.3f32 * 300.0f32) * (1.0f32 / 300.0f32) != 0.3f32`!).
        {
            let (rows, cols) = (8usize, 300usize);
            let div_rn_desc = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "float32", "read"),
                    buf_1d(rows, "float32", "write"),
                    buf_1d(rows, "float32", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                    {"id": "s1", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"id": "n_c", "op": "constant", "args": [], "dtype": "float32", "semantic_dtype": "float32", "value": cols as f64},
                    {"id": "mean", "op": "div_rn", "args": ["s1", "n_c"], "dtype": "float32", "semantic_dtype": "float32"},
                    {"id": "d", "op": "sub", "args": ["x", "mean"], "dtype": "float32", "semantic_dtype": "float32"},
                    {"id": "d2", "op": "mul", "args": ["d", "d"], "dtype": "float32", "semantic_dtype": "float32"},
                    {"id": "s2", "op": "reduction", "reduction_type": "sum", "args": ["d2"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"op": "store", "buffer": 1, "args": ["mean"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"id": "var", "op": "truediv", "args": ["s2", "n_c"], "dtype": "float32", "semantic_dtype": "float32"},
                    {"op": "store", "buffer": 2, "args": ["var"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&div_rn_desc, &layout_2d(rows, cols)).unwrap();
            assert_eq!(body.retention.outer_live_slots[0].id, "mean");
            // Value 0.3f32 across D = 300: sum(300 * 0.3) = 90.0f32 exact; 90.0f32 / 300.0f32 == 0.3f32
            // under IEEE div_rn, whereas 90.0f32 * (1.0f32 / 300.0f32) != 0.3f32!
            let x = vec![0.3f32; rows * cols];
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            for cand in cube_pair(&body.problem(), "div_rn_d300") {
                let mean_h = client.empty(rows * 4);
                let var_h = client.empty(rows * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (mean_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (var_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
                let var = f32::from_bytes(&client.read_one(var_h).unwrap()).to_vec();
                for r in 0..rows {
                    assert_eq!(mean[r], 0.3f32, "{} div_rn D=300 mean[{r}]", cand.name());
                    assert_eq!(
                        var[r],
                        0.0f32,
                        "{} div_rn D=300 exact zero var[{r}]",
                        cand.name()
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_launches_welford_vertical_slice() {
        use cubek_std::Hardware;

        let fixtures = load_captured_fixtures();
        let client = test_cuda_client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        let cube_pair = |prob: &ComposeRoutineProblem, label: &str| {
            let held = candidates
                .iter()
                .find(|c| c.name().starts_with("cube-held") && c.try_prepare_problem(prob).is_ok())
                .unwrap_or_else(|| panic!("missing cube-held for {label}"));
            let stream = candidates
                .iter()
                .find(|c| {
                    c.name().starts_with("cube-streaming") && c.try_prepare_problem(prob).is_ok()
                })
                .unwrap_or_else(|| panic!("missing cube-streaming for {label}"));
            [held, stream]
        };

        // 1. layernorm_fwd_welford_train_f32 (64x1280, dual-scope mean/rstd/y + special rows)
        {
            let fx = &fixtures["layernorm_fwd_welford_train_f32"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, cols) = (64usize, 1280usize);
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| 100.0 + (((i * 19 + 7) % 31) as f32 - 15.0) * 0.25)
                .collect();
            let w: Vec<f32> = (0..cols)
                .map(|c| 0.5 + ((c * 11 + 3) % 17) as f32 * 0.1)
                .collect();
            let b: Vec<f32> = (0..cols)
                .map(|c| (((c * 7 + 5) % 13) as f32 - 6.0) * 0.1)
                .collect();
            // Special rows:
            // row 0: constant 0.375
            x[0..cols].fill(0.375);
            // row 1: huge constant 3e19
            x[cols..2 * cols].fill(3e19);
            // row 2..4: NaN at first, mid, last
            x[2 * cols] = f32::NAN;
            x[3 * cols + cols / 2] = f32::NAN;
            x[4 * cols + cols - 1] = f32::NAN;
            // row 5..6: +inf and -inf
            x[5 * cols + 17] = f32::INFINITY;
            x[6 * cols + 19] = f32::NEG_INFINITY;

            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let w_h = client.create_from_slice(f32::as_bytes(&w));
            let b_h = client.create_from_slice(f32::as_bytes(&b));
            for cand in cube_pair(&body.problem(), "layernorm_fwd_welford_train_f32") {
                let m_h = client.empty(rows * 4);
                let r_h = client.empty(rows * 4);
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (w_h.clone(), ElemType::Float(FloatKind::F32), cols),
                    (b_h.clone(), ElemType::Float(FloatKind::F32), cols),
                    (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (r_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let rstd = f32::from_bytes(&client.read_one(r_h).unwrap()).to_vec();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();

                // Constant row 0: exact mean, rstd == rsqrt(1e-5)
                assert_eq!(mean[0], 0.375, "{} const row mean", cand.name());
                let want_rstd0 = (1e-5f64).sqrt().recip() as f32;
                assert!((rstd[0] - want_rstd0).abs() / want_rstd0 < 1e-5);
                // Huge constant row 1: exact mean 3e19, exact m2 == 0 -> same rstd
                assert_eq!(mean[1], 3e19, "{} huge const row mean", cand.name());
                assert!((rstd[1] - want_rstd0).abs() / want_rstd0 < 1e-5);
                // NaN rows 2..4 -> both mean and rstd are NaN
                for r in 2..=4 {
                    assert!(
                        mean[r].is_nan() && rstd[r].is_nan(),
                        "{} nan row {r}: mean={} rstd={}",
                        cand.name(),
                        mean[r],
                        rstd[r]
                    );
                }
                // ±inf rows 5..6 -> never both finite
                for r in 5..=6 {
                    assert!(
                        !(mean[r].is_finite() && rstd[r].is_finite()),
                        "{} inf row {r}: mean={} rstd={}",
                        cand.name(),
                        mean[r],
                        rstd[r]
                    );
                }
                // Finite rows 7..rows: match fp64
                for r in 7..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let ref_m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                    let ref_v: f64 =
                        row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                    let ref_r = (ref_v + 1e-5).sqrt().recip();
                    assert!(
                        (mean[r] as f64 - ref_m).abs() < 1e-4,
                        "{} row {r}",
                        cand.name()
                    );
                    assert!(
                        (rstd[r] as f64 - ref_r).abs() < 1e-4,
                        "{} row {r}",
                        cand.name()
                    );
                    for c in [0usize, 1, cols / 2, cols - 1] {
                        let ref_y = (row[c] as f64 - ref_m) * ref_r * w[c] as f64 + b[c] as f64;
                        assert!(
                            (y[r * cols + c] as f64 - ref_y).abs() < 1e-3,
                            "{} y[{r},{c}] got {} want {ref_y}",
                            cand.name(),
                            y[r * cols + c]
                        );
                    }
                }
            }
        }

        // 2. var_mean_welford (300x4096, outer-only) & welford_plus_sum (300x4096, mixed sum + welford)
        {
            let (rows, cols) = (300usize, 4096usize);
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| 50.0 + (((i * 23 + 11) % 37) as f32 - 18.0) * 0.25)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));

            let fx_vm = &fixtures["var_mean_welford"];
            let body_vm =
                ComposedBody::new(&fx_vm["descriptor"], &first_fixture_layout(fx_vm)).unwrap();
            for cand in cube_pair(&body_vm.problem(), "var_mean_welford") {
                let m_h = client.empty(rows * 4);
                let v_h = client.empty(rows * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body_vm, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let var = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();
                for r in [0usize, 1, 149, 299] {
                    let row = &x[r * cols..(r + 1) * cols];
                    let ref_m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                    let ref_v: f64 =
                        row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                    assert!(
                        (mean[r] as f64 - ref_m).abs() < 1e-4,
                        "{} row {r}",
                        cand.name()
                    );
                    assert!(
                        (var[r] as f64 - ref_v).abs() < 1e-3,
                        "{} row {r}",
                        cand.name()
                    );
                }
            }

            let fx_mix = &fixtures["welford_plus_sum"];
            let body_mix =
                ComposedBody::new(&fx_mix["descriptor"], &first_fixture_layout(fx_mix)).unwrap();
            for cand in cube_pair(&body_mix.problem(), "welford_plus_sum") {
                let s_h = client.empty(rows * 4);
                let y_h = client.empty(rows * cols * 4);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                    (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (y_h.clone(), ElemType::Float(FloatKind::F32), rows * cols),
                ];
                launch(&client, cand, &body_mix, &bufs, &[]).unwrap();
                let sum = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
                let y = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in [0usize, 1, 149, 299] {
                    let row = &x[r * cols..(r + 1) * cols];
                    let ref_s: f64 = row.iter().map(|&v| v as f64).sum();
                    let ref_m = ref_s / cols as f64;
                    let ref_v: f64 =
                        row.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum::<f64>() / cols as f64;
                    assert!(
                        (sum[r] as f64 - ref_s).abs() / ref_s.abs().max(1.0) < 1e-5,
                        "{} sum[{r}] got {} want {ref_s}",
                        cand.name(),
                        sum[r]
                    );
                    let ref_y0 = (row[0] as f64 - ref_m) / (ref_v.sqrt() + 1e-5);
                    assert!(
                        (y[r * cols] as f64 - ref_y0).abs() < 1e-3,
                        "{} y[{r},0] got {} want {ref_y0}",
                        cand.name(),
                        y[r * cols]
                    );
                }
            }
        }

        // 3. Split welford_combine (var_mean_stage1, 8x37) with dirty zero-weight partials in both
        //    positions, singleton NaN partial (NaN, 0.0, 1.0), singleton +inf partial, constant row,
        //    and general finite partials!
        {
            let fx = &fixtures["var_mean_stage1"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let (rows, splits) = (8usize, 37usize);
            let mut pm = vec![0.0f32; rows * splits];
            let mut pq = vec![0.0f32; rows * splits];
            let mut pw = vec![0.0f32; rows * splits];

            // Row 0: normal split totaling 300000 with last split weight == 0 (dirty payload!)
            for s in 0..35 {
                pm[s] = 10.0 + (s as f32) * 0.5;
                pq[s] = 200.0 + (s as f32) * 3.0;
                pw[s] = 8571.0;
            }
            pm[35] = -5.0;
            pq[35] = 42.0;
            pw[35] = 300_000.0 - 35.0 * 8571.0;
            pm[36] = f32::NAN;
            pq[36] = f32::INFINITY;
            pw[36] = 0.0;

            // Row 1: dirty zero-weight lhs slots (0..10) + valid constant splits (10..37)
            for s in 0..10 {
                pm[splits + s] = 1e38;
                pq[splits + s] = f32::NAN;
                pw[splits + s] = 0.0;
            }
            for s in 10..37 {
                pm[splits + s] = 0.375;
                pq[splits + s] = 0.0;
                pw[splits + s] = 100.0;
            }

            // Row 2: singleton nonempty NaN partial (NaN, 0.0, 1.0) at split 5 + 36 empty splits
            //        -> MUST reconcile to NaN in BOTH mean and var!
            pm[2 * splits + 5] = f32::NAN;
            pq[2 * splits + 5] = 0.0;
            pw[2 * splits + 5] = 1.0;

            // Row 3: singleton +inf partial at split 0 + 36 dirty empty splits -> mean == +inf (NOT NaN!)
            pm[3 * splits] = f32::INFINITY;
            pq[3 * splits] = 0.0;
            pw[3 * splits] = 1.0;
            for s in 1..splits {
                pm[3 * splits + s] = f32::NAN;
                pq[3 * splits + s] = f32::NEG_INFINITY;
                pw[3 * splits + s] = 0.0;
            }

            // Rows 4..8: general finite splits
            for r in 4..rows {
                for s in 0..splits {
                    pm[r * splits + s] = ((r * 7 + s * 3) % 19) as f32 - 9.0;
                    pq[r * splits + s] = ((r + s) % 11) as f32 * 50.0;
                    pw[r * splits + s] = if s == splits - 1 {
                        300_000.0 - 36.0 * 8109.0
                    } else {
                        8109.0
                    };
                }
            }

            let pm_h = client.create_from_slice(f32::as_bytes(&pm));
            let pq_h = client.create_from_slice(f32::as_bytes(&pq));
            let pw_h = client.create_from_slice(f32::as_bytes(&pw));
            for cand in cube_pair(&body.problem(), "var_mean_stage1") {
                let m_h = client.empty(rows * 4);
                let v_h = client.empty(rows * 4);
                let bufs = vec![
                    (pm_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                    (pq_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                    (pw_h.clone(), ElemType::Float(FloatKind::F32), rows * splits),
                    (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let var = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();

                // Row 0: matches fp64 (ignoring dirty empty split 36)
                let w0: f64 = pw[0..36].iter().map(|&v| v as f64).sum();
                let m0: f64 = (0..36).map(|s| pw[s] as f64 * pm[s] as f64).sum::<f64>() / w0;
                let v0: f64 = ((0..36).map(|s| pq[s] as f64).sum::<f64>()
                    + (0..36)
                        .map(|s| pw[s] as f64 * (pm[s] as f64 - m0).powi(2))
                        .sum::<f64>())
                    / 300_000.0;
                assert!(
                    (mean[0] as f64 - m0).abs() < 1e-4,
                    "{} row 0 mean",
                    cand.name()
                );
                assert!(
                    (var[0] as f64 - v0).abs() < 1e-3,
                    "{} row 0 var",
                    cand.name()
                );

                // Row 1: exact constant 0.375, m2 == 0.0 -> var == 0.0
                assert_eq!(mean[1], 0.375, "{} row 1 const mean", cand.name());
                assert_eq!(var[1], 0.0, "{} row 1 const var", cand.name());

                // Row 2: singleton nonempty NaN partial -> BOTH mean and var are NaN!
                assert!(
                    mean[2].is_nan() && var[2].is_nan(),
                    "{} row 2 singleton NaN: mean={} var={}",
                    cand.name(),
                    mean[2],
                    var[2]
                );

                // Row 3: singleton +inf + 36 dirty empty -> mean == +inf (NOT NaN!)
                assert!(
                    mean[3].is_infinite() && mean[3].is_sign_positive() && var[3] == 0.0,
                    "{} row 3 singleton +inf: mean={} var={}",
                    cand.name(),
                    mean[3],
                    var[3]
                );

                // Rows 4..8: match fp64
                for r in 4..rows {
                    let base = r * splits;
                    let wr: f64 = pw[base..base + splits].iter().map(|&v| v as f64).sum();
                    let mr: f64 = (0..splits)
                        .map(|s| pw[base + s] as f64 * pm[base + s] as f64)
                        .sum::<f64>()
                        / wr;
                    let vr: f64 = ((0..splits).map(|s| pq[base + s] as f64).sum::<f64>()
                        + (0..splits)
                            .map(|s| pw[base + s] as f64 * (pm[base + s] as f64 - mr).powi(2))
                            .sum::<f64>())
                        / 300_000.0;
                    assert!(
                        (mean[r] as f64 - mr).abs() < 1e-4,
                        "{} row {r}",
                        cand.name()
                    );
                    assert!((var[r] as f64 - vr).abs() < 1e-3, "{} row {r}", cand.name());
                }
            }
        }
    }

    #[test]
    fn gpu_launches_welford_all_topologies_and_split_stages() {
        use cubek_std::Hardware;

        let fixtures = load_captured_fixtures();
        let client = test_cuda_client();
        let hw = Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // 1. layernorm_fwd_welford_train_bf16 (64x1280 bf16, dual-scope stores, select_by_rule).
        {
            let fx = &fixtures["layernorm_fwd_welford_train_bf16"];
            let body = ComposedBody::new(&fx["descriptor"], &first_fixture_layout(fx)).unwrap();
            let prob = body.problem();
            let (rows, cols) = (64usize, 1280usize);
            let mut x_f32: Vec<f32> = (0..rows * cols)
                .map(|i| 12.0 + (((i * 17 + 5) % 29) as f32 - 14.0) * 0.25)
                .collect();
            x_f32[..cols].fill(0.5);
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16(v)).collect();
            let w_bf16: Vec<u16> = (0..cols)
                .map(|c| f32_to_bf16(0.5 + (c % 7) as f32 * 0.125))
                .collect();
            let b_bf16: Vec<u16> = (0..cols)
                .map(|c| f32_to_bf16(((c % 5) as f32 - 2.0) * 0.125))
                .collect();
            let x_h = client.create_from_slice(u16::as_bytes(&x_bf16));
            let w_h = client.create_from_slice(u16::as_bytes(&w_bf16));
            let b_h = client.create_from_slice(u16::as_bytes(&b_bf16));

            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let stream = candidates
                .iter()
                .find(|c| {
                    c.name().starts_with("cube-streaming") && c.try_prepare_problem(&prob).is_ok()
                })
                .unwrap();

            for cand in [sel, stream] {
                let m_h = client.empty(rows * 4);
                let r_h = client.empty(rows * 4);
                let y_h = client.empty(rows * cols * 2);
                let bufs = vec![
                    (x_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                    (w_h.clone(), ElemType::Float(FloatKind::BF16), cols),
                    (b_h.clone(), ElemType::Float(FloatKind::BF16), cols),
                    (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (r_h.clone(), ElemType::Float(FloatKind::F32), rows),
                    (y_h.clone(), ElemType::Float(FloatKind::BF16), rows * cols),
                ];
                launch(&client, cand, &body, &bufs, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
                let rstd = f32::from_bytes(&client.read_one(r_h).unwrap()).to_vec();
                let y: Vec<f32> = u16::from_bytes(&client.read_one(y_h).unwrap())
                    .iter()
                    .map(|&b| bf16_to_f32(b))
                    .collect();
                assert_eq!(mean[0], 0.5, "{} bf16 const mean", cand.name());
                let want_rstd0 = (1e-5f64).sqrt().recip();
                assert!((rstd[0] as f64 - want_rstd0).abs() / want_rstd0 < 1e-2);
                for r in [1usize, 17, rows - 1] {
                    let row: Vec<f64> = x_bf16[r * cols..(r + 1) * cols]
                        .iter()
                        .map(|&b| bf16_to_f32(b) as f64)
                        .collect();
                    let rm: f64 = row.iter().sum::<f64>() / cols as f64;
                    let rv: f64 = row.iter().map(|&v| (v - rm).powi(2)).sum::<f64>() / cols as f64;
                    let rr = (rv + 1e-5).sqrt().recip();
                    assert!(
                        (mean[r] as f64 - rm).abs() < 0.1,
                        "{} bf16 row {r}",
                        cand.name()
                    );
                    assert!(
                        (rstd[r] as f64 - rr).abs() < 0.05,
                        "{} bf16 row {r}",
                        cand.name()
                    );
                    let ry0 = (row[0] - rm) * rr * (bf16_to_f32(w_bf16[0]) as f64)
                        + (bf16_to_f32(b_bf16[0]) as f64);
                    assert!(
                        (y[r * cols] as f64 - ry0).abs() < 0.1,
                        "{} bf16 y[{r},0]",
                        cand.name()
                    );
                }
            }
        }

        // 2. End-to-end 2-stage unmasked GroupNorm: group_norm_stage0 (160x8192) -> group_norm_stage1 (32x5).
        {
            let fx0 = &fixtures["group_norm_stage0"];
            let body0 = ComposedBody::new(&fx0["descriptor"], &first_fixture_layout(fx0)).unwrap();
            let prob0 = body0.problem();
            let (rows0, cols0) = (160usize, 8192usize);
            let x: Vec<f32> = (0..rows0 * cols0)
                .map(|i| 5.0 + (((i * 29 + 13) % 41) as f32 - 20.0) * 0.125)
                .collect();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let pm_h = client.empty(rows0 * 4);
            let pq_h = client.empty(rows0 * 4);
            let pw_h = client.empty(rows0 * 4);
            let sel0_name = ComposeCandidate::select_by_rule(&hw, &prob0).unwrap();
            let sel0 = candidates.iter().find(|c| c.name() == sel0_name).unwrap();
            let bufs0 = vec![
                (x_h.clone(), ElemType::Float(FloatKind::F32), rows0 * cols0),
                (pm_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                (pq_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                (pw_h.clone(), ElemType::Float(FloatKind::F32), rows0),
            ];
            launch(&client, sel0, &body0, &bufs0, &[]).unwrap();

            // Stage 1: 32x5 welford_combine -> outputs (mean, m2) across select_by_rule AND every applicable topology!
            let fx1 = &fixtures["group_norm_stage1"];
            let body1 = ComposedBody::new(&fx1["descriptor"], &first_fixture_layout(fx1)).unwrap();
            let prob1 = body1.problem();
            let (groups, splits) = (32usize, 5usize);
            let sel1_name = ComposeCandidate::select_by_rule(&hw, &prob1).unwrap();
            let mut ran_prefixes: Vec<String> = Vec::new();
            for cand in &candidates {
                if cand.try_prepare_problem(&prob1).is_err() {
                    continue;
                }
                let mean_h = client.empty(groups * 4);
                let m2_h = client.empty(groups * 4);
                let bufs1 = vec![
                    (pm_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                    (pq_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                    (pw_h.clone(), ElemType::Float(FloatKind::F32), rows0),
                    (mean_h.clone(), ElemType::Float(FloatKind::F32), groups),
                    (m2_h.clone(), ElemType::Float(FloatKind::F32), groups),
                ];
                launch(&client, cand, &body1, &bufs1, &[]).unwrap();
                let mean = f32::from_bytes(&client.read_one(mean_h).unwrap()).to_vec();
                let m2 = f32::from_bytes(&client.read_one(m2_h).unwrap()).to_vec();
                let group_len = splits * cols0;
                for g in [0usize, 1, 15, groups - 1] {
                    let slice = &x[g * group_len..(g + 1) * group_len];
                    let ref_m: f64 =
                        slice.iter().map(|&v| v as f64).sum::<f64>() / group_len as f64;
                    let ref_q: f64 = slice.iter().map(|&v| (v as f64 - ref_m).powi(2)).sum();
                    assert!(
                        (mean[g] as f64 - ref_m).abs() < 1e-4,
                        "{} group_norm[{g}] mean got {} want {ref_m}",
                        cand.name(),
                        mean[g]
                    );
                    assert!(
                        (m2[g] as f64 - ref_q).abs() / ref_q.max(1.0) < 1e-4,
                        "{} group_norm[{g}] m2 got {} want {ref_q}",
                        cand.name(),
                        m2[g]
                    );
                }
                ran_prefixes.push(cand.name().to_string());
            }
            assert!(
                ran_prefixes.iter().any(|n| n == &sel1_name),
                "select_by_rule {sel1_name} did not run"
            );
            for prefix in [
                "unit-held",
                "unit-streaming",
                "cube-groups-held",
                "cube-groups-streaming",
                "plane-held",
                "plane-streaming",
                "cube-held",
                "cube-streaming",
            ] {
                assert!(
                    ran_prefixes.iter().any(|n| n.starts_with(prefix)),
                    "group_norm_stage1 (32x5) missing {prefix}; ran: {ran_prefixes:?}"
                );
            }
        }

        // 3. Short rows (D = 1, 5, 31, 33) via select_by_rule confirming Unit/CubeGroups/Plane
        //    topologies replay Welford descriptors cleanly through the bridge.
        for cols in [1usize, 5, 31, 33] {
            let rows = 32usize;
            let desc = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "float32", "read"),
                    buf_1d(rows, "float32", "write"),
                    buf_1d(rows, "float32", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                    {"id": "w", "op": "reduction", "reduction_type": "welford_reduce", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"id": "m", "op": "reduction_component", "args": ["w"], "index": 0, "dtype": "float32", "semantic_dtype": "float32"},
                    {"id": "q", "op": "reduction_component", "args": ["w"], "index": 1, "dtype": "float32", "semantic_dtype": "float32"},
                    {"op": "store", "buffer": 1, "args": ["m"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"op": "store", "buffer": 2, "args": ["q"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let mut x: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.25)
                .collect();
            x[0] = f32::NAN;
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let m_h = client.empty(rows * 4);
            let q_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h, ElemType::Float(FloatKind::F32), rows * cols),
                (m_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (q_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let mean = f32::from_bytes(&client.read_one(m_h).unwrap()).to_vec();
            let m2 = f32::from_bytes(&client.read_one(q_h).unwrap()).to_vec();
            assert!(
                mean[0].is_nan() && m2[0].is_nan(),
                "{sel_name} D={cols} NaN row: mean={} m2={}",
                mean[0],
                m2[0]
            );
            for r in 1..rows {
                let row = &x[r * cols..(r + 1) * cols];
                let rm: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
                let rq: f64 = row.iter().map(|&v| (v as f64 - rm).powi(2)).sum();
                assert!(
                    (mean[r] as f64 - rm).abs() < 1e-4,
                    "{sel_name} D={cols} row {r}"
                );
                assert!(
                    (m2[r] as f64 - rq).abs() < 1e-3,
                    "{sel_name} D={cols} row {r}"
                );
            }
        }
    }

    #[test]
    fn composed_float64_uniform_admitted_and_mixed_f32_f64_refused() {
        let rows = 8usize;
        let cols = 64usize;
        for rtype in ["sum", "max", "min"] {
            let desc = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "float64", "read"),
                    buf_1d(rows, "float64", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
                    {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
                    {"op": "store", "buffer": 1, "args": ["r"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            assert_eq!(body.accumulator_elem, ElemType::Float(FloatKind::F64));
            assert_eq!(body.storage_elem, ElemType::Float(FloatKind::F64));
        }

        // Uniform float64 Welford builds cleanly with F64 accumulator.
        let welf = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float64", "read"),
                buf_1d(rows, "float64", "write"),
                buf_1d(rows, "float64", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
                {"id": "w", "op": "reduction", "reduction_type": "welford_reduce", "args": ["x"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
                {"id": "m", "op": "reduction_component", "args": ["w"], "index": 0, "dtype": "float64", "semantic_dtype": "float64"},
                {"id": "q", "op": "reduction_component", "args": ["w"], "index": 1, "dtype": "float64", "semantic_dtype": "float64"},
                {"op": "store", "buffer": 1, "args": ["m"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 2, "args": ["q"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let wbody = ComposedBody::new(&welf, &layout_2d(rows, cols)).unwrap();
        assert_eq!(wbody.accumulator_elem, ElemType::Float(FloatKind::F64));

        // Mixed float32 + float64 accumulators in one composed kernel must be refused cleanly.
        let mixed = json!({
            "schema": 3,
            "index_dtype": "int64",
            "numel": {"op": "constant", "value": rows},
            "outer": {"op": "constant", "value": rows},
            "reduction_extent": {"op": "constant", "value": cols},
            "buffers": [
                buf_2d(rows, cols, "float32", "read"),
                buf_2d(rows, cols, "float64", "read"),
                buf_1d(rows, "float32", "write"),
                buf_1d(rows, "float64", "write"),
            ],
            "scalars": [],
            "ops": [
                {"id": "a", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                {"id": "b", "op": "load", "args": [], "buffer": 1, "dtype": "float64", "semantic_dtype": "float64", "index": idx_2d(cols)},
                {"id": "ra", "op": "reduction", "reduction_type": "sum", "args": ["a"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                {"id": "rb", "op": "reduction", "reduction_type": "sum", "args": ["b"], "dtype": "float64", "semantic_dtype": "float64", "source_dtype": "float64", "accumulator_dtype": "float64"},
                {"op": "store", "buffer": 2, "args": ["ra"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                {"op": "store", "buffer": 3, "args": ["rb"], "dtype": "float64", "semantic_dtype": "float64", "index": {"op": "linear"}, "iteration_scope": "outer"}
            ]
        });
        let err = ComposedBody::new(&mixed, &layout_2d(rows, cols))
            .unwrap_err()
            .to_string();
        assert!(err.contains("uniform accumulator dtype"), "{err}");
    }

    #[test]
    fn composed_integer_bool_prod_any_xor_gpu_and_mixed_refusals() {
        let client = test_cuda_client();
        let hw = cubek_std::Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        let make_simple = |rows: usize, cols: usize, rtype: &str, ty: &str| {
            json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, ty, "read"),
                    buf_1d(rows, ty, "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": ty, "semantic_dtype": ty, "index": idx_2d(cols)},
                    {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": ty, "semantic_dtype": ty, "source_dtype": ty, "accumulator_dtype": ty},
                    {"op": "store", "buffer": 1, "args": ["r"], "dtype": ty, "semantic_dtype": ty, "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            })
        };

        // 1. Signed overflowing int8 sum & prod on ragged extent (D = 37) and aligned (D = 128).
        for cols in [37usize, 128] {
            let rows = 6usize;
            let x: Vec<i8> = (0..rows * cols)
                .map(|i| match i % 5 {
                    0 => 100i8,
                    1 => -110i8,
                    2 => 73i8,
                    3 => -3i8,
                    _ => 5i8,
                })
                .collect();
            for rtype in ["sum", "prod", "max", "min", "xor_sum"] {
                let desc = make_simple(rows, cols, rtype, "int8");
                let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
                let prob = body.problem();
                let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
                let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
                let x_h = client.create_from_slice(i8::as_bytes(&x));
                let y_h = client.empty(rows);
                let bufs = vec![
                    (x_h, ElemType::Int(IntKind::I8), rows * cols),
                    (y_h.clone(), ElemType::Int(IntKind::I8), rows),
                ];
                launch(&client, sel, &body, &bufs, &[]).unwrap();
                let got = i8::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let expected = match rtype {
                        "sum" => row.iter().copied().fold(0i8, i8::wrapping_add),
                        "prod" => row.iter().copied().fold(1i8, i8::wrapping_mul),
                        "max" => row.iter().copied().max().unwrap(),
                        "min" => row.iter().copied().min().unwrap(),
                        "xor_sum" => row.iter().copied().fold(0i8, |a, b| a ^ b),
                        _ => unreachable!(),
                    };
                    assert_eq!(got[r], expected, "i8 {rtype} D={cols} row {r} ({sel_name})");
                }
            }
        }

        // 2. Signed overflowing int64 sum & prod on ragged extent (D = 67).
        {
            let (rows, cols) = (4usize, 67usize);
            let x: Vec<i64> = (0..rows * cols)
                .map(|i| {
                    if i % 3 == 0 {
                        i64::MAX - (i as i64 % 7)
                    } else if i % 3 == 1 {
                        i64::MIN + (i as i64 % 5)
                    } else {
                        (i as i64 * 17) | 1
                    }
                })
                .collect();
            for rtype in ["sum", "prod", "max", "min", "xor_sum"] {
                let desc = make_simple(rows, cols, rtype, "int64");
                let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
                let prob = body.problem();
                let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
                let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
                let x_h = client.create_from_slice(i64::as_bytes(&x));
                let y_h = client.empty(rows * 8);
                let bufs = vec![
                    (x_h, ElemType::Int(IntKind::I64), rows * cols),
                    (y_h.clone(), ElemType::Int(IntKind::I64), rows),
                ];
                launch(&client, sel, &body, &bufs, &[]).unwrap();
                let got = i64::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let expected = match rtype {
                        "sum" => row.iter().copied().fold(0i64, i64::wrapping_add),
                        "prod" => row.iter().copied().fold(1i64, i64::wrapping_mul),
                        "max" => row.iter().copied().max().unwrap(),
                        "min" => row.iter().copied().min().unwrap(),
                        "xor_sum" => row.iter().copied().fold(0i64, |a, b| a ^ b),
                        _ => unreachable!(),
                    };
                    assert_eq!(got[r], expected, "i64 {rtype} row {r} ({sel_name})");
                }
            }
        }

        // 3. Ragged bool any / prod (All padding with 1!) / min / max / xor_sum + fused HeldRow bool slot.
        {
            let (rows, cols) = (6usize, 37usize);
            let mut x = vec![0u8; rows * cols];
            // row 0: all false
            // row 1: all true (tests ragged All padding == 1!)
            for c in 0..cols {
                x[cols + c] = 1;
            }
            // row 2: single true at last element
            x[2 * cols + cols - 1] = 1;
            // row 3: all true except one false in middle
            for c in 0..cols {
                x[3 * cols + c] = 1;
            }
            x[3 * cols + 19] = 0;
            // row 4: even number of trues (2) -> xor_sum == false
            x[4 * cols + 1] = 1;
            x[4 * cols + 33] = 1;
            // row 5: odd number of trues (3) -> xor_sum == true
            x[5 * cols] = 1;
            x[5 * cols + 11] = 1;
            x[5 * cols + 36] = 1;

            for rtype in ["any", "prod", "max", "min", "xor_sum"] {
                let desc = make_simple(rows, cols, rtype, "bool");
                let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
                assert_eq!(body.accumulator_elem, ElemType::UInt(UIntKind::U32));
                let prob = body.problem();
                let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
                let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
                let x_h = client.create_from_slice(&x);
                let y_h = client.empty(rows);
                let bufs = vec![
                    (x_h, ElemType::Bool, rows * cols),
                    (y_h.clone(), ElemType::Bool, rows),
                ];
                launch(&client, sel, &body, &bufs, &[]).unwrap();
                let got = client.read_one(y_h).unwrap();
                for r in 0..rows {
                    let row = &x[r * cols..(r + 1) * cols];
                    let expected: u8 = match rtype {
                        "any" | "max" => u8::from(row.iter().any(|&v| v != 0)),
                        "prod" | "min" => u8::from(row.iter().all(|&v| v != 0)),
                        "xor_sum" => row.iter().fold(0u8, |a, &b| a ^ b),
                        _ => unreachable!(),
                    };
                    assert_eq!(got[r], expected, "bool {rtype} row {r} ({sel_name})");
                }
            }

            // Fused bool reduction + elementwise output retaining a bool slot in HeldRow.
            let fused_bool = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "bool", "read"),
                    buf_2d(rows, cols, "bool", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "bool", "semantic_dtype": "bool", "index": idx_2d(cols)},
                    {"id": "a", "op": "reduction", "reduction_type": "any", "args": ["x"], "dtype": "bool", "semantic_dtype": "bool", "source_dtype": "bool", "accumulator_dtype": "bool"},
                    {"id": "y", "op": "bitwise_xor", "args": ["x", "a"], "dtype": "bool", "semantic_dtype": "bool"},
                    {"op": "store", "buffer": 1, "args": ["y"], "dtype": "bool", "semantic_dtype": "bool", "index": idx_2d(cols), "iteration_scope": "reduction"}
                ]
            });
            let body = ComposedBody::new(&fused_bool, &layout_2d(rows, cols)).unwrap();
            let held_cand = candidates
                .iter()
                .find(|c| c.name().starts_with("plane-held"))
                .unwrap();
            let x_h = client.create_from_slice(&x);
            let y_h = client.empty(rows * cols);
            let bufs = vec![
                (x_h, ElemType::Bool, rows * cols),
                (y_h.clone(), ElemType::Bool, rows * cols),
            ];
            launch(&client, held_cand, &body, &bufs, &[]).unwrap();
            let got = client.read_one(y_h).unwrap();
            for r in 0..rows {
                let row_any = u8::from(x[r * cols..(r + 1) * cols].iter().any(|&v| v != 0));
                for c in 0..cols {
                    assert_eq!(got[r * cols + c], x[r * cols + c] ^ row_any);
                }
            }
        }

        // 4. Floating prod (f32 and f64).
        {
            let (rows, cols) = (4usize, 17usize);
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| 1.0 + ((i % 7) as f32 - 3.0) * 0.05)
                .collect();
            let desc = make_simple(rows, cols, "prod", "float32");
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let y_h = client.empty(rows * 4);
            let bufs = vec![
                (x_h, ElemType::Float(FloatKind::F32), rows * cols),
                (y_h.clone(), ElemType::Float(FloatKind::F32), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got = f32::from_bytes(&client.read_one(y_h).unwrap()).to_vec();
            for r in 0..rows {
                let ref_prod: f64 = x[r * cols..(r + 1) * cols]
                    .iter()
                    .map(|&v| v as f64)
                    .product();
                assert!(((got[r] as f64) - ref_prod).abs() / ref_prod.abs().max(1e-12) < 1e-5);
            }
        }

        // 5. Mixed-accumulator refusals (`int64 + float32`, `bool + int32`).
        for (ty_a, r_a, ty_b, r_b) in [
            ("int64", "sum", "float32", "sum"),
            ("bool", "any", "int32", "sum"),
            ("int8", "sum", "int64", "sum"),
        ] {
            let mixed = json!({
                "schema": 3,
                "index_dtype": "int64",
                "numel": {"op": "constant", "value": 8},
                "outer": {"op": "constant", "value": 8},
                "reduction_extent": {"op": "constant", "value": 32},
                "buffers": [
                    buf_2d(8, 32, ty_a, "read"),
                    buf_2d(8, 32, ty_b, "read"),
                    buf_1d(8, ty_a, "write"),
                    buf_1d(8, ty_b, "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "a", "op": "load", "args": [], "buffer": 0, "dtype": ty_a, "semantic_dtype": ty_a, "index": idx_2d(32)},
                    {"id": "b", "op": "load", "args": [], "buffer": 1, "dtype": ty_b, "semantic_dtype": ty_b, "index": idx_2d(32)},
                    {"id": "ra", "op": "reduction", "reduction_type": r_a, "args": ["a"], "dtype": ty_a, "semantic_dtype": ty_a, "source_dtype": ty_a, "accumulator_dtype": ty_a},
                    {"id": "rb", "op": "reduction", "reduction_type": r_b, "args": ["b"], "dtype": ty_b, "semantic_dtype": ty_b, "source_dtype": ty_b, "accumulator_dtype": ty_b},
                    {"op": "store", "buffer": 2, "args": ["ra"], "dtype": ty_a, "semantic_dtype": ty_a, "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"op": "store", "buffer": 3, "args": ["rb"], "dtype": ty_b, "semantic_dtype": ty_b, "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let err = ComposedBody::new(&mixed, &layout_2d(8, 32))
                .unwrap_err()
                .to_string();
            assert!(err.contains("uniform accumulator dtype"), "{err}");
        }
    }

    #[test]
    fn composed_arg_reductions_gpu_ragged_signed_zero_nan_and_mixed_barrier() {
        let client = test_cuda_client();
        let hw = cubek_std::Hardware::from_client(&client);
        let candidates = ComposeCandidate::list(&hw);

        // 1. Float32 argmax_with_value & argmin_with_value on ragged extent (D = 37):
        //    - row 0: all-negative values (tests ragged padding never wins!)
        //    - row 1: all-positive values (tests argmin ragged padding never wins!)
        //    - row 2: [-0.0, +0.0, -5.0, ...] -> argmax must pick (-0.0, 0) with exact sign bit!
        //    - row 3: [+0.0, -0.0, -5.0, ...] -> argmax must pick (+0.0, 0) with exact sign bit!
        //    - row 4: multiple NaNs at indices 5 and 29 -> both argmax & argmin pick index 5!
        //    - row 5: ties at indices 7 and 36 -> lowest index 7 wins!
        let (rows, cols) = (6usize, 37usize);
        let mut x = vec![0.0f32; rows * cols];
        for c in 0..cols {
            x[c] = -100.0 - (c as f32); // max at 0 (-100.0), min at 36 (-136.0)
            x[cols + c] = 100.0 + (c as f32); // max at 36 (136.0), min at 0 (100.0)
            x[2 * cols + c] = -5.0;
            x[3 * cols + c] = -5.0;
            x[4 * cols + c] = (c as f32) - 10.0;
            x[5 * cols + c] = 1.0;
        }
        x[2 * cols] = -0.0f32;
        x[2 * cols + 1] = 0.0f32;
        x[3 * cols] = 0.0f32;
        x[3 * cols + 1] = -0.0f32;
        x[4 * cols + 5] = f32::NAN;
        x[4 * cols + 29] = f32::NAN;
        x[5 * cols + 7] = 42.0;
        x[5 * cols + 36] = 42.0;
        x[5 * cols + 11] = -42.0;
        x[5 * cols + 35] = -42.0;

        for (rtype, expected_idx, expected_bits) in [
            (
                "argmax_with_value",
                [0i64, 36, 0, 0, 5, 7],
                [
                    (-100.0f32).to_bits(),
                    (136.0f32).to_bits(),
                    (-0.0f32).to_bits(),
                    (0.0f32).to_bits(),
                    0, // NaN
                    (42.0f32).to_bits(),
                ],
            ),
            (
                "argmin_with_value",
                [36i64, 0, 2, 2, 5, 11],
                [
                    (-136.0f32).to_bits(),
                    (100.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    (-5.0f32).to_bits(),
                    0, // NaN
                    (-42.0f32).to_bits(),
                ],
            ),
        ] {
            let desc = json!({
                "schema": 3, "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "float32", "read"),
                    buf_1d(rows, "float32", "write"),
                    buf_1d(rows, "int64", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                    {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"id": "v", "op": "reduction_component", "args": ["r"], "index": 0, "dtype": "float32", "semantic_dtype": "float32"},
                    {"id": "idx", "op": "reduction_component", "args": ["r"], "index": 1, "dtype": "int64", "semantic_dtype": "int64"},
                    {"op": "store", "buffer": 1, "args": ["v"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"op": "store", "buffer": 2, "args": ["idx"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let v_h = client.empty(rows * 4);
            let i_h = client.empty(rows * 8);
            let bufs = vec![
                (x_h, ElemType::Float(FloatKind::F32), rows * cols),
                (v_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (i_h.clone(), ElemType::Int(IntKind::I64), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got_v = f32::from_bytes(&client.read_one(v_h).unwrap()).to_vec();
            let got_i = i64::from_bytes(&client.read_one(i_h).unwrap()).to_vec();
            for r in 0..rows {
                assert_eq!(
                    got_i[r], expected_idx[r],
                    "{rtype} row {r} idx ({sel_name})"
                );
                if r == 4 {
                    assert!(got_v[r].is_nan(), "{rtype} row 4 must be NaN");
                } else {
                    assert_eq!(
                        got_v[r].to_bits(),
                        expected_bits[r],
                        "{rtype} row {r} bits ({sel_name})"
                    );
                }
            }
        }

        // 2. Type-bound i8 argmax (all i8::MIN!) & argmin (all i8::MAX!) on ragged D = 37.
        {
            let mut xi8 = vec![i8::MIN; 2 * cols];
            for c in 0..cols {
                xi8[cols + c] = i8::MAX;
            }
            for (rtype, expected_idx) in [("argmax", [0i64, 0]), ("argmin", [0i64, 0])] {
                let desc = json!({
                    "schema": 3, "index_dtype": "int64",
                    "numel": {"op": "constant", "value": 2},
                    "outer": {"op": "constant", "value": 2},
                    "reduction_extent": {"op": "constant", "value": cols},
                    "buffers": [
                        buf_2d(2, cols, "int8", "read"),
                        buf_1d(2, "int64", "write"),
                    ],
                    "scalars": [],
                    "ops": [
                        {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "int8", "semantic_dtype": "int8", "index": idx_2d(cols)},
                        {"id": "r", "op": "reduction", "reduction_type": rtype, "args": ["x"], "dtype": "int64", "semantic_dtype": "int64", "source_dtype": "int8", "accumulator_dtype": "int8"},
                        {"op": "store", "buffer": 1, "args": ["r"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
                    ]
                });
                let body = ComposedBody::new(&desc, &layout_2d(2, cols)).unwrap();
                let prob = body.problem();
                let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
                let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
                let x_h = client.create_from_slice(i8::as_bytes(&xi8));
                let i_h = client.empty(2 * 8);
                let bufs = vec![
                    (x_h, ElemType::Int(IntKind::I8), 2 * cols),
                    (i_h.clone(), ElemType::Int(IntKind::I64), 2),
                ];
                launch(&client, sel, &body, &bufs, &[]).unwrap();
                let got_i = i64::from_bytes(&client.read_one(i_h).unwrap()).to_vec();
                assert_eq!(got_i, expected_idx, "i8 {rtype} ({sel_name})");
            }
        }

        // 3. Mixed uniform-value barrier: sum(f32) + argmax(f32) in one composed kernel.
        {
            let desc = json!({
                "schema": 3, "index_dtype": "int64",
                "numel": {"op": "constant", "value": rows},
                "outer": {"op": "constant", "value": rows},
                "reduction_extent": {"op": "constant", "value": cols},
                "buffers": [
                    buf_2d(rows, cols, "float32", "read"),
                    buf_1d(rows, "float32", "write"),
                    buf_1d(rows, "int64", "write"),
                ],
                "scalars": [],
                "ops": [
                    {"id": "x", "op": "load", "args": [], "buffer": 0, "dtype": "float32", "semantic_dtype": "float32", "index": idx_2d(cols)},
                    {"id": "s", "op": "reduction", "reduction_type": "sum", "args": ["x"], "dtype": "float32", "semantic_dtype": "float32", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"id": "a", "op": "reduction", "reduction_type": "argmax", "args": ["x"], "dtype": "int64", "semantic_dtype": "int64", "source_dtype": "float32", "accumulator_dtype": "float32"},
                    {"op": "store", "buffer": 1, "args": ["s"], "dtype": "float32", "semantic_dtype": "float32", "index": {"op": "linear"}, "iteration_scope": "outer"},
                    {"op": "store", "buffer": 2, "args": ["a"], "dtype": "int64", "semantic_dtype": "int64", "index": {"op": "linear"}, "iteration_scope": "outer"}
                ]
            });
            let body = ComposedBody::new(&desc, &layout_2d(rows, cols)).unwrap();
            let prob = body.problem();
            let sel_name = ComposeCandidate::select_by_rule(&hw, &prob).unwrap();
            let sel = candidates.iter().find(|c| c.name() == sel_name).unwrap();
            let x_h = client.create_from_slice(f32::as_bytes(&x));
            let s_h = client.empty(rows * 4);
            let a_h = client.empty(rows * 8);
            let bufs = vec![
                (x_h, ElemType::Float(FloatKind::F32), rows * cols),
                (s_h.clone(), ElemType::Float(FloatKind::F32), rows),
                (a_h.clone(), ElemType::Int(IntKind::I64), rows),
            ];
            launch(&client, sel, &body, &bufs, &[]).unwrap();
            let got_s = f32::from_bytes(&client.read_one(s_h).unwrap()).to_vec();
            let got_a = i64::from_bytes(&client.read_one(a_h).unwrap()).to_vec();
            assert_eq!(got_a, [0, 36, 0, 0, 5, 7], "mixed sum+argmax ({sel_name})");
            assert!((got_s[0] - x[..cols].iter().sum::<f32>()).abs() < 1e-2);
            assert!(got_s[4].is_nan());
        }
    }
}
