//! Layer 1: Pure Semantic Stage-DAG & Liveness Analysis.

use super::Error;
use cubecl_torch_compiler::replay;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::ReduceItemSpec;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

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
pub(super) fn collect_index_scalar_slots(
    index: &Value,
    num_scalars: usize,
    out: &mut HashSet<usize>,
) {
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

pub(super) fn op_args(op: &Value) -> Vec<&str> {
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
pub(super) fn backward_closure(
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
pub(super) fn backward_closure_ids(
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
                "masked" | "indirect" | "atomic_add" | "rand" | "randn" | "randint64" | "load_seed"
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
                    let operand_count = parent["args"].as_array().map_or(0, Vec::len);
                    let _ = parse_reduce_item(rt, acc, operand_count)?;
                    let comp_idx = op["index"]
                        .as_u64()
                        .ok_or("reduction_component index missing")?
                        as usize;
                    let exposed = match rt {
                        "welford_reduce" | "welford_combine" => 3,
                        "online_softmax_reduce" | "argmax_with_value" | "argmin_with_value" => 2,
                        _ => 0,
                    };
                    if comp_idx >= exposed {
                        return Err(
                            format!("reduction type {rt} has no component {comp_idx}").into()
                        );
                    }
                    if rt == "online_softmax_reduce"
                        && (op["dtype"].as_str() != Some(acc)
                            || op["semantic_dtype"].as_str() != Some(acc))
                    {
                        return Err("reduction component dtype".into());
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
                let item = parse_reduce_item(
                    &red.reduction_type,
                    &red.accumulator_dtype,
                    red.operand_ids.len(),
                )?;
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

pub(super) fn parse_reduce_item(
    reduction_type: &str,
    accumulator_dtype: &str,
    operand_count: usize,
) -> Result<ReduceItemSpec, Error> {
    match (reduction_type, accumulator_dtype, operand_count) {
        ("any" | "sum" | "max", "bool", _) => Ok(ReduceItemSpec::scalar(ReduceOperation::Any)),
        ("prod" | "min", "bool", _) => Ok(ReduceItemSpec::scalar(ReduceOperation::All)),
        ("xor_sum", "bool", _) => Ok(ReduceItemSpec::scalar(ReduceOperation::BitXor)),
        ("sum", acc, _) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Sum)),
        ("max", acc, _) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Max)),
        ("min", acc, _) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Min)),
        ("fmax", "float32" | "float64", _) => Ok(ReduceItemSpec::scalar(ReduceOperation::FMax)),
        ("prod", acc, _) if acc != "bool" => Ok(ReduceItemSpec::scalar(ReduceOperation::Prod)),
        ("mean", "float32" | "float64", _) => Ok(ReduceItemSpec::scalar(ReduceOperation::Mean)),
        ("xor_sum", "int8" | "int16" | "int32" | "int64" | "uint8", _) => {
            Ok(ReduceItemSpec::scalar(ReduceOperation::BitXor))
        }
        ("welford_reduce", "float32" | "float64", _) => Ok(ReduceItemSpec::welford_reduce()),
        ("welford_combine", "float32" | "float64", _) => Ok(ReduceItemSpec::welford_combine()),
        ("online_softmax_reduce", "float32" | "float64", 1) => {
            Ok(ReduceItemSpec::online_softmax_reduce())
        }
        ("online_softmax_reduce", "float32" | "float64", 2) => {
            Ok(ReduceItemSpec::online_softmax_combine())
        }
        ("online_softmax_reduce", "float32" | "float64", n) => Err(format!(
            "reduction type online_softmax_reduce takes 1 or 2 operand(s), got {n}"
        )
        .into()),
        ("argmax" | "argmax_value" | "argmax_with_value", _, _) => Ok(ReduceItemSpec::arg_max()),
        ("argmin" | "argmin_value" | "argmin_with_value", _, _) => Ok(ReduceItemSpec::arg_min()),
        _ => Err(format!(
            "composed reduce: unsupported reduction {reduction_type}/{accumulator_dtype}"
        )
        .into()),
    }
}
