//! Parsed composed descriptor, buffer layout/spans, and CubeK problem construction.

use super::Error;
use super::dag::{
    SemanticStageDag, collect_index_scalar_slots, index_uses_linear, index_uses_reduction,
    parse_reduce_item,
};
use super::retention::RetentionPlan;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::Geometry;
use cubecl_torch_compiler::replay;
use cubek_reduce::compose::{BarrierSpec, ComposeRoutineProblem, ComposeSpec, RetentionSummary};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// ===========================================================================
// ComposedBody: Parsed Descriptor + Layout + CubeK Problem
// ===========================================================================

/// Collects unique `(buffer_index, writable)` pairs referenced across all slices in `op_slices`,
/// preserving first-seen order and marking writable if any `store` targets it.
pub(super) fn referenced_buffers_across<'a>(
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

fn eval_predicate_expr(expr: &Value, scalars: &[i64]) -> Result<bool, String> {
    let op = expr["op"]
        .as_str()
        .ok_or_else(|| "predicate expression missing op".to_string())?;
    match op {
        "bool_constant" => expr["value"]
            .as_bool()
            .ok_or_else(|| "bool_constant predicate missing bool value".to_string()),
        "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| format!("{op} predicate missing args"))?;
            if raw_args.len() != 2 {
                return Err(format!("{op} predicate expects 2 args"));
            }
            let a = eval_index_expr(&raw_args[0], scalars)?;
            let b = eval_index_expr(&raw_args[1], scalars)?;
            Ok(match op {
                "lt" => a < b,
                "le" => a <= b,
                "gt" => a > b,
                "ge" => a >= b,
                "eq" => a == b,
                "ne" => a != b,
                _ => unreachable!(),
            })
        }
        "not" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| "not predicate missing args".to_string())?;
            if raw_args.len() != 1 {
                return Err("not predicate expects 1 arg".into());
            }
            Ok(!eval_predicate_expr(&raw_args[0], scalars)?)
        }
        "and" | "or" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| format!("{op} predicate missing args"))?;
            if raw_args.len() < 2 {
                return Err(format!("{op} predicate expects at least 2 args"));
            }
            let vals: Vec<bool> = raw_args
                .iter()
                .map(|a| eval_predicate_expr(a, scalars))
                .collect::<Result<_, _>>()?;
            Ok(if op == "and" {
                vals.into_iter().all(|b| b)
            } else {
                vals.into_iter().any(|b| b)
            })
        }
        other => Err(format!("unsupported predicate op {other:?}")),
    }
}

/// Evaluates a schema-3 scalar index expression (`outer`, `reduction_extent`, ...)
/// against runtime `scalars` (in signed i64 arithmetic, matching `compiler/indexing.py`).
pub(crate) fn eval_index_expr(expr: &Value, scalars: &[i64]) -> Result<i64, String> {
    let op = expr["op"]
        .as_str()
        .ok_or_else(|| "index expression missing op".to_string())?;
    let val = match op {
        "constant" => expr["value"]
            .as_i64()
            .ok_or_else(|| "constant index value missing".to_string())?,
        "scalar" => {
            let slot = expr["slot"]
                .as_u64()
                .ok_or_else(|| "scalar slot missing".to_string())? as usize;
            scalars
                .get(slot)
                .copied()
                .ok_or_else(|| format!("runtime scalar slot {slot} out of range"))?
        }
        "abs" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| "abs missing args".to_string())?;
            if raw_args.len() != 1 {
                return Err("abs expects 1 arg".into());
            }
            let v = eval_index_expr(&raw_args[0], scalars)?;
            v.checked_abs()
                .ok_or_else(|| "index abs overflow".to_string())?
        }
        "where" => {
            let raw_args = expr["args"]
                .as_array()
                .ok_or_else(|| "where missing args".to_string())?;
            if raw_args.len() != 3 {
                return Err("where expects 3 args".into());
            }
            let cond = eval_predicate_expr(&raw_args[0], scalars)?;
            let then_v = eval_index_expr(&raw_args[1], scalars)?;
            let else_v = eval_index_expr(&raw_args[2], scalars)?;
            if cond { then_v } else { else_v }
        }
        "add" | "mul" | "floor_div" | "mod" | "max" | "min" => {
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
                    .try_fold(0i64, |acc, v| {
                        acc.checked_add(v).filter(|&next| next != i64::MIN)
                    })
                    .ok_or_else(|| "index add overflow".to_string())?,
                "mul" => args
                    .into_iter()
                    .try_fold(1i64, |acc, v| {
                        acc.checked_mul(v).filter(|&next| next != i64::MIN)
                    })
                    .ok_or_else(|| "index mul overflow".to_string())?,
                "floor_div" => {
                    let [a, b] = args.as_slice() else {
                        return Err("floor_div expects 2 args".into());
                    };
                    if *b <= 0 {
                        return Err(format!("floor_div non-positive divisor {b}"));
                    }
                    a.checked_div_euclid(*b)
                        .ok_or_else(|| "index floor_div overflow".to_string())?
                }
                "mod" => {
                    let [a, b] = args.as_slice() else {
                        return Err("mod expects 2 args".into());
                    };
                    if *b <= 0 {
                        return Err(format!("mod non-positive divisor {b}"));
                    }
                    a.checked_rem_euclid(*b)
                        .ok_or_else(|| "index mod overflow".to_string())?
                }
                "max" => {
                    if args.len() < 2 {
                        return Err("max expects at least 2 args".into());
                    }
                    args.into_iter().max().unwrap()
                }
                "min" => {
                    if args.len() < 2 {
                        return Err("min expects at least 2 args".into());
                    }
                    args.into_iter().min().unwrap()
                }
                _ => unreachable!(),
            }
        }
        other => {
            return Err(format!(
                "unsupported index op {other:?} in extent expression"
            ));
        }
    };
    if val == i64::MIN {
        return Err("signed index arithmetic overflow".into());
    }
    Ok(val)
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

pub(super) fn eval_buffer_min_len(
    span: &BufferSpanExpr,
    runtime_scalars: &[i64],
) -> Result<usize, String> {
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

pub(super) fn eval_buffer_min_lens(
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
    pub reduction_dims: Vec<usize>,
    pub reduction_strides: Vec<usize>,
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
    if reduction_dims.is_empty() || reduction_dims.len() != reduction_strides.len() {
        return Err(
            "composed reduce: non-empty matching reduction dims and strides required".into(),
        );
    }
    let outer_product = outer
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("composed reduce: outer extent overflow")?;
    let reduction_product = reduction_dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("composed reduce: reduction extent overflow")?;
    if reduction_product > 1
        && let Some(inner_idx) = reduction_dims
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, &d)| (d != 1).then_some(i))
        && reduction_strides[inner_idx] != 1
    {
        return Err(format!(
            "composed reduce: non-contiguous reduction layout (innermost stride {})",
            reduction_strides[inner_idx]
        )
        .into());
    }
    Ok(LayoutParts {
        outer,
        outer_strides,
        reduction_dims,
        reduction_strides,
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
        if buffers.iter().any(|b| {
            b["access"] == "read_write" || b.get("partial_write") == Some(&Value::Bool(true))
        }) {
            return Err(
                "composed reduce: read_write or partial_write buffers are not covered".into(),
            );
        }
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
                let item_spec = parse_reduce_item(
                    &red.reduction_type,
                    &red.accumulator_dtype,
                    red.operand_ids.len(),
                )?;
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
    /// Physical input geometry passed to CubeK (`outer` axes + `reduction` axes).
    pub input_shape: Vec<usize>,
    pub input_strides: Vec<usize>,
    pub reduce_axes: Vec<usize>,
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
        reduction_dims: Vec<usize>,
        reduction_strides: Vec<usize>,
    ) -> Result<Self, Error> {
        if outer.len() != outer_strides.len() {
            return Err("composed reduce: outer dims and strides length mismatch".into());
        }
        if reduction_dims.is_empty() || reduction_dims.len() != reduction_strides.len() {
            return Err(
                "composed reduce: non-empty matching reduction dims and strides required".into(),
            );
        }
        let outer_product = outer
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or("composed reduce: outer extent overflow")?;
        let extent = reduction_dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or("composed reduce: reduction extent overflow")?;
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
        let outer_rank = outer.len();
        let input_shape: Vec<usize> = outer.into_iter().chain(reduction_dims).collect();
        let input_strides: Vec<usize> =
            outer_strides.into_iter().chain(reduction_strides).collect();
        let mut asc: Vec<usize> = (0..input_shape.len()).collect();
        asc.sort_by_key(|&a| input_strides[a]);
        let mut span = 1usize;
        for &a in &asc {
            if input_shape[a] > 1 && input_strides[a] < span {
                return Err("composed reduce: the layout's dimensions overlap".into());
            }
            span = span.max(input_strides[a].saturating_mul(input_shape[a]));
        }
        let reduce_axes: Vec<usize> = (outer_rank..input_shape.len()).collect();
        Ok(Self {
            semantic,
            input_shape,
            input_strides,
            reduce_axes,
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
            parts.reduction_dims,
            parts.reduction_strides,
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
        let first_red = self.reduce_axes[0];
        let layout_outer: usize = self.input_shape[..first_red]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| "composed reduce: outer extent overflow".to_string())?;
        let layout_red: usize = self
            .reduce_axes
            .iter()
            .try_fold(1usize, |acc, &a| acc.checked_mul(self.input_shape[a]))
            .ok_or_else(|| "composed reduce: reduction extent overflow".to_string())?;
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
        ComposeRoutineProblem::stated_composed_axes(
            &self.input_geometry(),
            &self.reduce_axes,
            self.compose_spec.clone(),
            self.storage_elem,
            self.accumulator_elem,
            self.retention_summary.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::eval_index_expr;
    use serde_json::json;

    #[test]
    fn eval_index_expr_max_min_signed_and_arity() {
        let scalars = [10i64, -5i64, 0i64];
        let max_expr = json!({
            "op": "max",
            "args": [
                {"op": "constant", "value": 1},
                {"op": "scalar", "slot": 1},
                {"op": "scalar", "slot": 0}
            ]
        });
        assert_eq!(eval_index_expr(&max_expr, &scalars).unwrap(), 10);

        let max_neg = json!({
            "op": "max",
            "args": [
                {"op": "constant", "value": -100},
                {"op": "scalar", "slot": 1}
            ]
        });
        assert_eq!(eval_index_expr(&max_neg, &scalars).unwrap(), -5);

        let min_expr = json!({
            "op": "min",
            "args": [
                {"op": "scalar", "slot": 0},
                {"op": "scalar", "slot": 1},
                {"op": "scalar", "slot": 2}
            ]
        });
        assert_eq!(eval_index_expr(&min_expr, &scalars).unwrap(), -5);

        for op in ["max", "min"] {
            let bad = json!({"op": op, "args": [{"op": "constant", "value": 1}]});
            assert!(eval_index_expr(&bad, &scalars).is_err());
        }
    }

    #[test]
    fn eval_index_expr_abs_where_predicates_and_overflow() {
        let scalars = [8i64, -5i64, i64::MIN];
        let abs_neg = json!({"op": "abs", "args": [{"op": "scalar", "slot": 1}]});
        assert_eq!(eval_index_expr(&abs_neg, &scalars).unwrap(), 5);
        // i64::MIN is rejected by checked_abs / bounded i64 check.
        let abs_min = json!({"op": "abs", "args": [{"op": "scalar", "slot": 2}]});
        assert!(eval_index_expr(&abs_min, &scalars).is_err());

        let where_expr = json!({
            "op": "where",
            "args": [
                {
                    "op": "and",
                    "args": [
                        {"op": "lt", "args": [{"op": "scalar", "slot": 1}, {"op": "constant", "value": 0}]},
                        {"op": "not", "args": [{"op": "eq", "args": [{"op": "scalar", "slot": 0}, {"op": "constant", "value": 0}]}]}
                    ]
                },
                {"op": "abs", "args": [{"op": "scalar", "slot": 1}]},
                {"op": "scalar", "slot": 0}
            ]
        });
        assert_eq!(eval_index_expr(&where_expr, &scalars).unwrap(), 5);

        // Inactive branch overflow (including mid-fold i64::MIN crossing) must fail.
        let eager_overflow = json!({
            "op": "where",
            "args": [
                {"op": "bool_constant", "value": true},
                {"op": "constant", "value": 1},
                {"op": "add", "args": [{"op": "constant", "value": i64::MAX}, {"op": "constant", "value": 1}]}
            ]
        });
        assert!(eval_index_expr(&eager_overflow, &scalars).is_err());

        let mid_fold_min = json!({
            "op": "where",
            "args": [
                {"op": "bool_constant", "value": true},
                {"op": "constant", "value": 1},
                {
                    "op": "add",
                    "args": [
                        {"op": "constant", "value": -i64::MAX},
                        {"op": "constant", "value": -1},
                        {"op": "constant", "value": 1}
                    ]
                }
            ]
        });
        assert!(eval_index_expr(&mid_fold_min, &scalars).is_err());

        // Type mismatch (integer as predicate) rejected.
        let bad_pred = json!({
            "op": "where",
            "args": [
                {"op": "constant", "value": 1},
                {"op": "constant", "value": 2},
                {"op": "constant", "value": 3}
            ]
        });
        assert!(eval_index_expr(&bad_pred, &scalars).is_err());
    }
}
