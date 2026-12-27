//! Composed multi-stage reduction descriptor caching, candidate query, selection, and launch FFI entry points.

use crate::composed;
use crate::device::{Bridged, device};
use crate::ffi::{cube_count_json, fp, guarded, read_cstr};
use cubecl::ir::ElemType;
use cubecl::server::Handle;
use cubecl::with_static_sizes;
use cubek_reduce::compose::{ComposeCandidate, ComposePrepared};
use cubek_std::Hardware;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::sync::{Arc, OnceLock, RwLock};

pub(crate) struct ParsedComposed {
    pub(crate) body: composed::ComposedBody,
    pub(crate) elems: Vec<ElemType>,
}

type ComposedSemanticCache = RwLock<HashMap<(String, bool), Arc<composed::ComposedSemantic>>>;
type ComposedCache = RwLock<HashMap<String, HashMap<String, Arc<ParsedComposed>>>>;

static COMPOSED_SEMANTIC_CACHE: OnceLock<ComposedSemanticCache> = OnceLock::new();
static COMPOSED_CACHE: OnceLock<ComposedCache> = OnceLock::new();

fn parsed_composed_semantic(
    desc_str: &str,
    has_outer_rows: bool,
) -> Result<Arc<composed::ComposedSemantic>, String> {
    let cache = COMPOSED_SEMANTIC_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("composed semantic cache lock poisoned")
        .get(&(desc_str.to_owned(), has_outer_rows))
        .cloned()
    {
        return Ok(hit);
    }
    let descriptor: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("descriptor: {e}"))?;
    let semantic = Arc::new(
        composed::ComposedSemantic::new(&descriptor, has_outer_rows).map_err(|e| e.to_string())?,
    );
    let mut map = cache
        .write()
        .expect("composed semantic cache lock poisoned");
    if map.len() >= 1024 {
        map.clear();
    }
    map.insert((desc_str.to_owned(), has_outer_rows), semantic.clone());
    Ok(semantic)
}

pub(crate) fn parsed_composed(
    desc_str: &str,
    layout_str: &str,
) -> Result<Arc<ParsedComposed>, String> {
    let cache = COMPOSED_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("composed cache lock poisoned")
        .get(desc_str)
        .and_then(|by_layout| by_layout.get(layout_str))
        .cloned()
    {
        return Ok(hit);
    }
    let layout: Value = serde_json::from_str(layout_str).map_err(|e| format!("layout: {e}"))?;
    let parts = composed::parse_layout_parts(&layout).map_err(|e| e.to_string())?;
    let semantic = parsed_composed_semantic(desc_str, parts.has_outer_rows)?;
    let elems = semantic.declared_elems.clone();
    let body = composed::ComposedBody::from_semantic_parts(
        semantic,
        parts.outer,
        parts.outer_strides,
        parts.reduction_dims,
        parts.reduction_strides,
    )
    .map_err(|e| e.to_string())?;
    let entry = Arc::new(ParsedComposed { body, elems });
    let mut map = cache.write().expect("composed cache lock poisoned");
    if map.values().map(HashMap::len).sum::<usize>() >= 1024 {
        map.clear();
    }
    map.entry(desc_str.to_owned())
        .or_default()
        .insert(layout_str.to_owned(), entry.clone());
    Ok(entry)
}

fn query_composed_candidates(
    bridged: &Bridged,
    body: &composed::ComposedBody,
) -> Result<Value, String> {
    let problem = body.problem();
    let mut prepared_groups: Vec<ComposePrepared> = Vec::new();
    let mut entries: Vec<Value> = Vec::with_capacity(bridged.composed_candidates.len());
    for candidate in &bridged.composed_candidates {
        let is_held = candidate.is_held();
        match candidate.try_prepare_problem(&problem) {
            Ok(prepared) => {
                let group = match prepared_groups.iter().position(|p| p == &prepared) {
                    Some(idx) => idx,
                    None => {
                        let idx = prepared_groups.len();
                        prepared_groups.push(prepared.clone());
                        idx
                    }
                };
                let launch = prepared.launch();
                let estimate = candidate.estimate_problem(&problem).map(|est| {
                    json!({
                        "cubes": est.cubes,
                        "units": est.cube.units,
                        "shared_memory": est.cube.shared_memory,
                        "demand_bytes": est.demand.as_ref().map(|w| w.bytes),
                        "demand_ops": est.demand.as_ref().map(|w| w.compute_ops),
                        "stages": est.staging.as_ref().map(|s| s.stages),
                        "registers": est.work.as_ref().map(|w| w.registers),
                    })
                });
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": true,
                    "decline_reason": null,
                    "is_held": is_held,
                    "prepared_group": group,
                    "lane_count": prepared.lane_count(),
                    "cube_count": cube_count_json(&launch.cube_count),
                    "cube_dim": [launch.cube_dim.x, launch.cube_dim.y, launch.cube_dim.z],
                    "shared_memory": prepared.shared_memory(),
                    "estimate": estimate,
                }));
            }
            Err(decline) => {
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": false,
                    "decline_reason": format!("{decline}"),
                    "is_held": is_held,
                }));
            }
        }
    }
    let hw = Hardware::from_client(&bridged.client);
    let cubek_selected = ComposeCandidate::select_by_rule(&hw, &problem);
    Ok(json!({
        "cubek_selected": cubek_selected,
        "barrier_count": body.compose_spec.barrier_count(),
        "max_items_per_barrier": body.compose_spec.max_items_per_barrier(),
        "has_final_element_stage": body.compose_spec.has_final_element_stage,
        "held_slots": body.retention.physical_held_slots.len(),
        "live_bytes_per_elem": body.retention.live_bytes_per_elem,
        "outer_live_words": body.retention.outer_live_words,
        "streaming_recompute_ops_per_elem": body.retention.streaming_recompute_ops_per_elem,
        "storage_elem": format!("{:?}", body.storage_elem),
        "candidates": entries,
    }))
}

/// Queries CubeK's generic [`ComposeCandidate`] list for a composed reduction
/// (`descriptor` + `layout` JSON, plus optional runtime `scalars`) on
/// `device_index`, returning a newly allocated JSON string in `*out_json`
/// (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `scalars` must
/// point to `scalar_count` `i64` values when `scalar_count > 0`; `out_json`
/// must be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_composed_reduce_candidates(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    scalars: *const i64,
    scalar_count: u32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        let bridged = device(device_index)?;
        let payload = query_composed_candidates(bridged, &parsed.body)?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Launches a composed reduction (`descriptor` + `layout` JSON + runtime
/// `scalars`) over CubeK's `ComposeCandidate` seam using either an opaque
/// `candidate_name` or the sentinel `"CUBEK_RULE"` / `"cubek_rule"` (which
/// resolves `ComposeCandidate::select_by_rule` dynamically for the current
/// runtime problem).
///
/// Preserves the runtime-bridge contract: `ContextGuard`, `CallerAllocator`,
/// `with_fp_compilation`, `with_static_sizes`, external handle caching, and
/// compilation observation.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `scalars` must point to `scalar_count` `i64` values when `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_composed_reduce_launch(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    candidate_name: *const c_char,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        let count = count as usize;
        if parsed.elems.len() != count {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        // SAFETY: caller passes `count` pointers and sizes.
        let memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
            let elem_bytes = elem.size() as u64;
            if *size % elem_bytes != 0 {
                return Err(format!(
                    "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                ));
            }
        }
        let bridged = device(device_index)?;
        let candidate = if matches!(cname, "CUBEK_RULE" | "cubek_rule") {
            let hw = Hardware::from_client(&bridged.client);
            let problem = parsed.body.problem();
            let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
                "CUBEK_RULE found no applicable composed reduce candidate".to_string()
            })?;
            bridged.composed_candidate(&selected)?
        } else {
            bridged.composed_candidate(cname)?
        };
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory)
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let buf_aligns: Vec<usize> = memory
                    .iter()
                    .map(|&(ptr, _)| {
                        if ptr == 0 {
                            16
                        } else {
                            ptr.isolate_lowest_one().min(16) as usize
                        }
                    })
                    .collect();
                let run = || {
                    composed::launch_with_aligns(
                        client,
                        candidate,
                        &parsed.body,
                        &buffers,
                        &buf_aligns,
                        &runtime_scalars,
                    )
                };
                match static_sizes {
                    0 => run(),
                    _ => with_static_sizes(run),
                }
            },
        )
    })
}

/// Fast CubeK-owned candidate selection query for dynamic `CUBEK_RULE`
/// composed reductions: runs `ComposeCandidate::select_by_rule` +
/// `try_prepare_problem` on `body.problem()` without enumerating or serializing
/// all ~30 candidates to JSON.
///
/// Writes a newly allocated C string naming the selected applicable candidate
/// into `*out_name` (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `scalars` must
/// point to `scalar_count` `i64` values when `scalar_count > 0`; `out_name`
/// must be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_composed_reduce_select(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    scalars: *const i64,
    scalar_count: u32,
    out_name: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_name.is_null() {
            return Err("out_name pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return Err("scalars pointer is null".into());
        }
        // SAFETY: caller passes `scalar_count` i64 values when non-zero.
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let parsed = parsed_composed(desc_str, layout_str)?;
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let problem = parsed.body.problem();
        let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
            "CUBEK_RULE found no applicable composed reduce candidate".to_string()
        })?;
        let candidate = bridged.composed_candidate(&selected)?;
        candidate
            .try_prepare_problem(&problem)
            .map_err(|decline| format!("selected candidate {selected:?} declined: {decline}"))?;
        let cstr = CString::new(selected).map_err(|e| e.to_string())?;
        // SAFETY: `out_name` is checked non-null above.
        unsafe { *out_name = cstr.into_raw() };
        Ok(())
    })
}
