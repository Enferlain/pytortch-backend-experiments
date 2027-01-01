//! Plain and fused CubeK reduction candidate query and direct launch FFI entry points.

use crate::device::{Bridged, device};
use crate::ffi::{cube_count_json, fp, guarded, parse_elem, read_cstr};
use crate::fused;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::tile::Geometry;
use cubek_reduce::ReduceOperation;
use cubek_reduce::kernels::{
    ReduceCandidate, ReduceElements, ReducePrepared, ReduceRoutineProblem, ReduceTensors,
    ReduceWorkspace,
};
use cubek_std::Hardware;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::sync::{Arc, OnceLock, RwLock};

#[cube(launch_unchecked)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// `output[i] = input[i] + 1` for `n` float32 values, on `stream`: the
/// bridge's own test kernel, for ordering and lifetime checks.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_test_add_one(
    device_index: u32,
    stream: u64,
    input: u64,
    output: u64,
    n: u64,
) -> i32 {
    guarded(|| {
        let bytes = n * 4;
        device(device_index)?.call(
            stream,
            FpCompilation::default(),
            &[(input, bytes), (output, bytes)],
            |client, handles| {
                // SAFETY: both handles cover `n` values, and the kernel
                // bounds its index by the output's length.
                unsafe {
                    add_one::launch_unchecked(
                        client,
                        CubeCount::new_1d(n.div_ceil(256).max(1) as u32),
                        CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(handles[0].clone(), n as usize),
                        BufferArg::from_raw_parts(handles[1].clone(), n as usize),
                    )
                };
                Ok(())
            },
        )
    })
}

fn query_reduce_candidates(
    bridged: &Bridged,
    input_geom: &Geometry,
    out_geom: &Geometry,
    axis: usize,
    operation: ReduceOperation,
    elements: ReduceElements,
    has_epilogue: bool,
) -> Result<Value, String> {
    let problem = ReduceRoutineProblem::stated(input_geom, out_geom, axis, operation, elements)
        .with_unbounded_scratch();
    let ws_bytes = ReduceWorkspace::bytes_for(
        &bridged.client,
        input_geom.shape(),
        axis,
        operation,
        elements,
        cubek_reduce::ReduceOutputMode::Single,
    );

    let mut prepared_groups: Vec<ReducePrepared> = Vec::new();
    let mut entries: Vec<Value> = Vec::with_capacity(bridged.candidates.len());
    for candidate in &bridged.candidates {
        let is_atomic = candidate.is_atomic();
        let requires_workspace = candidate.takes_workspace();
        if has_epilogue && is_atomic {
            entries.push(json!({
                "name": candidate.name(),
                "applicable": false,
                "decline_reason": "atomic hypercube adds partials across cubes and cannot fuse an output destination",
                "is_atomic": is_atomic,
                "requires_workspace": requires_workspace,
            }));
            continue;
        }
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
                    })
                });
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": true,
                    "decline_reason": null,
                    "is_atomic": is_atomic,
                    "requires_workspace": requires_workspace,
                    "prepared_group": group,
                    "cube_count": cube_count_json(&launch.cube_count),
                    "cube_dim": [launch.cube_dim.x, launch.cube_dim.y, launch.cube_dim.z],
                    "estimate": estimate,
                }));
            }
            Err(decline) => {
                entries.push(json!({
                    "name": candidate.name(),
                    "applicable": false,
                    "decline_reason": format!("{decline}"),
                    "is_atomic": is_atomic,
                    "requires_workspace": requires_workspace,
                }));
            }
        }
    }
    let hw = Hardware::from_client(&bridged.client);
    let cubek_selected = ReduceCandidate::select_by_rule(&hw, &problem);
    Ok(json!({
        "cubek_selected": cubek_selected,
        "workspace_bytes": {
            "partials": ws_bytes.partials_bytes,
            "partial_indices": ws_bytes.partial_indices_bytes,
            "arrivals": ws_bytes.arrivals_bytes,
        },
        "candidates": entries,
    }))
}

/// Queries CubeK's generic [`ReduceCandidate`] list for a sum reduction problem
/// on `device_index`, returning a newly allocated JSON string in `*out_json`
/// (free with [`bridge_free_string`]).
///
/// The JSON payload reports:
/// - `workspace_bytes`: `{partials, partial_indices, arrivals}` from
///   [`ReduceWorkspace::bytes_for`],
/// - `candidates`: every candidate from `ReduceCandidate::list(hw)` with its
///   opaque `name`, `applicable`, `decline_reason`, `is_atomic`,
///   `requires_workspace`, `prepared_group` (matching equal `ReducePrepared`
///   compilations), `cube_count`, `cube_dim`, and `estimate`.
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, and `out_strides` must point to `rank`
/// `u64` values each; dtype pointers must be NUL-terminated C strings;
/// `out_json` must be a valid non-null pointer.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_reduce_candidates(
    device_index: u32,
    shape: *const u64,
    strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    axis: u32,
    input_dtype: *const c_char,
    acc_dtype: *const c_char,
    output_dtype: *const c_char,
    has_epilogue: i32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let rank = rank as usize;
        if rank == 0 {
            return Err("rank must be at least 1".into());
        }
        if shape.is_null() || strides.is_null() || out_shape.is_null() || out_strides.is_null() {
            return Err("shape or strides pointer is null".into());
        }
        let axis = axis as usize;
        if axis >= rank {
            return Err(format!("axis {axis} out of range for rank {rank}"));
        }
        // SAFETY: caller passes `rank` u64 entries in each slice.
        let in_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *shape.add(i) as usize })
            .collect();
        let in_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();
        let elements = ReduceElements {
            input: parse_elem(input_dtype, "input_dtype")?,
            accumulator: parse_elem(acc_dtype, "acc_dtype")?,
            out: parse_elem(output_dtype, "output_dtype")?,
        };
        let in_axes: Vec<(usize, usize)> = in_shape
            .iter()
            .copied()
            .zip(in_strides.iter().copied())
            .collect();
        let out_axes: Vec<(usize, usize)> = o_shape
            .iter()
            .copied()
            .zip(o_strides.iter().copied())
            .collect();
        let input_geom = Geometry::new(&in_axes);
        let out_geom = Geometry::new(&out_axes);
        let bridged = device(device_index)?;
        let payload = query_reduce_candidates(
            bridged,
            &input_geom,
            &out_geom,
            axis,
            ReduceOperation::Sum,
            elements,
            has_epilogue != 0,
        )?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Queries CubeK's generic [`ReduceCandidate`] list for a fused reduction
/// (`descriptor` + `layout` JSON) on `device_index`, returning a newly
/// allocated JSON string in `*out_json` (free with [`bridge_free_string`]).
///
/// # Safety
///
/// `descriptor` and `layout` must be NUL-terminated C strings; `out_json` must
/// be a valid non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_fused_reduce_candidates(
    device_index: u32,
    descriptor: *const c_char,
    layout: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let parse_json = |p: *const c_char, label: &str| -> Result<Value, String> {
            let s = unsafe { read_cstr(p, label)? };
            serde_json::from_str(s).map_err(|e| format!("{label}: {e}"))
        };
        let descriptor = parse_json(descriptor, "descriptor")?;
        let layout = parse_json(layout, "layout")?;
        let body = fused::FusedBody::new(&descriptor, &layout).map_err(|e| e.to_string())?;
        let elements = fused::elements(&descriptor, &body).map_err(|e| e.to_string())?;
        let bridged = device(device_index)?;
        let payload = query_reduce_candidates(
            bridged,
            &body.input_geometry(),
            &body.output_geometry(),
            body.axis(),
            body.operation(),
            elements,
            true,
        )?;
        let cstr = CString::new(payload.to_string()).map_err(|e| e.to_string())?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Launches a plain stored-input / stored-output CubeK sum reduction by opaque
/// `candidate_name` over arbitrary `(shape, strides)` -> `(out_shape, out_strides)`
/// along `axis`.
///
/// When `candidate.takes_workspace()` is true, `ws_*` provide the caller's
/// stream-ordered `ReduceWorkspace` buffers (`partials`, `partial_indices`,
/// `arrivals`); otherwise pass zeros.
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, `out_strides` must hold `rank` `u64`
/// values; `input_dtype`, `acc_dtype`, `output_dtype`, `candidate_name` must
/// be NUL-terminated C strings.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_reduce_launch(
    device_index: u32,
    stream: u64,
    input_ptr: u64,
    input_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    shape: *const u64,
    strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    axis: u32,
    input_dtype: *const c_char,
    acc_dtype: *const c_char,
    output_dtype: *const c_char,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let rank = rank as usize;
        if rank == 0 {
            return Err("rank must be at least 1".into());
        }
        if shape.is_null() || strides.is_null() || out_shape.is_null() || out_strides.is_null() {
            return Err("shape or strides pointer is null".into());
        }
        let axis = axis as usize;
        if axis >= rank {
            return Err(format!("axis {axis} out of range for rank {rank}"));
        }
        let in_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *shape.add(i) as usize })
            .collect();
        let in_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();
        let elements = ReduceElements {
            input: parse_elem(input_dtype, "input_dtype")?,
            accumulator: parse_elem(acc_dtype, "acc_dtype")?,
            out: parse_elem(output_dtype, "output_dtype")?,
        };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws = candidate.takes_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        let mut memory = vec![(input_ptr, input_bytes), (out_ptr, out_bytes)];
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                // SAFETY: caller guarantees shapes/strides stay within the
                // registered external buffer bounds.
                let (input, output) = unsafe {
                    (
                        TensorBinding::from_raw_parts(
                            handles[0].clone(),
                            in_strides.clone().into(),
                            in_shape.clone().into(),
                        ),
                        TensorBinding::from_raw_parts(
                            handles[1].clone(),
                            o_strides.clone().into(),
                            o_shape.clone().into(),
                        ),
                    )
                };
                let mut tensors =
                    ReduceTensors::new(client, input, output, axis, ReduceOperation::Sum, elements)
                        .map_err(|e| format!("{e}"))?;
                if has_ws {
                    tensors = tensors.with_workspace(ReduceWorkspace {
                        partials: handles[2].clone(),
                        partial_indices: handles[3].clone(),
                        arrivals: handles[4].clone(),
                    });
                }
                let run = || candidate.launch(&tensors);
                match static_sizes {
                    0 => run(),
                    _ => with_static_sizes(run),
                }
                .map_err(|e| format!("{e}"))
            },
        )
    })
}

pub(crate) struct ParsedFused {
    pub(crate) body: fused::FusedBody,
    pub(crate) elements: ReduceElements,
    pub(crate) elems: Vec<ElemType>,
}

type FusedCache = RwLock<HashMap<String, HashMap<String, Arc<ParsedFused>>>>;

static FUSED_CACHE: OnceLock<FusedCache> = OnceLock::new();

pub(crate) fn parsed_fused(desc_str: &str, layout_str: &str) -> Result<Arc<ParsedFused>, String> {
    let cache = FUSED_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("fused cache lock poisoned")
        .get(desc_str)
        .and_then(|by_layout| by_layout.get(layout_str))
        .cloned()
    {
        return Ok(hit);
    }
    let descriptor: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("descriptor: {e}"))?;
    let layout: Value = serde_json::from_str(layout_str).map_err(|e| format!("layout: {e}"))?;
    let body = fused::FusedBody::new(&descriptor, &layout).map_err(|e| e.to_string())?;
    let elements = fused::elements(&descriptor, &body).map_err(|e| e.to_string())?;
    let declared = descriptor["buffers"].as_array().ok_or("buffers missing")?;
    let elems = declared
        .iter()
        .map(|b| {
            cubecl_torch_compiler::replay::elem(b["dtype"].as_str().unwrap_or_default())
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entry = Arc::new(ParsedFused {
        body,
        elements,
        elems,
    });
    let mut map = cache.write().expect("fused cache lock poisoned");
    if map.values().map(HashMap::len).sum::<usize>() >= 1024 {
        map.clear();
    }
    map.entry(desc_str.to_owned())
        .or_default()
        .insert(layout_str.to_owned(), entry.clone());
    Ok(entry)
}

/// Launches a fused prologue+epilogue reduction over `cubek-reduce`'s
/// `TileOperand` + `DestinationLaunch` seam using opaque `candidate_name`.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_fused_reduce(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    layout: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_fused(desc_str, layout_str)?;
        if parsed.elems.len() != count as usize {
            return Err(format!(
                "{count} buffers for {} declared",
                parsed.elems.len()
            ));
        }
        let bridged = device(device_index)?;
        let candidate = bridged.candidate(cname)?;
        let has_ws = candidate.takes_workspace() || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!("candidate {cname:?} requires a complete workspace"));
        }
        let count = count as usize;
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        // SAFETY: caller passes `count` pointers and sizes.
        let mut memory: Vec<(u64, u64)> = (0..count)
            .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
            .collect();
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        bridged.call(
            stream,
            fp(contraction, precise_division),
            &memory,
            |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles[..count]
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory[..count])
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let workspace = has_ws.then(|| ReduceWorkspace {
                    partials: handles[count].clone(),
                    partial_indices: handles[count + 1].clone(),
                    arrivals: handles[count + 2].clone(),
                });
                fused::launch(
                    client,
                    candidate,
                    parsed.body.clone(),
                    parsed.elements,
                    &buffers,
                    workspace,
                )
            },
        )
    })
}
