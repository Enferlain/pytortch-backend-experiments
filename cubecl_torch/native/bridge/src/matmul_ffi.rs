//! C FFI entry points for bridged CubeK matmul and fused-epilogue templates.

use crate::cache::{PreparedEntry, PreparedFusedMatmulEntry, PreparedMatmulEntry};
use crate::device::device;
use crate::epilogue::ParsedMatmulEpilogue;
use crate::ffi::{BridgeStatus, fp, guarded, guarded_status, parse_elem, read_cstr};
use crate::matmul::{PreparedFusedMatmul, PreparedMatmul, list_matmul_candidates};
use cubecl::with_static_sizes;
use std::ffi::{CString, c_char};

/// Lists and ranks deduplicated legal CubeK matmul candidates on `device_index`
/// purely on CPU (zero NVRTC compiles, zero GPU launches) and writes a JSON
/// array to `*out_json` (caller frees via `bridge_free_string`).
///
/// # Safety
///
/// `lhs_shape`, `lhs_strides`, `rhs_shape`, `rhs_strides` must point to `rank`
/// `u64` entries; dtype pointers must be NUL-terminated C strings; `out_json`
/// must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_matmul_candidates(
    device_index: u32,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    rank: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    out_dtype: *const c_char,
    acc_dtype: *const c_char,
    reading_tf32: i32,
    has_sink: i32,
    budget: u32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let rank = rank as usize;
        if rank != 2 && rank != 3 {
            return Err(format!("matmul rank must be 2 or 3, got {rank}"));
        }
        if lhs_shape.is_null()
            || lhs_strides.is_null()
            || rhs_shape.is_null()
            || rhs_strides.is_null()
        {
            return Err("shape or strides pointer is null".into());
        }
        let l_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_shape.add(i) as usize })
            .collect();
        let l_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_strides.add(i) as usize })
            .collect();
        let r_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_shape.add(i) as usize })
            .collect();
        let r_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_strides.add(i) as usize })
            .collect();
        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let out_elem = parse_elem(out_dtype, "out_dtype")?;
        let acc_elem = parse_elem(acc_dtype, "acc_dtype")?;
        let bridged = device(device_index)?;
        let list = list_matmul_candidates(
            bridged,
            &l_shape,
            &l_strides,
            &r_shape,
            &r_strides,
            lhs_elem,
            rhs_elem,
            out_elem,
            acc_elem,
            reading_tf32 != 0,
            has_sink != 0,
            budget as usize,
        )?;
        let json_vals: Vec<serde_json::Value> = list.iter().map(|c| c.to_json_value()).collect();
        let json = serde_json::to_string(&json_vals).map_err(|e| format!("{e}"))?;
        let cstr = CString::new(json).map_err(|e| format!("{e}"))?;
        // SAFETY: `out_json` is checked non-null above.
        unsafe { *out_json = cstr.into_raw() };
        Ok(())
    })
}

/// Prepares a compiled standalone CubeK matmul once on `device_index` and
/// returns its bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// Shape/stride pointers must cover `rank` entries; string pointers must be
/// NUL-terminated; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_matmul(
    device_index: u32,
    stream: u64,
    lhs_ptr: u64,
    lhs_bytes: u64,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    out_ptr: u64,
    out_bytes: u64,
    out_shape: *const u64,
    out_strides: *const u64,
    rank: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    out_dtype: *const c_char,
    reading_tf32: i32,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let rank = rank as usize;
        if rank != 2 && rank != 3 {
            return Err(format!("matmul rank must be 2 or 3, got {rank}"));
        }
        if lhs_shape.is_null()
            || lhs_strides.is_null()
            || rhs_shape.is_null()
            || rhs_strides.is_null()
            || out_shape.is_null()
            || out_strides.is_null()
        {
            return Err("shape or strides pointer is null".into());
        }
        let l_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_shape.add(i) as usize })
            .collect();
        let l_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_strides.add(i) as usize })
            .collect();
        let r_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_shape.add(i) as usize })
            .collect();
        let r_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_strides.add(i) as usize })
            .collect();
        let o_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_shape.add(i) as usize })
            .collect();
        let o_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *out_strides.add(i) as usize })
            .collect();

        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let out_elem = parse_elem(out_dtype, "out_dtype")?;
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let bridged = device(device_index)?;
        let candidate = bridged.matmul_candidate(cname)?;

        let any_ws = ws_partials_ptr != 0
            || ws_partials_bytes != 0
            || ws_arrivals_ptr != 0
            || ws_arrivals_bytes != 0;
        let has_ws = candidate.settings().uses_workspace() || any_ws;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!(
                "matmul candidate {cname:?} requires a complete workspace"
            ));
        }

        let mut memory = vec![
            (lhs_ptr, lhs_bytes),
            (rhs_ptr, rhs_bytes),
            (out_ptr, out_bytes),
        ];
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }

        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<PreparedMatmul> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            with_static_sizes(|| {
                let ws = if has_ws {
                    Some((
                        handles[3].clone(),
                        (ws_partials_ptr, ws_partials_bytes),
                        handles[4].clone(),
                        (ws_arrivals_ptr, ws_arrivals_bytes),
                    ))
                } else {
                    None
                };
                let prep = PreparedMatmul::prepare(
                    client,
                    &bridged.hw,
                    candidate,
                    handles[0].clone(),
                    (lhs_ptr, lhs_bytes),
                    &l_shape,
                    &l_strides,
                    handles[1].clone(),
                    (rhs_ptr, rhs_bytes),
                    &r_shape,
                    &r_strides,
                    handles[2].clone(),
                    (out_ptr, out_bytes),
                    &o_shape,
                    &o_strides,
                    lhs_elem,
                    rhs_elem,
                    out_elem,
                    reading_tf32 != 0,
                    ws,
                )?;
                prepared_out = Some(prep);
                Ok(())
            })
        })?;

        let prepared =
            prepared_out.ok_or_else(|| "matmul prepare produced no launcher".to_string())?;
        let handle_id =
            bridged
                .prepared
                .insert(PreparedEntry::Matmul(Box::new(PreparedMatmulEntry {
                    prepared,
                    fp: fp_cfg,
                })));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Prepares a compiled fused-epilogue CubeK matmul once on `device_index` and
/// returns its bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// All array pointers must cover their declared counts; C strings must be
/// NUL-terminated; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_fused_matmul(
    device_index: u32,
    stream: u64,
    lhs_ptr: u64,
    lhs_bytes: u64,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    rank: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    acc_dtype: *const c_char,
    reading_tf32: i32,
    epilogue_descriptor: *const c_char,
    epilogue_input_id: *const c_char,
    epilogue_ptrs: *const u64,
    epilogue_bytes: *const u64,
    epilogue_count: u32,
    candidate_name: *const c_char,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let rank = rank as usize;
        if rank != 2 && rank != 3 {
            return Err(format!("fused matmul rank must be 2 or 3, got {rank}"));
        }
        if lhs_shape.is_null()
            || lhs_strides.is_null()
            || rhs_shape.is_null()
            || rhs_strides.is_null()
        {
            return Err("shape or strides pointer is null".into());
        }
        let l_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_shape.add(i) as usize })
            .collect();
        let l_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *lhs_strides.add(i) as usize })
            .collect();
        let r_shape: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_shape.add(i) as usize })
            .collect();
        let r_strides: Vec<usize> = (0..rank)
            .map(|i| unsafe { *rhs_strides.add(i) as usize })
            .collect();

        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let acc_elem = parse_elem(acc_dtype, "acc_dtype")?;
        let desc_str = unsafe { read_cstr(epilogue_descriptor, "epilogue_descriptor")? };
        let input_id = unsafe { read_cstr(epilogue_input_id, "epilogue_input_id")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };

        let parsed = ParsedMatmulEpilogue::parse(desc_str, input_id).map_err(|e| format!("{e}"))?;
        let ep_count = epilogue_count as usize;
        if ep_count != parsed.total_buffers {
            return Err(format!(
                "fused matmul received {ep_count} epilogue buffers, descriptor declares {}",
                parsed.total_buffers
            ));
        }
        if ep_count > 0 && (epilogue_ptrs.is_null() || epilogue_bytes.is_null()) {
            return Err("epilogue_ptrs or epilogue_bytes pointer is null".into());
        }
        let ep_mem: Vec<(u64, u64)> = (0..ep_count)
            .map(|i| unsafe { (*epilogue_ptrs.add(i), *epilogue_bytes.add(i)) })
            .collect();

        let bridged = device(device_index)?;
        let candidate = bridged.matmul_candidate(cname)?;
        let any_ws = ws_partials_ptr != 0
            || ws_partials_bytes != 0
            || ws_arrivals_ptr != 0
            || ws_arrivals_bytes != 0;
        let has_ws = candidate.settings().uses_workspace() || any_ws;
        if has_ws
            && (ws_partials_ptr == 0
                || ws_partials_bytes == 0
                || ws_arrivals_ptr == 0
                || ws_arrivals_bytes == 0)
        {
            return Err(format!(
                "fused matmul candidate {cname:?} requires a complete workspace"
            ));
        }

        let mut memory = Vec::with_capacity(2 + ep_count + usize::from(has_ws) * 2);
        memory.push((lhs_ptr, lhs_bytes));
        memory.push((rhs_ptr, rhs_bytes));
        memory.extend_from_slice(&ep_mem);
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }

        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<PreparedFusedMatmul> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            with_static_sizes(|| {
                let ws = if has_ws {
                    Some((
                        handles[2 + ep_count].clone(),
                        (ws_partials_ptr, ws_partials_bytes),
                        handles[3 + ep_count].clone(),
                        (ws_arrivals_ptr, ws_arrivals_bytes),
                    ))
                } else {
                    None
                };
                let prep = PreparedFusedMatmul::prepare(
                    client,
                    &bridged.hw,
                    candidate,
                    handles[0].clone(),
                    (lhs_ptr, lhs_bytes),
                    &l_shape,
                    &l_strides,
                    handles[1].clone(),
                    (rhs_ptr, rhs_bytes),
                    &r_shape,
                    &r_strides,
                    lhs_elem,
                    rhs_elem,
                    acc_elem,
                    reading_tf32 != 0,
                    &parsed,
                    &handles[2..2 + ep_count],
                    &ep_mem,
                    ws,
                )?;
                prepared_out = Some(prep);
                Ok(())
            })
        })?;

        let prepared =
            prepared_out.ok_or_else(|| "fused matmul prepare produced no launcher".to_string())?;
        let handle_id = bridged.prepared.insert(PreparedEntry::FusedMatmul(Box::new(
            PreparedFusedMatmulEntry {
                prepared,
                fp: fp_cfg,
            },
        )));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Launches a previously prepared standalone or fused-epilogue CubeK matmul
/// handle on `device_index` / `stream`.
///
/// Returns `BRIDGE_ERR_STALE_HANDLE` (2) if `handle_id` was evicted or
/// released so the caller can transparently re-prepare.
///
/// # Safety
///
/// For fused matmul handles, `epilogue_ptrs` and `epilogue_bytes` must cover
/// `epilogue_count` entries.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared_matmul(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    lhs_ptr: u64,
    lhs_bytes: u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    epilogue_ptrs: *const u64,
    epilogue_bytes: *const u64,
    epilogue_count: u32,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
) -> i32 {
    guarded_status(|| {
        let bridged = match device(device_index) {
            Ok(b) => b,
            Err(e) => return BridgeStatus::Error(e),
        };
        let Some(entry) = bridged.prepared.get(handle_id) else {
            return BridgeStatus::StaleHandle(format!(
                "prepared matmul handle {handle_id} is not present on cuda:{device_index}"
            ));
        };

        let res: Result<(), String> = match entry.as_ref() {
            PreparedEntry::Matmul(m_entry) => {
                (|| {
                    let needs_ws = m_entry.prepared.requires_workspace();
                    if (ws_partials_ptr == 0) != (ws_partials_bytes == 0)
                        || (ws_arrivals_ptr == 0) != (ws_arrivals_bytes == 0)
                    {
                        return Err("matmul workspace pointer/bytes pair must both be zero or both non-zero".into());
                    }
                    if needs_ws && (ws_partials_ptr == 0 || ws_arrivals_ptr == 0) {
                        return Err("prepared split-K matmul requires workspace pointers".into());
                    }
                    let mut memory = vec![
                        (lhs_ptr, lhs_bytes),
                        (rhs_ptr, rhs_bytes),
                        (out_ptr, out_bytes),
                    ];
                    if needs_ws {
                        memory.push((ws_partials_ptr, ws_partials_bytes));
                        memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
                    }
                    bridged.call(stream, m_entry.fp, &memory, |client, handles| {
                        with_static_sizes(|| {
                            let ws = if needs_ws {
                                Some((
                                    handles[3].clone(),
                                    (ws_partials_ptr, ws_partials_bytes),
                                    handles[4].clone(),
                                    (ws_arrivals_ptr, ws_arrivals_bytes),
                                ))
                            } else {
                                None
                            };
                            m_entry.prepared.launch(
                                client,
                                handles[0].clone(),
                                (lhs_ptr, lhs_bytes),
                                handles[1].clone(),
                                (rhs_ptr, rhs_bytes),
                                handles[2].clone(),
                                (out_ptr, out_bytes),
                                ws,
                            )
                        })
                    })
                })()
            }
            PreparedEntry::FusedMatmul(fm_entry) => (|| {
                let ep_count = epilogue_count as usize;
                if ep_count != fm_entry.prepared.total_epilogue_buffers() {
                    return Err(format!(
                        "prepared fused matmul expected {} epilogue buffers, got {ep_count}",
                        fm_entry.prepared.total_epilogue_buffers()
                    ));
                }
                if ep_count > 0 && (epilogue_ptrs.is_null() || epilogue_bytes.is_null()) {
                    return Err("epilogue_ptrs or epilogue_bytes pointer is null".into());
                }
                let ep_mem: Vec<(u64, u64)> = (0..ep_count)
                    .map(|i| unsafe { (*epilogue_ptrs.add(i), *epilogue_bytes.add(i)) })
                    .collect();
                let needs_ws = fm_entry.prepared.requires_workspace();
                if (ws_partials_ptr == 0) != (ws_partials_bytes == 0)
                    || (ws_arrivals_ptr == 0) != (ws_arrivals_bytes == 0)
                {
                    return Err("fused matmul workspace pointer/bytes pair must both be zero or both non-zero".into());
                }
                if needs_ws && (ws_partials_ptr == 0 || ws_arrivals_ptr == 0) {
                    return Err("prepared split-K fused matmul requires workspace pointers".into());
                }
                let mut memory = Vec::with_capacity(2 + ep_count + usize::from(needs_ws) * 2);
                memory.push((lhs_ptr, lhs_bytes));
                memory.push((rhs_ptr, rhs_bytes));
                memory.extend_from_slice(&ep_mem);
                if needs_ws {
                    memory.push((ws_partials_ptr, ws_partials_bytes));
                    memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
                }
                bridged.call(stream, fm_entry.fp, &memory, |client, handles| {
                    with_static_sizes(|| {
                        let ws = if needs_ws {
                            Some((
                                handles[2 + ep_count].clone(),
                                (ws_partials_ptr, ws_partials_bytes),
                                handles[3 + ep_count].clone(),
                                (ws_arrivals_ptr, ws_arrivals_bytes),
                            ))
                        } else {
                            None
                        };
                        fm_entry.prepared.launch(
                            client,
                            handles[0].clone(),
                            (lhs_ptr, lhs_bytes),
                            handles[1].clone(),
                            (rhs_ptr, rhs_bytes),
                            &handles[2..2 + ep_count],
                            &ep_mem,
                            ws,
                        )
                    })
                })
            })(),
            _ => Err(format!(
                "prepared handle {handle_id} is not a matmul handle"
            )),
        };
        match res {
            Ok(()) => BridgeStatus::Ok,
            Err(e) => BridgeStatus::Error(e),
        }
    })
}
