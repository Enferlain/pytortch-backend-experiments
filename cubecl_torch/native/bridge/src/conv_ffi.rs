//! C FFI entry points for bridged CubeK native NHWC Conv2d (forward, `dX`, `dW`)
//! and fused-epilogue templates.

use crate::cache::{PreparedConvEntry, PreparedEntry, PreparedFusedConvEntry};
use crate::conv::{PreparedConv, PreparedFusedConv, list_conv_candidates, parse_conv_op};
use crate::device::device;
use crate::epilogue::ParsedMatmulEpilogue;
use crate::ffi::{BridgeStatus, fp, guarded, guarded_status, parse_elem, read_cstr};
use cubecl::with_static_sizes;
use std::ffi::{CString, c_char};

unsafe fn read_u64_4(ptr: *const u64, name: &str) -> Result<[usize; 4], String> {
    if ptr.is_null() {
        return Err(format!("{name} pointer is null"));
    }
    Ok([
        unsafe { *ptr.add(0) as usize },
        unsafe { *ptr.add(1) as usize },
        unsafe { *ptr.add(2) as usize },
        unsafe { *ptr.add(3) as usize },
    ])
}

/// Lists and ranks deduplicated legal CubeK NHWC Conv2d candidates on
/// `device_index` purely on CPU (zero NVRTC compiles, zero GPU launches) and
/// writes a JSON array to `*out_json` (caller frees via `bridge_free_string`).
///
/// # Safety
///
/// Shape/stride pointers must cover 4 `u64` entries; dtype pointers must be
/// NUL-terminated C strings; `out_json` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_conv_candidates(
    device_index: u32,
    op: u32,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    out_shape: *const u64,
    out_strides: *const u64,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dil_h: u32,
    dil_w: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    out_dtype: *const c_char,
    acc_dtype: *const c_char,
    has_bias: i32,
    reading_tf32: i32,
    has_sink: i32,
    budget: u32,
    out_json: *mut *mut c_char,
) -> i32 {
    guarded(|| {
        if out_json.is_null() {
            return Err("out_json pointer is null".into());
        }
        let conv_op = parse_conv_op(op)?;
        let l_shape = unsafe { read_u64_4(lhs_shape, "lhs_shape")? };
        let l_strides = unsafe { read_u64_4(lhs_strides, "lhs_strides")? };
        let r_shape = unsafe { read_u64_4(rhs_shape, "rhs_shape")? };
        let r_strides = unsafe { read_u64_4(rhs_strides, "rhs_strides")? };
        let o_shape = unsafe { read_u64_4(out_shape, "out_shape")? };
        let o_strides = unsafe { read_u64_4(out_strides, "out_strides")? };
        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let out_elem = parse_elem(out_dtype, "out_dtype")?;
        let acc_elem = parse_elem(acc_dtype, "acc_dtype")?;
        let bridged = device(device_index)?;
        let list = list_conv_candidates(
            bridged,
            conv_op,
            &l_shape,
            &l_strides,
            &r_shape,
            &r_strides,
            &o_shape,
            &o_strides,
            [stride_h as usize, stride_w as usize],
            [pad_h as usize, pad_w as usize],
            [dil_h as usize, dil_w as usize],
            lhs_elem,
            rhs_elem,
            out_elem,
            acc_elem,
            has_bias != 0,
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

/// Prepares a compiled standalone CubeK NHWC Conv2d (forward with/without bias,
/// backward `dX`, or backward `dW`) once on `device_index` and returns its
/// bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// Shape/stride pointers must cover 4 `u64` entries; string pointers must be
/// NUL-terminated; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_conv(
    device_index: u32,
    stream: u64,
    op: u32,
    lhs_ptr: u64,
    lhs_bytes: u64,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    bias_ptr: u64,
    bias_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    out_shape: *const u64,
    out_strides: *const u64,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dil_h: u32,
    dil_w: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    out_dtype: *const c_char,
    reading_tf32: i32,
    candidate_name: *const c_char,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let conv_op = parse_conv_op(op)?;
        let l_shape = unsafe { read_u64_4(lhs_shape, "lhs_shape")? };
        let l_strides = unsafe { read_u64_4(lhs_strides, "lhs_strides")? };
        let r_shape = unsafe { read_u64_4(rhs_shape, "rhs_shape")? };
        let r_strides = unsafe { read_u64_4(rhs_strides, "rhs_strides")? };
        let o_shape = unsafe { read_u64_4(out_shape, "out_shape")? };
        let o_strides = unsafe { read_u64_4(out_strides, "out_strides")? };
        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let out_elem = parse_elem(out_dtype, "out_dtype")?;
        let cand_name = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let fp_cfg = fp(contraction, precise_division);

        let bridged = device(device_index)?;
        let cand = bridged.conv_candidate(cand_name)?;
        if (bias_ptr == 0) != (bias_bytes == 0) {
            return Err("conv bias_ptr and bias_bytes must both be zero or both non-zero".into());
        }
        let has_bias = bias_ptr != 0;

        let mut memory: Vec<(u64, u64)> = vec![
            (lhs_ptr, lhs_bytes),
            (rhs_ptr, rhs_bytes),
            (out_ptr, out_bytes),
        ];
        if has_bias {
            memory.push((bias_ptr, bias_bytes));
        }

        let mut prepared_out: Option<PreparedConv> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            let bias_arg = if has_bias {
                Some((handles[3].clone(), (bias_ptr, bias_bytes)))
            } else {
                None
            };
            let prep = with_static_sizes(|| {
                PreparedConv::prepare(
                    client,
                    cand,
                    conv_op,
                    handles[0].clone(),
                    (lhs_ptr, lhs_bytes),
                    &l_shape,
                    &l_strides,
                    handles[1].clone(),
                    (rhs_ptr, rhs_bytes),
                    &r_shape,
                    &r_strides,
                    bias_arg,
                    handles[2].clone(),
                    (out_ptr, out_bytes),
                    &o_shape,
                    &o_strides,
                    [stride_h as usize, stride_w as usize],
                    [pad_h as usize, pad_w as usize],
                    [dil_h as usize, dil_w as usize],
                    lhs_elem,
                    rhs_elem,
                    out_elem,
                    reading_tf32 != 0,
                )
            })?;
            prepared_out = Some(prep);
            Ok(())
        })?;

        let entry = PreparedEntry::Conv(Box::new(PreparedConvEntry {
            prepared: prepared_out.expect("prepared set above"),
            fp: fp_cfg,
        }));
        let id = bridged.prepared.insert(entry);
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = id };
        Ok(())
    })
}

/// Prepares a compiled fused-epilogue CubeK NHWC Conv2d once on `device_index`
/// and returns its bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// Shape/stride pointers must cover 4 `u64` entries; `epilogue_ptrs` and
/// `epilogue_bytes` must cover `n_epilogue` entries; string pointers must be
/// NUL-terminated; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_fused_conv(
    device_index: u32,
    stream: u64,
    op: u32,
    lhs_ptr: u64,
    lhs_bytes: u64,
    lhs_shape: *const u64,
    lhs_strides: *const u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    rhs_shape: *const u64,
    rhs_strides: *const u64,
    out_shape: *const u64,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dil_h: u32,
    dil_w: u32,
    lhs_dtype: *const c_char,
    rhs_dtype: *const c_char,
    acc_dtype: *const c_char,
    reading_tf32: i32,
    candidate_name: *const c_char,
    descriptor_json: *const c_char,
    input_id: *const c_char,
    epilogue_ptrs: *const u64,
    epilogue_bytes: *const u64,
    n_epilogue: u32,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let conv_op = parse_conv_op(op)?;
        let l_shape = unsafe { read_u64_4(lhs_shape, "lhs_shape")? };
        let l_strides = unsafe { read_u64_4(lhs_strides, "lhs_strides")? };
        let r_shape = unsafe { read_u64_4(rhs_shape, "rhs_shape")? };
        let r_strides = unsafe { read_u64_4(rhs_strides, "rhs_strides")? };
        let o_shape = unsafe { read_u64_4(out_shape, "out_shape")? };
        let lhs_elem = parse_elem(lhs_dtype, "lhs_dtype")?;
        let rhs_elem = parse_elem(rhs_dtype, "rhs_dtype")?;
        let acc_elem = parse_elem(acc_dtype, "acc_dtype")?;
        let cand_name = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let desc_str = unsafe { read_cstr(descriptor_json, "descriptor_json")? };
        let in_id = unsafe { read_cstr(input_id, "input_id")? };
        let parsed = ParsedMatmulEpilogue::parse(desc_str, in_id).map_err(|e| format!("{e}"))?;
        let n_ep = n_epilogue as usize;
        if n_ep > 0 && (epilogue_ptrs.is_null() || epilogue_bytes.is_null()) {
            return Err("epilogue_ptrs or epilogue_bytes is null".into());
        }
        let ep_mem: Vec<(u64, u64)> = (0..n_ep)
            .map(|i| unsafe { (*epilogue_ptrs.add(i), *epilogue_bytes.add(i)) })
            .collect();
        let fp_cfg = fp(contraction, precise_division);

        let bridged = device(device_index)?;
        let cand = bridged.conv_candidate(cand_name)?;

        let mut memory: Vec<(u64, u64)> = Vec::with_capacity(2 + n_ep);
        memory.push((lhs_ptr, lhs_bytes));
        memory.push((rhs_ptr, rhs_bytes));
        memory.extend_from_slice(&ep_mem);

        let mut prepared_out: Option<PreparedFusedConv> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            let prep = with_static_sizes(|| {
                PreparedFusedConv::prepare(
                    client,
                    cand,
                    conv_op,
                    handles[0].clone(),
                    (lhs_ptr, lhs_bytes),
                    &l_shape,
                    &l_strides,
                    handles[1].clone(),
                    (rhs_ptr, rhs_bytes),
                    &r_shape,
                    &r_strides,
                    &o_shape,
                    [stride_h as usize, stride_w as usize],
                    [pad_h as usize, pad_w as usize],
                    [dil_h as usize, dil_w as usize],
                    lhs_elem,
                    rhs_elem,
                    acc_elem,
                    reading_tf32 != 0,
                    &parsed,
                    &handles[2..2 + n_ep],
                    &ep_mem,
                )
            })?;
            prepared_out = Some(prep);
            Ok(())
        })?;

        let entry = PreparedEntry::FusedConv(Box::new(PreparedFusedConvEntry {
            prepared: prepared_out.expect("prepared set above"),
            fp: fp_cfg,
        }));
        let id = bridged.prepared.insert(entry);
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = id };
        Ok(())
    })
}

/// Launches a previously prepared standalone or fused-epilogue CubeK NHWC Conv2d
/// handle on `stream` with zero recompilation and zero host allocations.
///
/// Returns `BRIDGE_ERR_STALE_HANDLE` (`-2`) if `handle_id` was evicted or
/// released.
///
/// # Safety
///
/// For fused conv handles, `epilogue_ptrs` and `epilogue_bytes` must cover
/// `n_epilogue` entries; every non-zero device pointer must cover its declared
/// byte length on `device_index`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared_conv(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    lhs_ptr: u64,
    lhs_bytes: u64,
    rhs_ptr: u64,
    rhs_bytes: u64,
    bias_ptr: u64,
    bias_bytes: u64,
    out_ptr: u64,
    out_bytes: u64,
    epilogue_ptrs: *const u64,
    epilogue_bytes: *const u64,
    n_epilogue: u32,
) -> i32 {
    guarded_status(|| {
        let bridged = match device(device_index) {
            Ok(b) => b,
            Err(e) => return BridgeStatus::Error(e),
        };
        let Some(entry) = bridged.prepared.get(handle_id) else {
            return BridgeStatus::StaleHandle(format!(
                "prepared conv handle {handle_id} not found on cuda:{device_index}"
            ));
        };

        let res = match entry.as_ref() {
            PreparedEntry::Conv(ce) => {
                let has_bias = ce.prepared.has_bias();
                if (bias_ptr == 0) != (bias_bytes == 0) {
                    Err("conv bias_ptr and bias_bytes must both be zero or both non-zero".into())
                } else if has_bias && bias_ptr == 0 {
                    Err("conv handle prepared with bias requires bias pointer at launch".into())
                } else if !has_bias && bias_ptr != 0 {
                    Err("conv handle prepared without bias cannot receive a bias pointer".into())
                } else {
                    let mut memory: Vec<(u64, u64)> = vec![
                        (lhs_ptr, lhs_bytes),
                        (rhs_ptr, rhs_bytes),
                        (out_ptr, out_bytes),
                    ];
                    if has_bias {
                        memory.push((bias_ptr, bias_bytes));
                    }
                    bridged.call(stream, ce.fp, &memory, |client, handles| {
                        let bias_arg = if has_bias {
                            Some((handles[3].clone(), (bias_ptr, bias_bytes)))
                        } else {
                            None
                        };
                        with_static_sizes(|| {
                            ce.prepared.launch(
                                client,
                                handles[0].clone(),
                                (lhs_ptr, lhs_bytes),
                                handles[1].clone(),
                                (rhs_ptr, rhs_bytes),
                                bias_arg,
                                handles[2].clone(),
                                (out_ptr, out_bytes),
                            )
                        })
                    })
                }
            }
            PreparedEntry::FusedConv(fce) => {
                let n_ep = n_epilogue as usize;
                if n_ep != fce.prepared.total_epilogue_buffers() {
                    Err(format!(
                        "fused conv handle expected {} epilogue buffers, got {n_ep}",
                        fce.prepared.total_epilogue_buffers()
                    ))
                } else if n_ep > 0 && (epilogue_ptrs.is_null() || epilogue_bytes.is_null()) {
                    Err("epilogue_ptrs or epilogue_bytes is null".into())
                } else {
                    let ep_mem: Vec<(u64, u64)> = (0..n_ep)
                        .map(|i| unsafe { (*epilogue_ptrs.add(i), *epilogue_bytes.add(i)) })
                        .collect();
                    let mut memory: Vec<(u64, u64)> = Vec::with_capacity(2 + n_ep);
                    memory.push((lhs_ptr, lhs_bytes));
                    memory.push((rhs_ptr, rhs_bytes));
                    memory.extend_from_slice(&ep_mem);
                    bridged.call(stream, fce.fp, &memory, |client, handles| {
                        with_static_sizes(|| {
                            fce.prepared.launch(
                                client,
                                handles[0].clone(),
                                (lhs_ptr, lhs_bytes),
                                handles[1].clone(),
                                (rhs_ptr, rhs_bytes),
                                &handles[2..2 + n_ep],
                                &ep_mem,
                            )
                        })
                    })
                }
            }
            _ => Err(format!("prepared handle {handle_id} is not a conv handle")),
        };
        match res {
            Ok(()) => BridgeStatus::Ok,
            Err(e) => BridgeStatus::Error(e),
        }
    })
}
