//! Prepared-handle prepare, warm launch, release, and count FFI entry points.

use crate::cache::{
    ComposedPhysicalKey, PreparedComposedEntry, PreparedEntry, PreparedFusedEntry,
    PreparedReduceEntry,
};
use crate::composed;
use crate::composed_ffi::parsed_composed;
use crate::device::{DEVICES, device};
use crate::ffi::{BridgeStatus, fp, guarded, guarded_status, parse_elem, ptr_align, read_cstr};
use crate::fused;
use crate::reduce_ffi::parsed_fused;
use cubecl::ir::{ElemType, settings::NarrowBindings};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::with_static_sizes;
use cubek_reduce::ReduceOperation;
use cubek_reduce::compose::ComposeCandidate;
use cubek_reduce::kernels::{PreparedReduceLaunch, ReduceElements, ReduceTensors, ReduceWorkspace};
use cubek_std::Hardware;
use std::ffi::c_char;
use std::sync::{Arc, OnceLock};

/// Prepares a stored-buffer CubeK sum reduction once on `device_index` and
/// returns its bounded table handle ID in `*out_handle` (monotonic, never 0).
///
/// # Safety
///
/// `shape`, `strides`, `out_shape`, `out_strides` must hold `rank` `u64`
/// values; `input_dtype`, `acc_dtype`, `output_dtype`, `candidate_name` must
/// be NUL-terminated C strings; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_reduce(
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
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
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
        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<PreparedReduceLaunch> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
            // SAFETY: caller guarantees shapes/strides stay within registered bounds.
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
            let run = || candidate.prepare_launch(&tensors);
            let launcher = match static_sizes {
                0 => run(),
                _ => with_static_sizes(run),
            }
            .map_err(|e| format!("{e}"))?;
            prepared_out = Some(launcher);
            Ok(())
        })?;
        let launcher =
            prepared_out.ok_or_else(|| "reduce prepare produced no launcher".to_string())?;
        let requires_workspace = launcher.requires_workspace();
        let handle_id = bridged
            .prepared
            .insert(PreparedEntry::Reduce(PreparedReduceEntry {
                launcher,
                fp: fp_cfg,
                min_input_bytes: input_bytes,
                min_out_bytes: out_bytes,
                requires_workspace,
            }));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Prepares a fused prologue+epilogue CubeK reduction once on `device_index`
/// and returns its bounded table handle ID in `*out_handle`.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_fused_reduce(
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
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let layout_str = unsafe { read_cstr(layout, "layout")? };
        let cname = unsafe { read_cstr(candidate_name, "candidate_name")? };
        let parsed = parsed_fused(desc_str, layout_str)?;
        let count = count as usize;
        if parsed.elems.len() != count {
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
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return Err("pointers or bytes pointer is null".into());
        }
        let mut memory: Vec<(u64, u64)> = (0..count)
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
        if has_ws {
            memory.push((ws_partials_ptr, ws_partials_bytes));
            memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
            memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
        }
        let fp_cfg = fp(contraction, precise_division);
        let mut prepared_out: Option<fused::PreparedFusedReduce> = None;
        bridged.call(stream, fp_cfg, &memory, |client, handles| {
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
            let prep = fused::prepare(
                client,
                candidate,
                &parsed.body,
                parsed.elements,
                parsed.elems.clone(),
                &buffers,
                workspace,
            )?;
            prepared_out = Some(prep);
            Ok(())
        })?;
        let prepared =
            prepared_out.ok_or_else(|| "fused prepare produced no launcher".to_string())?;
        let handle_id =
            bridged
                .prepared
                .insert(PreparedEntry::FusedReduce(Box::new(PreparedFusedEntry {
                    prepared,
                    fp: fp_cfg,
                })));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Prepares a composed schema-3 CubeK reduction once on `device_index` and
/// returns its bounded table handle ID in `*out_handle`.
///
/// Preserves CubeK's ownership of candidate selection (`select_by_rule` +
/// `try_prepare_problem`). For dynamic (`static_sizes == 0`) shapes, reuses a
/// previously compiled [`PreparedComposeLaunch`] only when the exact
/// `(ComposeBlueprint, ProgramSpec, active_elems, num_scalars, has_outer_rows,
/// reduced_extent, fp, narrow_mask)` matches.
///
/// # Safety
///
/// `descriptor`, `layout`, and `candidate_name` must be NUL-terminated C
/// strings; `pointers` and `bytes` must point to `count` `u64` values each;
/// `scalars` must point to `scalar_count` `i64` values when `scalar_count > 0`;
/// `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_composed_reduce(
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
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("out_handle pointer is null".into());
        }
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
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        parsed.body.validate_runtime_extents(&runtime_scalars)?;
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
        let buf_aligns: Vec<usize> = memory.iter().map(|&(ptr, _)| ptr_align(ptr)).collect();
        let bridged = device(device_index)?;
        let problem = parsed.body.problem();
        let candidate = if matches!(cname, "CUBEK_RULE" | "cubek_rule") {
            let hw = Hardware::from_client(&bridged.client);
            let selected = ComposeCandidate::select_by_rule(&hw, &problem).ok_or_else(|| {
                "CUBEK_RULE found no applicable composed reduce candidate".to_string()
            })?;
            bridged.composed_candidate(&selected)?
        } else {
            bridged.composed_candidate(cname)?
        };
        let fp_cfg = fp(contraction, precise_division);
        let is_static = static_sizes != 0;

        // Ask CubeK for the exact physical preparation first (`ComposeBlueprint`).
        let cube_prep = candidate
            .try_prepare_problem(&problem)
            .map_err(|e| format!("{e}"))?;
        let is_held = cube_prep.is_held();
        let lane_count = cube_prep.lane_count();
        let active_raw = if is_held {
            &parsed.body.held_buffers
        } else {
            &parsed.body.streaming_buffers
        };
        let program_spec = Arc::new(composed::build_program_spec(
            &parsed.body.semantic,
            is_held,
            lane_count,
            &buf_aligns,
            &runtime_scalars,
        ));
        let active_elems: Vec<(ElemType, bool)> = active_raw
            .iter()
            .map(|&(desc_idx, writable)| (parsed.elems[desc_idx], writable))
            .collect();
        let mut narrow_mask = 0u64;
        for (pos, &(desc_idx, _)) in active_raw.iter().enumerate() {
            if pos < 64 && NarrowBindings::fits_size_bytes(memory[desc_idx].1) {
                narrow_mask |= 1u64 << pos;
            }
        }

        // For dynamic shapes (`static_sizes == false`), reuse an already-prepared
        // `PreparedComposeLaunch` ONLY when the exact physical key matches.
        let phys_key = (!is_static).then(|| ComposedPhysicalKey {
            blueprint: cube_prep.blueprint().clone(),
            program_spec: Arc::clone(&program_spec),
            active_elems,
            num_scalars: parsed.body.num_scalars,
            has_outer_rows: parsed.body.has_outer_rows,
            reduced_extent: problem.reduced_extent(),
            fp: fp_cfg,
            narrow_mask,
        });

        let prepared = if let Some(key) = &phys_key
            && let Some(reused_launcher) = bridged.composed_physical.get(key)
        {
            let prep = composed::PreparedComposedReduce::from_reused_launcher(
                reused_launcher,
                Arc::clone(&parsed.body.semantic),
                program_spec,
                &runtime_scalars,
                problem.row_count(),
                problem.reduced_extent(),
                is_held,
            )?;
            for (i, ((_, size), (elem, &min_len))) in memory
                .iter()
                .zip(parsed.elems.iter().zip(prep.min_buffer_lens()))
                .enumerate()
            {
                let len = *size as usize / elem.size();
                if len < min_len {
                    return Err(format!(
                        "prepared composed reduce: buffer {i} too small ({len} < {min_len} elements)"
                    ));
                }
            }
            prep
        } else {
            let mut prepared_out: Option<composed::PreparedComposedReduce> = None;
            bridged.call(stream, fp_cfg, &memory, |client, handles| {
                let buffers: Vec<(Handle, ElemType, usize)> = handles
                    .iter()
                    .zip(&parsed.elems)
                    .zip(&memory)
                    .map(|((handle, elem), (_, size))| {
                        let len = *size as usize / elem.size();
                        (handle.clone(), *elem, len)
                    })
                    .collect();
                let prep = composed::prepare_with_aligns(
                    client,
                    candidate,
                    &parsed.body,
                    &buffers,
                    &buf_aligns,
                    &runtime_scalars,
                    is_static,
                )?;
                prepared_out = Some(prep);
                Ok(())
            })?;
            let prep =
                prepared_out.ok_or_else(|| "composed prepare produced no launcher".to_string())?;
            if let Some(key) = phys_key {
                bridged
                    .composed_physical
                    .insert(key, prep.launcher().clone());
            }
            prep
        };

        let handle_id = bridged
            .prepared
            .insert(PreparedEntry::ComposedReduce(Box::new(
                PreparedComposedEntry {
                    prepared,
                    fp: fp_cfg,
                },
            )));
        // SAFETY: `out_handle` is checked non-null above.
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Launches a previously prepared bridge handle (`Reduce`, `FusedReduce`, or
/// `ComposedReduce`) with fresh runtime pointers, byte spans, canonical packed
/// scalars, and optional workspace pointers.
///
/// Resolves `handle_id` strictly BEFORE binding the stream, registering
/// external handles, or enqueueing any GPU work. Returns
/// [`BRIDGE_ERR_STALE_HANDLE`] (`2`) if `handle_id` is absent/evicted/released.
///
/// # Safety
///
/// `pointers` and `bytes` must point to `count` `u64` values each when
/// `count > 0`; `scalars` must point to `scalar_count` `i64` values when
/// `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    ws_partials_ptr: u64,
    ws_partials_bytes: u64,
    ws_partial_indices_ptr: u64,
    ws_partial_indices_bytes: u64,
    ws_arrivals_ptr: u64,
    ws_arrivals_bytes: u64,
) -> i32 {
    guarded_status(|| {
        let bridged = match device(device_index) {
            Ok(b) => b,
            Err(e) => return BridgeStatus::Error(e),
        };
        // Step 1 (pre-enqueue): resolve handle_id under read lock and clone Arc
        // BEFORE touching stream, handles, workspace, or GPU.
        let Some(entry) = bridged.prepared.get(handle_id) else {
            return BridgeStatus::StaleHandle(format!(
                "prepared handle {handle_id} is not present on cuda:{device_index}"
            ));
        };

        let count = count as usize;
        if count > 0 && (pointers.is_null() || bytes.is_null()) {
            return BridgeStatus::Error("pointers or bytes pointer is null".into());
        }
        let scalar_count = scalar_count as usize;
        if scalar_count > 0 && scalars.is_null() {
            return BridgeStatus::Error("scalars pointer is null".into());
        }

        let res = match entry.as_ref() {
            PreparedEntry::Reduce(red) => (|| -> Result<(), String> {
                if count != 2 {
                    return Err(format!(
                        "prepared reduce expects 2 buffers (input, out), got {count}"
                    ));
                }
                if scalar_count != 0 {
                    return Err(format!(
                        "prepared reduce expects 0 runtime scalars, got {scalar_count}"
                    ));
                }
                // SAFETY: caller passed `count == 2` pointers and byte lengths.
                let (in_ptr, in_bytes) = unsafe { (*pointers, *bytes) };
                let (out_ptr, out_bytes) = unsafe { (*pointers.add(1), *bytes.add(1)) };
                if in_ptr % 16 != 0 || out_ptr % 16 != 0 {
                    return Err(
                        "prepared reduce requires 16-byte aligned input and output pointers".into(),
                    );
                }
                if in_bytes < red.min_input_bytes || out_bytes < red.min_out_bytes {
                    return Err(format!(
                        "prepared reduce buffer spans ({in_bytes}, {out_bytes}) smaller than prepared ({}, {})",
                        red.min_input_bytes, red.min_out_bytes
                    ));
                }
                let has_ws =
                    red.requires_workspace || ws_partials_bytes > 0 || ws_arrivals_bytes > 0;
                if has_ws
                    && (ws_partials_ptr == 0
                        || ws_partials_bytes == 0
                        || ws_arrivals_ptr == 0
                        || ws_arrivals_bytes == 0)
                {
                    return Err("prepared reduce requires a complete workspace".into());
                }
                let mut memory = [(0u64, 0u64); 5];
                memory[0] = (in_ptr, in_bytes);
                memory[1] = (out_ptr, out_bytes);
                let mem_len = if has_ws {
                    memory[2] = (ws_partials_ptr, ws_partials_bytes);
                    memory[3] = (ws_partial_indices_ptr, ws_partial_indices_bytes);
                    memory[4] = (ws_arrivals_ptr, ws_arrivals_bytes);
                    5
                } else {
                    2
                };
                bridged.call(stream, red.fp, &memory[..mem_len], |client, handles| {
                    let ws = has_ws.then(|| ReduceWorkspace {
                        partials: handles[2].clone(),
                        partial_indices: handles[3].clone(),
                        arrivals: handles[4].clone(),
                    });
                    red.launcher
                        .launch(
                            client,
                            handles[0].clone(),
                            handles[1].clone(),
                            None,
                            ws.as_ref(),
                        )
                        .map_err(|e| format!("{e}"))
                })
            })(),
            PreparedEntry::FusedReduce(fused_entry) => (|| -> Result<(), String> {
                let elems = fused_entry.prepared.declared_elems();
                if count != elems.len() {
                    return Err(format!(
                        "prepared fused reduce: {count} buffers for {} declared",
                        elems.len()
                    ));
                }
                if scalar_count != 0 {
                    return Err(format!(
                        "prepared fused reduce expects 0 runtime scalars, got {scalar_count}"
                    ));
                }
                let has_ws = fused_entry.prepared.requires_workspace()
                    || ws_partials_bytes > 0
                    || ws_arrivals_bytes > 0;
                if has_ws
                    && (ws_partials_ptr == 0
                        || ws_partials_bytes == 0
                        || ws_arrivals_ptr == 0
                        || ws_arrivals_bytes == 0)
                {
                    return Err("prepared fused reduce requires a complete workspace".into());
                }
                let mut memory: Vec<(u64, u64)> =
                    Vec::with_capacity(count + if has_ws { 3 } else { 0 });
                for (i, elem) in elems.iter().enumerate() {
                    // SAFETY: caller passed `count == elems.len()` pointers and byte lengths.
                    let (ptr, size) = unsafe { (*pointers.add(i), *bytes.add(i)) };
                    let elem_bytes = elem.size() as u64;
                    if size % elem_bytes != 0 {
                        return Err(format!(
                            "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                        ));
                    }
                    memory.push((ptr, size));
                }
                if has_ws {
                    memory.push((ws_partials_ptr, ws_partials_bytes));
                    memory.push((ws_partial_indices_ptr, ws_partial_indices_bytes));
                    memory.push((ws_arrivals_ptr, ws_arrivals_bytes));
                }
                bridged.call(stream, fused_entry.fp, &memory, |client, handles| {
                    let buffers: Vec<(Handle, ElemType, usize)> = handles[..count]
                        .iter()
                        .zip(elems)
                        .zip(&memory[..count])
                        .map(|((handle, elem), (_, size))| {
                            let len = *size as usize / elem.size();
                            (handle.clone(), *elem, len)
                        })
                        .collect();
                    let ws = has_ws.then(|| ReduceWorkspace {
                        partials: handles[count].clone(),
                        partial_indices: handles[count + 1].clone(),
                        arrivals: handles[count + 2].clone(),
                    });
                    fused_entry.prepared.launch(client, &buffers, ws.as_ref())
                })
            })(),
            PreparedEntry::ComposedReduce(comp_entry) => (|| -> Result<(), String> {
                let elems = comp_entry.prepared.declared_elems();
                if count != elems.len() {
                    return Err(format!(
                        "prepared composed reduce: {count} buffers for {} declared",
                        elems.len()
                    ));
                }
                if scalar_count != comp_entry.prepared.num_scalars() {
                    return Err(format!(
                        "prepared composed reduce: {scalar_count} scalars for {} declared",
                        comp_entry.prepared.num_scalars()
                    ));
                }
                // SAFETY: caller passed `count` pointers/sizes and `scalar_count` scalars.
                let runtime_scalars: &[i64] = if scalar_count == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(scalars, scalar_count) }
                };
                let mut memory: Vec<(u64, u64)> = Vec::with_capacity(count);
                let mut buf_aligns: Vec<usize> = Vec::with_capacity(count);
                for (i, elem) in elems.iter().enumerate() {
                    let (ptr, size) = unsafe { (*pointers.add(i), *bytes.add(i)) };
                    let elem_bytes = elem.size() as u64;
                    if size % elem_bytes != 0 {
                        return Err(format!(
                            "buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
                        ));
                    }
                    memory.push((ptr, size));
                    buf_aligns.push(ptr_align(ptr));
                }
                bridged.call(stream, comp_entry.fp, &memory, |client, handles| {
                    let buffers: Vec<(Handle, ElemType, usize)> = handles
                        .iter()
                        .zip(elems)
                        .zip(&memory)
                        .map(|((handle, elem), (_, size))| {
                            let len = *size as usize / elem.size();
                            (handle.clone(), *elem, len)
                        })
                        .collect();
                    comp_entry
                        .prepared
                        .launch(client, &buffers, &buf_aligns, runtime_scalars)
                })
            })(),
            PreparedEntry::Scan(_) => {
                Err("prepared scan handle must be launched via bridge_launch_prepared_scan".into())
            }
            PreparedEntry::Sort(_) => {
                Err("prepared sort handle must be launched via bridge_launch_prepared_sort".into())
            }
            PreparedEntry::Matmul(_) | PreparedEntry::FusedMatmul(_) => Err(
                "prepared matmul handle must be launched via bridge_launch_prepared_matmul".into(),
            ),
            PreparedEntry::Conv(_) | PreparedEntry::FusedConv(_) => {
                Err("prepared conv handle must be launched via bridge_launch_prepared_conv".into())
            }
        };
        match res {
            Ok(()) => BridgeStatus::Ok,
            Err(e) => BridgeStatus::Error(e),
        }
    })
}

/// Releases a prepared handle from `device_index`'s bounded handle table.
///
/// Idempotent: releasing an already-evicted or unknown handle succeeds (`0`).
/// Active launches holding an `Arc<PreparedEntry>` and captured CUDA graphs
/// are unaffected.
#[unsafe(no_mangle)]
pub extern "C" fn bridge_release_prepared(device_index: u32, handle_id: u64) -> i32 {
    guarded(|| {
        if let Some(bridged) = DEVICES.get(device_index as usize).and_then(OnceLock::get) {
            let _ = bridged.prepared.remove(handle_id);
        }
        Ok(())
    })
}

/// Returns the current number of live entries in `device_index`'s bounded
/// prepared handle table (or `0` if the device is not yet initialized; `-1` if
/// `device_index` is out of range).
#[unsafe(no_mangle)]
pub extern "C" fn bridge_prepared_count(device_index: u32) -> i64 {
    let Some(slot) = DEVICES.get(device_index as usize) else {
        return -1;
    };
    match slot.get() {
        Some(bridged) => bridged.prepared.len() as i64,
        None => 0,
    }
}
