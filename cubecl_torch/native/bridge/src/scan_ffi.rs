//! FFI entry points for `cubek-scan` (workspace query, direct launch, prepared
//! handle creation, and zero-overhead prepared launch).

use crate::cache::{PreparedEntry, PreparedScanEntry};
use crate::device::{Bridged, device};
use crate::ffi::{BridgeStatus, fp, guarded, guarded_status, read_cstr};
use crate::fusion::RecordedBuffer;
use crate::scan::{ParsedScan, RecordedScanArgLaunch, RecordedScanProgram};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::with_static_sizes;
use cubek_scan::{ScanBlueprint, ScanMode, launch_scan, select_blueprint};
use cubek_std::Hardware;
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::c_char;
use std::sync::{Arc, OnceLock, RwLock};

type ScanCache = RwLock<HashMap<String, Arc<ParsedScan>>>;
static SCAN_CACHE: OnceLock<ScanCache> = OnceLock::new();

fn parsed_scan(desc_str: &str) -> Result<Arc<ParsedScan>, String> {
    let cache = SCAN_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("scan cache lock poisoned")
        .get(desc_str)
        .cloned()
    {
        return Ok(hit);
    }
    let desc: Value =
        serde_json::from_str(desc_str).map_err(|e| format!("scan descriptor: {e}"))?;
    let parsed = Arc::new(ParsedScan::parse(&desc)?);
    let mut map = cache.write().expect("scan cache lock poisoned");
    if map.len() >= 1024 {
        map.clear();
    }
    map.insert(desc_str.to_owned(), parsed.clone());
    Ok(parsed)
}

fn select_scan_blueprint(
    hw: &Hardware,
    parsed: &ParsedScan,
    problem: &cubek_scan::ScanProblem,
) -> Result<ScanBlueprint, String> {
    let mut bp = select_blueprint(hw, problem).map_err(|e| format!("scan blueprint: {e}"))?;
    if parsed.force_multipass && bp.mode == ScanMode::SplitDecoupledLookback {
        bp.mode = ScanMode::MultiPass;
        bp.status_format = None;
    }
    Ok(bp)
}

fn validate_and_build_memory(
    parsed: &ParsedScan,
    pointers: *const u64,
    bytes: *const u64,
    count: usize,
    ws_ptr: u64,
    ws_bytes: u64,
    ws_words_needed: usize,
) -> Result<(Vec<(u64, u64)>, bool), String> {
    if parsed.elems.len() != count {
        return Err(format!(
            "scan: {count} buffers passed for {} declared",
            parsed.elems.len()
        ));
    }
    if count > 0 && (pointers.is_null() || bytes.is_null()) {
        return Err("scan: pointers or bytes pointer is null".into());
    }
    let mut memory: Vec<(u64, u64)> = (0..count)
        .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
        .collect();
    for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
        let elem_bytes = elem.size() as u64;
        if *size % elem_bytes != 0 {
            return Err(format!(
                "scan: buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
            ));
        }
    }
    let has_ws = ws_words_needed > 0;
    if has_ws {
        let needed_bytes = (ws_words_needed as u64)
            .checked_mul(8)
            .ok_or("scan workspace size overflow")?;
        if ws_ptr == 0 || !ws_ptr.is_multiple_of(8) || ws_bytes < needed_bytes {
            return Err(format!(
                "scan: workspace invalid or too small (ptr={ws_ptr:#x}, {ws_bytes} < {needed_bytes} bytes)"
            ));
        }
        memory.push((ws_ptr, ws_bytes));
    }
    Ok((memory, has_ws))
}

#[allow(clippy::too_many_arguments)]
fn run_scan_on_bridged(
    bridged: &Bridged,
    stream: u64,
    fp_comp: cubecl::FpCompilation,
    parsed: &ParsedScan,
    blueprint: &ScanBlueprint,
    outer_numel: usize,
    scan_extent: usize,
    memory: &[(u64, u64)],
    has_ws: bool,
    ws_words_needed: usize,
    runtime_scalars: &[i64],
    static_sizes: bool,
) -> Result<(), String> {
    let problem = parsed.problem(outer_numel, scan_extent);
    let buf_count = parsed.elems.len();
    bridged.call(stream, fp_comp, memory, |client, handles| {
        let buf_handles: Vec<(Handle, cubecl::ir::ElemType, usize, bool)> = (0..buf_count)
            .map(|i| {
                let elem = parsed.elems[i];
                let len = memory[i].1 as usize / elem.size();
                (handles[i].clone(), elem, len, parsed.writables[i])
            })
            .collect();
        let workspace = if has_ws {
            Some((handles[buf_count].clone(), ws_words_needed))
        } else {
            None
        };
        let make_arg = || {
            let mut seq = SequenceArg::<RecordedBuffer>::new();
            for (handle, elem, len, writable) in &buf_handles {
                // SAFETY: caller guarantees handle covers `*len` elements of `*elem`.
                let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
                seq.push((arg, *elem, *writable));
            }
            let rseq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
            RecordedScanArgLaunch::new(seq, rseq, Arc::clone(&parsed.spec))
        };
        let run = || {
            launch_scan::<RecordedScanProgram>(client, blueprint, &problem, make_arg, workspace)
                .map_err(|e| format!("cubek-scan launch: {e}"))
        };
        match static_sizes {
            false => run(),
            true => with_static_sizes(run),
        }
    })
}

/// Queries the required `u64` workspace word count (0 for `SingleCube`, >0 for
/// `SplitDecoupledLookback` / `MultiPass`) for a scan descriptor and `(outer_numel, scan_extent)`.
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated C string; `out_words` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_scan_workspace_words(
    device_index: u32,
    descriptor: *const c_char,
    outer_numel: u64,
    scan_extent: u64,
    out_words: *mut u64,
) -> i32 {
    guarded(|| {
        if out_words.is_null() {
            return Err("out_words pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_scan(desc_str)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let problem = parsed.problem(outer_numel as usize, scan_extent as usize);
        let bp = select_scan_blueprint(&hw, &parsed, &problem)?;
        let words = bp
            .workspace_u64_words(&problem)
            .map_err(|e| format!("scan: {e}"))? as u64;
        unsafe { *out_words = words };
        Ok(())
    })
}

/// Launches a CubeK scan kernel directly (single-cube, decoupled-lookback `SplitScan`, or multi-pass).
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated C string; `pointers` and `bytes` must
/// point to `count` `u64` values; `scalars` must point to `scalar_count` `i64` values.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_scan_launch(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    outer_numel: u64,
    scan_extent: u64,
    ws_ptr: u64,
    ws_bytes: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_scan(desc_str)?;
        let scalar_count = scalar_count as usize;
        if scalar_count != parsed.num_scalars {
            return Err(format!(
                "scan: {scalar_count} scalars passed for {} declared",
                parsed.num_scalars
            ));
        }
        if scalar_count > 0 && scalars.is_null() {
            return Err("scan: scalars pointer is null".into());
        }
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();

        let outer = outer_numel as usize;
        let extent = scan_extent as usize;
        if outer == 0 || extent == 0 {
            return Ok(());
        }

        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let problem = parsed.problem(outer, extent);
        let bp = select_scan_blueprint(&hw, &parsed, &problem)?;
        let ws_words = bp
            .workspace_u64_words(&problem)
            .map_err(|e| format!("scan: {e}"))?;
        let (memory, has_ws) = validate_and_build_memory(
            &parsed,
            pointers,
            bytes,
            count as usize,
            ws_ptr,
            ws_bytes,
            ws_words,
        )?;
        run_scan_on_bridged(
            bridged,
            stream,
            fp(contraction, precise_division),
            &parsed,
            &bp,
            outer,
            extent,
            &memory,
            has_ws,
            ws_words,
            &runtime_scalars,
            static_sizes != 0,
        )
    })
}

/// Prepares a CubeK scan handle for zero-parse warm replays (and CUDA graph capture).
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated C string; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_scan(
    device_index: u32,
    descriptor: *const c_char,
    outer_numel: u64,
    scan_extent: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
    out_ws_words: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() || out_ws_words.is_null() {
            return Err("out_handle or out_ws_words pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_scan(desc_str)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let outer = outer_numel as usize;
        let extent = scan_extent as usize;
        let problem = parsed.problem(outer, extent);
        let bp = select_scan_blueprint(&hw, &parsed, &problem)?;
        let ws_words = bp
            .workspace_u64_words(&problem)
            .map_err(|e| format!("scan: {e}"))? as u64;
        let entry = PreparedEntry::Scan(Box::new(PreparedScanEntry {
            parsed,
            blueprint: bp,
            outer_numel: outer,
            scan_extent: extent,
            static_sizes: static_sizes != 0,
            fp: fp(contraction, precise_division),
        }));
        let id = bridged.prepared.insert(entry);
        unsafe {
            *out_handle = id;
            *out_ws_words = ws_words;
        }
        Ok(())
    })
}

/// Launches a previously prepared CubeK scan handle without JSON reparsing.
///
/// Returns `BRIDGE_ERR_STALE_HANDLE` (`2`) if `handle_id` was evicted or released.
///
/// # Safety
///
/// `pointers` and `bytes` must point to `count` `u64` values; `scalars` must
/// point to `scalar_count` `i64` values.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared_scan(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    outer_numel: u64,
    scan_extent: u64,
    ws_ptr: u64,
    ws_bytes: u64,
) -> i32 {
    guarded_status(|| {
        let res: Result<(), BridgeStatus> = (|| {
            let bridged = device(device_index).map_err(BridgeStatus::Error)?;
            let Some(entry) = bridged.prepared.get(handle_id) else {
                return Err(BridgeStatus::StaleHandle(format!(
                    "prepared scan handle {handle_id} not found"
                )));
            };
            let PreparedEntry::Scan(scan_entry) = entry.as_ref() else {
                return Err(BridgeStatus::Error(format!(
                    "prepared handle {handle_id} is not a scan entry"
                )));
            };
            let outer = outer_numel as usize;
            let extent = scan_extent as usize;
            if outer == 0 || extent == 0 {
                return Ok(());
            }
            if scan_entry.static_sizes
                && (outer != scan_entry.outer_numel || extent != scan_entry.scan_extent)
            {
                return Err(BridgeStatus::Error(format!(
                    "prepared static scan shape ({}, {}) != runtime ({outer}, {extent})",
                    scan_entry.outer_numel, scan_entry.scan_extent
                )));
            }
            let parsed = &scan_entry.parsed;
            let scalar_count = scalar_count as usize;
            if scalar_count != parsed.num_scalars {
                return Err(BridgeStatus::Error(format!(
                    "scan: {scalar_count} scalars passed for {} declared",
                    parsed.num_scalars
                )));
            }
            if scalar_count > 0 && scalars.is_null() {
                return Err(BridgeStatus::Error("scan: scalars pointer is null".into()));
            }
            let runtime_scalars: Vec<i64> = (0..scalar_count)
                .map(|i| unsafe { *scalars.add(i) })
                .collect();

            let problem = parsed.problem(outer, extent);
            // For dynamic scans, verify blueprint still matches (especially num_tiles for SplitScan).
            let bp = if outer == scan_entry.outer_numel && extent == scan_entry.scan_extent {
                scan_entry.blueprint.clone()
            } else {
                let hw = Hardware::from_client(&bridged.client);
                let dynamic_bp =
                    select_scan_blueprint(&hw, parsed, &problem).map_err(BridgeStatus::Error)?;
                if dynamic_bp.mode != scan_entry.blueprint.mode
                    || dynamic_bp.cube_dim_x != scan_entry.blueprint.cube_dim_x
                    || dynamic_bp.items_per_thread != scan_entry.blueprint.items_per_thread
                {
                    return Err(BridgeStatus::StaleHandle(
                        "dynamic scan shape crossed blueprint regime".into(),
                    ));
                }
                if dynamic_bp.mode != ScanMode::SingleCube {
                    dynamic_bp
                } else {
                    scan_entry.blueprint.clone()
                }
            };
            let ws_words = bp
                .workspace_u64_words(&problem)
                .map_err(|e| BridgeStatus::Error(format!("scan: {e}")))?;
            let (memory, has_ws) = validate_and_build_memory(
                parsed,
                pointers,
                bytes,
                count as usize,
                ws_ptr,
                ws_bytes,
                ws_words,
            )
            .map_err(BridgeStatus::Error)?;
            run_scan_on_bridged(
                bridged,
                stream,
                scan_entry.fp,
                parsed,
                &bp,
                outer,
                extent,
                &memory,
                has_ws,
                ws_words,
                &runtime_scalars,
                scan_entry.static_sizes,
            )
            .map_err(BridgeStatus::Error)
        })();
        match res {
            Ok(()) => BridgeStatus::Ok,
            Err(status) => status,
        }
    })
}
