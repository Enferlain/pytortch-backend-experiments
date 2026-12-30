//! FFI entry points for `cubek-sort` persistent bitonic sort kernels.

use crate::cache::{PreparedEntry, PreparedSortEntry};
use crate::device::{Bridged, device};
use crate::ffi::{BridgeStatus, fp, guarded, guarded_status, read_cstr};
use crate::fusion::RecordedBuffer;
use crate::sort::{ParsedSort, RecordedSortArgLaunch, RecordedSortProgram};
use cubecl::prelude::*;
use cubecl::with_static_sizes;
use cubek_sort::{SortBlueprint, launch_sort, select_blueprint};
use cubek_std::Hardware;
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::c_char;
use std::sync::{Arc, OnceLock, RwLock};

type SortCache = RwLock<HashMap<String, Arc<ParsedSort>>>;
static SORT_CACHE: OnceLock<SortCache> = OnceLock::new();

fn parsed_sort(descriptor: &str) -> Result<Arc<ParsedSort>, String> {
    let cache = SORT_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache
        .read()
        .expect("sort parse cache poisoned")
        .get(descriptor)
        .cloned()
    {
        return Ok(hit);
    }
    let val: Value =
        serde_json::from_str(descriptor).map_err(|e| format!("sort descriptor JSON: {e}"))?;
    let parsed = Arc::new(ParsedSort::parse(&val)?);
    let mut map = cache.write().expect("sort parse cache poisoned");
    if map.len() >= 1024 {
        map.clear();
    }
    map.insert(descriptor.to_owned(), Arc::clone(&parsed));
    Ok(parsed)
}

fn validate_and_build_memory(
    parsed: &ParsedSort,
    pointers: *const u64,
    bytes: *const u64,
    count: usize,
) -> Result<Vec<(u64, u64)>, String> {
    if parsed.elems.len() != count {
        return Err(format!(
            "sort: {count} buffers for {} declared",
            parsed.elems.len()
        ));
    }
    if count > 0 && (pointers.is_null() || bytes.is_null()) {
        return Err("sort: pointers or bytes pointer is null".into());
    }
    let memory: Vec<(u64, u64)> = (0..count)
        .map(|i| unsafe { (*pointers.add(i), *bytes.add(i)) })
        .collect();
    for (i, ((_, size), elem)) in memory.iter().zip(&parsed.elems).enumerate() {
        let elem_bytes = elem.size() as u64;
        if !(*size).is_multiple_of(elem_bytes) {
            return Err(format!(
                "sort: buffer {i} byte length {size} is not a multiple of element size {elem_bytes}"
            ));
        }
    }
    Ok(memory)
}

#[allow(clippy::too_many_arguments)]
fn run_sort_on_bridged(
    bridged: &Bridged,
    stream: u64,
    fp_comp: cubecl::FpCompilation,
    parsed: &ParsedSort,
    blueprint: &SortBlueprint,
    outer_numel: usize,
    sort_extent: usize,
    memory: &[(u64, u64)],
    runtime_scalars: &[i64],
    static_sizes: bool,
) -> Result<(), String> {
    if outer_numel == 0 || sort_extent == 0 {
        return Ok(());
    }
    let problem = parsed.problem(outer_numel, sort_extent);
    let n_buf = parsed.elems.len();
    bridged.call(stream, fp_comp, memory, |client, handles| {
        let mut seq = SequenceArg::<RecordedBuffer>::new();
        for i in 0..n_buf {
            let elem = parsed.elems[i];
            let len = memory[i].1 as usize / elem.size();
            // SAFETY: caller guarantees handle covers `len` elements of `elem`.
            let arg = unsafe { BufferArg::from_raw_parts(handles[i].clone(), len) };
            seq.push((arg, elem, parsed.writables[i]));
        }
        let rseq: SequenceArg<i64> = runtime_scalars.iter().copied().collect();
        let arg = RecordedSortArgLaunch::new(seq, rseq, Arc::clone(&parsed.spec));
        let run = || launch_sort::<RecordedSortProgram>(client, blueprint, &problem, arg);
        let res = if static_sizes {
            with_static_sizes(run)
        } else {
            run()
        };
        res.map_err(|e| format!("sort launch: {e}"))
    })
}

/// Validates whether `(descriptor, outer_numel, sort_extent)` fits `device_index`'s
/// `cubek-sort` blueprint and shared-memory budget without launching any GPU work.
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated UTF-8 JSON C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_sort_check(
    device_index: u32,
    descriptor: *const c_char,
    outer_numel: u64,
    sort_extent: u64,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_sort(desc_str)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let problem = parsed.problem(outer_numel as usize, sort_extent as usize);
        let _ = select_blueprint(&hw, &problem).map_err(|e| format!("sort blueprint: {e}"))?;
        Ok(())
    })
}

/// Direct launch of a `cubek-sort` kernel on `device_index` and `stream`.
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated UTF-8 JSON C string; `pointers` and
/// `bytes` must point to `count` `u64` values; `scalars` must point to
/// `scalar_count` `i64` values when `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_sort_launch(
    device_index: u32,
    stream: u64,
    descriptor: *const c_char,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    outer_numel: u64,
    sort_extent: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
) -> i32 {
    guarded(|| {
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_sort(desc_str)?;
        let scalar_count = scalar_count as usize;
        if scalar_count != parsed.num_scalars {
            return Err(format!(
                "sort: {scalar_count} scalars for {} declared",
                parsed.num_scalars
            ));
        }
        if scalar_count > 0 && scalars.is_null() {
            return Err("sort: scalars pointer is null".into());
        }
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let outer = outer_numel as usize;
        let extent = sort_extent as usize;
        let problem = parsed.problem(outer, extent);
        let bp = select_blueprint(&hw, &problem).map_err(|e| format!("sort blueprint: {e}"))?;
        let memory = validate_and_build_memory(&parsed, pointers, bytes, count as usize)?;
        let fp_comp = fp(contraction, precise_division);
        run_sort_on_bridged(
            bridged,
            stream,
            fp_comp,
            &parsed,
            &bp,
            outer,
            extent,
            &memory,
            &runtime_scalars,
            static_sizes != 0,
        )
    })
}

/// Prepares a `cubek-sort` handle on `device_index` and returns its bounded table
/// handle ID in `*out_handle`.
///
/// # Safety
///
/// `descriptor` must be a NUL-terminated UTF-8 JSON C string; `out_handle` must be non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_prepare_sort(
    device_index: u32,
    descriptor: *const c_char,
    outer_numel: u64,
    sort_extent: u64,
    static_sizes: i32,
    contraction: i32,
    precise_division: i32,
    out_handle: *mut u64,
) -> i32 {
    guarded(|| {
        if out_handle.is_null() {
            return Err("sort: out_handle pointer is null".into());
        }
        let desc_str = unsafe { read_cstr(descriptor, "descriptor")? };
        let parsed = parsed_sort(desc_str)?;
        let bridged = device(device_index)?;
        let hw = Hardware::from_client(&bridged.client);
        let outer = outer_numel as usize;
        let extent = sort_extent as usize;
        let problem = parsed.problem(outer, extent);
        let bp = select_blueprint(&hw, &problem).map_err(|e| format!("sort blueprint: {e}"))?;
        let fp_comp = fp(contraction, precise_division);
        let handle_id = bridged
            .prepared
            .insert(PreparedEntry::Sort(Box::new(PreparedSortEntry {
                parsed,
                blueprint: bp,
                outer_numel: outer,
                sort_extent: extent,
                static_sizes: static_sizes != 0,
                fp: fp_comp,
            })));
        unsafe { *out_handle = handle_id };
        Ok(())
    })
}

/// Launches a previously prepared `cubek-sort` handle on `device_index` and `stream`.
///
/// Returns [`crate::BRIDGE_ERR_STALE_HANDLE`] (`2`) if `handle_id` is absent/evicted
/// or if a dynamic shape crosses the prepared blueprint's padded extent / thread config.
///
/// # Safety
///
/// `pointers` and `bytes` must point to `count` `u64` values; `scalars` must point to
/// `scalar_count` `i64` values when `scalar_count > 0`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn bridge_launch_prepared_sort(
    device_index: u32,
    stream: u64,
    handle_id: u64,
    pointers: *const u64,
    bytes: *const u64,
    count: u32,
    scalars: *const i64,
    scalar_count: u32,
    outer_numel: u64,
    sort_extent: u64,
) -> i32 {
    guarded_status(|| {
        let bridged = match device(device_index) {
            Ok(b) => b,
            Err(e) => return BridgeStatus::Error(e),
        };
        let Some(entry) = bridged.prepared.get(handle_id) else {
            return BridgeStatus::StaleHandle(format!(
                "prepared sort handle {handle_id} is not present on cuda:{device_index}"
            ));
        };
        let PreparedEntry::Sort(sort_entry) = entry.as_ref() else {
            return BridgeStatus::Error(format!(
                "prepared handle {handle_id} is not a sort handle"
            ));
        };
        let outer = outer_numel as usize;
        let extent = sort_extent as usize;
        let parsed = &sort_entry.parsed;
        let scalar_count = scalar_count as usize;
        if scalar_count != parsed.num_scalars {
            return BridgeStatus::Error(format!(
                "prepared sort: {scalar_count} scalars for {} declared",
                parsed.num_scalars
            ));
        }
        if scalar_count > 0 && scalars.is_null() {
            return BridgeStatus::Error("prepared sort: scalars pointer is null".into());
        }
        let runtime_scalars: Vec<i64> = (0..scalar_count)
            .map(|i| unsafe { *scalars.add(i) })
            .collect();
        let problem = parsed.problem(outer, extent);
        let bp = if sort_entry.static_sizes {
            if outer != sort_entry.outer_numel || extent != sort_entry.sort_extent {
                return BridgeStatus::StaleHandle(
                    "static sort shape mismatch against prepared handle".into(),
                );
            }
            sort_entry.blueprint.clone()
        } else {
            let hw = Hardware::from_client(&bridged.client);
            let dynamic_bp = match select_blueprint(&hw, &problem) {
                Ok(b) => b,
                Err(e) => return BridgeStatus::Error(format!("sort blueprint: {e}")),
            };
            if dynamic_bp.padded_extent != sort_entry.blueprint.padded_extent
                || dynamic_bp.cube_dim_x != sort_entry.blueprint.cube_dim_x
                || dynamic_bp.items_per_thread != sort_entry.blueprint.items_per_thread
            {
                return BridgeStatus::StaleHandle(
                    "dynamic sort shape crossed padded_extent blueprint regime".into(),
                );
            }
            dynamic_bp
        };
        let memory = match validate_and_build_memory(parsed, pointers, bytes, count as usize) {
            Ok(m) => m,
            Err(e) => return BridgeStatus::Error(e),
        };
        match run_sort_on_bridged(
            bridged,
            stream,
            sort_entry.fp,
            parsed,
            &bp,
            outer,
            extent,
            &memory,
            &runtime_scalars,
            sort_entry.static_sizes,
        ) {
            Ok(()) => BridgeStatus::Ok,
            Err(e) => BridgeStatus::Error(e),
        }
    })
}
