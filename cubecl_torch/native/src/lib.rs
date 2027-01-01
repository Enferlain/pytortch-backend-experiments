extern crate cubecl_core as cubecl;

pub mod cli;
mod effects;
mod ir;
mod plan;
mod pointwise;
mod reduction;
pub mod replay;
mod require;
mod semantic;

use cubecl_core::InfoBuilder;
use cubecl_core::ir::AddressType;

/// Buffers a kernel may declare, inputs and outputs together (the compiler's
/// semantic.rs MAX_BUFFERS; launcher.c CUDA_PTX_MAX_POINTERS adds the metadata
/// buffer).
const MAX_BUFFERS: usize = 16;

/// Package runtime: CubeCL InfoBuilder words for up to MAX_BUFFERS buffer
/// lengths and 0..=33 signed scalars.
/// # Safety
/// Input pointers cover their declared counts (`scalars` may be null when
/// `count` is 0); output covers capacity words when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cubecl_torch_metadata(
    lengths: *const u64,
    buffers: usize,
    scalars: *const i64,
    count: usize,
    out: *mut u64,
    capacity: usize,
) -> usize {
    if !(1..=MAX_BUFFERS).contains(&buffers)
        || count > 33
        || lengths.is_null()
        || (count > 0 && scalars.is_null())
    {
        return 0;
    }
    let Ok(data) = std::panic::catch_unwind(|| {
        let lengths = unsafe { std::slice::from_raw_parts(lengths, buffers) };
        let mut info = InfoBuilder::default();
        if count > 0 {
            for v in unsafe { std::slice::from_raw_parts(scalars, count) } {
                info.scalars.push(*v);
            }
        }
        for n in lengths {
            info.metadata
                .register_buffer(*n, AddressType::U64)
                .expect("u64 buffer length fits");
        }
        info.finish(AddressType::U64).data
    }) else {
        return 0;
    };
    if !out.is_null() && capacity >= data.len() {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len()) };
    }
    data.len()
}

/// Copies the authoritative Rust static dtype-fact table as UTF-8 JSON bytes
/// into caller-owned host storage. Returns the required byte length (or 0 on
/// panic); no CUDA context or GPU runtime is touched.
///
/// # Safety
/// `out` must point to `capacity` writable bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cubecl_torch_dtype_facts_json(out: *mut u8, capacity: usize) -> usize {
    let Ok(payload) = std::panic::catch_unwind(ir::dtype_facts_json) else {
        return 0;
    };
    let bytes = payload.as_bytes();
    if !out.is_null() && capacity >= bytes.len() {
        // SAFETY: `out` is valid for `capacity >= bytes.len()` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    }
    bytes.len()
}

#[cfg(test)]
mod c_abi_tests {
    use super::*;

    #[test]
    fn dtype_facts_json_c_abi_two_call_query() {
        let len = unsafe { cubecl_torch_dtype_facts_json(std::ptr::null_mut(), 0) };
        assert!(len > 0);
        // Undersized buffer reports required length without writing past capacity.
        let mut small = vec![0xAAu8; 4];
        let reported = unsafe { cubecl_torch_dtype_facts_json(small.as_mut_ptr(), small.len()) };
        assert_eq!(reported, len);
        assert_eq!(small, vec![0xAAu8; 4]);
        // Exact-size buffer receives valid JSON matching ir::dtype_facts().
        let mut buf = vec![0u8; len];
        let written = unsafe { cubecl_torch_dtype_facts_json(buf.as_mut_ptr(), buf.len()) };
        assert_eq!(written, len);
        let parsed: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), ir::dtype_facts().len());
    }
}
