//! Kernel-name resolution of the GPU test harness, without the driver.
//!
//! `Session` (in `mod.rs`) lists each loaded module's function names once and
//! resolves a name here, then calls `cuModuleGetFunction` only on the module that
//! defines it. The previous harness probed every module in order, so each name
//! defined by a later module cost one `CUDA_ERROR_NOT_FOUND` per earlier module,
//! and `compute-sanitizer` counts those API errors in its summary
//! (t4a-cuda-kernels#55). This file has no CUDA dependency, so `cargo test`
//! checks it (`tests/harness_lookup.rs`) without a device.
#![allow(dead_code)]

use std::collections::HashSet;
use std::ffi::{c_char, CStr};

/// The panic message of a name no loaded module defines.
pub fn not_found(name: &str) -> String {
    format!("cuModuleGetFunction: {name} not found in the loaded modules")
}

/// Index of the first module whose name list holds `name`; panics with
/// [`not_found`] when none does.
pub fn resolve(symbols: &[HashSet<String>], name: &str) -> usize {
    match symbols.iter().position(|names| names.contains(name)) {
        Some(index) => index,
        None => panic!("{}", not_found(name)),
    }
}

/// `cuModuleGetFunction` misses the previous probe-every-module walk paid for
/// `name`: one per module tried before the defining one.
pub fn legacy_probe_misses(symbols: &[HashSet<String>], name: &str) -> usize {
    resolve(symbols, name)
}

/// The name `cuFuncGetName` wrote, as an owned string.
///
/// # Safety
///
/// `name` is null or points to a NUL-terminated string that stays alive for the
/// call (the driver's name is owned by the loaded module).
pub unsafe fn driver_name(name: *const c_char) -> String {
    assert!(!name.is_null(), "cuFuncGetName returned a null name");
    // SAFETY: non-null and NUL-terminated per the caller's contract.
    unsafe { CStr::from_ptr(name) }
        .to_str()
        .expect("cuFuncGetName returned a name that is not UTF-8")
        .to_owned()
}
