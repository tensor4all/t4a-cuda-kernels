//! SymTN compact QR and transposed QR (LQ). This is a standalone NVRTC unit.
//! Pass device pointers to input, Q, R (L for LQ), and the i64 table, in order.
//! All four allocations must be distinct. Initialize R/L to zero.
//!
//! The table contains [count, reserved, max_shared_bytes, transpose], then
//! [source_offset, m, n, q_offset, triangular_offset, 0, 0, 0] per job,
//! a permutation of job indices and one unused status word per job. All offsets
//! count elements. For LQ, m and n are the dimensions after transposition.
//! Submit one block per job with max_shared_bytes of dynamic shared memory.
//! The caller validates ranges and supplies at least
//! (m*n + 2*min(m,n))*sizeof(T) + 256 bytes per block for every job.
//!
//! ABI adapted from symtn-dense/src/cuda_adapter/small_qr.cu in
//! Ryo-wtnb11/symtn-rs@f830579b068721c446fb6e4bb6d667f877dbf4cc.
//! Copyright (c) 2026 Ryo-wtnb11. See THIRD_PARTY_NOTICES.md.

use crate::DType;

/// NVRTC source. Include [OPTIONS] in both compilation and cache identity.
pub const SOURCE: &str = concat!(
    include_str!("../cuda/small_qr/factor_common.cuh"),
    include_str!("../cuda/small_qr/small_factor.cuh"),
    include_str!("../cuda/small_qr/small_qr.cu"),
);

/// Mandatory arithmetic settings. Do not enable fast math.
pub const OPTIONS: [&str; 4] = [
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
];

/// Fixed reduction topology.
pub const THREADS: u32 = 256;

/// Exported CUDA symbol for a supported payload.
pub const fn symbol(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::F32 => Some("t4a_cuda_small_qr_f32"),
        DType::F64 => Some("t4a_cuda_small_qr_f64"),
        DType::C32 => Some("t4a_cuda_small_qr_c32"),
        DType::C64 => Some("t4a_cuda_small_qr_c64"),
        _ => None,
    }
}
