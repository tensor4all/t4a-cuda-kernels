# t4a-cuda-kernels

Runtime-independent CUDA (and Metal MSL) kernels for tensor4all and external GPU consumers.

**This repository does not depend on `t4a-cuda-runtime`, tenferro Tensor/Engine/AD types, CubeCL or CubeK.** Callers provide their own context, stream, device buffers, module compilation/loading, workspace, status buffers, and completion management.

## Status

- **CUDA ABI revision 19** (`cuda/src/*.cu`, `cuda/include/t4a/abi.cuh`): **78** fast-path entries (`Entry::ALL`, fixed-array rank cap `T4A_CUDA_MAX_RANK = 25`) plus **40** dynamic-rank general-path twins (`GeneralEntry::ALL`, `*_any` with device-resident geometry, unbounded rank) = **118 exported CUDA kernel symbols** across 13 translation units.
- **Fused element-wise source emitter** (`t4a_cuda_kernels::fusion`): emits self-contained CUDA C++ (`t4a_fused_elementwise`) with canonical `ArtifactKey` material and runtime `len`; compilation and module caching remain with the caller.
- **Counter-based RNG header** (`cuda/include/t4a/cbrng.cuh`, revision 2): Philox4x32-10 and Threefry2x32-20 block functions and operation templates (`--fmad=false`, zero `#include`s).
- **Metal MSL ABI revision 2** (`metal/src/*.msl`, `metal/include/t4a/abi.msl`, `t4a_cuda_kernels::metal`): **24** MSL entries in `F32` and `C32` across 5 modules (`T4A_METAL_MAX_RANK = 8`), with explicit refusal for everything else.
- **Inventory coverage**: all **213** symbols in the pinned CubeCL baseline (`tenferro-rs@14bc1ab933e3c7a9c966e08355670331ab9d993c`) are mapped in [the symbol inventory and coverage table](docs/kernel-inventory.md) and [its JSON counterpart](docs/kernel-inventory.json) (**208 ported**, **5 deliberately excluded** with reasons), verified by `tests/planning.rs`.

## Supported operations

### CUDA kernels (`t4a_cuda_*`, ABI revision 19)

Rows marked with `_any` also export a dynamic-rank general-path twin (`<symbol>_any`) taking `t4a_cuda_layout_any` / `t4a_cuda_axis_values_any` / `t4a_cuda_{gather,scatter}_plan_any` for ranks above `T4A_CUDA_MAX_RANK = 25`.

| Family (module) | Exported entries | `_any` twin | Dtypes |
| --- | --- | --- | --- |
| Movement (`movement.cu`) | `t4a_cuda_fill_zero`, `t4a_cuda_copy_exact`, `t4a_cuda_tiled_transpose` | no | all (`F32`, `F64`, `I32`, `I64`, `Bool`, `C32`, `C64`) |
| Movement views & layout (`movement.cu`) | `t4a_cuda_fill_zero_view`, `t4a_cuda_materialize_strided`, `t4a_cuda_contiguous_to_view`, `t4a_cuda_strided_to_strided`, `t4a_cuda_broadcast_in_dim`, `t4a_cuda_concatenate_copy` | yes | all |
| Elementary arithmetic (`arithmetic.cu`) | `t4a_cuda_add`, `t4a_cuda_sub`, `t4a_cuda_mul` | no | `F32`, `F64`, `I32`, `I64`, `C32`, `C64` (integers wrap; `mul` unfused) |
| Elementary division (`arithmetic.cu`) | `t4a_cuda_div` | no | `F32`, `F64` |
| Unary elementwise (`elementwise.cu`) | `t4a_cuda_unary` (`Neg`, `Exp`, `Log`, `Sin`, `Cos`, `Tanh`, `Sqrt`, `Rsqrt`, `Expm1`, `Log1p`, `Erf`, `Abs`, `Sign`, `Conj`) | no | op-dependent within `F32`/`F64`/`I32`/`I64`/`C32`/`C64` (`Abs` also `C32->F32`, `C64->F64`) |
| Binary elementwise (`elementwise.cu`) | `t4a_cuda_binary` (`Max`, `Min`, `Pow`, `Rem`, scalar `Add`/`Sub`/`Mul`/`Div`, `DivComplex`, checked integer `Div`/`Rem`/`Pow`, mixed real/complex `Add`/`Sub`/`Mul`/`Div`) | no | op- and side-dependent within `F32`/`F64`/`I32`/`I64`/`C32`/`C64` |
| Comparison, select & clamp (`elementwise.cu`) | `t4a_cuda_compare` (`Eq`/`Lt`/`Le`/`Gt`/`Ge` -> `Bool`), `t4a_cuda_select`, `t4a_cuda_clamp` | no | `compare`/`select`: `F32`, `F64`, `I32`, `I64`; `clamp`: `F32`, `F64` |
| Strided combination (`elementwise.cu`) | `t4a_cuda_combined_strided` (`Mul`, `Axpby`) | yes | `Mul`: `F32`/`F64`/`I32`/`I64`/`C32`/`C64`; `Axpby`: `F32`/`F64`/`C32`/`C64` |
| Strided elementwise (`elementwise.cu`, rev 15) | `t4a_cuda_strided_unary`, `t4a_cuda_strided_binary`, `t4a_cuda_strided_compare`, `t4a_cuda_strided_select` | yes | mirrors flat `unary`/`binary`/`compare`/`select` (bit-identical on compact copies) |
| Tiled elementwise (`elementwise.cu`, rev 16) | `t4a_cuda_tiled_unary`, `t4a_cuda_tiled_binary` | no | 32×32 shared-memory coalesced twin of strided unary/binary |
| Diagonal & triangles (`diagonal.cu`) | `t4a_cuda_tril`, `t4a_cuda_triu` | no | all |
| Diagonal & triangle views (`diagonal.cu`) | `t4a_cuda_extract_diagonal`, `t4a_cuda_embed_diagonal_copy`, `t4a_cuda_tril_view`, `t4a_cuda_triu_view` | yes | all |
| Windowing (`window.cu`) | `t4a_cuda_slice`, `t4a_cuda_dynamic_slice`, `t4a_cuda_dynamic_update_slice`, `t4a_cuda_pad` | yes | all data dtypes (`dynamic_slice` / `dynamic_update_slice` starts: `F32`/`F64`/`I32`/`I64`) |
| Validation status (`validation.cu`) | `t4a_cuda_init_validation`, `t4a_cuda_validate_float_indices`, `t4a_cuda_extract_invalid_float_index`, `t4a_cuda_validate_real_cast`, `t4a_cuda_extract_invalid_real_cast` | no | `F32`, `F64` |
| Single-axis reductions (`reduce.cu`) | `t4a_cuda_reduce` (unit / plane / combine), `t4a_cuda_reduce_partials` (split pass 1) | yes | `Sum`/`Prod`: `F32`/`F64`/`I32`/`I64`/`C32`/`C64`; `SumSquares`/`AbsSum`: `F32`/`F64`; `Max`/`Min`: `F32`/`F64`/`I32`/`I64` |
| Gather & additive scatter (`gather_scatter.cu`) | `t4a_cuda_gather`, `t4a_cuda_scatter_add` | yes | `gather`: all data dtypes + `F32`/`F64`/`I32`/`I64` indices; `scatter_add`: `F32`/`F64`/`C32`/`C64` |
| Dtype conversion (`convert.cu`) | `t4a_cuda_convert` | no | all 42 unequal pairs of the 7 dtypes |
| Linalg auxiliaries (`linalg_aux.cu`) | `t4a_cuda_fill_one`, `t4a_cuda_matrix_adjoint`, `t4a_cuda_householder_explicit_v`, `t4a_cuda_identity_shifted`, `t4a_cuda_qr_phase`, `t4a_cuda_qr_apply_phase`, `t4a_cuda_upper_trapezoidal_violation`, `t4a_cuda_householder_assemble`, `t4a_cuda_lu_extract_outputs`, `t4a_cuda_lu_apply_pivots` | yes | `fill_one`/`upper_trapezoidal_violation`: all; `qr_*`/`lu_extract_outputs`: `F32`/`F64`/`C32`/`C64`; others: `F32`/`F64`/`I32`/`I64`/`C32`/`C64` |
| Linalg parity (`linalg_aux.cu`) | `t4a_cuda_lu_parity` | no | `F32`, `F64`, `C32`, `C64` |
| RRQR primitives (`rrqr.cu`) | `t4a_cuda_initialize_permutation` (no `_any`), `t4a_cuda_column_norms`, `t4a_cuda_select_pivot`, `t4a_cuda_swap_columns`, `t4a_cuda_reflector`, `t4a_cuda_apply_reflector`, `t4a_cuda_extract_r`, `t4a_cuda_prefix_rank` | yes (except `initialize_permutation`) | `select_pivot`: `F32`/`F64`; `swap_columns`: `F32`/`F64`/`I32`/`I64`/`C32`/`C64`; `column_norms`/`reflector`/`apply_reflector`/`extract_r`/`prefix_rank`: `F32`/`F64`/`C32`/`C64`; `initialize_permutation`: `int64_t` |
| Softmax row family (`softmax.cu`, rev 18) | `t4a_cuda_softmax_forward`, `t4a_cuda_softmax_forward_partials`, `t4a_cuda_softmax_forward_combine`, `t4a_cuda_softmax_vjp`, `t4a_cuda_softmax_vjp_partials`, `t4a_cuda_softmax_vjp_combine` | no | `F32`, `F64` (softmax, log-softmax, optional broadcast byte mask) |
| Normalization row family (`norm.cu`, rev 18) | `t4a_cuda_norm_forward`, `t4a_cuda_norm_forward_partials`, `t4a_cuda_norm_forward_combine`, `t4a_cuda_norm_vjp_input`, `t4a_cuda_norm_vjp_input_partials`, `t4a_cuda_norm_vjp_input_combine`, `t4a_cuda_norm_vjp_params_partials`, `t4a_cuda_norm_vjp_params_combine` | no | `F32`, `F64` (layer norm & RMS norm, forward + input/parameter VJPs) |

### Fused element-wise emitter (`t4a_cuda_kernels::fusion`)

`emit_fusion` generates a self-contained CUDA C++ kernel `t4a_fused_elementwise` embedding `cuda/include/t4a/abi.cuh` with runtime `len` and caller-owned pointers only, plus canonical `ArtifactKey` material (`artifact_key`).

- **Real dtypes (`F32`, `F64`)**: `Add`, `Mul`, `Div`, `Neg`, `Abs`, `Max`, `Min`, `Clamp`, `Exp`, `Log`, `Sin`, `Cos`, `Tanh`, `Sqrt`, `Rsqrt`, `Pow`, `Expm1`, `Log1p`, `Erf`, comparisons (`Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne`), `Select`, and `Const` literals.
- **Complex dtypes (`C32`, `C64`)**: `Add`, `Mul`, `Div` (scaled Baudin–Smith), `Neg`, `Conj`, and real `Const` literals.

### Counter-based RNG header (`cuda/include/t4a/cbrng.cuh`)

Header-only CUDA C++ templates (`source::CBRNG_HEADER`, revision 2) implementing `Philox4x32-10` and `Threefry2x32-20` block functions and sampling transforms, compiled by consumers with `--fmad=false`.

### Metal MSL kernels (`t4a_metal_*`, ABI revision 2)

Beside the CUDA set, `metal/` ships 24 MSL entries planned by `t4a_cuda_kernels::metal` for `F32` and `C32` only (`T4A_METAL_MAX_RANK = 8`). Metal is a separate ABI; see [the Metal section of the ABI document](docs/abi/c-kernel-abi.md#metal-the-t4a_metal_-entries) and [the slice design](docs/design/slice-metal-structural.md).

| Module (`metal/src/`) | Exported entries | Dtypes |
| --- | --- | --- |
| `elementwise.msl` | `t4a_metal_fill_zero`, `t4a_metal_copy_exact`, `t4a_metal_add`, `t4a_metal_sub`, `t4a_metal_mul`, `t4a_metal_div`, `t4a_metal_unary` (11 ops: no `Expm1`/`Log1p`/`Erf`), `t4a_metal_binary` (`Max`/`Min`/`Pow`/`Rem`/scalar `Mul`/scalar `Div` on `F32`; scalar `Mul`/`DivComplex` on `C32`), `t4a_metal_compare`, `t4a_metal_select`, `t4a_metal_clamp` | `F32`, `C32` (`compare`/`select`/`clamp` and `div` are `F32`-only) |
| `movement.msl` | `t4a_metal_fill_zero_view`, `t4a_metal_materialize_strided`, `t4a_metal_contiguous_to_view`, `t4a_metal_strided_to_strided`, `t4a_metal_broadcast_in_dim` | `F32`, `C32` |
| `diagonal.msl` | `t4a_metal_extract_diagonal`, `t4a_metal_embed_diagonal_copy`, `t4a_metal_tril`, `t4a_metal_triu`, `t4a_metal_tril_view`, `t4a_metal_triu_view` | `F32`, `C32` |
| `convert.msl` | `t4a_metal_convert` | `F32 <-> C32` only |
| `reduce.msl` | `t4a_metal_reduce` (Unit & Plane strategies) | `Sum`/`Prod`: `F32`/`C32`; `SumSquares`/`Max`/`Min`: `F32` |

## Support boundary and deliberate exclusions

The crate owns kernel source text, the C-compatible ABI, host-side validation, launch/workspace planning, and fused-expression source emission. It **never** allocates device memory, creates streams/contexts, compiles or loads modules, or synchronizes.

Deliberately excluded from this crate (see [docs/kernel-inventory.md](docs/kernel-inventory.md) for the per-symbol mapping):

- **Vendor library routines**: GEMM/contractions (cuBLAS / cuTENSOR / MPS), dense decompositions (cuSOLVER), and FFT (cuFFT) stay outside this crate.
- **WebGPU/Metal baked-layout twins**: `materialize_strided_comptime_layout_kernel` and `tiled_transpose_comptime_layout_kernel` are excluded from CUDA (replaced by runtime-layout `t4a_cuda_materialize_strided` / `_any` and `t4a_cuda_tiled_transpose`) and WebGPU GEMM packing kernels (`webgpu/kernels.rs`) are excluded.
- **No dedicated `reverse` entry**: `reverse_kernel` is excluded as a separate symbol because a negated-stride, rebased-offset layout expresses axis reversal through `t4a_cuda_materialize_strided` / `t4a_cuda_contiguous_to_view` / `t4a_cuda_strided_to_strided`.
- **No separate `complex{32,64}_magnitude` linalg entries**: unused in the pinned baseline and covered by `t4a_cuda_unary` (`T4A_CUDA_UNARY_ABS`).
- **Unsupported dtype routes**: `Bool` arithmetic, integer/Bool additive scatter, and identity `convert` pairs (`src == dst`, use `t4a_cuda_copy_exact`) are rejected at planning time rather than silently admitted.
- **Runtime / compiler / cache ownership**: NVRTC/NVCC invocation, `CUmodule`/`MTLLibrary` caching, eviction, stream ordering, and host readback of status buffers belong to the caller (see [the prepare/cache contract](docs/design/cubecl-kernel-port.md#preparation-compilation-and-private-caches) and `tests/gpu_fusion.rs`).

## Standalone external consumer example

[`examples/standalone_consumer.rs`](examples/standalone_consumer.rs) links `t4a-cuda-kernels` strictly through its public API, with zero dependency on `t4a-cuda-runtime`, tenferro, CubeCL, CubeK, or internal test harnesses:

- **Host-only mode (no CUDA toolkit or GPU required)** — plans launches across all ported families, composes NVRTC translation units, emits a fused CUDA kernel with its `ArtifactKey`, and verifies Metal planning:
  ```bash
  cargo run --example standalone_consumer
  ```
- **CUDA execution mode (plain `cudarc` driver + NVRTC, caller-owned context/stream/buffers/workspace)** — compiles modules with NVRTC, runs ported kernels across movement, transpose, arithmetic, elementwise, diagonal/window, direct & two-pass split reductions, gather/scatter-add, convert, linalg/RRQR, and fused emission, and checks every result against host CPU references:
  ```bash
  cargo run --features gpu-tests --example standalone_consumer
  ```

## Documentation

- [C kernel ABI (CUDA rev 18 & Metal rev 2)](docs/abi/c-kernel-abi.md)
- [Pinned symbol inventory and coverage table](docs/kernel-inventory.md) ([JSON](docs/kernel-inventory.json))
- [Migration design](docs/design/cubecl-kernel-port.md)
- [CubeCL performance preservation contract](docs/design/cubecl-performance-parity.md)
- [Kernel and ABI review checklist](docs/review-checklist.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- Slice plans:
  - [ABI, movement, arithmetic](docs/design/slice-abi-movement-arithmetic.md)
  - [Diagonal, windowing, validation](docs/design/slice-diagonal-window-validation.md)
  - [Reductions](docs/design/slice-reductions.md), [throughput](docs/design/slice-reduction-throughput.md), [combine load-ahead](docs/design/slice-combine-load-ahead.md), [multi-warp pass 1](docs/design/slice-pass1-multiwarp.md)
  - [Gather and scatter](docs/design/slice-gather-scatter.md)
  - [Conversions](docs/design/slice-conversions.md)
  - [Elementwise, comparison, strided combination](docs/design/slice-elementwise.md), [strided elementwise (rev 15)](docs/design/slice-strided-elementwise.md), [tiled elementwise (rev 16)](docs/design/slice-tiled-elementwise.md)
  - [Linalg auxiliaries](docs/design/slice-linalg-aux.md), [RRQR primitives](docs/design/slice-rrqr.md)
  - [Dynamic rank (`_any`, rev 9)](docs/design/slice-dynamic-rank.md), [remaining families (rev 10)](docs/design/slice-remaining-families.md), [triangle views & dynamic update slice (rev 11)](docs/design/slice-layout-tril-dus.md)
  - [Fused-expression emitter](docs/design/slice-fusion-emitter.md), [counter-based RNG (`cbrng.cuh`)](docs/design/slice-cbrng.md)
  - [Softmax and normalization row families (rev 18)](docs/design/slice-nn-row-families.md)
  - [Metal elementwise](docs/design/slice-metal-elementwise.md), [Metal structural/reduce](docs/design/slice-metal-structural.md)
- Local GPU validation evidence: [`docs/worklogs/`](docs/worklogs/)

## Interfaces

Reusable CUDA C++ source/header assets (`cuda/`) and Metal MSL sources (`metal/`) with documented C-compatible ABIs, plus the dependency-free Rust facade (`t4a_cuda_kernels`) for metadata validation, source composition (`source::compose`, `metal::source::compose`), fused-expression emission (`fusion::emit_fusion`), and launch/workspace planning (`plan_*`, `metal::plan_*`).

The fused-expression emitter (`t4a_cuda_kernels::fusion`) receives a small
runtime-independent operation description: a dtype, the input count, a topologically
ordered instruction list and the live-out values. It emits a self-contained CUDA C++
kernel whose only runtime arguments are the buffer pointers and `len` (the
contiguous variant) or the pointers, a by-value layout of every operand and `len`
(the strided variant of a classified rank, `emit_fusion_strided`), together with a
declarations header and a JSON ABI manifest; extents,
strides and offsets never enter the source, and the artifact key is the canonical
key material (source plus the caller's compiler options, target and compiler
identity). The caller compiles or retrieves cached artifacts during prepare, binds
modules to its own runtimes, recomputes the grid from each `len` and reuses the code;
see the [preparation/cache contract](docs/design/cubecl-kernel-port.md#preparation-compilation-and-private-caches)
and `tests/gpu_fusion.rs` for the reference consumer with observed NVRTC counts.

Device compilation/testing is explicit; the default build and its tests do not initialize CUDA or Metal. Published on crates.io as [`t4a-cuda-kernels`](https://crates.io/crates/t4a-cuda-kernels).

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push to `main` and every pull request, on GitHub-hosted runners, never on a GPU.

| Job | What it proves |
| --- | --- |
| `rust` | `cargo fmt --check`, `cargo metadata --locked --offline`, `cargo clippy --locked --all-targets -D warnings` (default, `--features gpu-tests-metal`, and `--example standalone_consumer --features gpu-tests`), host tests (`cargo test --locked`), host execution of `examples/standalone_consumer`, device test and example compilation (`cargo test --locked --features gpu-tests --no-run`, `--features gpu-tests-metal --no-run`, and `cargo build --locked --example standalone_consumer --features gpu-tests`), and rustdoc build (`cargo doc --locked --no-deps`) |
| `kernel-compile` | every `cuda/src/*.cu` compiles with `nvcc -std=c++17 -cubin -arch=sm_80 -I cuda/include`, so does `tests/cuda/cbrng_kernels.cu` with `--fmad=false`, and so does every golden case of the fused-expression emitter (written out by `tests/fusion_golden.rs`, compiled with no include path), using the CUDA 12.6.3 toolkit installed by `Jimver/cuda-toolkit` (installer cached between runs) on `ubuntu-22.04` |

The host test lane is exactly the test set that needs no GPU: each `tests/gpu_*.rs` target declares `required-features = ["gpu-tests"]`, so a default `cargo test` runs `tests/planning.rs`, `tests/fusion.rs`, `tests/fusion_strided.rs`, `tests/fusion_golden.rs` (the emitter, its strided planning and its golden sources), `tests/harness_lookup.rs`, and `tests/metal_planning.rs` and touches no device. `tests/metal_kernels.rs` declares `required-features = ["gpu-tests-metal"]`. Numerical GPU validation runs on local hardware (`cargo test --features gpu-tests` on A100; `cargo test --features gpu-tests-metal` on Apple Silicon) and is recorded in [`docs/worklogs/`](docs/worklogs/); this repository has no hosted GPU gate, by design rather than by omission.

## Review and merge gate

The required check is the organization's common **`verdict at head`** ([`.github/workflows/xreview-labels.yml`](.github/workflows/xreview-labels.yml), which calls `tensor4all/.github/.github/workflows/xreview-labels.yml@main`). It is model-name independent: it accepts a cross-provider review whose body carries a line-initial `VERDICT: APPROVE` (or `VERDICT: CHANGES`) and a line naming the head it reviewed, `Reviewed head: <sha>`. A review of an older head does not count, and a push makes the check red again until the new head is approved.

Nobody may hand-write a model name or a marker to pass a gate, and a gate that will not pass goes back to the owner: no bypass, no admin merge, no pretend comment.

## Related repositories

- [t4a-gpu-backend](https://github.com/tensor4all/t4a-gpu-backend): execution foundations, including `t4a-cuda-runtime` and `t4a-metal-runtime`.
- [tenferro-rs](https://github.com/tensor4all/tenferro-rs): the consumer that supplies Tensor, graph and AD semantics (its CUDA backend since tenferro 0.8).

Development follows the applicable [tensor4all agent rules](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/index.md). Before a source translation, preserve and audit the inherited notices described in the design.
