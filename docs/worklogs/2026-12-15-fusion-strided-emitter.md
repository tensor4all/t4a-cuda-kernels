# Fused-expression emitter: runtime layouts, header, ABI manifest, golden sources (issue #74)

Date: 2026-12-15. Plan: [slice-fusion-emitter.md §2.2](../design/slice-fusion-emitter.md).

## What landed

- `emit_fusion_strided(plan, rank)`: the same `t4a_fused_elementwise` entry with a
  by-value `t4a_fused_layout` argument (shared extents, and an offset plus strides per
  operand). Shape, stride and offset are runtime arguments; only the rank and the
  layout variant are classified and enter the artifact key.
- `plan_fused_strided`: validates the runtime layouts against the emitted entry and
  returns the flat launch, `len` and the exact bytes of the `layout` argument.
- `EmittedFusion::{header, abi_manifest, layout, parameters, parameter_bytes}` for both
  variants. The source is the banner, `abi.cuh`, the header and the definition, each
  verbatim; prototype and definition share one generated parameter list.
- `FusionManifest`, `emit_fusion` and the contiguous signature are unchanged. The
  contiguous source gains the header block and the key material gains a layout tag,
  so contiguous artifact keys differ from 0.6.0's (an in-memory cache is unaffected;
  a persistent cache keyed on the old material misses once).
- `tests/fusion_golden.rs` + `tests/data/fusion-golden/`: golden text for the 62
  eligible (op, dtype) pairs, the contiguous and strided rank 0/1/2/4 variants of each
  of the four dtypes (header, kernel, manifest) and the special literals (signed zero,
  infinities, a NaN payload, the smallest subnormal, an `f32`-rounding value).
- `tests/fusion_strided.rs`: host tests of the parameter list, header/definition
  agreement, the key's classification (rank and variant in, layout values out), the
  packed bytes against the layout definition for ranks 0–4 with reversed, transposed,
  offset and broadcast views, every planner rejection and the parameter budget.
- `tests/gpu_fusion_strided.rs`: the CUDA device test (see below; **not run**).
- CI `kernel-compile` now writes the 86 golden cases out
  (`T4A_FUSION_EMIT_DIR`) and compiles each with `nvcc -std=c++17 -cubin -arch=sm_80`
  and no include path.

## Environment

| Item | Value |
| --- | --- |
| Host | evo (Ryzen AI 9 HX 470, Radeon 890M gfx1150), Ubuntu 24.04 |
| CUDA | **none** (no `nvidia-smi`, no `nvcc`, no NVRTC) |
| ROCm | HIP 7.2.53211, AMD clang 22.0.0git (roc-7.2.1) |
| Rust | rustc 1.99.0 |

## Commands and results

| Command | Result |
| --- | --- |
| `cargo fmt --check` | clean |
| `cargo clippy -j 16 --locked --all-targets -- -D warnings` | clean |
| `cargo clippy -j 16 --locked --all-targets --features gpu-tests-metal -- -D warnings` | clean |
| `cargo test -j 16 --locked` | all pass: fusion 11, fusion_golden 4, fusion_strided 6, planning 101, others unchanged |
| `cargo test -j 16 --locked --features gpu-tests --no-run` | builds (the new device test compiles) |
| `cargo clippy -j 16 --features gpu-tests --test gpu_fusion_strided -- -D warnings` | clean |
| `cargo test -j 16 --features gpu-tests --test gpu_fusion_strided` | **not run: no CUDA device on this host** |

`cargo clippy --all-targets --features gpu-tests` reports pre-existing lints in
`tests/gpu_remaining_families.rs` and `tests/gpu_fusion.rs` (not touched here; CI does
not lint that feature set).

## Cross-check on a non-CUDA device (HIP, ad hoc, not the CUDA gate)

Because no CUDA device was available, the emitted sources were also compiled and run
with HIP on the local Radeon 890M. This is evidence about the generated C++ and the
by-value layout ABI, **not** a substitute for the CUDA run: the compiler, math
library and device differ. The harness was throwaway (not committed); HIP needed
`-DHIP_DISABLE_WARP_SYNC_BUILTINS` and a one-line `__shfl_xor_sync` → `__shfl_xor`
macro for the reduction helpers in `abi.cuh`, which the fused entry does not call.

- `hipcc -x hip --offload-arch=gfx1150 --genco` on all 86 golden cases: 86/86
  compile, 0 failures.
- A HIP host (`hipModuleLoad` / `hipModuleLaunchKernel` with `kernelParams` = the
  pointers, the `plan_fused_strided` layout bytes, `len`) ran the F64 plan
  `select(a<b, exp(min(a,1))*c, sqrt(|b|)+0.5)`, `clamp(tanh(a*b+c), ±0.75)`, `b` with a
  padded, a reversed and a compact output and a transposed (offset 7), a broadcast and
  a reversed input, at shapes `[]`, `[300]`, `[5,61]`, `[17,9,5]`, `[1,1,1]`,
  `[64,32,40]`, `[3,0,2]`, `[7,13,3]`, `[2,3,5,7]`: **5 module loads (one per rank) for 9
  cases, 8 launches (none for the empty shape), 251 325 output elements checked against
  the Rust CPU reference at 1e-13 relative, 0 failures; every unaddressed element kept
  its 0xCD sentinel.** Flipping one bit of one stride in the rank-3 layout image made
  the same harness report 1 079 failures, so the check is not vacuous.

## Not done here

- The CUDA device run of `tests/gpu_fusion_strided.rs` (A100 or any CUDA host).
- Cross-provider review of the plan and the diff (repository rule); requested from
  the lead.
- No performance claim for the strided path (one 64-bit division per non-last axis
  per element); a 32-bit decode or a contiguous fast path is a later, benchmarked
  change.
