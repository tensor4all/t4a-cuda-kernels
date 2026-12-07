# Slice: counter-based random number block functions and operation templates

Status: implemented with this slice, 2026-11-29. Feature issue:
[tenferro-rs#2714](https://github.com/tensor4all/tenferro-rs/issues/2714); design
`tensor4all-meta/docs/design/random.md`, plan step 2. Reference:
tenferro-rs `crates/cbrng` at `bbe33d754d8cd6e3f62124f714ecc15e0be79abf` (plan steps 0-1).

## 1. Scope

New file `cuda/include/t4a/cbrng.cuh` (exposed as `source::CBRNG_HEADER`): the
Philox4x32-10 and Threefry2x32-20 block functions, key split and fold-in, the
word-stream reader, the exact bits-to-sample transforms and one operation template
per primitive of the design's section 4.5. **No ABI revision, no `Entry`, no
translation unit under `cuda/src`**: the design says the CUDA kernel is "one template
per operation into which the algorithm's block function is inserted; NVRTC modules
cached per (algorithm, operation, dtype)", so the consumer (tenferro-gpu, plan step 4)
instantiates `extern "C" __global__` entries itself. `tests/cuda/cbrng_kernels.cu` is
exactly such an instantiation and is not a shipped module.

Not in scope: Box-Muller, `log`, `sincospi`, uniform on `[lo, hi)`, exponential
(plan step 4). `pair_draws` fixes which words a normal sample reads and takes the
transform as a functor.

## 2. Contract

A sample is a pure function of `(algorithm, key, element index)`. The index of a
thread's work comes only from `first + i`, where `i` is walked by a grid-stride loop
over a 64-bit linearized thread rank (`thread_rank`/`thread_count`, 1-3 dimensional
grid and block). No block size, grid shape or thread count appears in what is written.

| Template | Element `e` reads | Notes |
| --- | --- | --- |
| `rng_bits` | word `e` | raw `u32` |
| `rng_uniform<R, float/double>` | words `W e .. W e + W` (`W` = 1, 2) | exact mantissa fill; complex = interleaved scalars, `n = 2 * elements` |
| `rng_integer<R, int/long long>` | words `2 e, 2 e + 1` (high first) | Lemire 64-bit multiply, no rejection; `hi <= lo` gives `lo`; `lo`, `hi` are device scalars |
| `pair_draws<R, T, F>` | draw `e / 2` = words `2W (e/2) ..`, parity `e & 1` | the normal sample shape; `F::apply(a, b, odd)` is step 4's |
| `rng_split<R>` | key `j` of the split | the input key is read at `key_word_stride` like every template; the output's `key_stride`/`word_stride` give interleaved `(2, 1)` or column-major `[n, 2]` `(1, n)` |
| `rng_fold_in<R>` | one derived key | scalar op, one thread does it |

* One key per launch, at any word stride: every template takes `key` and
  `key_word_stride` (right after `key`) and reads `key[0]` and
  `key[key_word_stride]`. Stride 1 is an `I32[2]` tensor; key `j` of the
  column-major `I32[n, 2]` that `RngSplit` returns is `base + j` with stride `n`.
  Batched keys (several keys per launch) are out of scope. `T4A_CBRNG_REVISION` is 2.
* `first` is the logical column-major index of `out[0]`; a range cut into launches
  concatenates to one launch. Output is contiguous in logical order; strided output
  is a step-4 layout concern.
* The reader follows `fill_words` of the reference, not "counter `i / words per
  sample`": a draw may start mid-block and span blocks (a 4-word draw on Threefry).
* Counters wrap modulo 2^64 like the reference.
* Counter layout per algorithm is the reference's: Philox `[c, c >> 32, 0, 0]`,
  split sets word 3 to 1 and fold-in to 2; Threefry `[c >> 32, c]`, split key `i` is
  the block at counter `i`, fold-in is the block at counter `data`.

## 3. Compiler options and capability

`--fmad=false` (also for NVRTC). The transforms in this header are exact (a bit fill
and one subtraction of 1.0, a multiply-high, integer arithmetic), so they do not
depend on it, but the step-4 transforms plugged into `pair_draws` must not be
contracted and share the module's options, as the design requires. No
`--use_fast_math`: the header has `#if defined(__USE_FAST_MATH__)` → `#error`, which
nvcc honours. **Gap:** whether NVRTC defines `__USE_FAST_MATH__` under
`-use_fast_math` has not been checked (no CUDA toolchain on the authoring host), so
the guard is only known to work for nvcc and there is no NVRTC test of it; to be
checked on a GPU host. Nothing needs a capability above the oldest the toolkit targets:
the header uses `__umulhi`, `__umul64hi` and 32/64-bit integer arithmetic; it is
compiled in the tests for `sm_70`, `sm_80`, `sm_90` (cubin, nvcc 12.0) and
`compute_70/80/90` (NVRTC); runs are on `sm_80`.

## 4. Verification

`tests/gpu_cbrng.rs` (GPU, `--features gpu-tests`): the Random123 vectors on the
device; each sampling kernel's whole output of `N` = 4 099 elements (prime, so the
last block, warp and counter block are partial) bit for bit against the `cbrng` crate
(a git dev-lane dependency, see `Cargo.toml`), at first index 0 and above 2^32, with
the integer edge ranges (`hi <= lo`, width 1, full `i32`/`i64`); launch
independence over five shapes (one 33-thread block, 3-D grid and blocks, an
oversubscribed grid of 2^16 blocks) on a whole output of about 10^6 elements
(`N_LARGE` = 1 000 003), checked against the reference; chunked launches; a guard
slab after every output; strided keys: key `j` of a column-major `[37, 2]` split,
read with `key_word_stride` = 37 and the word a stride of 1 would read overwritten,
for bits, uniform, pair draws and integers of both widths; the header compiled under
NVRTC. Only the launch-independence test runs at 10^6 elements; every other
comparison is at `N` or smaller. These tests run on a GPU host only; hosted CI
compiles the instantiations (`kernel-compile`) but does not run them. `tests/planning.rs` (CPU): the header is exposed and includes nothing.
