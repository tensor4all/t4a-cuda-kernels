# Slice plan: tiled layout-taking elementwise entries (revision 16)

Consumer: tenferro-rs#2973. Revision 15's `t4a_cuda_strided_unary` / `_binary` read a transposed view in place, one
thread per destination element in destination order. For a transposed operand neighbouring lanes then read addresses
one row apart, so every lane touches its own memory segment: on an A100 a transposed `[1024, 1024]` f64 read ran
2.5-2.9x behind PyTorch, at a cost that did not depend on the operation. The destination stays compact column-major
(tenferro's owned-tensor contract), so reordering the walk only moves the uncoalesced stream to the write side; a
tiled walk through shared memory makes both sides coalesced. tenferro also must keep one allocation and one launch
per operation (its `gpu_strided_reads_in_place` contract), which rules out "transpose, then the flat entry".

## Entries

| Entry | Mirrors | Dtypes |
| --- | --- | --- |
| `t4a_cuda_tiled_unary` | `t4a_cuda_strided_unary` (every `UnaryOp`, same dtype pairs) | as `UnaryOp::accepts` |
| `t4a_cuda_tiled_binary` | `t4a_cuda_strided_binary` (every `StridedBinaryOp`, status word included) | per `StridedBinaryOp::accepts` |

Arguments: the strided entry's, with `long long len` replaced by `int axis_x, int axis_y` (the binary entry keeps
`err` last). No `_any` twin: the consumer keeps the strided `_any` symbols above `MAX_RANK`. Compare and select keep
their strided entries; the benchmark rows of #2973 are unary and binary, and the same body extends to them if a row
asks for it.

## Classification (review checklist section 1)

- Runtime values: extents, strides and offsets of every layout; buffer addresses; the two tile axes.
- Operation attributes: `dtype` (or `dst_dtype`/`src_dtype`) and `op`, runtime tags as in revision 15.
- Algorithm configuration: the 32 x 32 tile, the `(32, 8, 1)` block, the shared pitch 33 and the tile order are
  compile-time constants of the entry, documented in the ABI. Which operands are staged is derived from the layouts
  (an operand whose stride along `axis_x` is not -1, 0 or 1) by the kernel and, identically, by the planner that sizes
  the dynamic shared memory.

## Parallelism (section 2)

A block owns one tile `(x0..x0+32, y0..y0+32)` at one batch coordinate (every axis but the two tile axes, decoded
once per tile through the destination extents). Tiles are numbered y-tile fastest, then x-tile, then batch, and
blocks walk them in a grid-stride loop, so the grid is `min(tiles, 2^31-1)` and no extent meets a grid limit. Phase
1: for each staged operand, lane `threadIdx.x` reads `y0 + lane` (the operand's unit-stride axis when the policy
chose `axis_y`), rows `threadIdx.y, +8, ...` read `x`, into `shared[x_local][y_local]`; `__syncthreads()`. Phase 2:
lane `threadIdx.x` owns `x0 + lane`, rows walk `y`; staged values come from `shared[lane][row]`, direct operands from
global memory; the value function runs and the destination is written; `__syncthreads()` before the next tile
reuses the shared slots. Edge tiles guard `x < X && y < Y` in both phases. Every element of the domain belongs to
exactly one `(tile, lane, row)`.

Tile order: on gfx1150, y-tile-fastest (neighbouring blocks stage neighbouring segments of the same rows of a
transposed operand) measured 1.1-2x faster than x-tile-fastest (neighbouring blocks stream the destination), e.g. a
transposed f64 `[1024, 1024]` add 702 -> 361 us. It is a documented launch-contract constant; a revision would be
needed to change it, but no result depends on it.

## Numerics

Each element is computed by the same device value function the strided entry calls (`unary_float`, `unary_int`,
`unary_complex`, `t4a_cuda_abs_complex`, `strided_binary_float/int/complex`), from the same operand values; staging
is a bit copy. So the output and the checked tags' sticky status word are bit-identical to the strided entry (and so
to the flat entries), with the revision 15 exception for a NaN result's sign and payload. Sharing the source is not
enough on its own where the compiler may contract: the `MUL` is `t4a_cuda_mul_unfused`, whose roundings are
pinned, because the plain form was contracted differently in this body and in the strided one (t4a-cuda-kernels#55).
For C32/C64 that means four `_rn` products and two `_rn` sums; for F32/F64 (`__fmul_rn`/`__dmul_rn`, added by the
review of t4a-cuda-kernels#60) it is the host's single product; an integer `MUL` wraps exactly and has nothing to
contract.

## Validation

`plan_tiled_unary` / `plan_tiled_binary` run the strided planner's validation unchanged (op/dtype, destination,
shared extents, every span inside its allocation), then refuse a rank above `MAX_RANK`, an axis outside the rank and
`axis_x == axis_y`. Shared memory is at most two staged C64 tiles, 33 792 bytes, under the 48 KiB default.

## Policy

`select_tile_axes(out, operands)` returns `x` = the destination's unit-stride axis and `y` = the unit-stride axis of
the first operand that would be staged along `x`, or `None` (use the strided entry) when the rank is outside
`2..=MAX_RANK`, no operand needs staging, the staged operand has no unit-stride axis, or either tile extent is below
`TILED_MIN_EXTENT = 16`. The planners accept any valid axes; the policy is the consumer's default.

## Tests

- `tests/planning.rs` (`revision_16_tiled_elementwise_planners`): grid, block and shared bytes for one and two staged
  operands and for the complex modulus (sized by the source dtype), the batch grid, the policy's acceptances and
  refusals, every refusal of the planners, the empty domain, the module and the absence of an `_any` twin.
- `tests/gpu_strided_elementwise.rs` (`tiled_unary_...`, `tiled_binary_...`; CUDA device): every accepted `(op,
  dtype)` on permuted, padded-and-offset, broadcast, reversed and compact operands into compact or permuted
  destinations, at three axis pairs of a `[67, 13, 5]` domain (batch axis, partial tiles) and on a transposed
  `[97, 70]` domain with one and two staged operands, plus a 103 000-element case; bit-for-bit (NaN as NaN) against
  the strided entry, the status word included, with the destination's guard checked.

## Evidence on this change

No NVIDIA device was available to the author; the CUDA tests above are compiled (`--no-run`) but not run here. The
kernel source was compiled with `hipcc` for gfx1150 (Radeon 890M, ROCm 7.2.1, a three-line shim mapping
`__shfl_xor_sync` and the HIP runtime header; `bench/hip-gfx1150/hipshim.h`) and checked against `t4a_cuda_strided_*` from the same source: 1242
launches over all six dtypes, every accepted unary and binary tag (operand order swapped for binary) and nine
layouts (square and odd transposes, offsets, reversed axes, broadcast, 3-D and 4-D permutations with batch axes,
thin `2 x 3000` and `3000 x 3` domains), 0 differing elements (`bench/hip-gfx1150/run.sh gfx1150 OUTDIR`, line `CORRECTNESS: 1242 launches compared, 0 mismatching` in `OUTDIR/correctness.txt`). The harness, the shim and the timing driver are in
`bench/hip-gfx1150/` (`run.sh`); timings are in the PR. The unary write loop is not unrolled: with `#pragma unroll 4`
a transposed f32 `[1024, 1024]` neg measured 237 us against 192 us without, f64 within noise.
