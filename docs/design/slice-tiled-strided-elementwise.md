# Slice plan: tiled shared-memory strided elementwise entries (revision 17)

Consumer: tenferro-rs#2973 (route F1, stacked on revision 16 / PR #42). Elementwise reads of
transposed views (`strides = [N, 1]` into a compact column-major `[1, M]` destination) previously
took the generic `t4a_cuda_strided_{unary,binary,compare,select}` entries, where each warp performs
uncoalesced strided loads along the input while writing coalesced along the destination. Revision 17
adds tiled shared-memory counterparts that coalesce both the read and the write in a single launch.

## Entries

| Entry | Mirrors | Dtypes |
| --- | --- | --- |
| `t4a_cuda_tiled_strided_unary` | `t4a_cuda_strided_unary` (every `UnaryOp`, same dtype pairs) | as `UnaryOp::accepts` |
| `t4a_cuda_tiled_strided_binary` | `t4a_cuda_strided_binary` (every `StridedBinaryOp`) | per `StridedBinaryOp::accepts` |
| `t4a_cuda_tiled_strided_compare` | `t4a_cuda_strided_compare` (every `CompareOp`) | F32/F64/I32/I64 |
| `t4a_cuda_tiled_strided_select` | `t4a_cuda_strided_select` | F32/F64/I32/I64 |

Fast-path only (`2 <= rank <= T4A_CUDA_MAX_RANK`, by-value `t4a_cuda_layout`); no `_any` twins.
Callers with rank > `MAX_RANK`, non-tiled layouts, or grid dimensions exceeding hardware limits keep
the revision-15 `t4a_cuda_strided_*` entries.

## Classification (review checklist section 1)

- Runtime values: extents, strides, offsets of every `t4a_cuda_layout`; buffer pointers (`out`,
  inputs, optional checked `err` status word).
- Operation attributes: `dtype` (or `dst_dtype`/`src_dtype`), `op`/`cmp` runtime tags, identical to
  revision 15.
- Algorithm configuration: fixed 32 x 32 tile with 1-element row padding (`pitch = 33`) and
  `(32, 8, 1)` thread block (`256` threads = 8 full warps), declared by
  `T4A_CUDA_TILED_ELEMENTWISE_{TILE,BLOCK_ROWS,PADDING}` and mirrored as crate constants. Dynamic
  shared memory is sized per invocation from the exact dtype and number of staged operands.

## Parallelism (section 2)

- Grid `(ceil(M / 32), ceil(N / 32), batches)` where `M = out.extents[0]`, `N = out.extents[1]`,
  `batches = product(out.extents[2..rank])`; block `(32, 8, 1)`.
- Each block handles one 32 x 32 tile of one batch slice `blockIdx.z`. Batch offsets for axes
  `2..rank` are decoded once per block in 32-bit unsigned arithmetic (zero loop iterations at rank
  2; every batch extent is bounded by `batches <= 65_535`).
- Load phase: each thread loads 4 elements (`row = ty, ty+8, ty+16, ty+24`) coalesced along axis 1
  (`tx = 0..31`) into `smem[row * 33 + tx]` for every operand satisfying
  `strides[0] != 1 && strides[1] == 1`.
- Unconditional `__syncthreads()` reached by all 256 threads in every block, including partial tail
  blocks.
- Store phase: each thread reads `smem[tx * 33 + row]` for staged operands (and reads non-staged
  operands directly), evaluates the exact same device value helper as `t4a_cuda_strided_*`, and
  writes coalesced along axis 0 (`out.strides[0] == 1`).

## Numerics

Identical per-element helpers to `t4a_cuda_strided_*` and the flat entries (`unary_float`,
`unary_int`, `unary_complex`, `t4a_cuda_abs_complex`, `strided_binary_float`,
`strided_binary_int`, `strided_binary_complex`, `compare_value`). Shared memory moves raw element
bits without arithmetic. Non-NaN outputs and checked integer status words are bit-identical to both
the generic strided entries and the flat entries on compact copies.

## Validation

- `plan_tiled_strided_{unary,binary,compare,select}` check op/dtype support, destination injectivity
  (no broadcast axis on `out`), matching extents, `2 <= rank <= MAX_RANK`, `out.strides()[0] == 1`,
  at least one staged input (`strides[0] != 1 && strides[1] == 1`), allocation spans (including
  negative strides), shared memory budget (`<= DEFAULT_SHARED_BYTES`), and grid limits
  (`grid.x <= MAX_GRID_X`, `grid.y <= MAX_GRID_YZ`, `grid.z <= MAX_GRID_YZ`).
- Empty domains return a zero grid with `shared_bytes == 0` so the caller skips the launch.
