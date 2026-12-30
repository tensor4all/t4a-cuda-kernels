# C kernel ABI (revision 19)

Every entry is an `extern "C" __global__` CUDA function in `cuda/src/`. A caller
loads the compiled module into its own context, looks the symbol up by the name
below, supplies its own stream, device buffers and completion management, and
launches with the geometry from the Rust facade (`t4a_cuda_kernels::plan_*`) or
the equivalent host arithmetic.

No entry takes a stream, allocates memory, frees memory, synchronizes, creates
runtime objects or allocates scratch. Nothing in this ABI returns a status
value: metadata errors are refused by the facade before planning and are caller
UB at the raw entry, whose kernels keep only the bounds guards of the ported
bodies. Launch success is not proof of asynchronous completion or numerical
validity.

Header: [`cuda/include/t4a/abi.cuh`](../../cuda/include/t4a/abi.cuh). It includes
nothing, so the same text compiles under NVCC and NVRTC.

The Metal (MSL) entry set is a separate ABI beside this one, with its own header
and revision; it is documented at the end of this file under "Metal: the
`t4a_metal_*` entries".

## Revision

`T4A_CUDA_ABI_REVISION == 19`. Revision 2 added `t4a_cuda_axis_values` and the
diagonal, windowing and validation-status entries; revision 3 added the reduction
entries; revision 4 added gather and additive scatter; revision 5 added the dtype
conversion entry; revision 6 added the elementwise, comparison and
strided-combination entries; revision 7 added the linalg auxiliary entries;
revision 8 added the rank-revealing QR primitives; revision 9 added dynamic rank:
four pointer-geometry structs and one general-path twin per rank-walking entry;
revision 10 adds the two remaining kernel families (`broadcast_in_dim` and
`concatenate_copy`) with their general-path twins; revision 11 adds the
layout-taking triangle views (`tril_view`, `triu_view`) and
`dynamic_update_slice`, each with a general-path twin, and no new struct;
revision 12 changes the *launch* contract of a split reduction's combine pass
(a wider plane block whose fold crosses warps through static shared memory) and
records the reassociation policy of `SUM`/`SUM_SQUARES`/`MAX`/`MIN`, with no new
symbol, signature or struct; revision 13 fixes which elements a lane of split pass 1
combines, and in what order, on a contiguous axis (the "Pass-1 lane assignment"
section), with no new symbol, signature, struct or launch geometry; revision 14 changes the
*launch* contract of split pass 1 only: at `plane_width == 32` one block may carry several
32-lane planes (the facade plans that only for few, short cubes), one `(output, split)` per warp, with each warp's lane assignment and fold
exactly those of revision 13, so every partial is bit-identical. No new symbol, signature or
struct, and a revision-13 launch (one plane per block) still computes the same partials;
revision 15 adds the layout-taking elementwise entries (`strided_unary`, `strided_binary`,
`strided_compare`, `strided_select`), each with a general-path twin, one new operation-tag
enum (`t4a_cuda_strided_binary_op`) and no new struct (see "Revision 15");
revision 16 adds the tiled layout-taking entries `tiled_unary` and `tiled_binary`, with no
general-path twin, no new struct and no new tag (see "Revision 16");
revision 17 raises `T4A_CUDA_MAX_RANK` from 8 to 25 (see "Revision 17"): the four fixed-rank
by-value PODs grow (`t4a_cuda_layout`, `t4a_cuda_axis_values`, `t4a_cuda_gather_plan`,
`t4a_cuda_scatter_plan`) — this is a binary ABI break for every consumer — while all symbol
names, parameter type names, and revision-9 `*_any` struct layouts remain unchanged;
revision 18 adds the softmax and normalization row-family entries (`cuda/src/softmax.cu`,
`cuda/src/norm.cu`), their flag enums (`t4a_cuda_softmax_flags`, `t4a_cuda_norm_flags`) and
the broadcast byte-mask descriptor `t4a_cuda_mask_map` (see "Revision 18"), with no `_any`
twins and no change to existing structs or symbols. Any
change to a struct layout, an entry signature, an element type
mapping, a launch contract or a documented numerical topology (which elements a
reduction combines, and in what order) requires a further revision bump and an entry in the
compilation/artifact key of any consumer that caches compiled code.

## Types

| C type | Size | Align | Notes |
| --- | --- | --- | --- |
| `t4a_cuda_layout` | 416 | 8 | by-value launch argument |
| `t4a_cuda_transpose_config` | 16 | 4 | by-value launch argument |
| `t4a_cuda_axis_values` | 208 | 8 | per-axis runtime values (revision 2) |
| `t4a_cuda_gather_plan` | 824 | 8 | gather dimension maps (revision 4) |
| `t4a_cuda_scatter_plan` | 624 | 8 | scatter dimension maps (revision 4) |
| `t4a_cuda_layout_any` | 32 | 8 | revision 9 general-path layout; arrays in device memory |
| `t4a_cuda_axis_values_any` | 16 | 8 | revision 9 general-path per-axis values |
| `t4a_cuda_gather_plan_any` | 56 | 8 | revision 9 general-path gather maps |
| `t4a_cuda_scatter_plan_any` | 48 | 8 | revision 9 general-path scatter maps |
| `t4a_cuda_c32` | 8 | 4 | interleaved `re, im`; matches `num_complex::Complex32`, not `float2` (align 8) |
| `t4a_cuda_c64` | 16 | 8 | interleaved `re, im`; matches `num_complex::Complex64`, not `double2` (align 16) |
| `t4a_cuda_mask_map` | 40 | 8 | revision 18 softmax broadcast byte-mask map (`inner_stride`, `axis_stride`, `outer_stride`, `inner_table`, `outer_table`) |

```c
typedef struct {              /* offsets: rank 0, reserved 4, offset 8, extents 16, strides 216 */
  int rank;                   /* 0..=25; 0 is a scalar view */
  int reserved;               /* must be 0 */
  long long offset;          /* element offset, may be negative */
  long long extents[25];
  long long strides[25];
} t4a_cuda_layout;

typedef struct {
  int tile;                   /* 8 | 16 | 32 */
  int block_rows;             /* 4 | 8 | 16 */
  int padding;                /* 0 | 1 */
  int vector_width;           /* 1 | 2 | 4, tile % vector_width == 0 */
} t4a_cuda_transpose_config;

typedef struct {              /* offsets: rank 0, reserved 4, values 8 */
  int rank;                   /* must equal the operation rank */
  int reserved;               /* must be 0 */
  long long values[25];
} t4a_cuda_axis_values;
```

`t4a_cuda_kernels::CLayout` / `CTransposeConfig` are the `#[repr(C)]` Rust
mirrors; both sides assert size, alignment and field offsets.

Element types:

| Tag | C type | Bytes | Alignment |
| --- | --- | --- | --- |
| `T4A_CUDA_F32` = 0 | `float` | 4 | 4 |
| `T4A_CUDA_F64` = 1 | `double` | 8 | 8 |
| `T4A_CUDA_I32` = 2 | `int` | 4 | 4 |
| `T4A_CUDA_I64` = 3 | `long long` | 8 | 8 |
| `T4A_CUDA_BOOL` = 4 | `unsigned char` | 1 | 1 |
| `T4A_CUDA_C32` = 5 | `t4a_cuda_c32` | 8 | 4 |
| `T4A_CUDA_C64` = 6 | `t4a_cuda_c64` | 16 | 8 |

The dtype tag is a runtime argument; one entry serves every supported dtype.
Passing an unsupported or unknown tag performs no work.

## Logical indexing

Axis 0 is the fastest-varying logical axis. A flat logical index `f` decodes as
`coordinate = f % extent`, `f /= extent`, from axis 0 upward, and the element
address is `offset + sum(coordinate * stride)`. Strides and offsets are signed
element counts. Stride zero is a broadcast axis.

For all whole-view entries, `len` equals the extent product, including the
empty (`len == 0`) and rank-0 (`len == 1`) cases. The two layouts of
`t4a_cuda_strided_to_strided` must have identical extents.

### Fixed-size metadata arrays

Each `long long x[25]` in the PODs above is a slot array of which the first
`rank` (or `*_len` / `window_rank`) entries are significant. A kernel resolves a
*runtime* axis with an unrolled masked select
(`t4a_cuda_axis_value`/`t4a_cuda_axis_add` in the header), which reads all 25
slots and masks the contribution of the insignificant ones; the coordinate
vectors a kernel builds for itself are filled completely for the same reason.
Callers must therefore zero-initialize the whole array -- every facade-side
mirror and every `plan_*` output does -- so that an insignificant slot is never
an uninitialized read. Its value cannot change a result.

## Entries

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_fill_zero` | `(void* out, int dtype, long long len)` | `out[i] = 0` for `i < len` |
| `t4a_cuda_fill_zero_view` | `(void* out, int dtype, t4a_cuda_layout dst, long long len)` | zero every logical coordinate of `dst` |
| `t4a_cuda_copy_exact` | `(void* dst, const void* src, int dtype, long long len)` | bit-preserving copy of `len` elements |
| `t4a_cuda_materialize_strided` | `(void* dst, const void* src, int dtype, t4a_cuda_layout src, long long len)` | gather the strided source into a compact destination |
| `t4a_cuda_contiguous_to_view` | `(void* dst, const void* src, int dtype, t4a_cuda_layout dst, long long len)` | scatter a compact source into the strided destination |
| `t4a_cuda_strided_to_strided` | `(void* dst, const void* src, int dtype, t4a_cuda_layout src, t4a_cuda_layout dst, long long len)` | copy between two layouts with the same extents |
| `t4a_cuda_tiled_transpose` | `(void* dst, const void* src, int dtype, long long src_offset, long long batch_stride, long long dst_fast_extent, long long src_fast_extent, t4a_cuda_transpose_config config)` | see below |
| `t4a_cuda_add` / `t4a_cuda_sub` / `t4a_cuda_mul` | `(void* out, const void* lhs, const void* rhs, int dtype, long long len)` | element-wise, `out` distinct from both inputs |
| `t4a_cuda_div` | same | F32/F64 only |

Supported dtypes are `DType::ALL` for the movement entries; add/sub/mul serve
F32/F64/I32/I64/C32/C64 (no Bool, which the baseline dispatch does not have);
div serves F32/F64 only.

### Tiled transpose

`t4a_cuda_tiled_transpose` reads a compact row-major `(M, N)` matrix per batch
and writes its transpose to a compact destination at element offset zero:

```
M = dst_fast_extent, N = src_fast_extent, S = M * N
dst[b*S + i + j*M] = src[src_offset + b*S + i*N + j]
```

This is the same coordinate map in column-major storage, not a relabelled
`(N, M)` transpose, matching `structural.rs:197-216`. `src_offset` must be
non-negative and `batch_stride` must equal `M*N` in revision 1. The kernel uses
dynamic shared memory: pass `tile * (tile + padding) * element_size` bytes.
Shared-memory padding is deliberate: it removes bank conflicts between the
transposed read and write patterns. The tile configuration selects a compiled
body (see the [specialization record](#specialization-record)); the extents, the
offset and the batch stride stay runtime scalars.

### Arithmetic semantics

- Float and complex arithmetic are IEEE; no fast-math, no flush-to-zero. FMA
  contraction is the compiler default (`--fmad=true`), so results match a CPU
  reference within tolerance, not bit-for-bit. Two cases are pinned instead, and
  only these two: the elementwise `MUL` of the flat (`t4a_cuda_mul`,
  `t4a_cuda_binary`), strided (`t4a_cuda_strided_binary`, including `_any`) and
  tiled (`t4a_cuda_tiled_binary`) entries is `t4a_cuda_mul_unfused`, which rounds
  every operation on its own (`__fmul_rn`/`__fsub_rn`/`__fadd_rn`,
  `__dmul_rn`/`__dsub_rn`/`__dadd_rn`) for F32, F64, C32 and C64 and therefore
  equals the host's `a * b` (and `(ac - bd, ad + bc)`) whatever `--fmad` says; see
  "Bit identity" in Revision 15. Every other entry that multiplies — the fused
  emitter, the reductions, the linear-algebra kernels and the coefficient blend of
  `t4a_cuda_combined_strided` / `_any` — keeps the contractible `t4a_cuda_mul` and
  still contracts as `--fmad` decides.
- Integer add/sub/mul wrap (two's-complement via unsigned arithmetic). No other
  integer operation is exported.
- Bool is a byte holding 0 or 1; only movement entries accept it.
- Division is float-only; complex division must port the scaled Baudin–Smith
  form and is not part of revision 1.

### Revision 2: diagonal, windowing and validation entries

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_extract_diagonal` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, int axis_a, int axis_b, long long len)` | gather the diagonal over `axis_a`/`axis_b` |
| `t4a_cuda_embed_diagonal_copy` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, int axis_a, int axis_b, long long len)` | write `in` onto the diagonal of a pre-zeroed `out` |
| `t4a_cuda_tril` / `t4a_cuda_triu` | `(void* out, const void* in, int dtype, long long k, long long rows, long long cols, long long len)` | triangle mask on axes 0/1, batched over higher axes |
| `t4a_cuda_slice` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, t4a_cuda_axis_values starts, t4a_cuda_axis_values steps, long long len)` | static starts and steps |
| `t4a_cuda_dynamic_slice` | `(void* out, const void* in, const void* starts, int dtype, int index_dtype, t4a_cuda_layout out, t4a_cuda_layout in, long long len)` | device-resident starts, window = output extents |
| `t4a_cuda_pad` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, t4a_cuda_axis_values edge_low, t4a_cuda_axis_values edge_high, t4a_cuda_axis_values interior, long long len)` | zero-padded copy; `edge_high` only defines the output extent |
| `t4a_cuda_init_validation` | `(unsigned int* flag, void* value, int dtype)` | `flag = UINT32_MAX`, `value = 0`; one thread |
| `t4a_cuda_validate_float_indices` | `(const void* indices, unsigned int* flag, int dtype, double max_exact_integer, long long len)` | NaN, Inf, non-integral and out-of-range positions; lowest wins |
| `t4a_cuda_extract_invalid_float_index` | `(const void* indices, const unsigned int* flag, void* value, int dtype)` | copy the offending index value; one thread |
| `t4a_cuda_validate_real_cast` | `(const void* input, unsigned int* flag, int dtype, double min, double max, long long stride, int max_inclusive, long long len)` | sample every `stride`-th element; NaN, Inf and range violations; the flag holds the **sampling position** (element index / stride) |
| `t4a_cuda_extract_invalid_real_cast` | `(const void* input, const unsigned int* flag, void* value, int dtype, long long stride)` | copy the offending sampled value; one thread |

Contract notes:

- **Compactness.** The baseline stores at the flat position while decoding
  coordinates from a layout, so it requires compact operands there. In revision 2
  `out` is compact for extract-diagonal, tril/triu, slice, dynamic-slice and pad;
  `in` is compact for embed-diagonal and tril/triu. The strided operand keeps
  signed strides.
- **Diagonal extraction corrects a baseline defect.** The baseline consumes the
  diagonal output coordinate where a remaining non-diagonal coordinate is
  required: it never skips the diagonal output axis while walking the other
  output coordinates, so any rank >= 3 layout with at least two remaining output
  axes reads the wrong input coordinate (input `[2,3,4]` with axes `(0,2)` and
  output coordinate `(0,1)` reads input `(0,0,0)` instead of `(0,1,0)`). This ABI
  implements the intended map; the diagonal output position is
  `axis_a - (axis_b < axis_a)` and is derived, not passed.
- **Embedding** uses `axis_a` in the input rank and `axis_b` as an insertion
  position in `[0, in.rank]`, so `axis_a == axis_b` is valid. Only diagonal
  positions are written: the caller must zero-fill `out` first, and the two
  launches are ordered on the caller's stream.
- **tril/triu** accept any rank >= 2: `rows` and `cols` are the extents of axes
  0 and 1, and `len` is a whole number of `rows * cols` matrices. The whole
  output is written. Comparisons use `col - row` so that extreme `k` values
  (`i64::MIN`, `i64::MAX`) are well defined instead of overflowing.
- **slice** requires `0 <= starts[a] <= in.extents[a]`, `steps[a] >= 1`, and
  `out.extents[a] <= ceil((in.extents[a] - starts[a]) / steps[a])`. The output
  extent is the slice length, which lets a caller stop before the input edge (the
  baseline expresses the same thing with an explicit `limit`).
- **dynamic_slice** requires `out.extents[a] <= in.extents[a]` and a
  device-resident starts vector of `in.rank` values. Starts must already be
  validated (integral and representable), matching the baseline, which runs the
  validator first; clamping is `start <= 0 -> 0`, else
  `min(trunc(start), extent - window)`.
- **pad** requires `interior >= 0` and
  `out.extents[a] == edge_low[a] + edge_high[a] + (in.extents[a] == 0 ? 0 :
  (in.extents[a]-1)*(interior[a]+1) + 1)`. Negative edge lows keep the baseline's
  unsigned-magnitude treatment; positions outside the input write zero.
- **Validation flags** are one 4-byte, 4-byte-aligned `uint32_t` word holding the
  lowest invalid position, initialized to `UINT32_MAX`. The value slot is
  `element_size` bytes with the dtype's alignment. Both must be distinct
  allocations, must not overlap the validated input, and are written only by
  `init_validation` / the validation entry; the caller orders
  initialize -> validate -> extract on one stream and decides when to read the
  value back with its own synchronization. The flag holds a *sample or element
  position*, so the domain must satisfy `samples <= UINT32_MAX`: for
  `validate_float_indices` the element count, and for `validate_real_cast` the
  sample count `ceil(len / stride)`; the planner rejects larger domains. The
  extracted value is the offending source value, not its position.
- **Validation predicates** reject NaN and +/-Infinity explicitly, then apply the
  range test (and, for float indices, the integrality test). Infinite bounds do
  not weaken this: an infinite value always reports invalid, as in the baseline.

### Revision 3: reductions

```c
typedef enum {
  T4A_CUDA_REDUCE_SUM = 0, T4A_CUDA_REDUCE_PROD = 1, T4A_CUDA_REDUCE_SUM_SQUARES = 2,
  T4A_CUDA_REDUCE_MAX = 3, T4A_CUDA_REDUCE_MIN = 4, T4A_CUDA_REDUCE_ABS_SUM = 5,
} t4a_cuda_reduce_op;

typedef enum {
  T4A_CUDA_REDUCE_UNIT = 0, T4A_CUDA_REDUCE_PLANE = 1,
} t4a_cuda_reduce_strategy;
```

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_reduce` | `(void* out, const void* in, int dtype, int op, int strategy, t4a_cuda_layout out, t4a_cuda_layout in, int axis, long long output_len)` |
| `t4a_cuda_reduce_partials` | `(void* partials, const void* in, int dtype, int op, t4a_cuda_layout partials, t4a_cuda_layout in, int axis, long long output_len, long long splits, long long chunk_len)` |

Semantics:

- **Keepdims.** `out` has the input rank with `out.extents[axis] == 1`;
  `output_len == out.element_count()`. The reduced axis is one axis and
  `in.extents[axis] >= 1`.
- **First-element seeding.** The accumulator starts from the axis' first element
  (or its square for `SUM_SQUARES`), so a length-1 axis returns `x` for sum, prod,
  max and min (`SUM([-0.0])` keeps its sign, a complex `PROD` never acquires a NaN
  component from a complex identity) and `x * x` for sum-of-squares.
- **Unit** (one thread per output) is only valid when
  `reduce_len <= plane_width`; **plane** (one block per output, lanes striding by
  `plane_width`) only when `reduce_len >= plane_width`. The planner enforces both
  bounds; a unit reduction never walks a long axis.
- **Plane collectives** use `__shfl_xor_sync` with ascending offsets
  `1, 2, 4, ... < plane_width` and a mask of exactly the participating lanes.
  The block is exactly `plane_width` (8, 16 or 32), every lane participates, and
  lane 0 writes. A split reduction's **combine pass** may instead use a wide block
  of 64, 128, 256 or 512 threads when its operation is not `PROD` and it has at
  least 64 partials: the xor tree then stops at the warp (`offset < 32`, full warp
  mask), lane 0 of each warp writes its result to static shared memory, one
  `__syncthreads()` follows, and lanes `0..warps` of warp 0 fold those results with
  mask `(1 << warps) - 1`. The partials axis is never split a second time, so the
  combine pass still folds the whole partials axis per output.
- **Split pass 1** runs one plane per `(output, split)` with
  `cube = output_index * splits + split` (block geometry: next item), reduces the half-open axis range
  `[split*chunk_len, end)` with `end = axis_len` for the last split and
  `start + chunk_len` otherwise, and writes one partial at reduce-axis
  coordinate `split`. The partials layout keeps the output's non-axis extents and
  sets the axis extent to `splits`; its strides are the caller's own. A chunk
  must hold at least one plane (`chunk_len >= plane_width`) and must be the floor
  split (`chunk_len == reduce_len / splits`), so every lane seeds inside its own
  slice; the last chunk absorbs `reduce_len % splits`.
- **Split pass-1 block geometry (revision 14).** The block is one-dimensional. When
  `blockDim.x <= 32` it is one plane of `blockDim.x` lanes and `cube = blockIdx.x`, as in
  revision 13. When `blockDim.x` is 64, 128 or 256 it holds `blockDim.x / 32` planes of 32
  lanes: thread `i` is lane `i % 32` of plane `i / 32`, and that plane reduces cube
  `blockIdx.x * (blockDim.x / 32) + i / 32`. A plane whose cube is
  `>= output_len * splits` returns as a whole warp. Planes never share data (the plane fold
  is warp shuffles, there is no shared memory and no barrier), so the partial of every cube
  is the revision-13 partial bit for bit. The facade returns
  `block = (32 * PARTIALS_PLANES_PER_BLOCK, 1, 1)` and
  `grid = ceil(output_len * splits / PARTIALS_PLANES_PER_BLOCK)` only for 32-lane planes
  with `output_len * splits <= PARTIALS_MULTIWARP_MAX_CUBES` (8192) and
  `chunk_len <= PARTIALS_MULTIWARP_MAX_CHUNK` (1024). Otherwise it returns the revision-13
  geometry `block = (plane_width, 1, 1)`, `grid = output_len * splits`.
- **Pass 2** is `t4a_cuda_reduce` over the partials, with `SUM` when pass 1 was
  `SUM_SQUARES` and `ABS_SUM`, and the same op otherwise, and is never split again.
- **Pass-1 lane assignment (revision 13).** `W` is the block width (`plane_width`)
  and `len` the chunk length.
  - **Group walk.** It applies to `SUM`, `SUM_SQUARES`, `ABS_SUM`, `MAX` and `MIN` over a
    contiguous axis (`stride == 1`) of an `F32`, `F64`, `I32` or `I64` operand,
    when the chunk holds at least `W` groups:
    - The chunk divides into `groups = len / V` groups of `V = 16 / element size`
      elements (4 for `F32`/`I32`, 2 for `F64`/`I64`). Group `g` is
      `[g*V, g*V + V)`, counted from the chunk's first element.
    - A group's value is a pairwise tree of its seeded elements: `(x0 ⊕ x1) ⊕
      (x2 ⊕ x3)`, or `x0 ⊕ x1`. `SUM_SQUARES` squares each element once.
    - Lane `t` takes groups `t, t + W, t + 2W, ...` in batches of four:
      - its first group seeds the accumulator, and the next three join it one at
        a time;
      - each whole batch `g0..g3` that follows joins as `(g0 ⊕ g1) ⊕ (g2 ⊕ g3)`;
      - the at most three groups left join one at a time.
    - Lane `t < len mod V` then folds trailing element `groups*V + t`.
    - The lanes combine with the xor tree.
  - **Address independence.** The topology depends only on `len`, `W`, the element
    type and the operation, and never on the input address. Alignment only decides
    whether a group is one 16-byte load or `V` element loads.
  - **Serial walk.** Every other case uses the serial lane-strided walk: lane `t`
    seeds from `start + t` and folds `start + t + k*W` in order. That covers a
    strided or broadcast axis, `PROD`, `C32`/`C64`, and a chunk with fewer than `W`
    groups.
  - **What changed against revision 12.** Revision 12 kept each element on the lane
    of the elements `W` apart from it, and allowed only a regrouping inside that
    lane's walk. Revision 13 moves an element onto the lane of its group neighbours.
    Where the group walk applies:
    - sums and sums of squares round differently;
    - integer sums agree, modulo wrap;
    - `MAX`/`MIN` select the same value, and only the NaN payload may differ;
    - near overflow, the classification can change in either direction.

    For example, take an `F32` `SUM` of 1024 elements at `W = 32` with
    `A = 2^127`, all other elements zero:
    - `x0 = x1 = A` and `x32 = x33 = -A` returned `0` under revision 12, because
      each lane cancelled `A` with `-A`. It now returns `NaN`: `A + A` and
      `-A + -A` overflow to `±Inf` in two lanes.
    - `x0 = x32 = A` and `x1 = x33 = -A` returned `NaN` under revision 12 and now
      returns `0`.

    `PROD`, and every case on the serial walk, is bit-identical to revision 12.
  - **Other guarantees.** Every element of the chunk is folded exactly once, and an
    empty axis is refused by the planner rather than folded. The topology is fixed
    for a given input, layout, plan and build, so results are reproducible. `PROD`
    is never regrouped: a regrouped product can turn an overflow-then-zero into
    `Inf * 0 = NaN`.
- **Arithmetic.** `ABS_SUM` takes the absolute value of each input before adding
  using the sum tree (including `-0 → +0` for a singleton). Integer `SUM`/`PROD` wrap. `SUM_SQUARES` squares each element
  through `fma(v, v, 0)` so the square rounds before the addition and cannot be
  contracted into it. Complex `SUM`/`PROD` use the revision-1 element-wise
  complex forms.
- **NaN.** Float `MAX`/`MIN` propagate NaN (a NaN operand wins) both inside a
  lane and across the plane, so a NaN anywhere in the axis yields NaN. The NaN
  payload is not part of the contract; only "is NaN" is.
- **Launch geometry.** Unit: `grid = ceil(output_len/plane_width)`. Plane:
  `grid = output_len`. Pass 1: see "Split pass-1 block geometry (revision 14)"; a
  revision-13 caller's `grid = output_len * splits`, `block = plane_width` stays valid. Pass 2 is whatever `ReductionPlan` reports — that is `Unit` with
  `grid = ceil(output_len/plane_width)` for a short partials axis (two partials,
  for example) and `Plane` otherwise — and its block is `plane_width`, or
  `64..512` for the wide combine of revision 12. A caller must launch the
  returned geometry rather than assume `Plane`: launching `Plane` over two
  partials lets lanes seed past the partials allocation.

Revision 19 adds `ABS_SUM` (F32/F64) without changing entry signatures or layouts.

Supported dtypes: `SUM`/`PROD` F32/F64/I32/I64/C32/C64, `SUM_SQUARES`/`ABS_SUM`
F32/F64, `MAX`/`MIN` F32/F64/I32/I64.

### Revision 4: gather and additive scatter

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_gather` | `(void* out, const void* operand, const void* indices, int dtype, int index_dtype, t4a_cuda_layout out, t4a_cuda_layout operand, t4a_cuda_layout indices, t4a_cuda_gather_plan plan, long long output_len)` |
| `t4a_cuda_scatter_add` | `(void* out, const void* indices, const void* updates, int dtype, int index_dtype, t4a_cuda_layout out, t4a_cuda_layout indices, t4a_cuda_layout updates, t4a_cuda_scatter_plan plan, long long update_len)` |

```c
typedef struct {              /* offsets: rank fields 0-20, window_dims 24, ... */
  int operand_rank;           /* 1..=25 */
  int out_rank;               /* 0..=25; a scalar gather has rank 0 */
  int index_vector_dim;       /* 0..=start_indices_rank; == rank when absent */
  int window_rank;            /* number of window positions */
  int start_map_len;          /* equal to the index vector size */
  int reserved;               /* 0 */
  long long window_dims[25];    /* operand axis per window position */
  long long offset_dims[25];    /* output axis per window position */
  long long start_index_map[25]; /* operand axis per start component */
  long long slice_sizes[25];    /* window extent per operand axis */
} t4a_cuda_gather_plan;

typedef struct {
  int operand_rank;
  int updates_rank;
  int index_vector_dim;
  int window_rank;
  int scatter_map_len;        /* equal to the index vector size */
  int reserved;
  long long window_dims[25];        /* operand axis per window position */
  long long update_window_dims[25]; /* updates axis per window position */
  long long scatter_dims[25];       /* operand axis per start component */
} t4a_cuda_scatter_plan;

void t4a_cuda_gather(void* out, const void* operand, const void* indices,
                     int dtype, int index_dtype, t4a_cuda_layout out_layout,
                     t4a_cuda_layout operand_layout, t4a_cuda_layout indices_layout,
                     t4a_cuda_gather_plan plan, long long output_len);
void t4a_cuda_scatter_add(void* out, const void* indices, const void* updates,
                          int dtype, int index_dtype, t4a_cuda_layout out_layout,
                          t4a_cuda_layout indices_layout, t4a_cuda_layout updates_layout,
                          t4a_cuda_scatter_plan plan, long long update_len);
```

- **Gather.** Window offsets fill the `window_dims` positions of the output
  coordinate, the remaining output coordinates fill the index batch shape in
  order, and each start component `c` (read at `index_vector_dim`, or from the
  flat batch position when that axis is absent) sets operand axis
  `start_index_map[c]` through `clamp_window_start`: `start <= 0 -> 0`, else
  `min(trunc(start), extent - window)`. The operand is read directly at its
  strided address. A rank-0 output is a valid scalar gather.
- **Scatter add.** One thread per update element. The window shape is the
  updates extent at each `update_window_dims` position (one on every other
  operand axis); the batch coordinates are the remaining updates axes, which must
  equal the index batch shape; the operand base is the clamped start per
  `scatter_dims`; a window that does not fit is skipped, per element, so scatter
  does not reject a window larger than the operand. The update is added with
  `atomicAdd` (complex updates add both components). The entry takes no operand
  pointer: the caller has already initialized `out` with an operand copy, and
  `out` carries every extent the fit check needs.
- **Index tensors** are compact, device-resident F32/F64/I32/I64. Their values
  must be validated integral starts within `|v| <= 2^24` (F32) and `<= 2^53`
  (F64); the entry does not re-validate and never reads them on the host.
- **Collisions.** Concurrent additive updates to one destination are
  nondeterministic, as in the baseline; the caller needs device atomics for the
  element type.
- **Initialization and empty cases.** The additive scatter must be preceded by a
  copy of the operand into `out` on the same stream. Use `t4a_cuda_copy_exact`
  only when both buffers are compact; use `t4a_cuda_contiguous_to_view` or
  `t4a_cuda_strided_to_strided` when either side is a view (the exact copy
  ignores offsets and strides). A zero update length plans no additive launch but
  still needs the copy when the destination is nonempty.
- **Launch geometry**: flat, `block = (256, 1, 1)`, `grid = ceil(len/256)`.

Supported dtypes: gather moves every data dtype with F32/F64/I32/I64 indices;
additive scatter serves F32/F64/C32/C64 with the same index dtypes.

### Revision 5: dtype conversions

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_convert` | `(void* out, const void* in, int dst_dtype, int src_dtype, long long len)` |

Flat (`block = (256,1,1)`, `grid = ceil(len/256)`), `len` logical elements,
source capacity `len * src_size`, destination capacity `len * dst_size`. Every
unequal pair of the seven dtypes is defined; an identity pair is not a
conversion (use `t4a_cuda_copy_exact` for a same-dtype copy).

- **Cast** follows the language cast `Out::cast_from(In)` lowers to: integer
  narrowing keeps the low bits, integer widening sign-extends, floats round to
  nearest-even, float→integer truncates toward zero, and Bool is a byte holding
  0 or 1.
- **Real→complex** writes `(cast(x), 0)`; **complex→real** writes `re`, never the
  magnitude; **C32↔C64** casts both components.
- **Bool destination** is a predicate: `x != 0` for numeric sources and
  `re != 0 || im != 0` for complex sources, writing exactly `1u8` or `0u8`.
  **Bool source** casts the 0/1 byte.
- **Floating-component → signed-integer precondition.** C++ float→int casts are
  undefined for NaN, infinity and out-of-range values, so the caller must run
  `t4a_cuda_validate_real_cast` and see no invalid position before converting:

  | Route | Validated buffer | Stride | Acceptance |
  | --- | --- | --- | --- |
  | F32/F64 → I32 | `len` | 1 | finite, `[-2^31, 2^31)` (F32 source) or `[-2^31, 2^31-1]` (F64 source) |
  | F32/F64 → I64 | `len` | 1 | finite, `[-2^63, 2^63)` |
  | C32/C64 → I32/I64 | `2 * len` | 2 | the same bounds on the real component; the imaginary slots are not read |

  The kernels do not re-validate: the planner cannot inspect values.
- **Aliasing**: source and destination byte spans must be disjoint, because a
  conversion can change the element width.

### Revision 6: elementwise, comparison and strided combination

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_unary` | `(void* out, const void* in, int dst_dtype, int src_dtype, int op, long long len)` |
| `t4a_cuda_binary` | `(void* out, const void* lhs, const void* rhs, int dtype, int op, int scalar_side, long long len, unsigned int* err)` |
| `t4a_cuda_compare` | `(void* out, const void* lhs, const void* rhs, int dtype, int cmp, long long len)` |
| `t4a_cuda_select` | `(void* out, const void* pred, const void* on_true, const void* on_false, int dtype, long long len)` |
| `t4a_cuda_clamp` | `(void* out, const void* in, const void* lower, const void* upper, int dtype, long long len)` |
| `t4a_cuda_combined_strided` | `(void* out, const void* a, const void* b, const void* coefficients, t4a_cuda_layout out_layout, t4a_cuda_layout a_layout, t4a_cuda_layout b_layout, int dtype, int op, long long len)` |

All except `t4a_cuda_combined_strided` are flat (`block = (256,1,1)`,
`grid = ceil(len/256)`) over `len` logical elements. Op tags are stable and
append-only; an unsupported `(op, dtype[, side])` triple is the caller's error and
is rejected by the facade planner. At the raw entry such a triple is caller UB and
the kernels make no promise about what they write, but the contract is the
facade's rejection, never that write.

`t4a_cuda_unary` — `len` elements of `src_dtype` into `dst_dtype`:

| Tag | Op | Dtype pair | Semantics |
| --- | --- | --- | --- |
| 0 | `NEG` | same, F32/F64/I32/I64/C32/C64 | `-x`; integer negation wraps |
| 1-10 | `EXP`, `LOG`, `SIN`, `COS`, `TANH`, `SQRT`, `RSQRT`, `EXPM1`, `LOG1P`, `ERF` | same, F32/F64 | CUDA math library; `RSQRT` is `rsqrtf`/`rsqrt` (~2 ulp), not `1/sqrt` |
| 11 | `ABS` | same F32/F64/I32/I64; F32←C32, F64←C64 | `fabs`; integers wrap on `INT_MIN`; complex is `hypotf`/`hypot` |
| 12 | `SIGN` | same, F32/F64/I32/I64/C32/C64 | float: NaN→NaN, **either zero → `+0`**, else `±1`; integer `0`/`±1`; complex `0` or `z/|z|` |
| 13 | `CONJ` | same, C32/C64 | imaginary part negated (`+0 → -0`) |

`t4a_cuda_binary` — `scalar_side` is `0` both elementwise, `1` `lhs` is one
element read at index 0, `2` `rhs` is one element read at index 0:

| Tag | Op | `dtype` | Sides | Semantics |
| --- | --- | --- | --- | --- |
| 0 | `MAX` | F32/F64/I32/I64 | 0,1,2 | NaN-propagating in lhs-then-rhs order; integer plain `>=` |
| 1 | `MIN` | F32/F64/I32/I64 | 0,1,2 | as `MAX` with `<=` |
| 2 | `POW` | F32/F64 | 0,1,2 | `powf`/`pow` |
| 3 | `REM` | F32/F64 | 0,1,2 | `fmodf`/`fmod`; a zero result keeps the dividend's sign |
| 4 | `MUL` | F32/F64/I32/I64/C32/C64 | 1,2 | `lhs*rhs`, integers wrap; the both-elementwise form is `t4a_cuda_mul` (F32/F64/C32/C64: `t4a_cuda_mul_unfused`) |
| 5 | `DIV_COMPLEX` | C32/C64 | 0 | scale-robust division over `2 * len` interleaved components |
| 6 | `DIV_CHECKED` | I32/I64 | 0,1,2 | `y==0` → `err=1`, out `0`; `y==-1` → wrapping `-x`; else `x/y` |
| 7 | `REM_CHECKED` | I32/I64 | 0,1,2 | `y==0` → `err=1`, out `0`; `y==-1` → out `0`; else `x - (x/y)*y` |
| 8 | `POW_CHECKED` | I32/I64 | 0,1,2 | `rhs<0` → `err=1`, out `0`; else square-and-multiply (`0^0 == 1`) |
| 9-12 | `MIXED_ADD`, `MIXED_SUB`, `MIXED_MUL`, `MIXED_DIV` | F32/F64 component | 1,2 | one real operand (1 element) with one complex operand (`2 * len` components); `1` = real is `lhs`. Only `MIXED_DIV` uses the robust form, with the real operand promoted to `(x, +0)` |
| 13 | `DIV` | F32/F64 | 1,2 | ordinary division; the both-elementwise form is `t4a_cuda_div` |
| 14 | `ADD` (revision 15) | F32/F64/I32/I64/C32/C64 | 1,2 | `t4a_cuda_add`, integers wrap; bit-identical to `t4a_cuda_add` on a materialized splat of the scalar; the both-elementwise form is `t4a_cuda_add` |
| 15 | `SUB` (revision 15) | F32/F64/I32/I64/C32/C64 | 1,2 | `t4a_cuda_sub`, as `ADD`; the both-elementwise form is `t4a_cuda_sub` |

- `err` is one 4-byte, 4-byte-aligned word the caller zeroes before the first
  checked launch of a batch. A rejected element stores `1u` with `atomicExch`, so
  the word means "at least one element was invalid" and is never cleared; it is
  required for tags 6-8, must not overlap the operands, and is untouched
  otherwise (NULL is allowed there). This is deliberately **not** the revision-2
  flag, which records the lowest invalid position; the baseline's checked integer
  ops record only the boolean.
- `err` is not a synchronization point: the caller decides when to observe it.

`t4a_cuda_compare` — `cmp` is `0 EQ`, `1 LT`, `2 LE`, `3 GT`, `4 GE`; `dtype` is
F32/F64/I32/I64; the output is one byte per element holding `1` or `0`. An unknown
`cmp` writes `0`, as the baseline's default arm does (the facade cannot express
one).

`t4a_cuda_select` — `pred` is one byte per element (nonzero selects `on_true`);
`dtype` is F32/F64/I32/I64. Complex is not a ternary dtype in the baseline.

`t4a_cuda_clamp` — F32/F64 only. `out = x < lo ? lo : (x > hi ? hi : x)` with
ordered comparisons: a NaN `x` propagates and a NaN bound disables its comparison.
Inverted bounds (`lo > hi`) are not rejected: the statement order decides, so a
value below `lo` yields `lo` and any other value yields `hi`. The baseline left
this to CubeCL's `clamp` expansion, so this expression is the pinned contract.

`t4a_cuda_combined_strided` — one logical domain of `len = product(out.extents)`
elements, decoded through the destination extents and re-addressed through each
operand layout:

| Tag | Op | `dtype` | Semantics |
| --- | --- | --- | --- |
| 0 | `MUL` | F32/F64/I32/I64/C32/C64 | `out = a * b` (the baseline broadcast multiply); integers wrap |
| 1 | `AXPBY` | F32/F64/C32/C64 | `out = coefficients[0] * a + coefficients[1] * b` |

- `out` must be a destination (no stride-zero axis with extent greater than one).
  `a` and `b` may carry stride-zero broadcast axes, negative strides and their own
  offsets; all three layouts share the destination extents.
- `coefficients` is a two-element device buffer of `dtype`; `MUL` ignores it and
  may be given NULL, `AXPBY` requires it.
- **Aliasing**: `out` may alias an input only when that input's element type and
  layout (extents, strides, offset) are identical to `out`'s, so the thread that
  writes an element is the thread that read it. `AXPBY` may therefore run in place
  on `b` and `MUL` may scale in place through `a`. A shifted, broadcast,
  negative-stride or width-changing overlap is caller UB, so `unary`'s `ABS` route
  (C32→F32, C64→F64) and `compare`'s Bool destination must be disjoint from their
  inputs even when the element counts match: a narrower write can reach a byte
  another thread has not read. The scalar operand of `t4a_cuda_binary` and
  `coefficients` must be disjoint from `out`; the other operands and `pred` must be
  distinct allocations.

`t4a_cuda_binary`, `t4a_cuda_compare` and `t4a_cuda_select` may read one operand at
`len` elements while writing one element per position of a same-width type; their
buffer capacities are `len` elements of the named tag, or `2 * len` components for
the component-length tags, which the facade cannot see and therefore documents
rather than checks. `t4a_cuda_combined_strided` receives the caller's allocation
lengths and rejects a layout that reaches outside them.

### Revision 7: linalg auxiliary entries

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_fill_one` | `(void* out, int dtype, t4a_cuda_layout out_layout)` |
| `t4a_cuda_matrix_adjoint` | `(void* out, const void* v, int dtype, t4a_cuda_layout out_layout, t4a_cuda_layout v_layout)` |
| `t4a_cuda_householder_explicit_v` | `(void* out, const void* packed, int dtype, t4a_cuda_layout out_layout, t4a_cuda_layout packed_layout)` |
| `t4a_cuda_identity_shifted` | `(void* out, int dtype, t4a_cuda_layout out_layout, long long start)` |
| `t4a_cuda_qr_phase` | `(void* phase, const void* r, int dtype, t4a_cuda_layout phase_layout, t4a_cuda_layout r_layout)` |
| `t4a_cuda_qr_apply_phase` | `(void* q, void* r, const void* phase, int dtype, t4a_cuda_layout q_layout, t4a_cuda_layout r_layout, t4a_cuda_layout phase_layout, long long q_start)` |
| `t4a_cuda_upper_trapezoidal_violation` | `(void* violation, const void* input, int dtype, t4a_cuda_layout violation_layout, t4a_cuda_layout input_layout)` |
| `t4a_cuda_householder_assemble` | `(void* packed_out, void* coeff_out, const void* packed_q, const void* coeff_q, const void* folded_r, int dtype, t4a_cuda_layout packed_out_layout, t4a_cuda_layout packed_q_layout, t4a_cuda_layout folded_r_layout, long long coeff_out_len, long long factor_width)` |
| `t4a_cuda_lu_extract_outputs` | `(void* p_out, void* l_out, void* u_out, void* parity_out, const void* work, const void* pivots, int dtype, t4a_cuda_layout p_layout, t4a_cuda_layout l_layout, t4a_cuda_layout u_layout, t4a_cuda_layout work_layout, long long k, long long batches)` |
| `t4a_cuda_lu_parity` | `(void* parity_out, const void* pivots, int dtype, long long k, long long batches)` |
| `t4a_cuda_lu_apply_pivots` | `(void* out, const void* input, const void* pivots, int dtype, t4a_cuda_layout out_layout, t4a_cuda_layout in_layout, long long k, int inverse)` |

All eleven are flat (`block = (256,1,1)`, `grid = ceil(domain/256)`); the domain is
the named output's logical length, or the maximum of several outputs where one
launch covers them.

**Logical bounds come from the layouts, never from an allocation length.** Each
entry derives its domain and every per-operand bound from the extent products, so
an operand whose allocation is longer than its logical extent is never addressed
past its logical end. The caller's allocation lengths are a *host-side* validation
input: the facade's `plan_*` functions take them and reject a layout that reaches
outside, exactly as the other revisions do; a C caller that skips the facade owes
the same checks itself.

Matrix operands are layouts with axis 0 as the row, axis 1 as the column and axes
2.. as batch axes. `phase` is the exception: its axis 0 is the diagonal index and
its axes 1.. are the matrix's axes 2.., so it has rank `matrix_rank - 1`. Unlike
the baseline, which drops the operand offset in its explicit stride arithmetic,
every entry here honours the layout offset.

- `fill_one`: one at every logical position, every dtype (Bool stores the byte 1).
- `matrix_adjoint`: `out(i, j, ..) = conj?(v(j, i, ..))`; both operands rank >= 2
  with equal batch extents and swapped row/column extents.
- `householder_explicit_v`: rank 2; `0` above the diagonal, `1` on it, `packed`
  below it. `out` rows equal `packed` rows and `out` columns may be narrower.
- `identity_shifted`: `out(i, j, ..) = (i == start + j)`; `start = 0` is the RRQR
  identity. Columns past `rows - start` are zero, so `start + columns` may exceed
  the row extent.
- `qr_phase`: `phase[i, ..] = positive_phase(R[i, i, ..])`. Real dtypes: `-1` for a
  negative diagonal and `+1` otherwise, so a NaN diagonal yields `+1` (the baseline's
  `diagonal < 0` test is false). Complex dtypes use the same sign on the real
  axis, `1` for off-axis non-finite values, and `diagonal / hypot(re, im)`
  otherwise. If the norm overflows, compute the phase using half-sized components.
  `phase.extent[0] <= min(rows, cols)`.
- `qr_apply_phase`: in-place positive-diagonal gauge using the phases from
  `qr_phase`. Q column `j` is multiplied by `phase[q_start + j]` when that index
  is below `phase.extent[0]` (a complement column is untouched). Off-diagonal R
  entries in row `i` are multiplied by `conj?(phase[i])`. Each diagonal is set
  directly to its magnitude (including `+0` and overflow to `+inf`), except
  that off-axis non-finite complex diagonals are preserved. The domain is the larger of the two logical
  lengths, and `r.rows <= phase.extent[0]` is required so no read leaves the phase
  array.
- `upper_trapezoidal_violation`: `i32` payload; `1` where `row > col` and the input
  is non-zero (a complex value is non-zero when either component is).
- `householder_assemble`: rank 2; one launch over
  `max(packed_out logical length, coeff_out_len)`. `packed_out(i, j)` is
  `folded_r(i, j)` when `i < factor_width && i <= j`, else `packed_q(i, j)` when
  `j < factor_width && i > j`, else zero. `coeff_out` and `coeff_q` are flat arrays
  of their own length: `coeff_out[p] = coeff_q[p]` for `p < factor_width`, else
  zero. The planner requires the sources to cover exactly the regions those
  branches read, not full extent equality.
- `lu_extract_outputs`: `work = [m, n, batch]`, `P = [m, m, batch]`,
  `L = [m, k, batch]`, `U = [k, n, batch]`, `parity = [batch]`, `k = min(m, n)`
  one-based `int32_t` pivots per batch with `k * batches` pivots in the caller's
  array, and `batches = product(batch extents)`. `p_out(i, j, batch)` is one where
  `final_row == i`, `final_row` starting at `j` and exchanged with
  `pivots[step + batch*k] - 1` for each step in `0..k`; `l_out` is unit lower
  triangular with `work` below the diagonal; `u_out` is upper triangular including
  the diagonal; `parity_out[batch]` is `-1` per pivoting step. The parity loop is
  serial over `k` per batch, with batches on separate threads, and the launch
  domain is `max(P, L, U, batches)`.
- `lu_parity`: the same parity from `pivots` alone, one thread per batch, domain
  `batches`.
- `lu_apply_pivots`: `out(i, j, batch) = input(source_row, j, batch)` with
  `source_row` starting at `i` and exchanged per pivot in ascending step order when
  `inverse != 0` and descending otherwise, exactly as the baseline. `input` must
  have the same extents as `out`, `k <= rows`, and the caller's pivot array must
  hold `k` pivots per batch (`k * product(batch extents)`). Pivot values must lie in
  `[1, rows]`; the kernels do not clamp them.

Dtype coverage: `fill_one` serves all seven; `matrix_adjoint`,
`householder_explicit_v`, `identity_shifted`, `householder_assemble` and
`lu_apply_pivots` serve F32/F64/I32/I64/C32/C64; `qr_phase`, `qr_apply_phase`,
`lu_extract_outputs` and `lu_parity` serve F32/F64/C32/C64;
`upper_trapezoidal_violation` accepts all seven input dtypes and always writes
`i32`.

### Revision 8: rank-revealing QR primitives

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_initialize_permutation` | `(void* permutation, long long n, long long len)` |
| `t4a_cuda_column_norms` | `(const void* work, void* norms, int dtype, t4a_cuda_layout work_layout, t4a_cuda_layout norms_layout, long long step)` |
| `t4a_cuda_select_pivot` | `(const void* norms, const void* permutation, void* pivots, void* status, int dtype, t4a_cuda_layout norms_layout, t4a_cuda_layout permutation_layout, long long step)` |
| `t4a_cuda_swap_columns` | `(void* work, void* permutation, const void* pivots, int dtype, t4a_cuda_layout work_layout, t4a_cuda_layout permutation_layout, long long step)` |
| `t4a_cuda_reflector` | `(void* work, void* coeff, int dtype, t4a_cuda_layout work_layout, t4a_cuda_layout coeff_layout, long long step)` |
| `t4a_cuda_apply_reflector` | `(const void* packed, void* target, const void* coeff, int dtype, t4a_cuda_layout packed_layout, t4a_cuda_layout target_layout, t4a_cuda_layout coeff_layout, long long step, long long first_column, long long column_count)` |
| `t4a_cuda_extract_r` | `(const void* work, void* r, int dtype, t4a_cuda_layout work_layout, t4a_cuda_layout r_layout)` |
| `t4a_cuda_prefix_rank` | `(const void* r, void* rank, void* status, int dtype, t4a_cuda_layout r_layout, double rtol, double atol)` |

`initialize_permutation` and `extract_r` are flat (`block = (256,1,1)`); the five
reduction entries use **one 32-lane plane per block** (`block = (32,1,1)`, full warp
mask) with `grid = tasks`, matching the baseline's `PLANE_DIM` and the caller's
`RRQR_PLANE_WIDTH = 32`. A lane that owns no rows contributes its zero accumulator
and never returns before a shuffle.

Operand conventions:

- `norms`, `permutation` and `coeff` are the one-axis-shorter operands: axis 0 is
  the column or step index and axes 1.. are the matrix's axes 2.. (the same rule as
  revision 7's `phase`).
- `pivots`, `rank` and `status` are flat `int64_t` arrays with one entry per batch.
  An RRQR pivot is a **0-based column index**; revision 7's LU pivots are 1-based
  `int32_t` values and the two are never mixed.
- `status[batch]` is a caller-zeroed `int64_t` word: `1` means "a participating
  magnitude, or the norm computed from it, was nonfinite". The kernel writes it and
  never reads it.

Per entry:

- `initialize_permutation`: `permutation[pos] = pos % n` for `pos < len`; no dtype
  tag, the payload is `int64_t`. `n >= 1` is required (the planner rejects `n <= 0`,
  because a zero modulus is a division by zero at the raw entry).
- `column_norms`: one task per `(batch, column)` with
  `column = step + task % (n - step)` and `batch = task / (n - step)`. The norm is the
  2-norm of `work(step..m-1, column, batch)` in the baseline's max-scale form: a
  plane maximum of the magnitudes, then the plane sum of the scaled squares, then
  `scale * sqrt(sum)`. `norms(column, batch)` receives that norm, or `-1` when a
  magnitude or the computed norm is nonfinite — the negative sentinel
  `select_pivot` reads.
- `select_pivot`: one task per batch. Lanes scan columns `step, step+32, ...`; a
  negative norm raises the invalid flag; the plane picks the largest norm, ties
  broken by the smaller original column `permutation(column, batch)`, then by the
  smaller column index. Lane 0 writes `pivots[batch]` (the chosen column, or `step`
  when nothing was chosen) and sets `status[batch] = 1` when a norm was invalid.
- `swap_columns`: flat over `rows * batches`; thread `pos` handles
  `(row = pos % rows, batch = pos / rows)` and, when `pivots[batch] != step`,
  exchanges `work(row, step, batch)` with `work(row, pivots[batch], batch)`; the
  `row == 0` thread also exchanges the two permutation entries. Pivot values must
  lie in `[0, n)`; the kernels do not clamp them.
- `reflector`: one task per batch, column `step`. `x0 = work(step, step, batch)` is
  read by lane 0 and broadcast before any store; `norm == 0` writes
  `coeff(step, batch) = 0` and nothing else. Otherwise the phase is `-1` for a
  negative real `x0` and `+1` for a non-negative or NaN one, or `x0 / |x0|` for
  complex (`1` for a zero `x0`); `alpha = -phase * norm`, `denominator = x0 - alpha`,
  every row below `step` is divided by `denominator` (the ordinary component form for
  complex), and lane 0 writes `work(step, step, batch) = alpha` and
  `coeff(step, batch) = 1 + |x0| / norm`.
- `apply_reflector`: one task per `(batch, column)` with
  `column = first_column + task % column_count`. The plane builds
  `vector(row) = row == step ? 1 : packed(row, step, batch)` over `row` in
  `step..m-1`, computes `dot = sum conj(vector) * target(row, column, batch)`
  (recombined as `re + i*im` for complex, times `coeff(step, batch)`), and subtracts
  `vector * dot` from the same positions. `target` must be a destination, disjoint
  from `packed` and `coeff`. The baseline's one-element imaginary-unit buffer is not
  part of this ABI: the complex dot is rebuilt from the two plane sums directly, so
  no unit value is needed.
- `extract_r`: flat over `r`'s logical count;
  `r(row, column, batch) = row <= column ? work(row, column, batch) : 0`.
- `prefix_rank`: one task per batch. `leading = |r(0,0,batch)|`,
  `threshold = atol > rtol*leading ? atol : rtol*leading` (the baseline comparison, so
  a NaN tolerance propagates the same way); lane `l` walks the diagonal
  `d = l, l+32, ... < k`, raises the invalid flag for a nonfinite magnitude, and
  records the smallest `d` with `!(value > threshold)`; lane 0 writes
  `rank[batch] = d` (or `k`) and sets `status[batch] = 1` on a nonfinite value.

Dtype coverage: `column_norms` serves F32/F64 (norms F32/F64) and C32/C64 (norms
F32/F64); `select_pivot` serves F32/F64 (its `norms` payload);
`swap_columns` serves F32/F64/I32/I64/C32/C64; `reflector`, `apply_reflector`,
`extract_r` and `prefix_rank` serve F32/F64/C32/C64.

## Revision 10: the remaining kernel families

Two families in tenferro's CUDA library had no entry. Both are pure copies, so
every dtype is eligible and the destination (broadcast) or source (concatenate) is
compact:

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_broadcast_in_dim` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, t4a_cuda_axis_values dims, long long out_len)` | rank-mapped broadcast into the compact destination |
| `t4a_cuda_broadcast_in_dim_any` | same with `t4a_cuda_layout_any` ×2 and `t4a_cuda_axis_values_any` | general path, any rank |
| `t4a_cuda_concatenate_copy` | `(void* out, const void* in, int dtype, t4a_cuda_layout out, t4a_cuda_layout in, int axis, long long axis_offset, long long in_len)` | copy the compact source into `out` at `axis_offset` along `axis` |
| `t4a_cuda_concatenate_copy_any` | same with the `_any` layouts | general path, any rank |

- **broadcast_in_dim** — one thread per destination element. `dims` is the input
  rank (which may be 0, a scalar input); `dims.values[src_axis]` is the destination
  axis carrying the input's `src_axis`, so a caller that wants the input axis 1 to
  land on the destination axis 2 passes `values[1] = 2`. The destination extent on
  that axis either equals the input extent or the input extent is 1 (broadcast, the
  coordinate is then 0). The destination axes no input axis maps to are free. The
  facade requires `dims.len() == in.rank`, every value below `out.rank`, no repeated
  value, the extent rule above, a **compact** destination and no broadcast axis in
  it.
- **concatenate_copy** — one thread per source element, source compact. The
  destination coordinate is the source coordinate with `axis_offset` added on
  `axis`; every other axis must match, and `axis_offset + in.extents[axis]` must fit
  the destination axis. One launch per input at the caller's stream order, so
  overlapping inputs are legal and ordered.
- Two families need **no new entry**: a per-axis reversal is a strided copy with
  negated strides and a rebased offset (`offset' += (extent - 1) * stride`, then
  `stride = -stride`) through `t4a_cuda_materialize_strided` (reading) or
  `t4a_cuda_contiguous_to_view` (writing), and the two `scale_in_place` kernels are
  `t4a_cuda_binary` with `op = MUL`, a scalar `rhs` and `out` aliasing `lhs`, which
  the aliasing rule below already permits.

## Revision 11: the layout-taking triangle views and the window write

A consumer that applies a triangle mask to a non-compact view, or writes a
StableHLO `dynamic_update_slice` whose starts stay on the device, has no entry in
revisions 1-10: the flat `t4a_cuda_tril`/`t4a_cuda_triu` require a compact input
and `t4a_cuda_dynamic_slice` only reads a window. Revision 11 adds both, with the
revision 9 general-path twins. Nothing in revisions 1-10 changes; in particular
the flat triangle entries keep their symbol, their signature and their compiled
code.

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_tril_view` | `(void* out, const void* in, int dtype, t4a_cuda_layout in, long long k, long long len)` | triangle mask of the strided input into a compact output |
| `t4a_cuda_triu_view` | same | upper triangle, `col - row >= k` |
| `t4a_cuda_tril_view_any` / `t4a_cuda_triu_view_any` | same with a `t4a_cuda_layout_any` | general path, any rank |
| `t4a_cuda_dynamic_update_slice` | `(void* out, const void* update, const void* starts, int dtype, int index_dtype, t4a_cuda_layout out, t4a_cuda_layout update, long long len)` | write the update into the compact operand at the device-resident window origin |
| `t4a_cuda_dynamic_update_slice_any` | same with the two `_any` layouts | general path, any rank |

- **tril_view / triu_view** — one thread per output element; `len` is the element
  count and the whole output is written. Axes 0 and 1 of the input carry the
  triangle (`rows = in.extents[0]`, `cols = in.extents[1]`) and every higher axis
  batches it. An element is kept when `col - row <= k` (tril) or
  `col - row >= k` (triu), the overflow-free comparison of the flat entries, so
  `k = i64::MIN` and `k = i64::MAX` are well defined. The output is the compact
  form of the input's extents at offset zero, so it takes no layout argument and
  `out_len` must hold the whole element count. The input is read through its own
  offset and signed strides — a transposed, offset, negative-stride or zero-stride
  input needs no staging copy — and only for a kept element: a masked element
  writes zero and touches no input address. The planner requires rank >= 2 and a
  checked input span. `out` must be disjoint from `in`: one launch reads and
  writes with no ordering between threads.
- **dynamic_update_slice** — StableHLO/XLA semantics: with
  `s[a] = clamp(trunc(starts[a]), 0, out.extents[a] - update.extents[a])` (the
  `dynamic_slice` clamp), every update coordinate `i` writes
  `out[s + i] = update[i]`. One thread per **update** element, so `len` is the
  update's element count and the work is proportional to the window, not to the
  operand: an empty update plans zero launches, and a rank-0 update writes one
  element and dereferences no start. `starts` is a device vector of `out.rank`
  values of `index_dtype` in {F32, F64, I32, I64}, already validated as integral
  and representable exactly as for `dynamic_slice`. `out` must be compact (the
  planner enforces it), which makes the stores injective by construction however
  the window was computed; `update` may have any offset and signed strides.
  Elements of `out` outside the window are untouched, so the caller copies the
  operand into `out` first, ordered before this launch on the same stream.
  `update` and `starts` are read-only: neither may overlap `out`, and they may
  overlap each other.
- Neither entry clamps a destination, atomically updates one, or allocates
  scratch. Dtype coverage is `DType::ALL` for both families, Bool included.

## Revision 15: layout-taking elementwise entries

The flat unary, binary, comparison and selection entries of revision 6 address
`in[index]` for a compact operand, so a consumer holding a permuted, offset,
broadcast (stride zero) or reversed view had to stage it into a compact copy first.
Revision 15 adds a layout-taking twin of each, plus the revision 9 general-path
twins. Nothing in revisions 1-14 changes: the flat entries keep their symbols,
their signatures and their per-element formulas (their bodies now call the same
value helpers the new entries call).

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_strided_unary` | `(void* out, const void* in, t4a_cuda_layout out_layout, t4a_cuda_layout in_layout, int dst_dtype, int src_dtype, int op, long long len)` | `t4a_cuda_unary`'s `op` (`t4a_cuda_unary_op`, same dtype pairs) through both layouts |
| `t4a_cuda_strided_binary` | `(void* out, const void* lhs, const void* rhs, t4a_cuda_layout out_layout, t4a_cuda_layout lhs_layout, t4a_cuda_layout rhs_layout, int dtype, int op, long long len, unsigned int* err)` | `op` from `t4a_cuda_strided_binary_op` (below) |
| `t4a_cuda_strided_compare` | `(void* out, const void* lhs, const void* rhs, t4a_cuda_layout out_layout, t4a_cuda_layout lhs_layout, t4a_cuda_layout rhs_layout, int dtype, int cmp, long long len)` | `t4a_cuda_compare`'s predicate; `out` is one byte per element |
| `t4a_cuda_strided_select` | `(void* out, const void* pred, const void* on_true, const void* on_false, t4a_cuda_layout out_layout, t4a_cuda_layout pred_layout, t4a_cuda_layout true_layout, t4a_cuda_layout false_layout, int dtype, long long len)` | `t4a_cuda_select`; `pred` is one byte per element |
| `t4a_cuda_strided_{unary,binary,compare,select}_any` | same with every layout a `t4a_cuda_layout_any` | general path, any rank |

`t4a_cuda_strided_binary_op`: `ADD = 0`, `SUB = 1`, `MUL = 2`, `DIV = 3`,
`MAX = 4`, `MIN = 5`, `POW = 6`, `REM = 7`, `DIV_CHECKED = 8`, `REM_CHECKED = 9`,
`POW_CHECKED = 10`.

| Tag | Dtypes | Per-element formula (the flat entry it mirrors) |
| --- | --- | --- |
| `ADD`, `SUB`, `MUL` | F32, F64, I32, I64, C32, C64 | `t4a_cuda_add` / `t4a_cuda_sub` / `t4a_cuda_mul` (`t4a_cuda_add`, `t4a_cuda_sub`, `t4a_cuda_mul`; wrapping integers) (F32/F64/C32/C64: `t4a_cuda_mul_unfused`) |
| `DIV` | F32, F64, C32, C64 | real: `lhs / rhs` (`t4a_cuda_div`, `t4a_cuda_binary` `DIV`); complex: the scaled Baudin-Smith division `t4a_cuda_div_complex_parts_at` (`t4a_cuda_binary` `DIV_COMPLEX`) |
| `MAX`, `MIN` | F32, F64, I32, I64 | `t4a_cuda_binary` `MAX` / `MIN` |
| `POW`, `REM` | F32, F64 | `t4a_cuda_binary` `POW` / `REM` |
| `DIV_CHECKED`, `REM_CHECKED`, `POW_CHECKED` | I32, I64 | `t4a_cuda_binary` with the same tag: a rejected element writes 0 and sets `*err = 1` |

- **Domain.** One thread per logical element; `len = product(out.extents)`, and
  every operand layout has exactly the destination's extents (the planner checks
  it). A flat index decodes axis 0 fastest; each operand is addressed by its own
  `offset + sum(coordinate * stride)`, so a stride may be zero (broadcast) or
  negative, and the offset nonzero.
- **Bit identity.** For every accepted `(op, dtype)` a strided launch writes the
  same bits as the mirrored flat entry run on compact copies of the operands: both
  call one shared device value function per element. The one exception is the
  sign and payload of a NaN result, which this ABI leaves unspecified (the
  revision-14 golden documents the same class): the GPU's `FMUL`/`FFMA`/`DMUL`/`DFMA`
  propagate one input NaN chosen by operand position, and the compiler may commute a
  product's operands differently in two bodies. A NaN result is a NaN in both; a
  non-NaN result is bit-identical. The elementwise `MUL` of the flat, strided and
  tiled entries is `t4a_cuda_mul_unfused`, pinned for all four dtypes it serves:
  - Complex (`__fmul_rn`/`__fsub_rn`/`__fadd_rn`, `__dmul_rn`/`__dsub_rn`/`__dadd_rn`):
    four products and two sums, each rounded on its own, which neither NVVM nor
    ptxas contracts. Its result therefore does not depend on `--fmad` or on the
    kernel body it is inlined into, and equals the host's `(ac - bd, ad + bc)`.
    (Until t4a-cuda-kernels#55 it was the plain `a*b - c*d`, and the compiler fused
    a different product into the imaginary part of the strided and the tiled body:
    one ulp apart.)
  - Real (`__fmul_rn` for F32, `__dmul_rn` for F64): one product, and it is the
    host's single multiply, not the fused-consumer value. `FLT_MAX * 2.0` is `+inf`
    here; a consumer that fused `FLT_MAX * 2.0 + (-FLT_MAX)` would get `FLT_MAX`.
    (Until the review of t4a-cuda-kernels#60 the real dtypes fell through to the
    contractible form.)
  - Integer: `t4a_cuda_mul`, an exact wrapping multiply, which has nothing to
    contract.
  The fused emitter, the reductions, the linear-algebra kernels and the coefficient
  blend of `t4a_cuda_combined_strided` / `_any` keep the contractible
  `t4a_cuda_mul`, so they are equal to these entries at the tolerance level only.
  `tests/gpu_strided_elementwise.rs` checks contraction-sensitive operands under the
  default options for C32/C64, and `tests/gpu_elementwise_mul_bits.rs` checks the
  host product bit for bit for F32/F64 across all five entries.
- **Destination.** `out_layout` must be a destination (no stride-zero axis with
  extent greater than one; the planner's `require_destination`); it may be permuted,
  offset or reversed. Operands are read-only and may overlap each other. `out` may
  alias an operand only when that operand's element type and layout (extents,
  strides, offset) are identical to `out`'s, so the thread that writes an element is
  the thread that read it (the `combined_strided` rule); the complex `ABS` route and
  the Bool destination of `strided_compare` must be disjoint from their inputs.
  `err` must not overlap any operand.
- **Status word.** Only the `*_CHECKED` tags touch `err`, which must then point at
  a 4-byte device word the caller zeroed; for every other tag `err` may be null.
  Like `t4a_cuda_binary`, the word is sticky and the rest of the output is still
  written.
- **Dtypes.** `strided_unary`: `t4a_cuda_unary`'s pairs (complex `ABS` writes the
  real component type). `strided_compare` / `strided_select`: F32, F64, I32, I64,
  as for the flat entries. No entry serves Bool arithmetic.
- No entry allocates scratch, atomically updates a destination element, or
  synchronizes.
- **Capacities.** Unlike the flat entries, each planner receives every allocation
  length (`out_len`, `in_len`, `lhs_len`, ...; elements of the named dtype, bytes for
  a Bool operand) and rejects a layout that reaches outside it, including the lowest
  address a negative stride reaches.

Revision 15 also appends two tags to `t4a_cuda_binary` (table above): `ADD = 14` and
`SUB = 15`, scalar side only. A compact tensor combined with a resident one-element
scalar (a constant such as `1 + erf(x)` or `var + eps`) then runs through the flat
kernel with no broadcast layout and no materialized splat.

## Revision 16: tiled layout-taking elementwise entries

`t4a_cuda_strided_unary` / `_binary` give each thread one logical element in
destination order. When an operand is a transposed view (its stride along the
destination's unit-stride axis is large), neighbouring threads read addresses one
row apart, so every lane touches its own memory segment (tenferro-rs#2973: a
transposed `[1024, 1024]` f64 read ran 2.5-2.9x behind PyTorch on an A100).
Revision 16 adds a tiled twin of each that stages such an operand through shared
memory, as `t4a_cuda_tiled_transpose` does for a copy, so the read and the write
are both coalesced. Nothing in revisions 1-15 changes.

| Symbol | Arguments | Semantics |
| --- | --- | --- |
| `t4a_cuda_tiled_unary` | `(void* out, const void* in, t4a_cuda_layout out_layout, t4a_cuda_layout in_layout, int dst_dtype, int src_dtype, int op, int axis_x, int axis_y)` | `t4a_cuda_strided_unary`'s `op` and dtype pairs |
| `t4a_cuda_tiled_binary` | `(void* out, const void* lhs, const void* rhs, t4a_cuda_layout out_layout, t4a_cuda_layout lhs_layout, t4a_cuda_layout rhs_layout, int dtype, int op, int axis_x, int axis_y, unsigned int* err)` | `t4a_cuda_strided_binary`'s `op` (`t4a_cuda_strided_binary_op`) and dtypes |

- **Operand extents.** Every operand layout has exactly `out_layout`'s extents, as
  in revision 15; a broadcast axis is stride 0 at the full extent. The kernel decodes
  tile and batch coordinates through `out_layout`'s extents and multiplies them by
  each operand's strides, so an operand axis of extent 1 (with any stride) under a
  larger destination extent reads the wrong elements. `plan_tiled_unary` /
  `plan_tiled_binary` refuse it (`ShapeMismatch`), like the strided planners.
- **Tiles.** The domain is `out_layout`'s extents. `axis_x != axis_y` are two axes
  below the rank; every other axis is a batch axis. The planners refuse an axis at or
  above the rank (`InvalidAxis`) and `axis_x == axis_y` (`DuplicateAxis`); at the raw
  entry the latter (including any rank-1 launch) writes every element twice and is
  caller undefined behaviour. A block owns one 32 x 32 tile
  of `(axis_x, axis_y)` at one batch coordinate at a time and walks the tiles
  `y`-tile fastest, then `x`-tile, then batch (the batch coordinate decodes axis 0
  fastest over the remaining axes), in a grid-stride loop, so no extent meets a
  grid limit. Lane `threadIdx.x` owns one `x` coordinate of the write.
- **Staging.** An operand whose stride along `axis_x` is not -1, 0 or 1 is
  staged: the block first reads its tile with the lanes along `axis_y` into
  dynamic shared memory (pitch 33), synchronizes, and each lane reads its element
  back. Every other operand is read directly. Staged operands take consecutive
  slots of 32 rows at pitch 33 (`32 * 33` elements) of their source dtype in the order `in` / `lhs`, `rhs`. Choosing
  `axis_y` as the staged operand's unit-stride axis (`select_tile_axes`) makes its
  read coalesced; any valid pair of axes is correct.
- **Bit identity.** Each element is computed by the same value function as
  `t4a_cuda_strided_unary` / `_binary` (and so as the flat entries) from the same
  operand values, so the output, and the sticky status word of the checked tags, are
  identical, with the revision-15 exception for a NaN result's sign and payload.
- **Destination, aliasing, status word, dtypes, capacities.** As revision 15. The
  aliasing rule is the same: `out` may alias an operand only when their element type
  and layout are identical, in which case that operand is not staged (it has the
  destination's stride along `axis_x`) and the thread that writes an element is the
  thread that read it.
- **Rank.** At most `T4A_CUDA_MAX_RANK`, by value; there is no `_any` twin (a
  consumer keeps `strided_*_any` above it).

## Dynamic rank (revision 9)

Every entry that takes a `t4a_cuda_layout`, `t4a_cuda_axis_values`,
`t4a_cuda_gather_plan` or `t4a_cuda_scatter_plan` walks that structure's rank, and
a fixed array length would cap the supported rank. Revision 9 therefore gives each
such entry a **general-path twin** whose name ends in `_any` and whose rank-bearing
parameters carry the same fields with the arrays in **caller-owned device
memory**:

```c
typedef struct {              /* rank 0, reserved 4, offset 8, extents 16, strides 24 */
  int rank;                   /* 0..=INT32_MAX */
  int reserved;               /* must be 0 */
  long long offset;
  const long long* extents;   /* rank values */
  const long long* strides;   /* rank values */
} t4a_cuda_layout_any;        /* 32 bytes, align 8 */

typedef struct {              /* rank 0, reserved 4, values 8 */
  int rank;
  int reserved;               /* must be 0 */
  const long long* values;    /* rank values */
} t4a_cuda_axis_values_any;   /* 16 bytes, align 8 */

typedef struct {              /* ints 0-20, pointers 24, 32, 40, 48 */
  int operand_rank;
  int out_rank;
  int index_vector_dim;
  int window_rank;
  int start_map_len;
  int reserved;               /* must be 0 */
  const long long* window_dims;      /* window_rank values */
  const long long* offset_dims;      /* window_rank values */
  const long long* start_index_map;  /* start_map_len values */
  const long long* slice_sizes;      /* operand_rank values */
} t4a_cuda_gather_plan_any;   /* 56 bytes, align 8 */

typedef struct {              /* ints 0-20, pointers 24, 32, 40 */
  int operand_rank;
  int updates_rank;
  int index_vector_dim;
  int window_rank;
  int scatter_map_len;
  int reserved;               /* must be 0 */
  const long long* window_dims;        /* window_rank values */
  const long long* update_window_dims; /* window_rank values */
  const long long* scatter_dims;       /* scatter_map_len values */
} t4a_cuda_scatter_plan_any;  /* 48 bytes, align 8 */
```

Geometry contract:

- Each array holds exactly the number of `int64` values named above, tightly
  packed (no row stride, no padding between elements), in that order.
- Every **used** array must be 8-byte aligned, readable for its whole length and
  unchanged until the launch completes. A zero-length array may be `NULL` or any
  other value: it is never dereferenced, and no pointer arithmetic is performed on
  it.
- The consumer uploads the geometry itself. The upload must be ordered before the
  launch on the launch's stream, or by an event that stream waits on; an upload
  queued on another stream alone is not ordering.
- The geometry must not overlap the operands the launch reads or writes.
- The kernels allocate no scratch, take no stream and synchronize nothing. They
  read the geometry through ordinary global loads and cache nothing, so one
  geometry buffer may serve several launches of the same shape.
- The host produces the geometry (`t4a_cuda_kernels::LayoutRef::pack`,
  `pack_gather_plan`, `pack_scatter_plan`, or the equivalent host arithmetic). A
  wrong length is caller UB, like a wrong `rank` in revision 8.

Rank rule: the revision 1-8 and 15-16 fixed-rank symbols accept `0..=25`
(`T4A_CUDA_MAX_RANK`; `0..=8` before revision 17); the `_any` symbols accept
`0..=INT32_MAX`, bounded in practice by the facade's extent-product and
address-arithmetic checks and by the launch limits. `T4A_CUDA_MAX_RANK` is 25
from revision 17; a rank above it is the host's `Error::RankOutOfRange`
("rank exceeds the supported maximum of 25") on the by-value path and selects
the `_any` symbol on the general path.

Fast/general pairs, per source:

| Source | Pairs |
| --- | --- |
| `movement.cu` | `fill_zero_view`, `materialize_strided`, `contiguous_to_view`, `strided_to_strided`, `broadcast_in_dim`, `concatenate_copy` |
| `window.cu` | `slice`, `dynamic_slice`, `dynamic_update_slice`, `pad` (the general `pad` takes `edge_low` and `interior` only; `edge_high` is a by-value extent input that the facade folds into `out_layout`) |
| `diagonal.cu` | `extract_diagonal`, `embed_diagonal_copy`, `tril_view`, `triu_view` |
| `elementwise.cu` | `combined_strided`, `strided_unary`, `strided_binary`, `strided_compare`, `strided_select` |
| `gather_scatter.cu` | `gather`, `scatter_add` |
| `reduce.cu` | `reduce`, `reduce_partials` |
| `linalg_aux.cu` | `fill_one`, `matrix_adjoint`, `householder_explicit_v`, `identity_shifted`, `qr_phase`, `qr_apply_phase`, `upper_trapezoidal_violation`, `householder_assemble`, `lu_extract_outputs`, `lu_apply_pivots` |
| `rrqr.cu` | `column_norms`, `select_pivot`, `swap_columns`, `reflector`, `apply_reflector`, `extract_r`, `prefix_rank` |

Each pair is `t4a_cuda_<entry>` and `t4a_cuda_<entry>_any`; the twin takes the same
arguments with each rank-bearing parameter replaced by its `_any` form.

The general path is numerically identical to the fast path: the same formulas, the
same fold objects and the same per-output accumulation order. It does not inherit
the fast path's fixed-capacity `T4A_CUDA_MAX_RANK` arrays or masked select helpers,
so its bodies keep no rank-sized state and read a runtime axis with a direct subscript.

[`docs/design/slice-dynamic-rank.md`](../design/slice-dynamic-rank.md) §1 records
why the linalg and RRQR entries are in scope although issue #13's scope line
excluded them: their bodies walk a runtime batch rank, so excluding them would
leave the rank gap open.

## Generated entry: `t4a_fused_elementwise`

The fused-expression emitter (`t4a_cuda_kernels::fusion`) generates a source that
defines one additional entry. It is not part of the revisioned static ABI above: its
signature depends on the plan, and the caller compiles the emitted source itself.

```c
extern "C" __global__ void t4a_fused_elementwise(
    T* out0, ..., const T* in0, ..., long long len);
```

- `T` is the plan's dtype (F32/F64/C32/C64); the outputs come first in plan order,
  then the inputs, then `len`. The manifest (`FusionManifest`) records the dtype, the
  input and output counts, the block size and the index width.
- The emitted source embeds the whole of this header's text as its prelude and
  contains no `#include`, so it compiles with NVRTC or NVCC without an include path
  and the helper semantics are the ones defined above.
- Every buffer holds at least `len` elements of `T` (`len` logical complex elements
  for C32/C64, whose components are interleaved), bases are 16-byte aligned, the
  outputs are pairwise disjoint and disjoint from the inputs, and each launch uses
  `plan_fused(len)` geometry on the caller's stream. Values are written only for
  `index < len`.
- Fused and separate launches use the same numerical contract. A chain compiled with
  FMA contraction may differ from the same chain of per-operation launches at the
  tolerance level, including where a contraction turns an intermediate overflow into
  a finite result; a caller that needs bit parity with separate launches must compile both with
  `--fmad=false` *and* use only `Add`, `Sub`, `Mul`, `Div` (real), `Neg`, `Conj`, `Max`, `Min`, `Clamp`, `Abs`
  (the operations whose entry is an `_rn` form or an exact predicate); the transcendental helpers (`exp`, `log`,
  `sin`, `cos`, `tanh`, `sqrt`, `rsqrt`, `expm1`, `log1p`, `erf`, `pow`) and the scaled complex division are not
  bit-exact between two launches even with `--fmad=false`. The option string is part of the artifact key.

### Strided variant (issue #74)

`emit_fusion_strided(plan, rank)` emits the same entry name with runtime layouts:

```c
typedef struct { long long offset; long long strides[R]; } t4a_fused_operand;
typedef struct { long long extents[R]; t4a_fused_operand operand[N]; } t4a_fused_layout;

extern "C" __global__ void t4a_fused_elementwise(
    T* out0, ..., const T* in0, ..., t4a_fused_layout layout, long long len);
```

- `R` is the emitted rank (0 ≤ R ≤ `T4A_CUDA_MAX_RANK`; the arrays are omitted at
  rank 0) and `N` the number of operands, outputs first, then inputs, in plan order.
  Every field is a `long long`: the struct is `8 * (R + N * (R + 1))` bytes, 8-byte
  aligned, with no padding, and the emitted header asserts its size.
- All operands share `layout.extents` (axis 0 fastest). Operand `n` at logical
  coordinate `c` is element `operand[n].offset + sum(c[k] * operand[n].strides[k])` of
  its buffer. `len` is the product of the extents. The extents, strides and offsets are
  runtime values: one compiled artifact serves every shape, stride and offset of that
  rank; only the rank and the plan enter the source and the key.
- Inputs may broadcast (stride zero), and strides may be negative. Every operand
  must stay inside its allocation. Each output must be injective (no two logical
  elements of that output may alias), and outputs must be pairwise disjoint and
  disjoint from the inputs. Full output injectivity and disjointness are caller
  contracts that `plan_fused_strided` does not validate. The planner returns the
  flat launch geometry over `len` and the exact `layout` argument bytes.
- `EmittedFusion::header()` is the typedefs above plus the prototype (under
  `__CUDACC__`), and `EmittedFusion::abi_manifest()` is the machine-readable JSON
  description of the entry and its parameters (name, kind, C type, size, alignment).
  Both exist for the contiguous variant as well, which has no `layout` parameter.

## Overlap and aliasing

- Gather writes only its destination: the destination must be disjoint from the
  operand and from the index tensor, and it must be injective.
- Additive scatter reads `indices` and `updates` while other threads write `out`
  atomically, so both must be disjoint from `out` (logical collision in the
  scatter does not make aliasing safe). The destination must be injective for the
  preceding operand copy.
- Reduction destinations (output and partials) must be injective and disjoint
  from the source of their own pass. Partials are pass 2's source, so they must
  be disjoint from the original input and from the final output.
- Movement destinations must be injective and must not overlap their source.
  `t4a_cuda_fill_zero_view` is included: two threads storing to one address is a
  data race even when both store zero.
- Arithmetic outputs must not overlap either input; in-place use is not part of
  revision 1.
- `t4a_cuda_tiled_transpose` requires disjoint source and destination.

Revision 7 adds: `qr_apply_phase` is in place on both `q` and `r`, which must be
destinations, mutually disjoint and disjoint from `phase`.

Revision 8, per entry: `initialize_permutation` writes only its flat array;
`column_norms` writes `norms` and reads `work`; `select_pivot` reads `norms` and
`permutation` and writes the flat `pivots` and `status`; `swap_columns` **updates
`work` and `permutation` in place** and reads `pivots`; `reflector` **updates
`work` in place** and writes `coeff`; `apply_reflector` reads `packed` and `coeff`
and **updates `target` in place**; `extract_r` writes `r` and reads `work`;
`prefix_rank` reads `r` and writes the flat `rank` and `status`. Every written
layout must therefore be a destination (no stride-zero axis with extent greater than
one), the in-place operands must be disjoint from everything their launch reads, and
each launch's written operands must be mutually disjoint.

Earlier revisions: every other revision-7 output is a
destination disjoint from all of its reads (`lu_extract_outputs`' four outputs are
mutually disjoint, and `householder_assemble`'s two outputs are disjoint from its
three sources).

Revision 11 adds: `tril_view`/`triu_view` write only their compact destination and
must not overlap their input. `dynamic_update_slice` writes only `out`, which must
be a compact destination disjoint from `update` and `starts`; the two read-only
operands may alias each other.

The facade rejects any destination axis that has stride zero with extent greater
than one, for every destination including `t4a_cuda_fill_zero_view`. That is a
necessary condition only: full injectivity of a destination remains the caller's
proof, as it already is in the consumer planners.

## Specialization record

Every parameter of the CUDA ABI and fused-expression emitter is classified by
`t4a_cuda_kernels::PARAMETER_TABLE` (`src/specialization.rs`) into either a
**compiled parameter** (may specialize compiled code and enters the artifact key)
or a **runtime value** (passed as a launch argument only; never enters emitted
constants or artifact keys), per the [performance preservation
contract](../design/cubecl-performance-parity.md) §1:

| Parameter class | Boundary | Enters artifact key | ABI examples | Native CUDA treatment |
| --- | --- | --- | --- | --- |
| `dtype` | Compiled | yes | `DType`, `(dst_dtype, src_dtype)`, `(dtype, index_dtype)`, `FusionPlan::dtype` | Selects typed kernel/template instantiation and enters the artifact key. |
| `rank_class` | Compiled | yes | `RankVariant::Fast` (`rank <= MAX_RANK`) vs `RankVariant::General` (`_any` twin) | Host selects fast vs `_any` symbol; enters the artifact key. |
| `axis_map` | Compiled | yes | `Permutation`, `BroadcastDims`, `Gather`/`Scatter` dimension maps (excluding `slice_sizes`), `DiagonalAxes`, `ReduceAxis`, `TileAxes`, `ConcatAxis`, `StaticSliceSteps` | Structural axis mapping enters the artifact key; concrete extents, tensor strides and starts stay runtime. |
| `algorithm_config` | Compiled | yes | `TransposeConfig`, `ReduceOp`/`ReduceStrategy`, `UnaryOp`, `BinaryOp`/`ScalarSide`, `CompareOp`, `StridedOp`, `StridedBinaryOp`, `SoftmaxFlags`/`NormFlags`, `FusionPlan` op graph | Selects compiled algorithm/mode variant and enters the artifact key; split chunk counts stay runtime, and so do the 32/64-bit index width (`IndexWidth`) and the contiguous/tiled `RowSchedule`, which the symbol derives from runtime sizes at launch (see below). |
| `unrolled_small_rank_layout` | Compiled | yes | `SmallRankLayout::{None, ByValueFixedCap, DeviceDynamicRank}` | Classifies fixed-capacity by-value POD vs device `_any` transport; the concrete rank stays a runtime POD field, and extents/strides/offsets are never baked (WebGPU/Metal `*_comptime_layout_kernel` twins are excluded). |
| `size` | Runtime | no | `Layout::extents`, `len`, `out_len`, `in_len`, `dst_fast_extent`, `src_fast_extent`, `batches`, `rows`, `cols`, `inner`/`axis_len`/`outer`, `chunks`/`chunk_len`, `row_chunks`/`chunk_rows`, `GatherPlan::slice_sizes` | Runtime launch argument only; launch geometry and workspace are recomputed separately. |
| `stride` | Runtime | no | `Layout::strides` (signed and broadcast 0), `batch_stride`, validation `stride`, `CMaskMap` strides | Runtime launch argument only; carried by value in PODs or device geometry in `_any`. |
| `offset` | Runtime | no | `Layout::offset`, `src_offset`, slice starts, dynamic starts, pad `edge_low`/`edge_high`/`interior`, `axis_offset`, diagonal `k` | Runtime launch argument only; never enters emitted constants or artifact keys. |
| `scalar` | Runtime | no | `CombinedStrided` `alpha`/`beta`, `Norm` `eps`, validation bounds, scalar operand values, buffer pointers | Runtime launch argument only (distinct from expression literals in `FusionOperand::Const`). |

### Static compiled variants

The static translation units export C-ABI symbols whose internal variants are
selected from runtime tags/configs by launch-uniform branches (or by host symbol
selection between fast and `_any` twins). No static entry is compiled per shape,
and no shape value enters a compiled constant:

| Entry | Compiled variants | Selection |
| --- | --- | --- |
| `t4a_cuda_tiled_transpose` | Narrow 32-bit tiles specialize `(16,8,1,1)`, `(32,8,1,1)` and `(16,8,1,2)` (row unroll 4 for tile 32, 2 for tile 16). The remaining 51 use a generic 32-bit body ([measured bandwidth](../design/slice-movement-tiled-transpose-compile.md) −4.29% to +6.27% versus specialized baseline on RTX PRO 5000 Blackwell for sampled fallbacks). | A uniform entry guard accepts `tile ∈ {8,16,32}` × `block_rows ∈ {4,8,16}` × `padding ∈ {0,1}` × `vector_width ∈ {1,2,4}`. Unsupported configurations perform no work before either narrow or wide dispatch. |
| `t4a_cuda_tiled_transpose` | 32-bit and 64-bit element indices | every argument that the narrow body declares as a 32-bit `int` must fit the signed 32-bit range before the cast: `src_offset`, `batch_stride`, `dst_fast_extent`, `src_fast_extent` are all non-negative and at most `2^31-1`, and the last reachable index `src_offset + (batches-1)*batch_stride + dst_fast_extent*src_fast_extent - 1` is at most `2^31-1` too. Testing only that span is not enough: an extent of `2^31` with the other extent one has a last index of `2^31-1` while its own value does not fit. Otherwise the generic 64-bit body runs |
| `t4a_cuda_materialize_strided`, `t4a_cuda_contiguous_to_view`, `t4a_cuda_strided_to_strided`, `t4a_cuda_fill_zero_view` | 32-bit and 64-bit quotient walk of the coordinate decode; the element address, the strides and the offset are 64-bit in both | `len <= INT32_MAX`, where `len` is the logical count and therefore the extent product, so every extent and every quotient fits 32 bits before anything is cast; otherwise the 64-bit decoder runs |
| every other entry | dtype, plus the op/strategy/flag tags of the reduction, elementwise and row-family entries | runtime tags |
| `t4a_cuda_broadcast_in_dim` | the dimension map is a by-value `t4a_cuda_axis_values` (bounded by `T4A_CUDA_MAX_RANK`) or a device-resident int64 array in the `_any` form | the host: the map is runtime data, never a compiled constant, so one module serves every map of a rank |
| every rank-walking entry (`t4a_cuda_layout`, `t4a_cuda_axis_values`, gather/scatter plan parameters) | fast path (`rank <= 25`, by-value fixed-capacity POD; unrolled decode in `t4a_cuda_decode` and runtime `#pragma unroll 1` axis walks in gather/scatter/movement/diagonal/window) and general path (`_any` symbol, runtime-bounded walk, geometry in device memory) | the **host** selects the symbol from every participating rank and map length. Both symbols live in the same translation unit and share its module artifact, while their specialization keys differ by symbol and `RankVariant`. Concrete ranks, extents and map lengths stay runtime values in both |

### Artifact keys

The Rust facade provides canonical length-prefixed `ArtifactKey` builders for
both cache granularities:

- `specialization_artifact_key(&KernelSpecialization, options, target, compiler)`:
  keys on `ABI_REVISION`, module name, resolved symbol (`Fast` or `_any`), all
  five compiled parameter classes (`dtype`, `rank_class`, `small_rank_layout`,
  `axis_map`, `algorithm`), the complete composed CUDA source (`abi.cuh` + `.cu`),
  and the caller's compiler options, target and compiler identity. Runtime sizes,
  strides, offsets and scalars cannot enter the struct or key.
- `module_artifact_key(&source::Module, options, target, compiler)`:
  keys on `ABI_REVISION`, module name, the complete composed CUDA source, and
  compiler options, target and compiler identity for callers compiling each
  translation unit once.
- `artifact_key(&EmittedFusion, options, target, compiler)`:
  keys a generated `t4a_fused_elementwise` source on `ABI_REVISION`, entry name,
  dtype, input/output counts, full self-contained source and compiler identity.

Rank stays a runtime argument in every entry (the layout POD carries it), and so
do the reduction split policy, the reduction order and the shuffle topology; none
of them is a compiled variant. The index width and the row schedule are not
compiled variants either: each is chosen by a launch-uniform branch on runtime
sizes inside one symbol (`t4a_cuda_decode_fits_narrow(len)` and the
`t4a_cuda_tiled_transpose` guard in `movement.cu`, the `inner == 1` branch in
`softmax.cu` and `norm.cu`), so a `KernelSpecialization` carries neither and calls
on both sides of the line share one key. The two index-width variants
change no result: they replace a 64-bit quotient by a 32-bit one over a proved
range and keep the same 64-bit address arithmetic, so the element index, and with
it every value, is identical.

## Launch geometry

| Entry | Grid | Block | Shared |
| --- | --- | --- | --- |
| flat entries | `(ceil(len/256), 1, 1)` | `(256, 1, 1)` | 0 |
| revision 11 (`tril_view`, `triu_view`, `dynamic_update_slice`) | `(ceil(len/256), 1, 1)` | `(256, 1, 1)` | 0 |
| reductions | see the revision-3 section | `(plane_width, 1, 1)`, or `(64..512, 1, 1)` for a split reduction's combine pass (revision 12), or `(32 * PARTIALS_PLANES_PER_BLOCK, 1, 1)` for split pass 1 with 32-lane planes, at most 8192 cubes and chunks of at most 1024 (revision 14) | 0 for the baseline geometries; the wide combine block allocates 16 accumulators of the element type as static shared memory (≤ 256 B for `C64`) |
| gather / scatter add / convert | `(ceil(len/256), 1, 1)` | `(256, 1, 1)` | 0 |
| unary / binary / compare / select / clamp / combined strided | `(ceil(len/256), 1, 1)` | `(256, 1, 1)` | 0 |
| revision 15 (`strided_unary`, `strided_binary`, `strided_compare`, `strided_select`) | `(ceil(len/256), 1, 1)`, `len = product(out.extents)` | `(256, 1, 1)` | 0 |
| revision 16 (`tiled_unary`, `tiled_binary`) | `(min(tiles, 2^31-1), 1, 1)`, `tiles = ceil(X/32) * ceil(Y/32) * len/(X*Y)`; no launch (`Launch::EMPTY` grid) when `len == 0`, i.e. `X` or `Y` is 0 | `(32, 8, 1)` | `staged * 32 * 33 * element_size` (source dtype) |
| revision 7 linalg auxiliaries | `(ceil(domain/256), 1, 1)` | `(256, 1, 1)` | 0 |
| revision 8 flat entries (`initialize_permutation`, `extract_r`, `swap_columns`) | `(ceil(domain/256), 1, 1)` | `(256, 1, 1)` | 0 |
| revision 8 plane entries (`column_norms`, `select_pivot`, `reflector`, `apply_reflector`, `prefix_rank`) | `(tasks, 1, 1)` | `(32, 1, 1)` | 0 |
| one-thread entries (`init_validation`, `extract_invalid_*`) | `(1, 1, 1)` | `(1, 1, 1)` | 0 |
| `validate_real_cast` | `(ceil(len/stride/256), 1, 1)` | `(256, 1, 1)` | 0 |
| `t4a_cuda_tiled_transpose` | `(ceil(M/tile), ceil(N/tile), batches)` | `(tile/vector_width, block_rows, 1)` | `tile*(tile+padding)*element_size` |
| revision 18 row families (single launch) | contiguous (`inner == 1`): `(min(outer, 2^31-1), 1, 1)`; tiled (`inner > 1`): `(min(ceil(inner/256) * outer, 2^31-1), 1, 1)` | contiguous: `(32|64|128|256, 1, 1)` from `axis_len`; tiled: `(256, 1, 1)` | contiguous: `axis_len * element_size` (forward) or `2 * axis_len * element_size` (VJP) when `<= 32 KiB`, else 0; tiled: 0 |
| revision 18 row families (split long row) | `(min(outer * chunks, 2^31-1), 1, 1)` for both partials and combine | `(32|64|128|256, 1, 1)` from `chunk_len` | 0 |
| revision 18 `norm_vjp_params_partials` / `_combine` | partials: contiguous `(min(ceil(axis_len/256) * row_chunks, 2^31-1), 1, 1)`, tiled `(min(axis_len * row_chunks, 2^31-1), 1, 1)`; combine: `(ceil(axis_len/256), 1, 1)` | partials: contiguous `(256, 1, 1)`, tiled `(32|64|128|256, 1, 1)`; combine: `(256, 1, 1)` | 0 |

`grid.x <= 2^31-1` and `grid.y, grid.z <= 65535`, each checked by the facade.
A validated empty request (`len == 0`, or a zero extent, or zero batches) plans
a zero grid; the caller skips the launch, so it is zero physical launches.

## Compiler options

The tests compile with `nvcc -std=c++17 -arch=sm_80` (no `--use_fast_math`, no
`-ftz=true`). NVRTC consumers must pass the same options and the include path
for `cuda/include`. CUBIN is architecture-specific; ship or cache artifacts
with an explicit target, never a single architecture's CUBIN as universal.

## Integration note

A by-value POD argument needs a launcher that can marshal more than 8 bytes per
argument. `t4a-cuda-runtime`'s `Arg` currently exposes scalar and pointer
arguments only, so connecting this ABI to that runtime requires generic
by-value argument support (or a raw launch) there. This crate deliberately does
not reshape the metadata into a device upload to avoid that work.

## Metal: the `t4a_metal_*` entries

The Metal entry set is a second ABI beside the CUDA one, and it is not a
revision of it: Metal kernels are MSL (`kernel void`, `[[buffer(n)]]`), which is
not CUDA-source compatible, and `T4A_METAL_ABI_REVISION == 2` is independent of
`T4A_CUDA_ABI_REVISION == 19`. Header:
[`metal/include/t4a/abi.msl`](../../metal/include/t4a/abi.msl). A wrong-vendor
lookup fails by name, as the vendor-prefix rule requires.

The library is compiled at run time from the text this crate ships
(`t4a_cuda_kernels::metal::source`). `newLibraryWithSource:` has no include path,
so a module carries an `#include <t4a/abi.msl>` line for a file-based compile and
`metal::source::compose` removes it while prepending the header; the SHA-256 of
the composed text identifies the artifact. Revision 2 adds four modules
(`movement`, `diagonal`, `convert`, `reduce`) beside `elementwise`, and the
by-value layout and dimension mirrors with their tags.

### Dtypes

| Tag | Dtype | Element |
| --- | --- | --- |
| 0 | `F32` | `float` |
| 5 | `C32` | `struct { float re; float im; }` — size 8, alignment 4, the same layout as `t4a_cuda_c32` and `num_complex::Complex32` |

Anything else is refused by `metal::plan_*` with `UnsupportedDType` before a
launch: MSL rejects a wider floating type, and f64/Complex64 work belongs to the
paired `CpuEngine` (that routing is the engine's, in the design's §4; the shared
`UnsupportedDType` message is the generic one, since the CUDA entries use it too).
`Entry::Div` serves f32 here: the CUDA dtype table has F32 and F64, this set has no
F64, and Complex32 division belongs to `Entry::Binary`'s `DIV_COMPLEX` tag.
`compare`, `select` and `clamp` intersect the shared dtype tables with this set, so
`compare` and `clamp` are f32-only and `select` is f32-only (the shared table has no
Complex32 select on either vendor).

### Entries

Parameters are bound by index in the order below; every entry is one flat launch over
its logical domain. `dtype`, `op`, `cmp`, `scalar_side`, `strategy`, `axis`,
`axis_a`, `axis_b`, `dst_dtype`, `src_dtype` are `constant int&` (4 bytes); `len`,
`out_len`, `output_len`, `offset`, `k`, `rows`, `cols` are `constant long&` (8
bytes); a layout is the 144-byte `constant t4a_metal_layout&` and a dimension map the
72-byte `constant t4a_metal_axis_values&`, both passed with
`MTLComputeCommandEncoder setBytes:length:atIndex:`.

| MSL kernel | Buffers | Scalars |
| --- | --- | --- |
| `t4a_metal_fill_zero` | 0 `out` | 1 `dtype`, 2 `len` |
| `t4a_metal_copy_exact` | 0 `out`, 1 `in` | 2 `dtype`, 3 `len` |
| `t4a_metal_add` | 0 `out`, 1 `lhs`, 2 `rhs` | 3 `dtype`, 4 `len` |
| `t4a_metal_sub` | as `add` | as `add` |
| `t4a_metal_mul` | as `add` | as `add` |
| `t4a_metal_div` | as `add` | as `add`; f32 only |
| `t4a_metal_unary` | 0 `out`, 1 `in` | 2 `dst_dtype`, 3 `src_dtype`, 4 `op`, 5 `len` |
| `t4a_metal_binary` | 0 `out`, 1 `lhs`, 2 `rhs` | 3 `dtype`, 4 `op`, 5 `scalar_side`, 6 `len` |
| `t4a_metal_compare` | 0 `out`, 1 `lhs`, 2 `rhs` | 3 `dtype`, 4 `cmp`, 5 `len` |
| `t4a_metal_select` | 0 `out`, 1 `pred`, 2 `on_true`, 3 `on_false` | 4 `dtype`, 5 `len` |
| `t4a_metal_clamp` | 0 `out`, 1 `in`, 2 `lower`, 3 `upper` | 4 `dtype`, 5 `len` |
| `t4a_metal_fill_zero_view` | 0 `out` | 1 `dtype`, 2 `dst_layout`, 3 `len` |
| `t4a_metal_materialize_strided` | 0 `dst`, 1 `src` | 2 `dtype`, 3 `src_layout`, 4 `len` |
| `t4a_metal_contiguous_to_view` | 0 `dst`, 1 `src` | 2 `dtype`, 3 `dst_layout`, 4 `len` |
| `t4a_metal_strided_to_strided` | 0 `dst`, 1 `src` | 2 `dtype`, 3 `src_layout`, 4 `dst_layout`, 5 `len` |
| `t4a_metal_broadcast_in_dim` | 0 `out`, 1 `in` | 2 `dtype`, 3 `out_layout`, 4 `in_layout`, 5 `dims`, 6 `out_len` |
| `t4a_metal_extract_diagonal` | 0 `out`, 1 `in` | 2 `dtype`, 3 `out_layout`, 4 `in_layout`, 5 `axis_a`, 6 `axis_b`, 7 `len` |
| `t4a_metal_embed_diagonal_copy` | as `extract_diagonal` | as `extract_diagonal` |
| `t4a_metal_tril` | 0 `out`, 1 `in` | 2 `dtype`, 3 `k`, 4 `rows`, 5 `cols`, 6 `len` |
| `t4a_metal_triu` | as `tril` | as `tril` |
| `t4a_metal_tril_view` | 0 `out`, 1 `in` | 2 `dtype`, 3 `in_layout`, 4 `k`, 5 `len` |
| `t4a_metal_triu_view` | as `tril_view` | as `tril_view` |
| `t4a_metal_convert` | 0 `out`, 1 `in` | 2 `dst_dtype`, 3 `src_dtype`, 4 `len` |
| `t4a_metal_reduce` | 0 `out`, 1 `in` | 2 `dtype`, 3 `op`, 4 `strategy`, 5 `out_layout`, 6 `in_layout`, 7 `axis`, 8 `output_len` |

`t4a_metal_unary` takes two dtype tags because `abs` of a Complex32 operand writes
f32; that is the only unequal pair, as in the CUDA entry. `t4a_metal_convert` takes
both tags for the same reason: the served pairs are f32 → Complex32 and Complex32 →
f32, the imaginary part of a widened value is `+0`, and a narrowed value keeps its
real part.

The launch domain of each entry is its position count: `len` elements for the flat
entries, `out_layout.element_count()` for `fill_zero_view`, `contiguous_to_view`,
`broadcast_in_dim` and `extract_diagonal`, the source's `element_count()` for
`materialize_strided` and `embed_diagonal_copy` (the destination gains the inserted
axis, so `Plan::bytes` is the output's allocation, not the position count), the input's
for `tril_view`/`triu_view`, `len` for `tril`/`triu` and `output_len` for `reduce`.

### Operation tags

The values are those of the Rust enums, so one vocabulary describes both vendors, and
a host test compares every served tag against its `#define`. `BinaryOp`, `ScalarSide`,
`CompareOp`, `ReduceOp` and `ReduceStrategy` keep the CUDA numbers unchanged.

| Tag | Operation | f32 | C32 |
| --- | --- | --- | --- |
| 0 | `BINARY_MAX` | ✔ | — |
| 1 | `BINARY_MIN` | ✔ | — |
| 2 | `BINARY_POW` | ✔ (`precise::pow`) | — |
| 3 | `BINARY_REM` | ✔ (`precise::fmod`, the truncating remainder) | — |
| 4 | `BINARY_MUL` | ✔ with a scalar side | ✔ with a scalar side |
| 5 | `BINARY_DIV_COMPLEX` | — | ✔ `Both` only, scaled Baudin-Smith |
| 6–8 | `DIV_CHECKED`, `REM_CHECKED`, `POW_CHECKED` | rejected | rejected |
| 9–12 | `MIXED_ADD`, `MIXED_SUB`, `MIXED_MUL`, `MIXED_DIV` | rejected | rejected |
| 13 | `BINARY_DIV` | ✔ with a scalar side | — |

`MAX`/`MIN` propagate NaN (the ordered operand wins only when the other is not NaN),
`POW`/`REM`/`DIV` are the same operations the CUDA twins call (`powf`, `fmod` and the
correctly rounded quotient), and `DIV_COMPLEX` is the scaled form below. The checked integer tags and `Mixed*` are not served: this
set has no integer dtype and no Metal caller reaches a mixed real/complex pair, so the
facade refuses them with `UnsupportedOp` before a launch. `Max`/`Min`/`Pow`/`Rem` on
Complex32 are refused the same way.

`ReduceOp` serves `SUMSQUARES` and `MAX`/`MIN` on f32 and `SUM`/`PROD` on both dtypes,
the intersection of `ReduceOp::supported_dtypes` with this set.

### Unary operation tags

The values are those of `t4a_cuda_kernels::UnaryOp::tag()`, so one Rust enum
describes both vendors. `metal::UNARY_OPS` is the subset MSL implements.

| Tag | Operation | f32 | C32 |
| --- | --- | --- | --- |
| 0 | `NEG` | ✔ | ✔ |
| 1 | `EXP` | ✔ | — |
| 2 | `LOG` | ✔ | — |
| 3 | `SIN` | ✔ | — |
| 4 | `COS` | ✔ | — |
| 5 | `TANH` | ✔ | — |
| 6 | `SQRT` | ✔ | — |
| 7 | `RSQRT` | ✔ | — |
| 8 | `EXPM1` | rejected | rejected |
| 9 | `LOG1P` | rejected | rejected |
| 10 | `ERF` | rejected | rejected |
| 11 | `ABS` | ✔ | ✔ → f32 |
| 12 | `SIGN` | ✔ | ✔ |
| 13 | `CONJ` | rejected | ✔ |

`EXPM1`, `LOG1P` and `ERF` keep their numbers so the table reads against the CUDA
one, but this MSL library provides no such function — measured against
`…/GPUCompiler.framework/Versions/32023/…/metal/metal_math`, which has `exp`,
`log`, `sin`, `cos`, `tanh`, `sqrt`, `rsqrt`, `pow`, `fmod`, `fabs`, `fma`,
`fmin`, `fmax` and `divide` and nothing for the three. The facade refuses them with
`UnsupportedOp` instead of computing an approximation. `CONJ` on a real dtype is
refused by `UnaryOp::accepts`, as on the CUDA side.

### Structural semantics

- **Movement** (`fill_zero_view`, `materialize_strided`, `contiguous_to_view`,
  `strided_to_strided`) decodes the logical position through the by-value layout:
  axis 0 is fastest, `offset + sum(coordinate * stride)` is the element index, and a
  signed stride, an offset and a stride-zero broadcast axis are all read through it.
  A destination must be injective (`require_destination`: no stride-zero axis with an
  extent above one), which is refused as `BroadcastDestination`; a stride-zero
  *source* is legal. Every element moves as 32-bit words, never through arithmetic, so
  a NaN payload, a signed zero and a subnormal arrive unchanged; a Complex32 element is
  two 4-byte words at its 4-byte alignment.
- **Broadcast** (`broadcast_in_dim`) reads `dims.values[src_axis]` as the destination
  axis carrying that source axis, takes coordinate 0 for a source extent of one, and
  writes the compact destination at its flat position. The destination must be
  compact and a destination (`require_compact`, `require_destination`).
- **Diagonals** (`extract_diagonal`, `embed_diagonal_copy`) use the corrected map from
  `cuda/src/diagonal.cu`: the diagonal output axis is `axis_a - (axis_b < axis_a)` and
  is skipped while the remaining output coordinates are walked, which the baseline's
  rank ≥ 3 defect did not do. The extract destination is the compact input without
  `axis_b`, with the diagonal length at that axis; the embed input is compact, the
  output must be zero-filled before the launch (only diagonal positions are written),
  and `axis_b` is an insertion position in `[0, in.rank]`.
- **Triangles** (`tril`, `triu`) compare `col - row` with `k` on axes 0 and 1 of a
  compact pair, so an extreme `k` is well defined (the baseline's `col - k` was not);
  a masked element stores zero. The `*_view` twins read the input through its own
  layout and write the compact output over the input's extents, storing zero for a
  masked element and touching no input address for it.
- **Convert** (`convert`) serves f32 ↔ Complex32 only; any other pair, including an
  identity pair, is refused before the launch.
- **Reduce** (`reduce`) is a single-axis fold with a keepdims output. `UNIT` walks the
  axis serially from its first element, one thread per output, and is legal only when
  the axis is at most one threadgroup wide; `PLANE` puts one threadgroup per output,
  has lane `l` seed from axis position `l` and stride by the threadgroup width, folds
  the lanes through `threadgroup` memory with a barrier per level, and is legal only
  when the axis is at least that wide. Sum-of-squares seeds with the square and
  combines with a plain add. `MAX`/`MIN` propagate NaN.

### Numerics

Measured on an M5 Max and asserted by the device lane, not inferred:

- Bit-exact, integer for integer: `fill_zero`, `copy_exact` (copied as 32-bit
  words), every movement entry (a copy is a copy), `convert`'s kept component, the
  seven f32 arithmetic and sign entries (`ADD`, `SUB`, `MUL`, `DIV`, `NEG`, `ABS`,
  `SIGN`) over normal-range operands, and `ADD`/`SUB` of Complex32 — the device lane
  asserts 0 ulp for each. `DIV` and `BINARY_DIV` are the correctly rounded IEEE
  quotient, so they match the CUDA entry bit for bit. `compare` writes exactly one
  byte per position; `clamp` keeps the reference's statement order, so a NaN input
  propagates and a NaN bound disables its own comparison.
- **Subnormals flush to zero.** The runtime compiles with Metal's default options,
  where fast math is enabled, and this device flushes a subnormal operand and a
  subnormal result (`smallest + smallest` is `0`, not `2 * smallest`). The CUDA
  entries do not flush — nvcc runs without `--use_fast_math` — so this is a measured
  difference between the backends on identical inputs, and the device lane asserts it
  so it cannot change silently. `MTLCompileOptions.fastMathEnabled = NO` would remove
  it, and `t4a-metal-runtime` does not expose compile options yet.
- Within a few ulp, not bit-exact: the transcendental unary operations and
  `BINARY_POW`, which the device lane bounds at 8 ulp against the host's libm;
  Complex32 `MUL` and `BINARY_MUL`, which are three IEEE operations the compiler may
  fuse; `BINARY_DIV_COMPLEX` against the same scaled form implemented on the host
  (8 ulp); and a `PLANE`-strategy reduction, whose threadgroup tree is this vendor's
  own, against the exact sum at `1e-5` relative — a `UNIT` reduction is the CUDA unit
  body's fold in the same order, therefore bit-identical wherever the subnormal flush
  cannot reach (every operand and partial stays normal), and `MAX`/`MIN` are exact.

`metal::precise::*` is used for every transcendental and for every division whose
rounding is part of the contract — including the four in the scaled complex division,
so no bare `/` remains on a path a caller can observe — because the compile flag is not
the caller's to set here. Classification never goes through `x != x` or `isnan(x)`: it tests the bit
pattern, which a fast-math assumption cannot fold — including inside the scaled
complex division, where the reference's `a == a` test became a bit test.

`SIGN` returns the literal `+0` for either signed zero and propagates NaN, like the
baseline. `SIGN` of a Complex32 operand whose magnitude flushes to zero is also that
zero: a direction built by dividing by the vanished magnitude would be `inf`/`NaN`,
and `ABS` already answers zero. `ABS` of a Complex32 operand is a scaled magnitude, not `sqrt(re²+im²)`,
because MSL has no `hypot`; the order of its three outcomes is the C standard's for
`hypotf` — an infinite component wins over a NaN one (which `fmax(NaN, 0) == 0`
would otherwise swallow), any other NaN propagates, and `(0, 0)` is `+0`.

`BINARY_MAX`/`BINARY_MIN` follow `t4a_cuda_nan_max`/`t4a_cuda_nan_min`; the sign of a
zero result is not part of the contract (C's `fmin`/`fmax` may return either sign), and
the device lane accepts either.

### Overlap and aliasing

- `fill_zero`, `fill_zero_view`, `materialize_strided`, `contiguous_to_view`,
  `strided_to_strided`, `broadcast_in_dim`, `extract_diagonal`,
  `embed_diagonal_copy`, `tril`, `triu`, `tril_view`, `triu_view`, `convert`,
  `compare`, `select` and `clamp` write only their destination.
- `copy_exact` writes only its destination, which must be disjoint from `in`.
- `add`, `sub`, `mul`, `div`, `binary`, `unary` and `reduce` write every destination
  element exactly once from read-only operands; a destination that overlaps an operand
  is undefined (in-place use is not part of this revision, as on the CUDA side).
- Every entry fully overwrites its destination domain and writes nothing at or beyond
  it. `embed_diagonal_copy` is the exception by contract: it writes only the diagonal
  positions, so the destination must already be zero.
- `tril_view`/`triu_view` read the input through its layout while writing the compact
  output, so the two spans must be disjoint within one launch.

### Launch geometry

`threadgroups = ceil(len / 256)`, `threads_per_threadgroup = 256`, which is eight
SIMD groups of the Metal SIMD-group width 32. Every kernel guards its own tail
(`index >= len`), because Metal does not bound-check an index and the product
covers more positions than elements when `len` is not a multiple of 256: the
runtime's tiled dispatch is the correct form here and its exact-coverage form is
not. `len == 0` plans a zero grid and the caller skips the launch.

`reduce` is the one entry with a second geometry: `UNIT` uses the flat form over
`output_len`, `PLANE` uses `threadgroups = output_len` with the same width, so its
threadgroup count can be the output length itself. The threadgroup tree's width is
compile-time (`T4A_METAL_THREADGROUP`), and `metal::THREADGROUP` must equal it —
a host test fails if they drift.

`len <= u32::MAX` is a planning precondition: every kernel reads its position as a
32-bit `uint`, so a longer domain would name elements no thread can reach. The
facade refuses it with `LaunchLimit`, and it widens the index to 64 bits before any
other scaling (the two-word copy, for example), so the last admissible element
cannot wrap. `BINARY_DIV_COMPLEX` addresses two interleaved components per element,
so its planner additionally refuses `len > u32::MAX / 2`: the component position
`2 * index` must fit the same 32-bit index.

### What this set deliberately does not contain

- **GEMM and contractions**: they go through `MPSMatrixMultiplication`, which is
  U5 of tensor4all/tenferro-rs#2402 and belongs to the engine, not to a kernel
  catalogue. No MSL contraction kernel exists here and none should be added.
- **FFT and linalg**: later units of the same design; until they land the engine
  returns a typed `Unsupported`.
- **A split reduction**: `Entry::ReducePartials` and the split/combine policy are
  absent, because no caller exists until the engine adopts a split policy (its U4
  slice 3 uses MPS where it can). Pass 1 is a second function over the same fold
  helpers, not a change to `t4a_metal_reduce`.
- **`FillOne`**: no Metal caller reaches it; it is an auxiliary entry of the linalg
  family.
- **`MixedAdd`/`MixedSub`/`MixedMul`/`MixedDiv`**: no caller reaches a mixed
  real/complex pair (the CUDA engine never emits one either), and serving them would
  add a second buffer-interpretation rule to `t4a_metal_binary`.
- **`TiledTranspose`**: transpose is a stride relabelling into `materialize_strided`;
  the CUDA tiled form is a performance variant whose MSL structure and threadgroup
  sizing the design leaves to the builder (design §11).
- **`CombinedStrided` and `ConcatenateCopy`**: the elementwise family stages
  non-compact operands into `MaterializeStrided`/`ContiguousToView` first, and
  `ConcatenateCopy`'s address map is `ContiguousToView` with a shifted layout.
- **The indexing family** (`Slice`, `DynamicSlice`, `DynamicUpdateSlice`, `Pad`,
  `Gather`, `ScatterAdd`), the validation entries, `MatrixAdjoint` and every linalg
  entry, the fusion entry, and the dynamic-rank `_any` twins: later units, or entries
  whose parameter block needs geometry this revision does not carry (a device-resident
  layout for `_any`, a gather plan for `Gather`).

## Random number header (no ABI revision)

`cuda/include/t4a/cbrng.cuh` (`source::CBRNG_HEADER`, `T4A_CBRNG_REVISION == 2`) is a
header of device functions and templates, not an entry set: it adds no symbol,
struct or `Entry` and does not change `T4A_CUDA_ABI_REVISION`. A consumer includes
it in its own translation unit and instantiates one `__global__` entry per
(algorithm, operation, dtype), compiling with `--fmad=false`. It is independent of
`abi.cuh` and includes nothing. The output of an algorithm is frozen: a change in
output is a new algorithm, not a new revision. See `docs/design/slice-cbrng.md`.

## Revision 17: `T4A_CUDA_MAX_RANK` 8 -> 25

`T4A_CUDA_MAX_RANK` is 25, matching PyTorch's CUDA-kernel limit (`MAX_TENSORINFO_DIMS`), which
covers the rank-22 contraction of tenferro-rs#2675. Because the four fixed-rank PODs are passed
by value, this is a binary ABI break and every consumer moves in lockstep.

| POD | revision 16 | revision 17 |
| --- | ---: | ---: |
| `t4a_cuda_layout` | 144 | 416 (`16 + 2 * 8 * 25`, `strides` at offset 216) |
| `t4a_cuda_axis_values` | 72 | 208 (`8 + 8 * 25`) |
| `t4a_cuda_gather_plan` | 280 | 824 (`24 + 4 * 8 * 25`) |
| `t4a_cuda_scatter_plan` | 216 | 624 (`24 + 3 * 8 * 25`) |

The largest by-value kernel parameter block is `t4a_cuda_gather` (three pointers, two `int`s,
three `t4a_cuda_layout`, one `t4a_cuda_gather_plan`, one `long long`): `24 + 8 + 3*416 + 824 + 8
= 2,112` bytes on 64-bit targets, under the 4 KiB parameter limit. No symbol name or parameter
type name changes, and the revision-9 `*_any` structs are unchanged. In `cuda/src/gather_scatter.cu`,
the inner window-position search loops bound by `plan.window_rank` at runtime instead of unrolling
over `T4A_CUDA_MAX_RANK`, avoiding cubic unroll expansion while keeping `plan` in constant memory
and `base` in registers. The Metal ABI keeps its own eight-slot structs
(`T4A_METAL_ABI_REVISION == 2`, `metal::MAX_RANK == 8`).

## Revision 18: softmax and normalization row families

Adds 14 `F32`/`F64` entries in two translation units (`cuda/src/softmax.cu` and
`cuda/src/norm.cu`) serving the softmax family (`softmax`, `log_softmax`, `masked_softmax`,
`masked_log_softmax`) and the normalization family (`layer_norm`, `rms_norm`), forward and
VJP, plus split long-row passes and parameter-gradient reductions. Both families operate on a
column-major `[inner, axis_len, outer]` view where element `(i, j, o)` is at
`i + inner * (j + axis_len * o)` and row `(i, o)` is at `i + inner * o`. Because the view is
parameterized by three `long long` extents rather than a fixed-rank layout POD, none of these
entries has a rank cap or an `_any` twin.

### Flags and mask map

```c
typedef enum {
  T4A_CUDA_SOFTMAX_LOG = 1 << 0,
  T4A_CUDA_SOFTMAX_MASKED = 1 << 1,
  T4A_CUDA_SOFTMAX_MASK_DY = 1 << 2
} t4a_cuda_softmax_flags;

typedef enum {
  T4A_CUDA_NORM_CENTER = 1 << 0,
  T4A_CUDA_NORM_HAS_WEIGHT = 1 << 1,
  T4A_CUDA_NORM_HAS_BIAS = 1 << 2,
  T4A_CUDA_NORM_EMIT_STATS = 1 << 3
} t4a_cuda_norm_flags;

typedef struct {              /* size 40, align 8; offsets 0, 8, 16, 24, 32 */
  long long inner_stride;
  long long axis_stride;
  long long outer_stride;
  const long long* inner_table;
  const long long* outer_table;
} t4a_cuda_mask_map;
```

`t4a_cuda_kernels::CMaskMap` is the `#[repr(C)]` Rust mirror; both sides assert size, alignment
and field offsets. When `T4A_CUDA_SOFTMAX_MASKED` is clear, `mask` and `mask_map` are ignored
and never dereferenced. When set, byte `mask[inner_map(i) + j * axis_stride + outer_map(o)]`
masks out the element when equal to `0` and keeps it when non-zero; a non-null `inner_table`
(length `inner`) or `outer_table` (length `outer`) lives in caller-owned device memory and
overrides the corresponding linear stride.

### Entries

| Symbol | Arguments |
| --- | --- |
| `t4a_cuda_softmax_forward` | `(void* y, const void* x, const unsigned char* mask, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer)` |
| `t4a_cuda_softmax_forward_partials` | `(void* partials, const void* x, const unsigned char* mask, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_softmax_forward_combine` | `(void* y, const void* x, const unsigned char* mask, const void* partials, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_softmax_vjp` | `(void* dx, const void* y, const void* dy, const unsigned char* mask, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer)` |
| `t4a_cuda_softmax_vjp_partials` | `(void* partials, const void* y, const void* dy, const unsigned char* mask, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_softmax_vjp_combine` | `(void* dx, const void* y, const void* dy, const unsigned char* mask, const void* partials, int dtype, int flags, t4a_cuda_mask_map mask_map, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_norm_forward` | `(void* y, void* mean_out, void* inv_out, const void* x, const void* weight, const void* bias, int dtype, int flags, double eps, long long inner, long long axis_len, long long outer)` |
| `t4a_cuda_norm_forward_partials` | `(void* partials, const void* x, int dtype, int flags, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_norm_forward_combine` | `(void* y, void* mean_out, void* inv_out, const void* x, const void* weight, const void* bias, const void* partials, int dtype, int flags, double eps, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_norm_vjp_input` | `(void* dx, const void* x, const void* dy, const void* mean, const void* inv, const void* weight, int dtype, int flags, long long inner, long long axis_len, long long outer)` |
| `t4a_cuda_norm_vjp_input_partials` | `(void* partials, const void* x, const void* dy, const void* mean, const void* inv, const void* weight, int dtype, int flags, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_norm_vjp_input_combine` | `(void* dx, const void* x, const void* dy, const void* mean, const void* inv, const void* weight, const void* partials, int dtype, int flags, long long inner, long long axis_len, long long outer, long long chunks, long long chunk_len)` |
| `t4a_cuda_norm_vjp_params_partials` | `(void* partials_dw, void* partials_db, const void* x, const void* dy, const void* mean, const void* inv, int dtype, int flags, long long inner, long long axis_len, long long outer, long long row_chunks, long long chunk_rows)` |
| `t4a_cuda_norm_vjp_params_combine` | `(void* dweight, void* dbias, const void* partials_dw, const void* partials_db, int dtype, int flags, long long axis_len, long long row_chunks)` |

### Semantics and numerical contract

- **Schedules.** `inner == 1` selects the contiguous schedule (one block per row or per
  `(row, chunk)` slice); `inner > 1` selects the tiled schedule (threads march along `inner`
  for coalesced loads and stores). Split long-row entries (`*_partials` / `*_combine` except
  `norm_vjp_params_*`) serve the contiguous schedule only (`inner == 1`).
- **Short-row staging.** On the single-launch contiguous path, `t4a_cuda_softmax_forward` and
  `t4a_cuda_norm_forward` stage one row in dynamic shared memory when
  `axis_len * sizeof(T) <= T4A_CUDA_ROW_SHARED_BUDGET` (32 KiB), reading `x` once and writing
  `y` once; `t4a_cuda_softmax_vjp` and `t4a_cuda_norm_vjp_input` stage two arrays when
  `2 * axis_len * sizeof(T) <= T4A_CUDA_ROW_SHARED_BUDGET`. Longer rows use the online
  Milakov–Gimelshein / Welford–Chan recurrences (or two-pass VJP) with zero dynamic shared
  memory.
- **Softmax forward.** Masked elements are read as `-inf` before any reduction so masked `NaN`
  or `+inf` inputs cannot poison a row. `m = max_j x'[j]` (NaN-propagating via
  `t4a_cuda_nan_max`), `m' = max(m, lowest_finite)`, `s[j] = x'[j] - m'`,
  `sum = sum_j exp(s[j])`, `sum' = max(sum, min_positive_normal)`, and
  `y[j] = log ? (s[j] - log(sum')) : (exp(s[j]) / sum')` using `t4a_cuda_exp` / `t4a_cuda_log`.
  An all-masked or all-`-inf` row produces `y = 0` (`softmax`) or `y = -inf` (`log_softmax`);
  any participating `NaN` or `+inf` yields `NaN` across the row.
- **Softmax VJP.** Closed form: `dx[j] = y[j] * (dy[j] - sum(y * dy))` (`softmax`) or
  `dx[j] = dy[j] - exp(y[j]) * sum(dy)` (`log_softmax`). Masked entries select exact `0` in
  `dx` (never `0 * dy`). When `T4A_CUDA_SOFTMAX_MASK_DY` is set alongside
  `T4A_CUDA_SOFTMAX_MASKED`, masked `dy` entries are excluded from the row dot/sum reduction;
  when clear, the reduction sums all entries while masked outputs still select `0`.
- **Norm forward.** `mean = sum_j x[j] / n` (`T4A_CUDA_NORM_CENTER` only),
  `c[j] = center ? (x[j] - mean) : x[j]`, `var = sum_j c[j]^2 / n`,
  `inv = t4a_cuda_rsqrt(var + eps)`, `y[j] = ((c[j] * inv) [* weight[j]]) [+ bias[j]]`.
  When `T4A_CUDA_NORM_EMIT_STATS` is set, `inv_out[i + inner * o]` (and `mean_out[i + inner * o]`
  when `CENTER`) is written; otherwise both pointers may be `NULL`. Compile with `--fmad=false`
  when matching unfused affine rounding.
- **Norm VJP.** `t4a_cuda_norm_vjp_input` recomputes `xhat[j] = c[j] * inv[row]` and computes
  `g[j] = has_weight ? dy[j] * weight[j] : dy[j]`, `c0 = center ? sum(g) / n : 0`,
  `c1 = sum(g * xhat) / n`, `dx[j] = inv[row] * (g[j] - c0 - xhat[j] * c1)`.
  `t4a_cuda_norm_vjp_params_partials` reduces `dweight[j] = sum_{i,o} dy * xhat` and/or
  `dbias[j] = sum_{i,o} dy` in fixed `chunk_rows` slices into `[row_chunks, axis_len]` partials;
  when `row_chunks == 1`, pass 1 writes `dweight`/`dbias` directly and
  `t4a_cuda_norm_vjp_params_combine` is skipped; otherwise pass 2 sums `row_chunks` partials in
  ascending chunk order.
- **Partials buffers and aliasing.** Every written output (`y`, `dx`, `mean_out`, `inv_out`,
  `dweight`, `dbias`, `partials*`) must be disjoint from every read operand and from every
  other written output of the same launch. Split partials sizes (in elements of the operation
  dtype): `softmax_forward` `2 * outer * chunks`, `softmax_vjp` `outer * chunks`,
  `norm_forward` `2 * outer * chunks`, `norm_vjp_input` `2 * outer * chunks`, and
  `norm_vjp_params` `row_chunks * axis_len` per active parameter (`dweight` / `dbias`).
  Empty shapes (`inner == 0 || axis_len == 0 || outer == 0`) plan `Launch::EMPTY` (zero
  launches); for `norm_vjp_params` with `axis_len > 0` and zero rows, the caller zero-fills
  `dweight`/`dbias`.
