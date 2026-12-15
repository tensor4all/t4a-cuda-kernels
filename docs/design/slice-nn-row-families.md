# Slice plan: softmax and normalization row families (revision 18)

Consumer: `tensor4all/tenferro-rs#3138`, specification at
`tensor4all/tenferro-rs@953f2c5a85e15c469b870645e7d5b5b11d45dbbc`
`docs/design/nn-ops-speed.md` (§1 and §3.2).

## Scope

Add the CUDA catalogue entries and host-side planners for the two dependent-reduction NN row
families over column-major `[inner, axis_len, outer]` views (`F32` and `F64`):

- **SoftmaxRow (`cuda/src/softmax.cu`)**: `softmax`, `log_softmax`, `masked_softmax`,
  `masked_log_softmax` — single-launch forward & VJP, plus split long-row partials & combine
  passes (`t4a_cuda_softmax_forward`, `_forward_partials`, `_forward_combine`, `_vjp`,
  `_vjp_partials`, `_vjp_combine`).
- **NormRow (`cuda/src/norm.cu`)**: `layer_norm` (`center = true`) and `rms_norm`
  (`center = false`), with optional per-channel `weight`, optional per-channel `bias` (both
  norms) and optional per-row stats output (`mean`, `inv`) — single-launch forward & input VJP,
  split long-row partials & combine passes, and parameter-gradient (`dweight`, `dbias`)
  partials & combine passes (`t4a_cuda_norm_forward`, `_forward_partials`, `_forward_combine`,
  `_vjp_input`, `_vjp_input_partials`, `_vjp_input_combine`, `_vjp_params_partials`,
  `_vjp_params_combine`).

## Classification (review checklist section 1)

- Runtime values: `inner`, `axis_len`, `outer`, `chunks`, `chunk_len`, `row_chunks`,
  `chunk_rows`, `eps` (`double` cast to `T`), buffer pointers, and `t4a_cuda_mask_map`.
- Operation attributes: `dtype` (`F32` / `F64`), `t4a_cuda_softmax_flags`,
  `t4a_cuda_norm_flags`.
- Algorithm configuration: `T4A_CUDA_ROW_SHARED_BUDGET` (32 KiB), `ROW_MAX_BLOCK` (256),
  `ROW_CHUNK` (16384), `NORM_PARAM_ROW_CHUNK` (128), `ROW_SPLIT_MAX_ROWS` (64). Every concrete
  shape and split length stays a runtime value.

## Parallelism (section 2)

- Contiguous (`inner == 1`): one block per row (or per `(row, chunk)` slice for split long
  rows) in a 1-D grid-stride loop capped at `MAX_GRID_X`, with `block.x` in `{32, 64, 128, 256}`
  cooperating across `axis_len` through warp shuffles and an 8-warp static shared buffer.
  Every thread in the block reaches every `__syncthreads()`.
- Tiled (`inner > 1`): 1-D grid-stride loop over `ceil(inner / 256) * outer` tiles; threads
  march along `inner` for unit-stride coalesced global memory traffic.
- `norm_vjp_params_partials`: contiguous schedule maps threads along `j` (coalesced) with a
  fixed `chunk_rows` loop over `outer`; tiled schedule assigns one block per `(chunk, j)` with
  threads reading consecutive `(i, o)` rows coalesced along `i`.
- `norm_vjp_params_combine`: flat 1-D launch over `axis_len`, summing `row_chunks` partials in
  ascending chunk order.

## Numerics

- Reuses `t4a_cuda_nan_max`, `t4a_cuda_exp`, `t4a_cuda_log`, `t4a_cuda_rsqrt`, `t4a_cuda_add`
  and `t4a_cuda_is_finite` from `cuda/include/t4a/abi.cuh`.
- Special values (masked `NaN`/`+inf`, all-masked and all-`-inf` rows, participating `NaN` /
  `+inf`, empty axes) follow `nn-ops-speed.md` §1.2, §1.5, §1.6.
- `T4A_CUDA_SOFTMAX_MASK_DY` selects whether masked `dy` entries are zeroed before reducing
  `dot` (design D2e(a) vs D2e(b)), while masked `dx` outputs always select exact `0`.

## Validation and tests

- Host-side (`tests/planning.rs`): ABI revision 18 sync (`src/lib.rs`, `abi.cuh`,
  `docs/abi/c-kernel-abi.md`), `CMaskMap` layout, all 14 entries in `Entry::ALL` and
  `source::MODULES`, flag bitmasks matching `abi.cuh`, launch geometry and shared-memory sizing
  for contiguous/tiled/split/empty cases, and every error refusal.
- Device suite (`tests/gpu_nn_row.rs`, `required-features = ["gpu-tests"]`): compiles under
  `cargo test --locked --features gpu-tests --no-run` and exercises all 14 entries against CPU
  references when run on a CUDA host.
