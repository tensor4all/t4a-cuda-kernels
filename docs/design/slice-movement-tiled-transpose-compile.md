<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# Reduce cold compilation of tiled transpose (#70)

At baseline `5a2f97a`, isolated tiled transpose took 23.178 of 25.899 s
(89.5%) of cold movement NVRTC time targeting sm_80. NVVM and ptxas
accounted for roughly half each. Compile cost grew superlinearly as the
switch inlined 7 dtypes × 54 configurations = 378 tile bodies.

## Dispatch and correctness

Hybrid3 keeps the default and two hot alternatives specialized. In
(tile, block rows, padding, vector width) order these are (16,8,1,1),
(32,8,1,1) and (16,8,1,2), with row unroll 2, 4 and 2 respectively.
The other 51 narrow cases share a runtime-configured int loop per dtype
following the existing wide body. Validate the four fields uniformly at
entry before selecting index width, so even zero row steps exit before
any loop or barrier. Preserve the wide function, launch bounds and ABI.

Block (x,y,z) selects a destination-fast tile, source-fast tile and batch.
Threads cover rows from threadIdx.y by block_rows and consecutive lanes
from threadIdx.x times vector_width. Predicate edge accesses on both sides
of an unconditional shared-memory barrier. With S = M*N, copy bits from
offset + b*S + i*N + j to b*S + j*M + i without conjugation.

Check all 54 configurations at four element widths, plus seven dtypes on
seven multi-block cases, using ragged batches, source offsets, exceptional
payloads and sentinel tails. Raw invalid configurations must leave both
narrow and wide destinations untouched. Compare resources on both targets,
time cold compiles serially and pair 27 checked bandwidth cases with baseline.

## Prototype evidence

On RTX PRO 5000 Blackwell (CUDA 13.2), a fully generic narrow loop (OptC)
lost 26% on batched f32 and 8.8% on 32×8 f32. Rolling the narrow decoder
lost up to 26% on strided-to-strided at ranks 16–25, so both decoders
stay unchanged.

## Paired measurements against `5a2f97a`

On RTX PRO 5000 72GB Blackwell (driver 595.80, CUDA 13.2.78),
`nvrtc_compile_time <checkout> movement <arch> 3` ran serially with
`CUDA_CACHE_DISABLE=1`. Median cold compile times fell from 25.716 to
3.273 s (7.86×) for sm_80 and from 17.939 to 5.280 s (3.40×) for sm_120.
`scripts/resource-usage.sh` reported identical resources for all 15
movement entries, including 32 registers on sm_80 and 40 on sm_120 for
transpose with zero stack, local memory, spills or LDL/STL.

Run `cargo run --release --locked --features gpu-tests --example bench_tiled_transpose_70`
with `T4A_CUDA_ARCH=sm_120` on each build using the same harness.
All 27 pairs passed byte comparison. The table shows 4096² f32 effective
GB/s (read plus write, median of 21 synchronized batches of 50 launches).

| Generic configuration | Baseline | Hybrid3 | Change |
| --- | ---: | ---: | ---: |
| (32,8,1,2) | 1209.3873 | 1235.6422 | +2.17% |
| (32,8,1,4) | 1158.0925 | 1230.7160 | +6.27% |
| (8,4,0,1) | 593.2929 | 592.7368 | −0.09% |
| (16,4,0,2) | 1072.2018 | 1026.2196 | −4.29% |

The fourth case extends the original three-configuration fallback sample.
These measurements cover only the sampled layouts and GPU. A100 runtime
verification remains pending.
