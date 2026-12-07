# HIP harness for the tiled elementwise entries (tenferro-rs#2973)

Measurement only; not part of the crate or its CI. It compiles the catalogue's own
`cuda/src/elementwise.cu` and `cuda/src/movement.cu` with `hipcc` and launches them
directly, so an AMD GPU (here gfx1150, ROCm 7.2.1) can check and time the CUDA sources
when no NVIDIA device is available.

```bash
bench/hip-gfx1150/run.sh [ARCH] [OUTDIR]   # defaults: gfx1150, $PWD/hip-out (the caller's directory)
```

- `harness check`: `t4a_cuda_tiled_{unary,binary}` against `t4a_cuda_strided_{unary,binary}`
  over all six dtypes, every accepted tag and nine layouts; prints the number of
  differing launches (NaN components compare equal to NaN). `run.sh` runs it first and
  writes its last line, `CORRECTNESS: <n> launches compared, <m> mismatching`, to
  `OUTDIR/correctness.txt`; the PR's "1242 launches, 0 mismatching" is that line from
  `bench/hip-gfx1150/run.sh gfx1150 /tmp/hip-out` at the PR head.
- `harness bench`: median per-launch time (21 samples of 50 launches, after 20 warm-up
  launches, HIP events) of the flat entry on a compact input, the strided entry and the
  tiled entry on transposed / permuted views.
- `transpose_ref`: the catalogue's `t4a_cuda_tiled_transpose` copy on the same shapes, as a
  transpose reference.

The numbers are relative timings on one machine with CPU boost on and no isolation;
they compare the kernels with each other, not with any published benchmark.

`hipshim.h` is required: it includes the HIP runtime header and maps
`__shfl_xor_sync` (used by `abi.cuh`) onto HIP's `__shfl_xor`, which is what lets the
unmodified CUDA sources compile under `hipcc`.
