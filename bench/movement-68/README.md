# movement / diagonal / window NVRTC compile time (t4a-cuda-kernels#68) — primerose runbook

Measures, for the 0.4.x-equivalent baseline (`t4a-cuda-kernels-v0.4.0`), 0.5.1
(`t4a-cuda-kernels-v0.5.1`) and 0.5.2 (this branch, #68), the same four things
with the same code (`run.sh`):

1. Cold NVRTC compile time and `$T4A_CUDA_ARCH` (default `sm_80`) cubin size of
   all 11 `cuda/src/*.cu` translation units (`movement`, `diagonal`, `window`,
   `reduce`, `elementwise`, `gather_scatter`, `linalg_aux`, `rrqr`, `arithmetic`,
   `convert`, `validation`) via `examples/nvrtc_compile_time.rs` (3 repetitions
   per module, min/median printed);
2. the version's own numerical GPU test targets covering the changed modules
   (`gpu_remaining_families`, `gpu_slice_b`, `gpu_tril_dus`,
   `gpu_dynamic_rank`);
3. static resource usage of the version's `cuda/src/*.cu`
   (`scripts/resource-usage.sh -a "$T4A_CUDA_ARCH"`): one line per entry with
   registers, shared, stack, local, ptxas spill stores/loads and the static SASS
   `LDL`/`STL` count. It needs `nvcc`, `cuobjdump` and `python3`, but no GPU;
4. execution time of all 9 changed fixed-array entries (`broadcast_in_dim`,
   `concatenate_copy`, `extract_diagonal`, `embed_diagonal_copy`, `tril_view`,
   `slice`, `dynamic_slice`, `dynamic_update_slice`, `pad`) at ranks 1, 2, 4, 8,
   9, 16, 25 for f64 and c64 (`examples/bench_movement_68_rank.rs`). 0.4.x has
   `MAX_RANK = 8`, so ranks 9, 16 and 25 print `skipped` for it; rank 1 skips
   the rank >= 2 diagonal entries.

`run.sh` never writes to the measured checkout. The rank sweep is built in a
temporary detached `git worktree` of the measured commit (cargo discovers
`examples/*.rs` by itself, so no `[[example]]` entry has to be added to any
manifest); the worktree is removed and `git worktree prune` runs when the run
ends, so a second run cannot append a duplicate target either.

Each of the three jobs writes all four result files (`nvrtc.txt`, `test.txt`,
`resource-usage.txt`, `bench.txt`) plus `env.txt` for its version.

## Checkout (login node, once)

```bash
mkdir -p ~/t4a-68 && cd ~/t4a-68
git clone https://github.com/tensor4all/t4a-cuda-kernels.git cand
git -C cand checkout fix/movement-diagonal-runtime-axis-loop
git -C cand worktree add ../v0.4.0 t4a-cuda-kernels-v0.4.0
git -C cand worktree add ../v0.5.1 t4a-cuda-kernels-v0.5.1
```

`run.sh` records the exact commit of each checkout in `env.txt`, together with
`measured_status` / `measured_status_after`: `git -C <measured> status
--porcelain` before and after the run, which a reviewer can check stayed empty.
`measured_status_after` is written from the script's exit trap, so it is there
even when a step fails and the script stops early.

## Jobs (paste-ready; primerose: `-p gpu`, at most `-c 4`)

Assumed, not verified from this host: `--gres=gpu:1` is how primerose hands out
one GPU, and the CUDA toolkit (`nvcc`, `libnvrtc`, `cuobjdump`) plus `python3`
is on `PATH`/`LD_LIBRARY_PATH` in a batch job (add the site's `module load cuda`
inside `--wrap` if not). The batch job requests the GPU for steps 2 (numerical
tests) and 4 (rank sweep). Step 1 needs only `libnvrtc`, and step 3 needs only
`nvcc`, `cuobjdump` and `python3`; neither step 1 nor step 3 needs a GPU.

`run.sh` defaults the architecture with
`export T4A_CUDA_ARCH="${T4A_CUDA_ARCH:-sm_80}"`; the same resolved value is
passed to NVRTC and to `scripts/resource-usage.sh -a`, and `env.txt` records it
as `resource_usage_arch=...`.

```bash
cd ~/t4a-68
# 0.4.x-equivalent baseline (MAX_RANK = 8)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a68-v040 -o v040-%j.log --wrap "bash ~/t4a-68/cand/bench/movement-68/run.sh ~/t4a-68/cand ~/t4a-68/v0.4.0 ~/t4a-68/out/v0.4.0"
# 0.5.1 (the version reported in t4a-cuda-kernels#68)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a68-v051 -o v051-%j.log --wrap "bash ~/t4a-68/cand/bench/movement-68/run.sh ~/t4a-68/cand ~/t4a-68/v0.5.1 ~/t4a-68/out/v0.5.1"
# 0.5.2 (this #68 candidate)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a68-v052 -o v052-%j.log --wrap "bash ~/t4a-68/cand/bench/movement-68/run.sh ~/t4a-68/cand ~/t4a-68/cand ~/t4a-68/out/v0.5.2"
```

Run the three jobs one after another on the same node type if the timings are to
be compared (`--dependency=afterany:<jobid>` or one at a time); they share the
tools checkout's `target/` (cargo serialises on its lock).

## Reading the results

- `out/<v>/nvrtc.txt`: `summary module=<m> arch=<a> reps=3 min_s=<s> median_s=<s> cubin_bytes=<n>` for all 11 modules → NVRTC table. Extract summaries with `grep '^summary ' out/<v>/nvrtc.txt`.
- `out/<v>/test.txt`: `test result: ok.` for all 4 test targets.
- `out/<v>/bench.txt`: one `case=<op> rank=<r> dtype=<f64|c64> elems=<n> median_us=<t> min_us=<t> check=ok` line per cell → rank-sweep table. Any `check=MISMATCH` invalidates that cell.
- `out/<v>/resource-usage.txt`: the complete `scripts/resource-usage.sh` table (`source entry registers shared stack local spill_stores spill_loads local_memory_ops`). Extract the changed fixed-array entries with:

```bash
awk -F'\t' 'NR==1 || $2=="t4a_cuda_broadcast_in_dim" || $2=="t4a_cuda_concatenate_copy" || $2=="t4a_cuda_extract_diagonal" || $2=="t4a_cuda_embed_diagonal_copy" || $2=="t4a_cuda_tril_view" || $2=="t4a_cuda_triu_view" || $2=="t4a_cuda_slice" || $2=="t4a_cuda_dynamic_slice" || $2=="t4a_cuda_dynamic_update_slice" || $2=="t4a_cuda_pad"' out/<v>/resource-usage.txt
```

The NVRTC options are `--gpu-architecture=$T4A_CUDA_ARCH --std=c++17` (default
`sm_80`); each source is composed as `kernel_sources::compose` does (header
prepended).
