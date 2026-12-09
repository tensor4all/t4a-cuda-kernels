# gather_scatter NVRTC compile time (tenferro-rs#3021) — primerose runbook

Measures, for the 0.4.x-equivalent baseline (`t4a-cuda-kernels-v0.4.0`), 0.5.0
(`t4a-cuda-kernels-v0.5.0`) and 0.5.1 (`1adfce4`, the squash merge of #66), the
same four things with the same code (`run.sh`):

1. NVRTC compile time and sm_80 cubin size of `cuda/src/gather_scatter.cu`
   (`examples/nvrtc_compile_time.rs`, 3 repetitions, min/median printed);
2. the version's own `gpu_gather_scatter` numerical tests;
3. static resource usage of the version's `cuda/src/*.cu`
   (`scripts/resource-usage.sh`): one line per entry with registers, shared,
   stack, local, ptxas spill stores/loads and the static SASS `LDL`/`STL` count.
   This is the row the review of #66 deferred: the entries
   `t4a_cuda_gather` and `t4a_cuda_scatter_add`, 0.5.0 vs 0.5.1. It needs
   `nvcc`, `cuobjdump` and `python3`, but no GPU, and compiles every entry (the
   script has no per-entry switch), so the runbook keeps the full table and
   compares the two rows by their `entry` column;
4. execution time of the fixed-array gather and scatter-add entries at ranks
   1, 2, 4, 8, 9, 16, 25 for f64 and c64 (complex of two f64)
   (`examples/bench_gather_scatter_rank.rs`). 0.4.x has MAX_RANK = 8, so ranks
   9, 16 and 25 print `skipped` for it.

`run.sh` never writes to the measured checkout. The rank sweep is built in a
temporary detached `git worktree` of the measured commit (cargo discovers
`examples/*.rs` by itself, so no `[[example]]` entry has to be added to any
manifest); the worktree is removed and `git worktree prune` runs when the run
ends, so a second run cannot append a duplicate target either.

Each of the three jobs writes all four result files (`nvrtc.txt`, `test.txt`,
`resource-usage.txt`, `bench.txt`) plus `env.txt` for its version.
Table (a) uses `nvrtc.txt` from the three jobs, table (b) `bench.txt` from each
version, and table (c) `resource-usage.txt` from every version; the deferred
evidence for #66 is the 0.5.0 vs 0.5.1 rows of `t4a_cuda_gather` and
`t4a_cuda_scatter_add`.

Acceptance target (owner): gather_scatter compiles in about 50 s or less on primerose.

## Checkout (login node, once)

```bash
mkdir -p ~/t4a-3021 && cd ~/t4a-3021
git clone https://github.com/tensor4all/t4a-cuda-kernels.git cand
git -C cand checkout main
# main carries this runbook's resource-usage step; its kernel is 0.5.1 (#66)
git -C cand worktree add ../v0.4.0 t4a-cuda-kernels-v0.4.0
git -C cand worktree add ../v0.5.0 t4a-cuda-kernels-v0.5.0
git -C cand worktree add ../v0.5.1 1adfce4
```

`run.sh` records the exact commit of each checkout in `env.txt`, together with
`measured_status` / `measured_status_after`: `git -C <measured> status
--porcelain` before and after the run, which a reviewer can check stayed empty.
If the measured working tree is dirty, steps 1-3 read its working tree while
step 4 measures the recorded commit; `measured_status` makes that visible.
`measured_status_after` is written from the script's exit trap, so it is there
even when a step fails and the script stops early.

## Jobs (paste-ready; primerose: `-p gpu`, at most `-c 4`)

Assumed, not verified from this host: `--gres=gpu:1` is how primerose hands out one
GPU, and the CUDA toolkit (`nvcc`, `libnvrtc`, `cuobjdump`) plus `python3` is on
`PATH`/`LD_LIBRARY_PATH` in a batch job (add the site's `module load cuda` inside
`--wrap` if not). The batch job requests the GPU for steps 2
(`gpu_gather_scatter`) and 4 (rank sweep). Step 1 needs only `libnvrtc`, and step
3 needs only `nvcc`, `cuobjdump` and `python3`; neither step 1 nor step 3 needs a
GPU.

`run.sh` defaults the architecture with
`export T4A_CUDA_ARCH="${T4A_CUDA_ARCH:-sm_80}"`; the same resolved value is
passed to NVRTC and to `scripts/resource-usage.sh -a`, and `env.txt` records it
as `resource_usage_arch=...`.

```bash
cd ~/t4a-3021
# 0.4.x-equivalent baseline (mandatory)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v040 -o v040-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/v0.4.0 ~/t4a-3021/out/v0.4.0"
# 0.5.0 (the version reported in tenferro-rs#3021)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v050 -o v050-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/v0.5.0 ~/t4a-3021/out/v0.5.0"
# 0.5.1 (the squash merge of #66)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v051 -o v051-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/v0.5.1 ~/t4a-3021/out/v0.5.1"
```

Run the three jobs one after another on the same node type if the timings are to
be compared (`--dependency=afterany:<jobid>` or one at a time); they share the
tools checkout's `target/` (cargo serialises on its lock).

## Reading the results

- `out/<v>/nvrtc.txt`: `summary ... min_s=<s> median_s=<s> cubin_bytes=<n>` → table (a).
- `out/<v>/test.txt`: `test result: ok.` for the version's own tests.
- `out/<v>/bench.txt`: one `case=... rank=... dtype=... median_us=... check=ok` line
  per cell → table (b). A `check=MISMATCH` line invalidates that cell. This step
  compiles the crate and its dependencies again in the temporary worktree (its own
  `target/`, removed with it), so it takes a build on top of the timings.
- `out/<v>/resource-usage.txt`: the complete `scripts/resource-usage.sh` table
  (header `source entry registers shared stack local spill_stores spill_loads
  local_memory_ops`) → table (c). The evidence rows for #66 are the two target
  entries; extract them with
  `awk -F'\t' 'NR==1 || $2=="t4a_cuda_gather" || $2=="t4a_cuda_scatter_add"' out/<v>/resource-usage.txt`
  and read the 0.5.0 file against the 0.5.1 file. `env.txt` records the
  `nvcc --version` and `resource_usage_arch` behind these rows.

The NVRTC options are `--gpu-architecture=sm_80 --std=c++17`; the source is
composed as `kernel_sources::compose` does (header prepended). A consumer that
passes other options (e.g. `-O3`, `--use_fast_math`, `-lineinfo`) may see other
absolute times; the comparison between versions holds for the options used here.
