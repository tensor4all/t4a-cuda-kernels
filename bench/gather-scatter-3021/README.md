# gather_scatter NVRTC compile time (tenferro-rs#3021) — primerose runbook

Measures, for the 0.4.x-equivalent baseline (`t4a-cuda-kernels-v0.4.0`), 0.5.0
(`t4a-cuda-kernels-v0.5.0`) and the 0.5.1 candidate
(`fix/gather-scatter-runtime-axis-loop`), the same three things with the same code
(`run.sh`):

1. NVRTC compile time and sm_80 cubin size of `cuda/src/gather_scatter.cu`
   (`examples/nvrtc_compile_time.rs`, 3 repetitions, min/median printed);
2. the version's own `gpu_gather_scatter` numerical tests;
3. execution time of the fixed-array gather and scatter-add entries at ranks
   1, 2, 4, 8, 9, 16, 25 for f64 and c64 (complex of two f64)
   (`examples/bench_gather_scatter_rank.rs`). 0.4.x has MAX_RANK = 8, so ranks
   9, 16 and 25 print `skipped` for it.

`run.sh` never writes to the measured checkout. The rank sweep is built in a
temporary detached `git worktree` of the measured commit (cargo discovers
`examples/*.rs` by itself, so no `[[example]]` entry has to be added to any
manifest); the worktree is removed when the run ends, so a second run cannot
append a duplicate target either.

Acceptance target (owner): gather_scatter compiles in about 50 s or less on primerose.

## Checkout (login node, once)

```bash
mkdir -p ~/t4a-3021 && cd ~/t4a-3021
git clone https://github.com/tensor4all/t4a-cuda-kernels.git cand
git -C cand checkout fix/gather-scatter-runtime-axis-loop
git -C cand worktree add ../v0.4.0 t4a-cuda-kernels-v0.4.0
git -C cand worktree add ../v0.5.0 t4a-cuda-kernels-v0.5.0
```

`run.sh` records the exact commit of each checkout in `env.txt`, together with
`measured_status` / `measured_status_after`: `git -C <measured> status
--porcelain` before and after the run, which a reviewer can check stayed empty.
If the measured working tree is dirty, steps 1 and 2 read its working tree while
step 3 measures the recorded commit; `measured_status` makes that visible.
`measured_status_after` is written from the script's exit trap, so it is there
even when a step fails and the script stops early.

## Jobs (paste-ready; primerose: `-p gpu`, at most `-c 4`)

Assumed, not verified from this host: `--gres=gpu:1` is how primerose hands out one
GPU, and `nvcc`/`libnvrtc` are on `PATH`/`LD_LIBRARY_PATH` in a batch job (add the
site's `module load cuda` inside `--wrap` if they are not).

```bash
cd ~/t4a-3021
# 0.4.x-equivalent baseline (mandatory)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v040 -o v040-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/v0.4.0 ~/t4a-3021/out/v0.4.0"
# 0.5.0 (the version reported in tenferro-rs#3021)
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v050 -o v050-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/v0.5.0 ~/t4a-3021/out/v0.5.0"
# 0.5.1 candidate
sbatch -p gpu -c 4 --gres=gpu:1 -J t4a3021-v051 -o v051-%j.log --wrap "bash ~/t4a-3021/cand/bench/gather-scatter-3021/run.sh ~/t4a-3021/cand ~/t4a-3021/cand ~/t4a-3021/out/v0.5.1"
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

The NVRTC options are `--gpu-architecture=sm_80 --std=c++17`; the source is
composed as `kernel_sources::compose` does (header prepended). A consumer that
passes other options (e.g. `-O3`, `--use_fast_math`, `-lineinfo`) may see other
absolute times; the comparison between versions holds for the options used here.
