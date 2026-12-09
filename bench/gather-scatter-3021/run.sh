#!/usr/bin/env bash
# One measurement run for tenferro-rs#3021 (gather_scatter NVRTC compile time).
#
#   bench/gather-scatter-3021/run.sh <tools-checkout> <measured-checkout> <out-dir>
#
# <tools-checkout> is a checkout of the 0.5.1 candidate branch: it provides this
# script, examples/nvrtc_compile_time.rs and examples/bench_gather_scatter_rank.rs.
# <measured-checkout> is the version being measured (0.4.0, 0.5.0 or the candidate
# itself). Every version is measured by the same code:
#   1. NVRTC compile time + sm_80 cubin size of cuda/src/gather_scatter.cu, by the
#      tools checkout's `nvrtc_compile_time`, reading the measured checkout's
#      sources (3 repetitions);
#   2. the measured checkout's own `gpu_gather_scatter` test target (numerical
#      tests, unchanged per version);
#   3. the rank sweep bench, copied from the tools checkout into the measured
#      checkout if it lacks it (the example only uses APIs present since 0.4.0) and
#      built against the measured checkout's kernels. Ranks above that version's
#      MAX_RANK are reported as skipped (0.4.x: MAX_RANK = 8).
# Parallelism is capped at 4 (cargo -j4, 4 test threads).
set -euo pipefail
tools="$(cd "${1:?tools checkout}" && pwd)"
measured="$(cd "${2:?measured checkout}" && pwd)"
out="${3:?out dir}"
mkdir -p "$out"
export CARGO_BUILD_JOBS=4 OMP_NUM_THREADS=4
export T4A_CUDA_ARCH="${T4A_CUDA_ARCH:-sm_80}"

{
    echo "host=$(hostname) date=$(date -Is)"
    echo "tools=$(git -C "$tools" rev-parse HEAD)"
    echo "measured=$(git -C "$measured" rev-parse HEAD) ($(git -C "$measured" describe --tags --always))"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
    nvcc --version | tail -2 || true
} | tee "$out/env.txt"

# 1. NVRTC compile time and cubin size.
(cd "$tools" && cargo build --release -j4 --features gpu-tests --example nvrtc_compile_time)
"$tools/target/release/examples/nvrtc_compile_time" "$measured" gather_scatter "$T4A_CUDA_ARCH" 3 \
    | tee "$out/nvrtc.txt"

# 2. Numerical tests of the measured version.
(cd "$measured" && cargo test --release -j4 --features gpu-tests --test gpu_gather_scatter \
    -- --test-threads=4) 2>&1 | tee "$out/test.txt"

# 3. Rank sweep.
if [ ! -f "$measured/examples/bench_gather_scatter_rank.rs" ]; then
    cp "$tools/examples/bench_gather_scatter_rank.rs" "$measured/examples/"
    printf '\n[[example]]\nname = "bench_gather_scatter_rank"\npath = "examples/bench_gather_scatter_rank.rs"\nrequired-features = ["gpu-tests"]\n' \
        >> "$measured/Cargo.toml"
fi
(cd "$measured" && cargo run --release -j4 --features gpu-tests --example bench_gather_scatter_rank) \
    2>&1 | tee "$out/bench.txt"
