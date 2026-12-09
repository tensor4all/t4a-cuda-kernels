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
#   3. the rank sweep bench from the tools checkout (the example only uses APIs
#      present since 0.4.0), built against the measured checkout's kernels in a
#      temporary detached worktree of the measured commit, so the measured
#      checkout itself is never written to. Ranks above that version's MAX_RANK
#      are reported as skipped (0.4.x: MAX_RANK = 8).
# Parallelism is capped at 4 (cargo -j4, 4 test threads).
#
# The measured checkout is read, never written: `measured_status` in env.txt is
# its `git status --porcelain` before the run (empty means untouched), and
# `measured_status_after` is the same after it. The after-value is written from
# the EXIT trap, so it is recorded even when a step fails and the script stops.
set -euo pipefail
tools="$(cd "${1:?tools checkout}" && pwd)"
measured="$(cd "${2:?measured checkout}" && pwd)"
out="${3:?out dir}"
mkdir -p "$out"
export CARGO_BUILD_JOBS=4 OMP_NUM_THREADS=4
export T4A_CUDA_ARCH="${T4A_CUDA_ARCH:-sm_80}"

measured_head="$(git -C "$measured" rev-parse HEAD)"
measured_status="$(git -C "$measured" status --porcelain)"

bench_tree=""
cleanup() {
    local rc=$?
    if [ -n "$bench_tree" ]; then
        git -C "$measured" worktree remove --force "$bench_tree" >/dev/null 2>&1 \
            || rm -rf "$bench_tree"
    fi
    # Every exit path, including a failing step: a review that says "the measured
    # tree stayed clean" must not depend on all three steps having succeeded.
    echo "measured_status_after=$(git -C "$measured" status --porcelain)" >> "$out/env.txt"
    exit "$rc"
}
trap cleanup EXIT

{
    echo "host=$(hostname) date=$(date -Is)"
    echo "tools=$(git -C "$tools" rev-parse HEAD)"
    echo "measured=$measured_head ($(git -C "$measured" describe --tags --always))"
    # Empty: the measured tree is clean, so the sha above describes what is built.
    echo "measured_status=$measured_status"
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

# 3. Rank sweep, built outside the measured checkout.
# Cargo discovers `examples/*.rs` by itself, so the example needs no [[example]]
# entry in the measured manifest: dropping the file into the tree is enough, and
# `--features gpu-tests` on the command line selects the dependencies it uses.
# It is built in a temporary detached worktree of $measured_head, which keeps the
# measured checkout (its tracked files and its Cargo.toml) untouched and makes a
# second run repeatable: nothing is appended anywhere, so no duplicate target can
# appear.
bench_tree="$(mktemp -d "${TMPDIR:-/tmp}/t4a3021-bench.XXXXXX")"
git -C "$measured" worktree add --detach "$bench_tree" "$measured_head" >/dev/null
mkdir -p "$bench_tree/examples"
cp "$tools/examples/bench_gather_scatter_rank.rs" "$bench_tree/examples/"
(cd "$bench_tree" && cargo run --release -j4 --features gpu-tests \
    --example bench_gather_scatter_rank) 2>&1 | tee "$out/bench.txt"

# Still empty (written by cleanup, also when a step above failed): the run did
# not write to the measured checkout.
