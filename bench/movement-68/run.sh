#!/usr/bin/env bash
# One measurement run for t4a-cuda-kernels#68 (movement / diagonal / window
# NVRTC compile time, cubin size, resource usage and rank sweep).
#
#   bench/movement-68/run.sh <tools-checkout> <measured-checkout> <out-dir>
#   bench/movement-68/run.sh --compare <v0.5.1-resource-usage.txt> <v0.5.2-resource-usage.txt> [out-file]
#
# <tools-checkout> is a checkout of the #68 branch carrying this runbook: it
# provides this script, examples/nvrtc_compile_time.rs and
# examples/bench_movement_68_rank.rs.
# <measured-checkout> is the version being measured (t4a-cuda-kernels-v0.4.0,
# t4a-cuda-kernels-v0.5.1 or the #68 candidate itself). Every version is
# measured by the same code:
#   1. cold NVRTC compile time + $T4A_CUDA_ARCH (default sm_80) cubin size of
#      every cuda/src/*.cu module (movement, diagonal, window, reduce,
#      elementwise, gather_scatter, linalg_aux, rrqr, arithmetic, convert,
#      validation), by the tools checkout's `nvrtc_compile_time`, reading the
#      measured checkout's sources (3 repetitions per module; libnvrtc only,
#      no GPU);
#   2. static resource usage of the measured checkout's cuda/src/*.cu, by that
#      checkout's scripts/resource-usage.sh with nvcc (`-Xptxas -v` /
#      `--ptxas-options=-v`), cuobjdump and python3 (no GPU): one row per entry
#      with registers/shared/stack/local, ptxas spill stores/loads and the
#      static SASS LDL/STL count. Gated to require all 10 changed fixed-array
#      entry symbols covering all 9 changed operations (each entry instantiates
#      both f64 and c64 via T4A_CUDA_DTYPE_SWITCH);
#   3. the rank sweep bench from the tools checkout (the example only uses APIs
#      present since 0.4.0), built against the measured checkout's kernels in a
#      temporary detached worktree of the measured commit, so the measured
#      checkout itself is never written to. Ranks above that version's MAX_RANK
#      are reported as skipped (0.4.x: MAX_RANK = 8);
#   4. the measured checkout's own GPU numerical test targets covering the
#      changed modules (`gpu_remaining_families`, `gpu_slice_b`, `gpu_tril_dus`,
#      `gpu_dynamic_rank`; GPU required).
#
# Every step captures its own exit status so a failing numerical test (or any
# earlier failure) never suppresses the resource table or the rank sweep that
# localises a regression. All step statuses are recorded in env.txt and the
# script exits non-zero at the end naming every failed step.
#
# Parallelism is capped at 4 (cargo -j4, 4 test threads).
#
# The measured checkout is read, never written: `measured_status` in env.txt is
# its `git status --porcelain` before the run (empty means untouched), and
# `measured_status_after` is the same after it. The after-value is written from
# the EXIT trap, so it is recorded even when a step fails.
set -euo pipefail

# The 10 exported fixed-array entry symbols for the 9 changed operations in #68
# (extract_diagonal, embed_diagonal, triangular_view = tril_view + triu_view,
# broadcast_in_dim, concatenate, slice, dynamic_slice, dynamic_update_slice,
# pad). Each entry dispatches all supported dtypes including f64 and c64 via
# T4A_CUDA_DTYPE_SWITCH inside its single compiled symbol.
REQUIRED_RESOURCE_ENTRIES=(
    t4a_cuda_broadcast_in_dim
    t4a_cuda_concatenate_copy
    t4a_cuda_extract_diagonal
    t4a_cuda_embed_diagonal_copy
    t4a_cuda_tril_view
    t4a_cuda_triu_view
    t4a_cuda_slice
    t4a_cuda_dynamic_slice
    t4a_cuda_dynamic_update_slice
    t4a_cuda_pad
)

validate_resource_usage() {
    local file="$1"
    if [ ! -s "$file" ]; then
        echo "resource-usage gate failed: $file is missing or empty" >&2
        return 1
    fi
    local required_csv
    required_csv="$(IFS=,; printf '%s' "${REQUIRED_RESOURCE_ENTRIES[*]}")"
    awk -F'\t' -v req="$required_csv" '
        BEGIN {
            n = split(req, list, ",")
            for (i = 1; i <= n; i++) need[list[i]] = 1
        }
        NR > 1 && ($2 in need) {
            seen[$2] = 1
            if (NF < 9) {
                printf("resource-usage gate failed: %s has %d columns (expected 9)\n", $2, NF) > "/dev/stderr"
                bad = 1
            } else {
                if ($3 !~ /^[0-9]+$/) {
                    printf("resource-usage gate failed: %s has non-numeric registers=%s\n", $2, $3) > "/dev/stderr"
                    bad = 1
                }
                if ($7 !~ /^([0-9]+|-)$/ || $8 !~ /^([0-9]+|-)$/ || $9 !~ /^([0-9]+|-)$/) {
                    printf("resource-usage gate failed: %s has malformed spill/local fields (%s, %s, %s)\n", $2, $7, $8, $9) > "/dev/stderr"
                    bad = 1
                }
            }
        }
        END {
            for (i = 1; i <= n; i++) {
                e = list[i]
                if (!(e in seen)) {
                    printf("resource-usage gate failed: missing required entry %s\n", e) > "/dev/stderr"
                    bad = 1
                }
            }
            if (bad) exit 1
        }
    ' "$file"
}

compare_resource_usage() {
    local base_file="${1:?v0.5.1 resource-usage.txt}"
    local cand_file="${2:?v0.5.2 resource-usage.txt}"
    local out_file="${3:-}"
    validate_resource_usage "$base_file"
    validate_resource_usage "$cand_file"
    local required_csv
    required_csv="$(IFS=,; printf '%s' "${REQUIRED_RESOURCE_ENTRIES[*]}")"
    local table
    table="$(awk -F'\t' -v req="$required_csv" '
        BEGIN {
            n = split(req, list, ",")
            for (i = 1; i <= n; i++) need[list[i]] = 1
            OFS = "\t"
        }
        FNR == 1 { file_idx++; next }
        file_idx == 1 && ($2 in need) {
            r1[$2] = $3; st1[$2] = $5; ss1[$2] = $7; sl1[$2] = $8; lo1[$2] = $9
            next
        }
        file_idx == 2 && ($2 in need) {
            r2[$2] = $3; st2[$2] = $5; ss2[$2] = $7; sl2[$2] = $8; lo2[$2] = $9
            next
        }
        END {
            print "entry", "regs_051", "regs_052", "stack_051", "stack_052", "spill_stores_051", "spill_stores_052", "spill_loads_051", "spill_loads_052", "local_ops_051", "local_ops_052"
            for (i = 1; i <= n; i++) {
                e = list[i]
                print e, r1[e], r2[e], st1[e], st2[e], ss1[e], ss2[e], sl1[e], sl2[e], lo1[e], lo2[e]
            }
        }
    ' "$base_file" "$cand_file")"
    if [ -n "$out_file" ]; then
        printf '%s\n' "$table" | tee "$out_file"
    else
        printf '%s\n' "$table"
    fi
}

if [ "${1:-}" = "--compare" ]; then
    shift
    compare_resource_usage "${1:?v0.5.1 resource-usage.txt}" "${2:?v0.5.2 resource-usage.txt}" "${3:-}"
    exit 0
fi

tools="$(cd "${1:?tools checkout}" && pwd)"
measured="$(cd "${2:?measured checkout}" && pwd)"
out="${3:?out dir}"
mkdir -p "$out"
export CARGO_BUILD_JOBS=4 OMP_NUM_THREADS=4
# NVRTC (step 1) and resource-usage (step 2) share this architecture; default it
# here so the job never passes an empty -a.
export T4A_CUDA_ARCH="${T4A_CUDA_ARCH:-sm_80}"

measured_head="$(git -C "$measured" rev-parse HEAD)"
measured_status="$(git -C "$measured" status --porcelain)"

bench_parent=""
bench_tree=""
worktree_registered=0
cleanup() {
    local rc=$?
    if [ "$worktree_registered" -eq 1 ]; then
        git -C "$measured" worktree remove --force "$bench_tree" >/dev/null 2>&1 || true
        git -C "$measured" worktree prune >/dev/null 2>&1 || true
    fi
    if [ -n "$bench_parent" ] && [ -d "$bench_parent" ]; then
        rm -rf "$bench_parent"
    fi
    # Every exit path, including a failing step: a review that says "the measured
    # tree stayed clean" must not depend on all four steps having succeeded.
    if [ -d "$out" ]; then
        echo "measured_status_after=$(git -C "$measured" status --porcelain)" >> "$out/env.txt"
    fi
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
    # Names the compiler and architecture behind the resource-usage register rows.
    echo "resource_usage_nvcc=$(nvcc --version 2>/dev/null | tail -2 | tr '\n' ' ' || true)"
    echo "resource_usage_arch=$T4A_CUDA_ARCH"
} | tee "$out/env.txt"

# 1. Cold NVRTC compile time and cubin size across all 11 modules (libnvrtc
# only, no GPU).
rc_nvrtc=0
: > "$out/nvrtc.txt"
set +e
(cd "$tools" && cargo build --release -j4 --features gpu-tests --example nvrtc_compile_time)
step_rc=$?
set -e
if [ "$step_rc" -ne 0 ]; then
    rc_nvrtc="$step_rc"
else
    for mod in movement diagonal window reduce elementwise gather_scatter linalg_aux rrqr arithmetic convert validation; do
        set +e
        "$tools/target/release/examples/nvrtc_compile_time" "$measured" "$mod" "$T4A_CUDA_ARCH" 3 \
            | tee -a "$out/nvrtc.txt"
        step_rc=$?
        set -e
        if [ "$step_rc" -ne 0 ]; then
            rc_nvrtc="$step_rc"
        fi
    done
fi

# 2. Static resource usage for every cuda/src/*.cu entry: registers/shared/
# stack/local, ptxas spill stores/loads (`nvcc -Xptxas -v` / `--ptxas-options=-v`)
# and the static SASS local-memory instruction count. Requires nvcc, cuobjdump
# and python3; no GPU. Runs unconditionally before GPU steps and is gated on
# all 10 changed fixed-array entry symbols (all 9 operations, covering both f64
# and c64 via T4A_CUDA_DTYPE_SWITCH). Reads the measured checkout and writes
# only to mktemp, so the measured tree stays untouched.
rc_resource=0
set +e
(cd "$measured" && bash scripts/resource-usage.sh -a "$T4A_CUDA_ARCH") \
    | tee "$out/resource-usage.txt"
step_rc=$?
set -e
if [ "$step_rc" -ne 0 ]; then
    rc_resource="$step_rc"
else
    set +e
    validate_resource_usage "$out/resource-usage.txt"
    step_rc=$?
    set -e
    if [ "$step_rc" -ne 0 ]; then
        rc_resource="$step_rc"
    fi
fi

# 3. Rank sweep, built outside the measured checkout (GPU required). Runs
# unconditionally even if numerical tests fail so per-op/rank/dtype results are
# always available to localise a regression. Cargo discovers `examples/*.rs` by
# itself, so the example needs no [[example]] entry in the measured manifest.
rc_bench=0
bench_parent="$(mktemp -d "${TMPDIR:-/tmp}/t4a68-bench.XXXXXX")"
bench_tree="$bench_parent/tree"
set +e
git -C "$measured" worktree add --detach "$bench_tree" "$measured_head" >/dev/null
step_rc=$?
set -e
if [ "$step_rc" -ne 0 ]; then
    rc_bench="$step_rc"
    echo "step 3 (bench): git worktree add --detach failed (rc=$step_rc)" >&2
else
    worktree_registered=1
    mkdir -p "$bench_tree/examples"
    cp "$tools/examples/bench_movement_68_rank.rs" "$bench_tree/examples/"
    set +e
    (cd "$bench_tree" && cargo run --release -j4 --features gpu-tests \
        --example bench_movement_68_rank) 2>&1 | tee "$out/bench.txt"
    step_rc=$?
    set -e
    if [ "$step_rc" -ne 0 ]; then
        rc_bench="$step_rc"
    fi
fi

# 4. Numerical tests of the measured version covering movement, diagonal and
# window (GPU required).
rc_test=0
set +e
(cd "$measured" && cargo test --release -j4 --features gpu-tests \
    --test gpu_remaining_families \
    --test gpu_slice_b \
    --test gpu_tril_dus \
    --test gpu_dynamic_rank \
    -- --test-threads=4) 2>&1 | tee "$out/test.txt"
step_rc=$?
set -e
if [ "$step_rc" -ne 0 ]; then
    rc_test="$step_rc"
fi

failed_steps=()
if [ "$rc_nvrtc" -ne 0 ]; then
    failed_steps+=("nvrtc(rc=$rc_nvrtc)")
fi
if [ "$rc_resource" -ne 0 ]; then
    failed_steps+=("resource-usage(rc=$rc_resource)")
fi
if [ "$rc_bench" -ne 0 ]; then
    failed_steps+=("bench(rc=$rc_bench)")
fi
if [ "$rc_test" -ne 0 ]; then
    failed_steps+=("test(rc=$rc_test)")
fi

{
    echo "step_rc_nvrtc=$rc_nvrtc"
    echo "step_rc_resource=$rc_resource"
    echo "step_rc_bench=$rc_bench"
    echo "step_rc_test=$rc_test"
    echo "failed_steps=${failed_steps[*]:-none}"
} >> "$out/env.txt"

if [ "${#failed_steps[@]}" -gt 0 ]; then
    echo "run.sh completed with failed steps: ${failed_steps[*]}" >&2
    exit 1
fi

# Still empty (written by cleanup, also when a step above failed): the run did
# not write to the measured checkout.
