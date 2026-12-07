#!/usr/bin/env bash
# Measurement-only HIP harness for the revision 16 tiled elementwise entries (tenferro-rs#2973).
# Compiles the catalogue's own cuda/src/elementwise.cu and movement.cu with hipcc through
# hipshim.h, then checks t4a_cuda_tiled_{unary,binary} bit-for-bit against
# t4a_cuda_strided_{unary,binary} and times flat / strided / tiled launches.
#
# Usage: bench/hip-gfx1150/run.sh [ARCH] [OUTDIR]   (default gfx1150, hip-out under the current directory)
# Outputs: OUTDIR/correctness.txt, OUTDIR/bench.csv, OUTDIR/transpose-ref.csv
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
arch="${1:-gfx1150}"
out="${2:-$PWD/hip-out}"
mkdir -p "$out"
flags=(--offload-arch="$arch" -O3 -x hip -I "$here" -I "$root/cuda/include" -DHIP_DISABLE_WARP_SYNC_BUILTINS)
hipcc "${flags[@]}" "-DELEMENTWISE_CU=\"$root/cuda/src/elementwise.cu\"" "$here/harness.hip" -o "$out/harness"
hipcc "${flags[@]}" "-DMOVEMENT_CU=\"$root/cuda/src/movement.cu\"" "$here/transpose_ref.hip" -o "$out/transpose_ref"
"$out/harness" check | tee "$out/correctness.txt"
"$out/harness" bench "$out/bench.csv"
"$out/transpose_ref" | tee "$out/transpose-ref.csv"
