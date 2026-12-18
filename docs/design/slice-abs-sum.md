# Slice plan: CUDA absolute-sum reduction

Append `AbsSum` to the CUDA reduction tags and increment the CUDA ABI revision.
Advertise F32/F64 only: the reduction uses one dtype for input, partials, and
output. Leave Metal and complex magnitude reductions out of scope.

Reuse the existing sum geometry and reduction tree. Transform each input at
fold ingress (both seed and step), add using the existing sum arithmetic, and
use plain Sum for the second launch when split. Wire all four static/dynamic
single/partial dispatchers, with no additional buffer or kernel entry.

Check capability, planner geometry, split combine, and fixed exact CPU reference
values. The CUDA harness test runs without `#[ignore]` when `gpu-tests` is
enabled. The recorded A100 run (Slurm job 13683) passed for F32 and F64.
