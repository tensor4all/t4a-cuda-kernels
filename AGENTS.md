# t4a-cuda-kernels — repository rules

Runtime-independent CUDA kernels for tensor4all and external CUDA consumers.

Before acting, read the latest shared tensor4all agent rules, starting from:

```bash
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

If the command fails, stop and say so. Use the sibling checkout
`../tensor4all-agent-rules/rules/index.md` only for work without network access.
Load only the rule files relevant to the task.

## Read first

- [Migration design](docs/design/cubecl-kernel-port.md) — dependency boundary,
  ABI contract, prepare/cache contract, acceptance criteria.
- [CubeCL performance preservation contract](docs/design/cubecl-performance-parity.md)
  — normative for what must not regress.
- [Kernel and ABI review checklist](docs/review-checklist.md) — every change
  must pass it, and an independent reviewer must be given it.
- [Symbol inventory](docs/kernel-inventory.md) — pinned source of the port.

## Hard boundary

This crate does not depend on `t4a-cuda-runtime`, tenferro, CubeCL or CubeK, and
does not allocate device memory, create streams or synchronize. Callers own the
CUDA context, stream, buffers, module loading and completion. The default
build and its tests must work without a CUDA installation; device compilation
and GPU runs are explicit.

The Metal source set beside `cuda/` follows the same boundary: this crate ships
MSL text (`metal/`) and plans it, and the caller owns the device, the library, the
`MTLComputePipelineState` and completion, through `t4a-metal-runtime`. Nothing here
links Metal, MetalPerformanceShaders or Accelerate at build time, and the Metal
dtype set is f32 + Complex32 only.

## Workflow

- Read the workspace rules in `../AGENTS.md` and the shared
  [tensor4all agent rules](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/index.md)
  (`common/performance.md`, `common/provenance.md`, `rust/performance.md`) before
  implementing.
- Plan the slice in `docs/design/` before code, and get an independent review from
  a different provider or model family on the plan before implementing and on the
  finished diff before opening a PR. The review is posted as a normal PR review or
  comment and the merge gate reads it, not a model name.
- Verify against [the review checklist](docs/review-checklist.md) — in
  particular section 2, parallelism: a kernel that compiles and matches a small
  CPU reference proves nothing about whether any thread beyond the first runs.
- Ported code keeps its derivation notice and the upstream license text; new
  files are `MIT OR Apache-2.0`.

## Review and merge gate

The required check is the organization's common **`verdict at head`**
(`.github/workflows/xreview-labels.yml`, which calls
`tensor4all/.github/.github/workflows/xreview-labels.yml@main`). It is
model-name independent: it accepts a cross-provider review whose body carries a
line-initial `VERDICT: APPROVE` (or `VERDICT: CHANGES`) and a line naming the head
it reviewed, `Reviewed head: `<sha>``. A review of an older head does not count, and
a push makes the check red again until the new head is approved.

The rules that follow, for anyone contributing here:

- Do not present a review under a model name you did not write.
- Do not build a gate marker by hand to make a gate pass.
- When a gate will not pass, stop and return to the owner: no bypass, no admin
  merge, no pretend comment.

## Commands

```bash
cargo fmt --check
cargo clippy -j 16 --all-targets -- -D warnings
cargo test -j 16                     # CPU-only: planning, validation, manifest
cargo test -j 16 --features gpu-tests  # local A100: nvcc -> cubin -> driver API
cargo test -j 16 --features gpu-tests-metal  # local Apple GPU: MSL -> MTLibrary
```

GPU evidence must record the GPU model, driver and toolkit versions, the exact
command and the observed result. Do not push to a hosted GPU gate to check.
