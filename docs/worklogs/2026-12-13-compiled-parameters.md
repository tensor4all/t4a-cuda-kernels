# Compiled-parameter classification and the artifact key — host evidence

Date: 2026-12-13. Issue:
[t4a-cuda-kernels#75](https://github.com/tensor4all/t4a-cuda-kernels/issues/75).
Design: [slice-compiled-parameters.md](../design/slice-compiled-parameters.md)
(revision 2, after the pre-implementation review of revision 1).

## What landed

- `src/specialization.rs`: `symbol(entry, rank)` (fast name or the `_any` twin),
  `module_artifact_key(module, options, target, compiler)` (compilation artifact:
  ABI revision, module name, composed header + translation unit, options, target,
  compiler) and `prepared_entry_key(...)`/`PreparedEntryKey` (the module artifact
  plus the launched symbol, i.e. the prepared-plan identity).
- `tests/specialization.rs`: every `Entry::ALL`/`GeneralEntry::ALL` entry resolves
  to its catalogued symbol (fast name or `_any` twin, `None` without a twin); the
  key material carries the complete composed source and changes with
  options/target/compiler/module; compact, strided, offset, reversed,
  algorithm-config and dtype variants select one fast symbol; rank 2/5/`MAX_RANK`
  stay fast and `MAX_RANK + 1` (or a map length above it) is general; entries of
  one module share the artifact and differ in the prepared key.
- `src/fusion.rs`: `ArtifactKey::from_material` and the field encoding are
  crate-visible only; no behaviour change. The fusion key is unchanged.
- Docs: the migration design's compilation-artifact sentence now says how a
  compiled parameter enters the key (through the source the compiler sees); the
  ABI rank-policy row and the `RankVariant` doc no longer claim that the fast and
  general symbols cannot share a cached module; the ABI "Specialization record"
  has an "Artifact key" subsection; the compiled-parameter acceptance box is
  ticked. The four-layout/NVRTC-count box stays unticked (next work package).

No ABI revision, symbol, struct or kernel source changed.

## Local gates

Host: evo-w5, no CUDA device (`nvidia-smi` absent), so no device run was possible
and none is needed: the change is host-only.

```
cargo fmt --check                                            # clean
cargo clippy -j 4 --locked --all-targets -- -D warnings      # clean
cargo test -j 4 --locked                                     # 150 tests, 0 failed
                                                             # (planning 101, metal_planning 28,
                                                             #  fusion 11, harness_lookup 5,
                                                             #  specialization 5)
cargo metadata --locked --offline --format-version 1         # ok
cargo doc --no-deps --locked                                 # generated; 2 pre-existing
                                                             # broken intra-doc links in
                                                             # src/metal.rs (not this change)
```

Not run: `cargo test --features gpu-tests` (no device/toolkit in this slot),
`cargo test --features gpu-tests-metal` (no Apple GPU), compile-count observation
(deferred to the next work package, not claimed).
