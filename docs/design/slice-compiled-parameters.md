# Slice J: compiled-parameter classification and the artifact key

Status: design revision 2 for review, 2026-12-13. Issue:
[t4a-cuda-kernels#75](https://github.com/tensor4all/t4a-cuda-kernels/issues/75)
(work package D of [#1](https://github.com/tensor4all/t4a-cuda-kernels/issues/1)).
Normative sources: [performance preservation contract](cubecl-performance-parity.md)
§1, [migration design](cubecl-kernel-port.md) §4 and the
[ABI specialization record](../abi/c-kernel-abi.md#specialization-record).

Baseline: `main` at `938e2a0`, ABI revision 18. This slice is host-only: no kernel
source, no symbol, no ABI revision and no launch-contract change. It adds the
host-side classification and artifact keys the design requires, corrects the two
contract statements that the source contradicts, and tests that pin the
runtime-value boundary.

Revision 1 proposed one per-entry artifact key and was reviewed as revision 1; this
revision answers that review in full (§5 lists each finding).

## 1. What is compiled, by source

The boundary exists in the code today; this slice makes it callable and testable.

| Parameter kind | Static ABI entries (`cuda/src/`) | Fusion emitter (`src/fusion.rs`) |
| --- | --- | --- |
| dtype | runtime tag (`int dtype`/`dst_dtype`/`src_dtype`): one exported symbol serves every dtype it supports. One exception: `t4a_cuda_initialize_permutation` has no dtype parameter at all (int64 payload). | compiled: the scalar type of the generated source |
| rank class | host picks the fast symbol (fixed-capacity by-value layout PODs) or the `_any` general symbol; both are defined in the same translation unit | not applicable (flat entry) |
| small-rank layout | the fast symbol's parameters are `T4A_CUDA_MAX_RANK`-capacity PODs, so the capacity is compiled into that symbol. The loop policy is per entry: the movement coordinate decode (`t4a_cuda_decode`/`t4a_cuda_decode_narrow`) unrolls the fixed capacity with a `rank` break, while gather, broadcast and concatenate walk the runtime rank with `#pragma unroll 1` and direct subscripts (`cuda/src/movement.cu`, `cuda/src/gather_scatter.cu`, `cuda/include/t4a/abi.cuh`). Neither makes the concrete rank a separate artifact. | not applicable |
| axis map | map **values** are runtime arguments (`t4a_cuda_axis_values`, gather/scatter maps); only the map **length** participates in the rank-class choice (`RankVariant::select`) | not applicable |
| algorithm configuration | the tile/block-rows/padding/vector bodies, the 32/64-bit index bodies and the reduction strategy bodies are distinct compiled templates, packed into the one exported symbol and chosen by a launch-uniform runtime switch (`cuda/src/movement.cu`, `cuda/src/reduce.cu`); they are not separate artifacts | block size is launch geometry (`blockDim.x` in the source, `FLAT_BLOCK` in the manifest); the index width is emitted |
| extents, strides, offsets, lengths, starts, padding/window amounts, numerical scalars | runtime arguments everywhere | runtime `len`; expression literals are part of the requested expression |

`source::CBRNG_HEADER` documents caller-generated per-algorithm/operation/dtype
entries. Those are outside the static `Entry` catalogue and the table above.

Two consequences drive the keys:

1. **`dtype` and algorithm tags do not enter a static module's compilation key.**
   The compiled text is identical for every runtime tag the symbol dispatches;
   keying them separately would compile the same module once per tag. The
   migration design's "selected dtype and declared specialization" is satisfied
   by the source the compiler sees: when the source carries a choice (the fusion
   emitter's dtype, any future per-dtype split), it is in the key through its
   text. §4 below qualifies that sentence.
2. **The selected symbol is prepared-entry identity, not module artifact
   identity.** It is the declared specialization the plan will launch, and the
   rank-policy row requires it in the consumer's prepared-plan key. It does not
   change the module's compiled text, because both rank symbols are compiled from
   the same translation unit; §4 corrects the two places that claimed otherwise.

## 2. API

New module `src/specialization.rs`:

```rust
/// The exported symbol a prepared plan of `entry` at `rank` launches.
pub fn symbol(entry: Entry, rank: RankVariant) -> Option<&'static str>;

/// Compilation artifact key of one source module.
pub fn module_artifact_key(
    module: &source::Module,
    options: &str,
    target: &str,
    compiler: &str,
) -> ArtifactKey;

/// Identity of one prepared static entry: its module's artifact and the symbol a
/// launch calls.
pub fn prepared_entry_key(
    entry: Entry,
    rank: RankVariant,
    options: &str,
    target: &str,
    compiler: &str,
) -> Option<PreparedEntryKey>;

pub struct PreparedEntryKey { /* artifact: ArtifactKey, symbol: &'static str */ }
impl PreparedEntryKey {
    pub fn artifact(&self) -> &ArtifactKey;
    pub fn symbol(&self) -> &'static str;
}
```

- `symbol` returns `entry.name()` for `RankVariant::Fast` and
  `entry.general()?.name()` for `General`, matching the existing
  `GeneralEntry`/`metal::symbol` style. An entry without a general twin (flat
  entries, `tiled_unary`/`tiled_binary`, `tiled_transpose`) gives `None` for
  `General`; a `plan_*` launch never produces that pair, and the public API does
  not panic.
- `module_artifact_key` is the compilation-cache key: ABI revision, module name,
  the composed module source (`source::compose`: header + translation unit) and
  the caller's options, target and compiler version. No extent, stride, offset,
  length, start, padding/window amount, numerical scalar, dtype tag or algorithm
  tag has a parameter to enter it.
- `prepared_entry_key` is the prepared-plan key: the module artifact plus the
  selected symbol. Two entries — or the two rank classes of one entry — of one
  module share the artifact and differ here, so a consumer compiles the module
  once and caches one prepared binding per symbol.
- It reuses `fusion::ArtifactKey` and its field encoding (`push_field`/`push_text`
  become `pub(crate)`, plus a `pub(crate)` `ArtifactKey::from_material`) instead
  of adding a second key type or a second encoding. The fusion path keeps its
  own `emit_fusion`/`artifact_key` unchanged: its dtype, op set, arity and
  output count are compiled into the generated source, and its `len` is runtime.
- The module is the organization home of the classification (symbol resolution,
  both keys, the boundary docs). It adds no cache, no configuration and no second
  code path.

## 3. Tests (`tests/specialization.rs`)

The key functions cannot receive a runtime value, so the meaningful tests are on
the planner boundary and on key content:

- Every `Entry::ALL` resolves to its fast symbol; every `GeneralEntry` resolves
  through `RankVariant::General`; every entry without a general twin is `None`
  there.
- Key content: the module artifact material contains the complete composed source
  bytes (so omitting the source cannot pass), and its length matches the encoding;
  options, target, compiler and a different module each change the key.
- Planner boundary, for plans with different concrete layouts: compact, strided,
  offset and reversed `MaterializeStrided` plans at one rank, including one with a
  different extent product, select the same variant and symbol; two
  `TransposeConfig`s and different transpose extents and offsets select the same
  variant and symbol; `Add` at F32 and F64 selects the same symbol; a
  `BroadcastInDim` axis-map permutation selects the same symbol.
- Concrete rank inside a class: `MaterializeStrided` at rank 2 and rank 5 selects
  the same fast symbol; rank `MAX_RANK` is fast and `MAX_RANK + 1` is general with
  the `_any` symbol; `RankVariant::select(&[], &[MAX_RANK + 1])` is `General`, so
  a map length alone changes the class.
- Prepared identity: two entries of one module (`materialize_strided`,
  `contiguous_to_view`, both `movement.cu`) have equal artifacts and different
  symbols, hence different prepared keys; the fast and general symbols of one
  entry likewise; a compiler change alters both keys.

Device execution is not involved (host-only change); the CPU suite is the gate.
Fusion key reuse and runtime-length coverage already exist in `tests/fusion.rs`
and are not duplicated. Actual NVRTC invocation counts are the next work package;
nothing here claims them.

## 4. Contract corrections

- `docs/design/cubecl-kernel-port.md` §3, compilation artifacts: qualify "selected
  dtype and declared specialization" as *the source the compiler sees* — a
  compiled parameter enters the key through the generated source when the source
  carries it, and a runtime tag does not fragment the artifact of one symbol.
- `docs/abi/c-kernel-abi.md`, rank-policy row and the `RankVariant` doc in
  `src/lib.rs`: both say that the fast and general symbols "cannot share a cached
  module". They are compiled from the same translation unit, so the correct
  statement is: the symbol is part of the prepared-plan key; the compilation
  artifact is the module.
- The ABI rank-policy row's "unrolled literal subscripts" is stale: the fast
  path's loop policy is per entry (the movement decode unrolls the fixed
  capacity, gather/broadcast/concatenate walk the runtime rank with
  `#pragma unroll 1`). State the POD capacity and the per-entry loop policy
  instead, and drop the blanket claim.
- The ABI "Specialization record" gains an "Artifact key" paragraph naming the two
  keys and their inputs.
- `docs/design/cubecl-kernel-port.md`: tick *Every compiled parameter is
  classified ...* (acceptance line 1 of the compiled-parameter pair). The next
  line (four layouts, actual NVRTC invocation counts) stays unticked.

## 5. Answers to the revision-1 review

- **Key meaning (IMPORTANT 1):** resolved. Module artifact and prepared-entry
  identity are split, and the prepared key is not the compilation key; the
  stale "cannot share a cached module" statements are corrected in §4.
- **Contract wording (IMPORTANT 2):** resolved by §4's qualification of the
  migration design's key sentence, rather than by a new key field.
- **Audit table (IMPORTANT 3):** corrected: `initialize_permutation` has no dtype
  tag; algorithm templates are compiled bodies behind one symbol; the fast
  symbol's fixed POD capacity carries a per-entry loop policy (movement's decode
  unrolls the capacity, gather/broadcast/concatenate do not) and is not a concrete
  rank specialization; fusion block size is launch geometry; CBRNG
  caller-generated entries are out of the table's scope.
- **Tests (IMPORTANT 4):** source coverage in the key is asserted directly;
  `Entry::ALL`/`GeneralEntry::ALL` and `None` are covered; concrete rank within a
  class and the `MAX_RANK` boundary are covered; same-module reuse across symbols
  is asserted and no longer locked out; the tautological fusion reuse test is
  deleted (already covered in `tests/fusion.rs`).
- **API (MINOR 5):** Option retained; the "no general twin" wording is used
  instead of "flat entry"; `ArtifactKey` and its encoding are reused; the module
  stays as organization only.

## 6. Not in this slice

- Counting actual NVRTC invocations across layouts (the next work package).
- Cache eviction/clear, module lifetime and two-runtime cache isolation.
- Any device run: this worker slot has no CUDA device, and the change has no
  device path.
