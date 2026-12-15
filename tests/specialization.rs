//! Compiled-parameter classification (issue #75): the module artifact key and the
//! prepared-entry key, and the planner boundary that keeps runtime layout values out
//! of both.

use t4a_cuda_kernels::specialization::{module_artifact_key, prepared_entry_key, symbol};
use t4a_cuda_kernels::{
    plan_broadcast_in_dim, plan_elementwise, plan_materialize_strided, plan_tiled_transpose,
    source, DType, Entry, GeneralEntry, Layout, RankVariant, TransposeConfig, WideLayout, MAX_RANK,
};

const OPTIONS: &str = "-O3 --fmad=false";
const TARGET: &str = "sm_80:cubin";
const COMPILER: &str = "nvrtc 12.6";

fn module_of(entry: Entry) -> &'static source::Module {
    source::module_of(entry).expect("every Entry is exported by a module")
}

fn module_key(entry: Entry) -> t4a_cuda_kernels::ArtifactKey {
    module_artifact_key(module_of(entry), OPTIONS, TARGET, COMPILER)
}

#[test]
fn every_entry_resolves_to_its_catalogued_symbol() {
    for entry in Entry::ALL {
        assert_eq!(symbol(entry, RankVariant::Fast), Some(entry.name()));
        match entry.general() {
            Some(general) => {
                let twin = symbol(entry, RankVariant::General).expect("a general twin");
                assert_eq!(twin, general.name());
            }
            None => assert_eq!(symbol(entry, RankVariant::General), None),
        }
    }
    // The list is the exported set, not a subset of it.
    for general in GeneralEntry::ALL {
        assert_eq!(
            symbol(general.fast(), RankVariant::General),
            Some(general.name())
        );
    }
}

#[test]
fn the_module_key_carries_the_composed_source_and_the_compiler_identity() {
    let module = module_of(Entry::MaterializeStrided);
    let key = module_artifact_key(module, OPTIONS, TARGET, COMPILER);
    let composed = source::compose(module);
    assert!(key
        .material()
        .windows(composed.len())
        .any(|window| window == composed.as_bytes()));
    // Revision field (8-byte length + 4 bytes), five length-prefixed text fields.
    assert_eq!(
        key.material().len(),
        12 + 5 * 8
            + module.name.len()
            + composed.len()
            + OPTIONS.len()
            + TARGET.len()
            + COMPILER.len()
    );
    assert!(key.material().len() > composed.len());
    assert_eq!(
        key,
        module_artifact_key(module, OPTIONS, TARGET, COMPILER),
        "the key is deterministic"
    );

    // A different compiler identity or module is a different artifact. Keys are
    // compared as values so a failure does not print two whole sources.
    for other in [
        module_artifact_key(module, "-O0", TARGET, COMPILER),
        module_artifact_key(module, OPTIONS, "sm_90:cubin", COMPILER),
        module_artifact_key(module, OPTIONS, "sm_80:ptx", COMPILER),
        module_artifact_key(module, OPTIONS, TARGET, "nvrtc 12.0"),
        module_key(Entry::Add),
    ] {
        assert!(key != other);
    }
    // Entries of one module share the module artifact.
    assert_eq!(key, module_key(Entry::ContiguousToView));
}

#[test]
fn concrete_layout_values_select_one_fast_symbol() {
    // Compact, strided, offset and reversed source layouts of one rank, with two
    // different extent products and allocations.
    let compact = Layout::compact(&[2, 3]).unwrap();
    let wider = Layout::compact(&[3, 4]).unwrap();
    let strided = Layout::new(&[2, 3], &[4, 1], 7).unwrap();
    let reversed = Layout::new(&[2, 3], &[-1, 2], 5).unwrap();
    for (src, src_len) in [(compact, 6), (wider, 12), (strided, 64), (reversed, 64)] {
        let launch = plan_materialize_strided(DType::F64, &src, src_len).unwrap();
        assert_eq!(launch.variant, RankVariant::Fast);
        assert_eq!(
            symbol(Entry::MaterializeStrided, launch.variant),
            Some(Entry::MaterializeStrided.name())
        );
    }

    // Two algorithm configurations, different extents and offsets.
    let small =
        plan_tiled_transpose(DType::F64, TransposeConfig::DEFAULT, 0, 6, 2, 3, 1, 8, 8).unwrap();
    let wide = plan_tiled_transpose(
        DType::F64,
        TransposeConfig::new(32, 16, 0, 4).unwrap(),
        11,
        24,
        4,
        6,
        1,
        64,
        64,
    )
    .unwrap();
    assert_eq!(small.variant, wide.variant);
    assert_eq!(
        symbol(Entry::TiledTranspose, wide.variant),
        Some(Entry::TiledTranspose.name())
    );

    // The dtype is a runtime tag of the one `Add` symbol.
    let f32 = plan_elementwise(Entry::Add, DType::F32, 8).unwrap();
    let f64 = plan_elementwise(Entry::Add, DType::F64, 4096).unwrap();
    assert_eq!(f32.variant, f64.variant);
    assert_eq!(
        symbol(Entry::Add, f32.variant),
        symbol(Entry::Add, f64.variant)
    );

    // Axis-map values are runtime: both permutations use the same `broadcast_in_dim`.
    let out = Layout::compact(&[4, 5]).unwrap();
    let identity = Layout::compact(&[4, 5]).unwrap();
    let swapped = Layout::new(&[5, 4], &[1, 5], 0).unwrap();
    let first = plan_broadcast_in_dim(
        DType::F64,
        &out,
        out.element_count().unwrap(),
        &identity,
        identity.element_count().unwrap(),
        &[0, 1],
    )
    .unwrap();
    let second = plan_broadcast_in_dim(
        DType::F64,
        &out,
        out.element_count().unwrap(),
        &swapped,
        swapped.element_count().unwrap(),
        &[1, 0],
    )
    .unwrap();
    assert_eq!(first.variant, second.variant);
    assert_eq!(
        symbol(Entry::BroadcastInDim, first.variant),
        symbol(Entry::BroadcastInDim, second.variant)
    );
}

#[test]
fn the_rank_class_is_the_boundary_not_the_concrete_rank() {
    let rank_two = Layout::compact(&[2, 3]).unwrap();
    let rank_five = Layout::compact(&[1, 2, 1, 2, 3]).unwrap();
    let at_cap = WideLayout::compact(vec![2; MAX_RANK]).unwrap();
    let above_cap = WideLayout::compact(vec![2; MAX_RANK + 1]).unwrap();

    let two = plan_materialize_strided(DType::F64, &rank_two, 6).unwrap();
    let five = plan_materialize_strided(DType::F64, &rank_five, 12).unwrap();
    let cap = plan_materialize_strided(DType::F64, &at_cap, 1 << MAX_RANK).unwrap();
    let above = plan_materialize_strided(DType::F64, &above_cap, 1 << (MAX_RANK + 1)).unwrap();

    assert_eq!(two.variant, five.variant);
    assert_eq!(two.variant, cap.variant);
    assert_eq!(cap.variant, RankVariant::Fast);
    assert_eq!(above.variant, RankVariant::General);

    let fast = symbol(Entry::MaterializeStrided, two.variant).unwrap();
    let general = symbol(Entry::MaterializeStrided, above.variant).unwrap();
    assert_eq!(fast, Entry::MaterializeStrided.name());
    assert_eq!(general, Entry::MaterializeStrided.general().unwrap().name());
    assert_ne!(fast, general);

    // A map length alone selects the general class.
    assert_eq!(RankVariant::select(&[], &[MAX_RANK]), RankVariant::Fast);
    assert_eq!(
        RankVariant::select(&[], &[MAX_RANK + 1]),
        RankVariant::General
    );
    assert_eq!(RankVariant::select(&[], &[]), RankVariant::Fast);
}

#[test]
fn entries_of_one_module_share_the_artifact_and_differ_in_the_prepared_key() {
    let move_strided = module_of(Entry::MaterializeStrided);
    let to_view = module_of(Entry::ContiguousToView);
    assert_eq!(move_strided.name, to_view.name);

    let strided = prepared_entry_key(
        Entry::MaterializeStrided,
        RankVariant::Fast,
        OPTIONS,
        TARGET,
        COMPILER,
    )
    .unwrap();
    let view = prepared_entry_key(
        Entry::ContiguousToView,
        RankVariant::Fast,
        OPTIONS,
        TARGET,
        COMPILER,
    )
    .unwrap();
    assert_eq!(strided.artifact(), view.artifact());
    assert_eq!(strided.symbol(), Entry::MaterializeStrided.name());
    assert_eq!(view.symbol(), Entry::ContiguousToView.name());
    assert!(strided != view);

    // The two rank classes share the compiled module and differ in the symbol.
    let general = prepared_entry_key(
        Entry::MaterializeStrided,
        RankVariant::General,
        OPTIONS,
        TARGET,
        COMPILER,
    )
    .unwrap();
    assert_eq!(strided.artifact(), general.artifact());
    assert_eq!(
        general.symbol(),
        Entry::MaterializeStrided.general().unwrap().name()
    );
    assert!(strided != general);

    // A compiler change moves the artifact, and with it the prepared key.
    let other = prepared_entry_key(
        Entry::MaterializeStrided,
        RankVariant::Fast,
        OPTIONS,
        TARGET,
        "nvrtc 12.0",
    )
    .unwrap();
    assert!(strided.artifact() != other.artifact());
    assert!(strided != other);

    // An entry without a general twin has no general prepared entry.
    assert_eq!(
        prepared_entry_key(Entry::Add, RankVariant::General, OPTIONS, TARGET, COMPILER),
        None
    );
}
