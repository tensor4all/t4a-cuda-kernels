//! Host-side validation, planning and manifest consistency. Needs no CUDA.

use t4a_cuda_kernels::{
    bytes, pack_gather_plan, pack_scatter_plan, plan_broadcast_in_dim, plan_concatenate_copy,
    plan_contiguous_to_view, plan_copy_exact, plan_elementwise, plan_fill_zero,
    plan_fill_zero_view, plan_materialize_strided, plan_strided_to_strided, plan_tiled_transpose,
    CAxisValuesAny, CLayout, CTransposeConfig, DType, Entry, Error, GeneralEntry, Launch, Layout,
    RankVariant, TransposeConfig, WideLayout, ABI_REVISION, DEFAULT_SHARED_BYTES, FLAT_BLOCK,
    MAX_RANK,
};

#[test]
fn abi_revision_matches_the_c_header() {
    let header = include_str!("../cuda/include/t4a/abi.cuh");
    let declared = header
        .lines()
        .find(|line| line.starts_with("#define T4A_CUDA_ABI_REVISION "))
        .expect("the header declares the ABI revision")
        .rsplit(' ')
        .next()
        .expect("a numeric revision");
    assert_eq!(
        declared.trim().parse::<u32>().unwrap(),
        ABI_REVISION,
        "the C header and the Rust crate must declare the same revision"
    );
}

#[test]
fn max_rank_matches_the_c_header() {
    let header = include_str!("../cuda/include/t4a/abi.cuh");
    let declared = header
        .lines()
        .find(|line| line.starts_with("#define T4A_CUDA_MAX_RANK "))
        .expect("the header declares the rank cap")
        .rsplit(' ')
        .next()
        .expect("a numeric cap");
    assert_eq!(declared.trim().parse::<usize>().unwrap(), MAX_RANK);
}

#[test]
fn abi_revision_is_documented() {
    let abi = include_str!("../docs/abi/c-kernel-abi.md");
    assert!(abi.contains(&format!("revision {ABI_REVISION}")) || abi.contains("Revision"));
    assert!(abi.contains(&format!("T4A_CUDA_ABI_REVISION == {ABI_REVISION}")));
}

#[test]
fn layout_rejects_bad_inputs() {
    assert_eq!(
        Layout::new(&[1; 26], &[1; 26], 0),
        Err(Error::RankOutOfRange)
    );
    assert_eq!(Layout::new(&[1, 2], &[1], 0), Err(Error::RankLength));
    assert_eq!(Layout::new(&[-1], &[1], 0), Err(Error::NegativeExtent));
}

#[test]
fn rank_zero_is_a_scalar_view() {
    let layout = Layout::new(&[], &[], 7).unwrap();
    assert_eq!(layout.rank(), 0);
    assert_eq!(layout.element_count().unwrap(), 1);
    assert_eq!(layout.min_reachable_offset().unwrap(), 7);
    assert_eq!(layout.max_reachable_offset().unwrap(), 7);
    assert!(layout.rejects_broadcast_axis());
    let launch = plan_fill_zero_view(DType::F64, &layout, 8).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
}

#[test]
fn compact_layout_has_axis_zero_fastest() {
    let layout = Layout::compact(&[2, 3, 4]).unwrap();
    assert_eq!(layout.strides(), &[1, 2, 6]);
    assert_eq!(layout.element_count().unwrap(), 24);
    assert_eq!(layout.max_reachable_offset().unwrap(), 23);
}

#[test]
fn negative_strides_report_the_reachable_span() {
    let layout = Layout::new(&[3], &[-2], 4).unwrap();
    assert_eq!(layout.min_reachable_offset().unwrap(), 0);
    assert_eq!(layout.max_reachable_offset().unwrap(), 4);
    // A three-element reversed view at offset 2 spans [0, 2].
    let reversed = Layout::new(&[3], &[-1], 2).unwrap();
    assert_eq!(reversed.min_reachable_offset().unwrap(), 0);
    assert_eq!(reversed.max_reachable_offset().unwrap(), 2);
}

#[test]
fn extent_product_overflow_is_rejected() {
    let layout = Layout::new(&[i64::MAX, 2], &[1, 1], 0).unwrap();
    assert_eq!(layout.element_count(), Err(Error::Overflow));
    assert_eq!(Layout::compact(&[i64::MAX, 2]), Err(Error::Overflow));
}

#[test]
fn broadcast_axis_is_not_a_destination() {
    let broadcast = Layout::new(&[3, 4], &[1, 0], 0).unwrap();
    assert!(!broadcast.rejects_broadcast_axis());
    assert_eq!(
        plan_contiguous_to_view(DType::F32, &broadcast, 12),
        Err(Error::BroadcastDestination)
    );
    // A broadcast read is fine.
    assert!(plan_materialize_strided(DType::F32, &broadcast, 12).is_ok());
}

#[test]
fn fill_zero_plans_one_block_per_256_elements() {
    assert_eq!(plan_fill_zero(DType::F32, 0).unwrap(), Launch::EMPTY);
    assert_eq!(plan_fill_zero(DType::F32, 1).unwrap().grid, [1, 1, 1]);
    assert_eq!(plan_fill_zero(DType::F32, 256).unwrap().grid, [1, 1, 1]);
    assert_eq!(plan_fill_zero(DType::F32, 257).unwrap().grid, [2, 1, 1]);
    let launch = plan_fill_zero(DType::F32, 1_000_000).unwrap();
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert_eq!(u64::from(launch.grid[0]), 1_000_000u64.div_ceil(256));
    assert_eq!(plan_fill_zero(DType::F32, -1), Err(Error::NegativeCount));
}

#[test]
fn flat_plan_rejects_negative_and_oversized_counts() {
    let too_many = i64::from(i32::MAX) * i64::from(FLAT_BLOCK) + 1;
    assert_eq!(
        plan_fill_zero(DType::F32, too_many),
        Err(Error::LaunchLimit)
    );
}

#[test]
fn view_entries_derive_the_count_from_the_extents() {
    // Three logical elements, spaced by two, inside a five-element allocation.
    let layout = Layout::new(&[3], &[2], 0).unwrap();
    let launch = plan_fill_zero_view(DType::F32, &layout, 5).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    let launch = plan_materialize_strided(DType::F32, &layout, 5).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
}

#[test]
fn view_entries_reject_out_of_span_layouts() {
    // Three elements spaced by two reach element 4, past a four-element span.
    let layout = Layout::new(&[3], &[2], 0).unwrap();
    assert_eq!(
        plan_fill_zero_view(DType::F32, &layout, 4),
        Err(Error::OffsetOutOfSpan)
    );
    let sparse = Layout::new(&[3], &[3], 0).unwrap();
    let compact = Layout::new(&[3], &[1], 0).unwrap();
    assert_eq!(
        plan_strided_to_strided(DType::F32, &compact, 3, &sparse, 3),
        Err(Error::OffsetOutOfSpan)
    );
    // A negative reachable offset is out of span too.
    let negative = Layout::new(&[3], &[-1], 1).unwrap();
    assert_eq!(
        plan_contiguous_to_view(DType::F32, &negative, 3),
        Err(Error::OffsetOutOfSpan)
    );
    // A destination that repeats an address is a data race even when every
    // write stores the same value, so a broadcast destination is rejected.
    let broadcast = Layout::new(&[3], &[0], 0).unwrap();
    assert_eq!(
        plan_fill_zero_view(DType::F32, &broadcast, 1),
        Err(Error::BroadcastDestination)
    );
    // The destination side is checked as well.
    assert_eq!(
        plan_strided_to_strided(DType::F32, &compact, 3, &sparse, 6),
        Err(Error::OffsetOutOfSpan)
    );
}

#[test]
fn strided_to_strided_requires_equal_extents() {
    let src = Layout::compact(&[2, 2]).unwrap();
    let dst = Layout::compact(&[4]).unwrap();
    assert_eq!(
        plan_strided_to_strided(DType::F32, &src, 4, &dst, 4),
        Err(Error::CountMismatch)
    );
}

#[test]
fn binary_entries_follow_the_dtype_matrix() {
    assert_eq!(
        plan_elementwise(Entry::Add, DType::Bool, 4),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_elementwise(Entry::Div, DType::I32, 4),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_elementwise(Entry::Div, DType::C64, 4),
        Err(Error::UnsupportedDType)
    );
    for dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        assert!(plan_elementwise(Entry::Add, dtype, 4).is_ok());
        assert!(plan_elementwise(Entry::Mul, dtype, 4).is_ok());
    }
    assert!(plan_elementwise(Entry::Sub, DType::C32, 4).is_ok());
    assert_eq!(
        plan_elementwise(Entry::TiledTranspose, DType::F32, 4),
        Err(Error::NotElementwise)
    );
    assert_eq!(plan_copy_exact(DType::Bool, 0).unwrap(), Launch::EMPTY);
}

#[test]
fn transpose_configuration_range() {
    assert!(TransposeConfig::new(12, 8, 1, 1).is_err());
    assert!(TransposeConfig::new(16, 3, 1, 1).is_err());
    assert!(TransposeConfig::new(16, 8, 2, 1).is_err());
    assert!(TransposeConfig::new(16, 8, 1, 8).is_err());
    assert!(TransposeConfig::new(8, 16, 0, 4).is_ok());
    assert_eq!(TransposeConfig::DEFAULT.tile(), 16);
}

#[test]
fn transpose_plans_grid_shared_memory_and_batches() {
    let config = TransposeConfig::DEFAULT;
    let span = 512 * 1024 * 3;
    let launch =
        plan_tiled_transpose(DType::F64, config, 0, 512 * 1024, 512, 1024, 3, span, span).unwrap();
    assert_eq!(launch.grid, [32, 64, 3]);
    assert_eq!(launch.block, [16, 8, 1]);
    assert_eq!(launch.shared_bytes, 16 * 17 * 8);

    // Vector width splits the x block.
    let wide = TransposeConfig::new(16, 8, 1, 2).unwrap();
    let span = 512 * 1024;
    let launch =
        plan_tiled_transpose(DType::F32, wide, 0, 512 * 1024, 512, 1024, 1, span, span).unwrap();
    assert_eq!(launch.block, [8, 8, 1]);

    // Ragged extents round up.
    let launch = plan_tiled_transpose(DType::F32, config, 0, 5 * 7, 5, 7, 1, 35, 35).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
}

#[test]
fn transpose_rejects_bad_batches_and_limits() {
    let config = TransposeConfig::DEFAULT;
    // batch_stride must be the matrix product.
    assert_eq!(
        plan_tiled_transpose(DType::F32, config, 0, 5, 2, 3, 1, 6, 6),
        Err(Error::InvalidTransposeConfig)
    );
    assert_eq!(
        plan_tiled_transpose(DType::F32, config, -1, 6, 2, 3, 1, 6, 6),
        Err(Error::NegativeCount)
    );
    // The source span must include every batch.
    assert_eq!(
        plan_tiled_transpose(DType::F32, config, 1, 6, 2, 3, 1, 6, 6),
        Err(Error::OffsetOutOfSpan)
    );
    // grid.y is capped at 65535, while grid.x may use the full 2^31-1 range.
    let wide_rows = 65_535 * 16 + 1;
    assert_eq!(
        plan_tiled_transpose(
            DType::F32,
            config,
            0,
            wide_rows,
            1,
            wide_rows,
            1,
            wide_rows,
            wide_rows
        ),
        Err(Error::LaunchLimit)
    );
    let long_columns = 65_535 * 16 + 1;
    let plan = plan_tiled_transpose(
        DType::F32,
        config,
        0,
        long_columns,
        long_columns,
        1,
        1,
        long_columns,
        long_columns,
    )
    .unwrap();
    assert_eq!(plan.grid, [65_536, 1, 1]);
    // A zero extent plans no launch, but keeps the configuration's block.
    let empty = plan_tiled_transpose(DType::F32, config, 0, 0, 0, 8, 4, 0, 0).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.block, [16, 8, 1]);
    // Complex64 with the largest tile still fits the shared-memory budget.
    let big = TransposeConfig::new(32, 8, 1, 1).unwrap();
    assert!(big.shared_bytes(DType::C64.size()).unwrap() <= DEFAULT_SHARED_BYTES);
}

#[test]
fn byte_lengths_are_checked() {
    assert_eq!(bytes(DType::C64, 3).unwrap(), 48);
    assert_eq!(bytes(DType::Bool, 0).unwrap(), 0);
    assert_eq!(bytes(DType::F32, -1), Err(Error::NegativeCount));
    assert_eq!(bytes(DType::C64, i64::MAX), Err(Error::Overflow));
}

#[test]
fn c_layout_mirror_round_trips() {
    let layout = Layout::new(&[2, 3], &[1, 2], 4).unwrap();
    let mirror = CLayout::new(&layout);
    assert_eq!(mirror.rank, 2);
    assert_eq!(mirror.reserved, 0);
    assert_eq!(mirror.offset, 4);
    assert_eq!(&mirror.extents[..3], &[2, 3, 0]);
    assert_eq!(&mirror.strides[..3], &[1, 2, 0]);
    assert_eq!(std::mem::size_of::<CLayout>(), 416);
    assert_eq!(std::mem::size_of::<CTransposeConfig>(), 16);
    let config = TransposeConfig::DEFAULT;
    let c_config: CTransposeConfig = config.into();
    assert_eq!(c_config.tile, 16);
    assert_eq!(c_config.vector_width, 1);
}

#[test]
fn entry_names_are_unique_and_exported_by_the_sources() {
    let sources = concat!(
        include_str!("../cuda/src/movement.cu"),
        include_str!("../cuda/src/arithmetic.cu"),
        include_str!("../cuda/src/diagonal.cu"),
        include_str!("../cuda/src/window.cu"),
        include_str!("../cuda/src/validation.cu"),
        include_str!("../cuda/src/reduce.cu"),
        include_str!("../cuda/src/gather_scatter.cu"),
        include_str!("../cuda/src/convert.cu"),
        include_str!("../cuda/src/elementwise.cu"),
        include_str!("../cuda/src/linalg_aux.cu"),
        include_str!("../cuda/src/rrqr.cu"),
        include_str!("../cuda/src/softmax.cu"),
        include_str!("../cuda/src/norm.cu")
    );
    // A declaration may carry a `__launch_bounds__` register cap between the
    // return type and the entry name (`t4a_cuda_tiled_transpose` does, to keep its
    // common tile configuration at the 32-register occupancy point). Drop the
    // attribute so this check still sees exactly one plain declaration per entry.
    let sources = {
        let mut text = sources.to_string();
        while let Some(start) = text.find("__launch_bounds__(") {
            let end = start + text[start..].find(')').expect("unterminated launch_bounds") + 1;
            text.replace_range(start..end, "");
            text = text.replace("void  ", "void ");
        }
        text
    };
    for (index, entry) in Entry::ALL.iter().enumerate() {
        let name = entry.name();
        assert!(name.starts_with("t4a_cuda_"), "{name}");
        assert!(
            Entry::ALL
                .iter()
                .skip(index + 1)
                .all(|other| other.name() != name),
            "duplicate {name}"
        );
        let declaration = format!("extern \"C\" __global__ void {name}(");
        assert!(sources.contains(&declaration), "{name} is not exported");
    }
    // Revision 9 adds one general-path twin per rank-walking entry; it is a
    // separate symbol, so `Entry::ALL` plus `GeneralEntry::ALL` must still be
    // exactly the exported set.
    for (index, entry) in GeneralEntry::ALL.iter().enumerate() {
        let name = entry.name();
        assert!(name.starts_with("t4a_cuda_"), "{name}");
        assert!(name.ends_with("_any"), "{name}");
        assert!(
            GeneralEntry::ALL
                .iter()
                .skip(index + 1)
                .all(|other| other.name() != name),
            "duplicate {name}"
        );
        let declaration = format!("extern \"C\" __global__ void {name}(");
        assert!(sources.contains(&declaration), "{name} is not exported");
        // The twin mirrors a fast entry and inherits its dtype matrix.
        assert_eq!(
            entry.supports(DType::F32),
            entry.fast().supports(DType::F32)
        );
        assert!(entry.supports(entry.fast().supported_dtypes()[0]));
        assert!(Entry::ALL.iter().all(|fast| fast.name() != name));
    }
    for entry in Entry::ALL {
        if entry.general().is_some() {
            continue;
        }
        // A flat entry walks no rank, so it must not have a twin.
        assert!(!sources.contains(&format!("void {}_any(", entry.name())));
    }
    // Nothing else is exported: the source declares exactly these entries.
    assert_eq!(
        sources.matches("extern \"C\" __global__ void ").count(),
        Entry::ALL.len() + GeneralEntry::ALL.len()
    );
}

#[test]
fn entry_dtype_matrix_matches_the_abi_document() {
    let abi = include_str!("../docs/abi/c-kernel-abi.md");
    for entry in Entry::ALL {
        assert!(
            abi.contains(&format!("`{}`", entry.name())),
            "{}",
            entry.name()
        );
    }
    assert_eq!(Entry::Div.supported_dtypes(), &[DType::F32, DType::F64]);
    assert_eq!(
        Entry::ValidateRealCast.supported_dtypes(),
        &[DType::F32, DType::F64]
    );
    assert_eq!(Entry::Pad.supported_dtypes(), &DType::ALL);
    assert_eq!(Entry::Add.supported_dtypes().len(), 6);
    assert_eq!(Entry::FillZero.supported_dtypes(), &DType::ALL);
    assert_eq!(MAX_RANK, 25);
    assert!((0..7).all(|tag| DType::from_tag(tag).map(DType::tag) == Some(tag)));
    assert_eq!(DType::from_tag(7), None);
}

#[test]
fn empty_views_need_no_span() {
    // A zero extent addresses nothing, so a leading zero axis must not be
    // rejected by the reachability check.
    let layout = Layout::new(&[0, 3], &[1, 1], 0).unwrap();
    assert!(plan_fill_zero_view(DType::F32, &layout, 0)
        .unwrap()
        .is_empty());
    assert!(plan_materialize_strided(DType::F32, &layout, 0)
        .unwrap()
        .is_empty());
    assert!(plan_contiguous_to_view(DType::F32, &layout, 0)
        .unwrap()
        .is_empty());
}

#[test]
fn offsets_must_fit_a_64_bit_byte_address() {
    // A single element offset that is representable as an element count but not
    // as `offset * element_size` bytes would overflow device address arithmetic.
    let offset = i64::MAX / 16 + 1;
    let layout = Layout::new(&[1], &[1], offset).unwrap();
    let allocation = offset + 1;
    assert_eq!(
        plan_fill_zero_view(DType::C64, &layout, allocation),
        Err(Error::Overflow)
    );
    // The same element offset is fine for a four-byte element.
    assert!(plan_fill_zero_view(DType::F32, &layout, allocation).is_ok());
}

// --- revision 2: diagonal, windowing and validation ------------------------

use t4a_cuda_kernels::{
    plan_dynamic_slice, plan_embed_diagonal_copy, plan_extract_diagonal,
    plan_extract_invalid_float_index, plan_extract_invalid_real_cast, plan_init_validation,
    plan_pad, plan_slice, plan_tril, plan_triu, plan_validate_float_indices,
    plan_validate_real_cast, CAxisValues,
};

#[test]
fn extract_diagonal_derives_the_output_layout() {
    let input = Layout::compact(&[2, 3, 4]).unwrap();
    // axes (0, 2): remove axis 2, diagonal length min(2, 4) = 2 at axis 0.
    let output = Layout::compact(&[2, 3]).unwrap();
    assert!(plan_extract_diagonal(DType::F32, &input, 24, &output, 6, 0, 2).is_ok());
    // The diagonal output position is derived, so a different supplied shape is
    // refused instead of reinterpreted.
    let wrong = Layout::compact(&[3, 2]).unwrap();
    assert_eq!(
        plan_extract_diagonal(DType::F32, &input, 24, &wrong, 6, 0, 2),
        Err(Error::ShapeMismatch)
    );
    // axes (2, 0) put the diagonal at output position 1: extents [3, 2].
    let output = Layout::compact(&[3, 2]).unwrap();
    assert!(plan_extract_diagonal(DType::F32, &input, 24, &output, 6, 2, 0).is_ok());
    assert_eq!(
        plan_extract_diagonal(DType::F32, &input, 24, &output, 6, 0, 0),
        Err(Error::DuplicateAxis)
    );
    assert_eq!(
        plan_extract_diagonal(DType::F32, &input, 24, &output, 6, 0, 3),
        Err(Error::InvalidAxis)
    );
    let strided_out = Layout::new(&[2, 3], &[1, 4], 0).unwrap();
    assert_eq!(
        plan_extract_diagonal(DType::F32, &input, 24, &strided_out, 12, 0, 2),
        Err(Error::NotCompact)
    );
}

#[test]
fn embed_diagonal_allows_an_insertion_position_at_the_end() {
    let input = Layout::compact(&[2, 3]).unwrap();
    let output = Layout::compact(&[2, 3, 3]).unwrap();
    // axis_a = 1 (input), axis_b = 2 (insertion at the end), equal axes allowed.
    assert!(plan_embed_diagonal_copy(DType::F32, &input, 6, &output, 18, 1, 2).is_ok());
    assert!(plan_embed_diagonal_copy(DType::F32, &input, 6, &output, 18, 1, 3).is_err());
    let same = Layout::compact(&[2, 3, 3]).unwrap();
    assert!(plan_embed_diagonal_copy(DType::F32, &input, 6, &same, 18, 1, 1).is_ok());
    let strided_in = Layout::new(&[2, 3], &[1, 4], 0).unwrap();
    assert_eq!(
        plan_embed_diagonal_copy(DType::F32, &strided_in, 12, &output, 18, 1, 2),
        Err(Error::NotCompact)
    );
    let wrong = Layout::compact(&[2, 3]).unwrap();
    assert_eq!(
        plan_embed_diagonal_copy(DType::F32, &input, 6, &wrong, 6, 1, 2),
        Err(Error::ShapeMismatch)
    );
    // A destination that repeats an address is a data race.
    let broadcast_out = Layout::new(&[2, 3, 3], &[0, 0, 0], 0).unwrap();
    assert_eq!(
        plan_embed_diagonal_copy(DType::F32, &input, 6, &broadcast_out, 1, 1, 2),
        Err(Error::BroadcastDestination)
    );
}

#[test]
fn triangular_plans_accept_batches_and_extreme_offsets() {
    assert_eq!(plan_tril(DType::F32, 3, 4, 12).unwrap().grid, [1, 1, 1]);
    // Three 3x4 matrices: the mask repeats per batch.
    assert!(plan_tril(DType::F32, 3, 4, 36).is_ok());
    assert_eq!(plan_tril(DType::F32, 3, 4, 13), Err(Error::ShapeMismatch));
    assert!(plan_tril(DType::F32, 0, 4, 0).is_ok());
    assert_eq!(plan_triu(DType::F32, 2, 2, -1), Err(Error::NegativeCount));
    assert!(plan_triu(DType::C64, 2, 2, 4).is_ok());
}

#[test]
fn slice_requires_the_reachable_count() {
    let input = Layout::compact(&[10, 4]).unwrap();
    let output = Layout::compact(&[5, 2]).unwrap();
    // starts (0, 0), steps (2, 2): ceil(10/2) = 5 and ceil(4/2) = 2.
    assert!(plan_slice(DType::F32, &output, 10, &input, 40, &[0, 0], &[2, 2]).is_ok());
    assert_eq!(
        plan_slice(DType::F32, &output, 10, &input, 40, &[0, 0], &[0, 2]),
        Err(Error::InvalidStep)
    );
    assert_eq!(
        plan_slice(DType::F32, &output, 10, &input, 40, &[11, 0], &[2, 2]),
        Err(Error::OffsetOutOfSpan)
    );
    // A shorter output is the caller's slice limit and stays valid.
    let shorter = Layout::compact(&[4, 2]).unwrap();
    assert!(plan_slice(DType::F32, &shorter, 8, &input, 40, &[0, 0], &[2, 2]).is_ok());
    // Longer than the reachable count is not.
    let wrong_output = Layout::compact(&[6, 2]).unwrap();
    assert_eq!(
        plan_slice(DType::F32, &wrong_output, 12, &input, 40, &[0, 0], &[2, 2]),
        Err(Error::ShapeMismatch)
    );
    let strided_out = Layout::new(&[5, 2], &[1, 7], 0).unwrap();
    assert_eq!(
        plan_slice(DType::F32, &strided_out, 20, &input, 40, &[0, 0], &[2, 2]),
        Err(Error::NotCompact)
    );
}

#[test]
fn dynamic_slice_checks_windows_and_index_dtype() {
    let input = Layout::compact(&[10, 4]).unwrap();
    let output = Layout::compact(&[3, 4]).unwrap();
    assert!(plan_dynamic_slice(DType::F32, DType::I64, &output, 12, &input, 40, 2).is_ok());
    assert!(plan_dynamic_slice(DType::F32, DType::F64, &output, 12, &input, 40, 2).is_ok());
    assert_eq!(
        plan_dynamic_slice(DType::F32, DType::Bool, &output, 12, &input, 40, 2),
        Err(Error::UnsupportedDType)
    );
    let too_wide = Layout::compact(&[11, 4]).unwrap();
    assert_eq!(
        plan_dynamic_slice(DType::F32, DType::I64, &too_wide, 44, &input, 40, 2),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_dynamic_slice(DType::F32, DType::I64, &output, 12, &input, 40, 3),
        Err(Error::RankLength)
    );
}

#[test]
fn pad_derives_the_padded_extents() {
    let input = Layout::compact(&[3, 4]).unwrap();
    // low (1, 0), high (2, 1), interior (0, 1): [3 + 0 + 3, 4 + 1 + 4] with
    // interior spacing 2 giving (4-1)*2 + 1 = 7.
    let output = Layout::compact(&[6, 8]).unwrap();
    assert!(plan_pad(
        DType::F32,
        &output,
        48,
        &input,
        12,
        &[1, 0],
        &[2, 1],
        &[0, 1]
    )
    .is_ok());
    assert_eq!(
        plan_pad(
            DType::F32,
            &output,
            48,
            &input,
            12,
            &[1, 0],
            &[2, 1],
            &[0, -1]
        ),
        Err(Error::InvalidPadding)
    );
    let wrong = Layout::compact(&[6, 7]).unwrap();
    assert_eq!(
        plan_pad(
            DType::F32,
            &wrong,
            42,
            &input,
            12,
            &[1, 0],
            &[2, 1],
            &[0, 1]
        ),
        Err(Error::ShapeMismatch)
    );
    // A negative edge low is allowed and reduces the output extent.
    let negative = Layout::compact(&[2, 4]).unwrap();
    assert!(plan_pad(
        DType::F32,
        &negative,
        8,
        &input,
        12,
        &[-1, 0],
        &[0, 0],
        &[0, 0]
    )
    .is_ok());
    // An empty input axis pads from zero.
    let empty = Layout::compact(&[0]).unwrap();
    let padded = Layout::compact(&[2]).unwrap();
    assert!(plan_pad(DType::F32, &padded, 2, &empty, 0, &[1], &[1], &[5]).is_ok());
}

#[test]
fn validation_plans_cap_the_domain_and_check_stride() {
    assert_eq!(plan_init_validation(DType::F32).unwrap().block, [1, 1, 1]);
    assert_eq!(
        plan_init_validation(DType::I32),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_validate_float_indices(DType::F64, i64::from(u32::MAX) + 1),
        Err(Error::DomainTooLarge)
    );
    assert!(plan_validate_float_indices(DType::F64, i64::from(u32::MAX)).is_ok());
    assert_eq!(
        plan_validate_float_indices(DType::I32, 4),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_extract_invalid_float_index(DType::F32).unwrap().block,
        [1, 1, 1]
    );
    assert_eq!(
        plan_validate_real_cast(DType::F32, 8, 0),
        Err(Error::InvalidStride)
    );
    // Sampling every second element halves the launch domain.
    let launch = plan_validate_real_cast(DType::F32, 1_000, 2).unwrap();
    assert_eq!(u64::from(launch.grid[0]), 500u64.div_ceil(256));
    // The cap applies to the sample count, so a buffer twice the cap is fine at
    // stride 2 while one sample more than the cap is not.
    assert!(plan_validate_real_cast(DType::F32, 2 * i64::from(u32::MAX), 2).is_ok());
    assert_eq!(
        plan_validate_real_cast(DType::F32, 2 * i64::from(u32::MAX) + 1, 2),
        Err(Error::DomainTooLarge)
    );
    // A tiny buffer with a huge stride is a legal one-sample plan.
    assert!(plan_validate_real_cast(DType::F64, 3, i64::MAX).is_ok());
    assert_eq!(
        plan_extract_invalid_real_cast(DType::F64).unwrap().grid,
        [1, 1, 1]
    );
}

#[test]
fn c_axis_values_mirror_layout() {
    let mirror = CAxisValues::new(&[1, -2, 3]).unwrap();
    assert_eq!(mirror.rank, 3);
    assert_eq!(&mirror.values[..4], &[1, -2, 3, 0]);
    assert_eq!(std::mem::size_of::<CAxisValues>(), 208);
    assert_eq!(CAxisValues::new(&[0; 26]), Err(Error::RankOutOfRange));
}

// --- revision 3: reductions -------------------------------------------------

use t4a_cuda_kernels::{
    plan_reduce, plan_reduce_partials, plan_reduction, reduction_partials_layout, split_policy,
    ReduceOp, ReduceStrategy, ReductionPlan, Split, MAX_SPLITS,
};

fn reduced_layouts(extents: &[i64], axis: usize) -> (Layout, Layout) {
    let input = Layout::compact(extents).unwrap();
    let mut out_extents = extents.to_vec();
    out_extents[axis] = 1;
    (input, Layout::compact(&out_extents).unwrap())
}

#[test]
fn split_policy_matches_the_baseline() {
    // min_chunk = plane_width * 8 = 256 at width 32.
    assert_eq!(split_policy(255, 32), Ok(None));
    assert_eq!(split_policy(256, 32), Ok(None));
    assert_eq!(
        split_policy(512, 32),
        Ok(Some(Split {
            splits: 2,
            chunk_len: 256
        }))
    );
    assert_eq!(
        split_policy(513, 32),
        Ok(Some(Split {
            splits: 2,
            chunk_len: 256
        }))
    );
    assert_eq!(
        split_policy(1000, 32),
        Ok(Some(Split {
            splits: 3,
            chunk_len: 333
        }))
    );
    // 33 chunks: the combine pass is a plane reduction again.
    assert_eq!(
        split_policy(8448, 32),
        Ok(Some(Split {
            splits: 33,
            chunk_len: 256
        }))
    );
    // 1e7 elements: capped at 4096 chunks, floor chunk length.
    let capped = split_policy(10_000_000, 32).unwrap().unwrap();
    assert_eq!(capped.splits, MAX_SPLITS);
    assert_eq!(capped.chunk_len, 10_000_000 / MAX_SPLITS);
    // Narrower planes split later.
    assert_eq!(
        split_policy(256, 16),
        Ok(Some(Split {
            splits: 2,
            chunk_len: 128
        }))
    );
    assert_eq!(
        split_policy(255, 8),
        Ok(Some(Split {
            splits: 3,
            chunk_len: 85
        }))
    );
    assert_eq!(split_policy(0, 32), Ok(None));
    assert_eq!(split_policy(512, 0), Err(Error::InvalidPlaneWidth));
}

#[test]
fn strategy_boundary_is_the_plane_width() {
    let (input, output) = reduced_layouts(&[32, 3], 0);
    assert!(plan_reduce(
        DType::F32,
        ReduceOp::Sum,
        ReduceStrategy::Unit,
        &output,
        3,
        &input,
        96,
        0,
        32
    )
    .is_ok());
    // Exactly one plane is a valid plane reduction.
    assert!(plan_reduce(
        DType::F32,
        ReduceOp::Sum,
        ReduceStrategy::Plane,
        &output,
        3,
        &input,
        96,
        0,
        32
    )
    .is_ok());
    // One element short of a plane cannot be a plane reduction.
    let (short_input, short_output) = reduced_layouts(&[31, 3], 0);
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Plane,
            &short_output,
            3,
            &short_input,
            93,
            0,
            32
        ),
        Err(Error::StrategyMismatch)
    );
    let (input, output) = reduced_layouts(&[33, 3], 0);
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Unit,
            &output,
            3,
            &input,
            99,
            0,
            32
        ),
        Err(Error::StrategyMismatch)
    );
    assert!(plan_reduce(
        DType::F32,
        ReduceOp::Sum,
        ReduceStrategy::Plane,
        &output,
        3,
        &input,
        99,
        0,
        32
    )
    .is_ok());
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Plane,
            &output,
            3,
            &input,
            99,
            0,
            24
        ),
        Err(Error::InvalidPlaneWidth)
    );
}

#[test]
fn reduction_geometry_and_shapes() {
    let (input, output) = reduced_layouts(&[4, 64, 2], 1);
    // 4 * 2 = 8 outputs, axis 64 > 32: plane, one block per output.
    let launch = plan_reduce(
        DType::F32,
        ReduceOp::Max,
        ReduceStrategy::Plane,
        &output,
        8,
        &input,
        512,
        1,
        32,
    )
    .unwrap();
    assert_eq!(launch.grid, [8, 1, 1]);
    assert_eq!(launch.block, [32, 1, 1]);

    // A short axis uses one thread per output.
    let (input, output) = reduced_layouts(&[4, 4, 2], 1);
    let launch = plan_reduce(
        DType::F32,
        ReduceOp::Sum,
        ReduceStrategy::Unit,
        &output,
        8,
        &input,
        32,
        1,
        8,
    )
    .unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);

    // Non-keepdims output, mismatched extents and a zero axis are rejected.
    let (input, _output) = reduced_layouts(&[4, 64], 1);
    let not_keepdims = Layout::compact(&[4]).unwrap();
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Plane,
            &not_keepdims,
            4,
            &input,
            256,
            1,
            32
        )
        .map(|_| ()),
        Err(Error::RankLength)
    );
    let (input, _output) = reduced_layouts(&[4, 64], 1);
    let wrong = Layout::compact(&[5, 1]).unwrap();
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Plane,
            &wrong,
            5,
            &input,
            256,
            1,
            32
        ),
        Err(Error::ShapeMismatch)
    );
    let (zero_axis_in, zero_axis_out) = reduced_layouts(&[4, 0], 1);
    assert_eq!(
        plan_reduce(
            DType::F32,
            ReduceOp::Sum,
            ReduceStrategy::Unit,
            &zero_axis_out,
            4,
            &zero_axis_in,
            0,
            1,
            32
        ),
        Err(Error::NegativeCount)
    );
    // An empty output on another axis plans no launch.
    let (input, output) = reduced_layouts(&[0, 64], 1);
    let launch = plan_reduce(
        DType::F32,
        ReduceOp::Sum,
        ReduceStrategy::Plane,
        &output,
        0,
        &input,
        0,
        1,
        32,
    )
    .unwrap();
    assert!(launch.is_empty());
}

#[test]
fn reduction_dtype_gates_follow_the_operation() {
    let (input, output) = reduced_layouts(&[64, 2], 0);
    assert_eq!(
        plan_reduce(
            DType::C64,
            ReduceOp::Max,
            ReduceStrategy::Plane,
            &output,
            2,
            &input,
            128,
            0,
            32
        ),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_reduce(
            DType::I32,
            ReduceOp::SumSquares,
            ReduceStrategy::Plane,
            &output,
            2,
            &input,
            128,
            0,
            32
        ),
        Err(Error::UnsupportedDType)
    );
    assert!(plan_reduce(
        DType::C64,
        ReduceOp::Prod,
        ReduceStrategy::Plane,
        &output,
        2,
        &input,
        128,
        0,
        32
    )
    .is_ok());
    assert_eq!(ReduceOp::SumSquares.combine(), ReduceOp::Sum);
    assert_eq!(ReduceOp::Max.combine(), ReduceOp::Max);
}

#[test]
fn abs_sum_capability_and_geometry() {
    let op = ReduceOp::AbsSum;
    assert!(ReduceOp::ALL.contains(&op));
    assert_eq!(op.tag(), 5);
    assert!(include_str!("../cuda/include/t4a/abi.cuh").contains("T4A_CUDA_REDUCE_ABS_SUM = 5"));
    assert_eq!(op.supported_dtypes(), &[DType::F32, DType::F64]);
    assert_eq!(op.combine(), ReduceOp::Sum);
    for dtype in [DType::F32, DType::F64] {
        for len in [3, 64, 512, 8448] {
            for rank in [2, 26] {
                let mut shape = vec![1; rank];
                shape[..2].copy_from_slice(&[len, 4]);
                let input = WideLayout::compact(shape.clone()).unwrap();
                shape[0] = 1;
                let output = WideLayout::compact(shape).unwrap();
                let plan =
                    |dtype, op| plan_reduction(dtype, op, &output, 4, &input, len * 4, 0, 32);
                assert_eq!(
                    plan(dtype, op).unwrap(),
                    plan(dtype, ReduceOp::Sum).unwrap()
                );
                assert_eq!(plan(DType::C64, op), Err(Error::UnsupportedDType));
            }
        }
    }
}

#[test]
fn abs_sum_cpu_reference() {
    for (values, expected) in [([-1.0_f64, 2.0, -3.0], 6.0), ([-0.0, -4.0, 1.0], 5.0)] {
        assert_eq!(values.into_iter().map(f64::abs).sum::<f64>(), expected);
        assert_eq!(
            values.into_iter().map(|x| (x as f32).abs()).sum::<f32>(),
            expected as f32
        );
    }
    assert_eq!((-0.0_f64).abs().to_bits(), 0);
    assert!((-f64::INFINITY).abs().is_infinite());
    assert!(f64::NAN.abs().is_nan());
}

#[test]
fn reduction_plan_applies_the_auto_policy() {
    // Short axis: one direct pass.
    let (input, output) = reduced_layouts(&[64, 4], 0);
    match plan_reduction(DType::F64, ReduceOp::Sum, &output, 4, &input, 256, 0, 32).unwrap() {
        ReductionPlan::Direct { strategy, launch } => {
            assert_eq!(strategy, ReduceStrategy::Plane);
            assert_eq!(launch.grid, [4, 1, 1]);
        }
        other => panic!("expected a direct plan, got {other:?}"),
    }

    // 512-long axis: two partials chunks, then a direct combine (2 <= 32).
    let (input, output) = reduced_layouts(&[512, 4], 0);
    match plan_reduction(DType::F64, ReduceOp::Sum, &output, 4, &input, 2048, 0, 32).unwrap() {
        ReductionPlan::Split {
            split,
            pass1,
            combine_strategy,
            combine_op,
            pass2,
            ..
        } => {
            assert_eq!(
                split,
                Split {
                    splits: 2,
                    chunk_len: 256
                }
            );
            // Eight (output, split) cubes, four 32-lane planes per block (revision 14).
            assert_eq!(pass1.grid, [2, 1, 1]);
            assert_eq!(pass1.block, [128, 1, 1]);
            assert_eq!(combine_strategy, ReduceStrategy::Unit);
            assert_eq!(combine_op, ReduceOp::Sum);
            assert_eq!(pass2.grid, [1, 1, 1]);
        }
        other => panic!("expected a split plan, got {other:?}"),
    }

    // 8448-long axis: 33 chunks, so the combine is a plane reduction, and
    // sum-of-squares combines as a plain sum.
    let (input, output) = reduced_layouts(&[8448, 2], 0);
    match plan_reduction(
        DType::F32,
        ReduceOp::SumSquares,
        &output,
        2,
        &input,
        16896,
        0,
        32,
    )
    .unwrap()
    {
        ReductionPlan::Split {
            split,
            combine_strategy,
            combine_op,
            pass2,
            ..
        } => {
            assert_eq!(split.splits, 33);
            assert_eq!(combine_strategy, ReduceStrategy::Plane);
            assert_eq!(combine_op, ReduceOp::Sum);
            assert_eq!(pass2.grid, [2, 1, 1]);
        }
        other => panic!("expected a split plan, got {other:?}"),
    }
}

#[test]
fn partials_plans_enforce_the_floor_split() {
    let (input, _) = reduced_layouts(&[512, 4], 0);
    let partials = Layout::compact(&[2, 4]).unwrap();
    let split = Split {
        splits: 2,
        chunk_len: 256,
    };
    let launch = plan_reduce_partials(
        DType::F32,
        ReduceOp::Sum,
        &partials,
        8,
        &input,
        2048,
        0,
        split,
        32,
    )
    .unwrap();
    assert_eq!(launch.grid, [2, 1, 1]);
    assert_eq!(launch.block, [128, 1, 1]);

    // A chunk shorter than a plane, or not the floor split, is refused: a lane
    // would seed outside its own slice.
    let too_short = Split {
        splits: 64,
        chunk_len: 1,
    };
    assert_eq!(
        plan_reduce_partials(
            DType::F32,
            ReduceOp::Sum,
            &partials,
            8,
            &input,
            2048,
            0,
            too_short,
            32
        ),
        Err(Error::InvalidSplit)
    );
    let not_floor = Split {
        splits: 2,
        chunk_len: 200,
    };
    assert_eq!(
        plan_reduce_partials(
            DType::F32,
            ReduceOp::Sum,
            &partials,
            8,
            &input,
            2048,
            0,
            not_floor,
            32
        ),
        Err(Error::InvalidSplit)
    );
    let single = Split {
        splits: 1,
        chunk_len: 512,
    };
    assert_eq!(
        plan_reduce_partials(
            DType::F32,
            ReduceOp::Sum,
            &partials,
            8,
            &input,
            2048,
            0,
            single,
            32
        ),
        Err(Error::InvalidSplit)
    );
    // The partials axis extent must equal the split count.
    let wrong = Layout::compact(&[3, 4]).unwrap();
    assert_eq!(
        plan_reduce_partials(
            DType::F32,
            ReduceOp::Sum,
            &wrong,
            12,
            &input,
            2048,
            0,
            split,
            32
        ),
        Err(Error::ShapeMismatch)
    );
}

// --- revision 4: gather and scatter -----------------------------------------

use t4a_cuda_kernels::{
    plan_gather, plan_scatter_add, window_dims, CGatherPlan, CScatterPlan, GatherPlan, ScatterPlan,
};

fn gather_case() -> (Layout, Layout, Layout, GatherPlan) {
    // Operand [4, 3]: axis 0 is collapsed, so the window lives on axis 1.
    let operand = Layout::compact(&[4, 3]).unwrap();
    // Index tensor [2, 5]: two batches of one start component.
    let indices = Layout::compact(&[2, 1]).unwrap();
    let out = Layout::compact(&[2, 3]).unwrap();
    let plan = GatherPlan {
        window_dims: window_dims(2, &[0]),
        offset_dims: vec![1],
        start_index_map: vec![0],
        slice_sizes: vec![1, 3],
        index_vector_dim: 1,
    };
    (operand, indices, out, plan)
}

#[test]
fn gather_derives_the_output_and_plans_one_flat_launch() {
    let (operand, indices, out, plan) = gather_case();
    let (launch, output_len) = plan_gather(
        DType::F32,
        DType::I64,
        &out,
        6,
        &operand,
        12,
        &indices,
        2,
        &plan,
    )
    .unwrap();
    assert_eq!(output_len, 6);
    assert_eq!(launch.grid, [1, 1, 1]);

    // A mismatched output layout is refused instead of reinterpreted.
    let wrong = Layout::compact(&[2, 2]).unwrap();
    assert_eq!(
        plan_gather(
            DType::F32,
            DType::I64,
            &wrong,
            4,
            &operand,
            12,
            &indices,
            2,
            &plan
        ),
        Err(Error::ShapeMismatch)
    );
    // The index vector size must match the start map length.
    let bad_vector = GatherPlan {
        index_vector_dim: 0,
        ..plan.clone()
    };
    assert_eq!(
        plan_gather(
            DType::F32,
            DType::I64,
            &out,
            6,
            &operand,
            12,
            &indices,
            2,
            &bad_vector
        ),
        Err(Error::IndexVectorMismatch)
    );
    // A slice larger than the operand axis is refused.
    let big = GatherPlan {
        slice_sizes: vec![1, 5],
        ..plan.clone()
    };
    assert_eq!(
        plan_gather(
            DType::F32,
            DType::I64,
            &out,
            6,
            &operand,
            12,
            &indices,
            2,
            &big
        ),
        Err(Error::ShapeMismatch)
    );
    // Duplicate or out-of-range axes are refused.
    let duplicate = GatherPlan {
        start_index_map: vec![0, 0],
        ..plan.clone()
    };
    assert!(matches!(
        plan_gather(
            DType::F32,
            DType::I64,
            &out,
            6,
            &operand,
            12,
            &indices,
            2,
            &duplicate
        ),
        Err(Error::IndexVectorMismatch) | Err(Error::DuplicateAxis)
    ));
    // Index tensors must be compact: an offset view would need strides the
    // entries do not transport.
    let offset_indices = Layout::new(&[2, 1], &[1, 2], 3).unwrap();
    assert_eq!(
        plan_gather(
            DType::F32,
            DType::I64,
            &out,
            6,
            &operand,
            12,
            &offset_indices,
            8,
            &plan
        ),
        Err(Error::NotCompact)
    );
    // A rank-0 output is a scalar gather of one element.
    let scalar_plan = GatherPlan {
        window_dims: vec![],
        offset_dims: vec![],
        start_index_map: vec![0],
        slice_sizes: vec![1],
        index_vector_dim: 0,
    };
    let scalar_operand = Layout::compact(&[5]).unwrap();
    let scalar_indices = Layout::compact(&[1]).unwrap();
    let scalar_out = Layout::compact(&[]).unwrap();
    let (launch, output_len) = plan_gather(
        DType::F64,
        DType::I32,
        &scalar_out,
        1,
        &scalar_operand,
        5,
        &scalar_indices,
        1,
        &scalar_plan,
    )
    .unwrap();
    assert_eq!(output_len, 1);
    assert_eq!(launch.grid, [1, 1, 1]);
}

#[test]
fn scatter_validates_the_batch_shape_and_ignores_operand_fit() {
    // Operand [6], indices [4, 1], updates [4, 2]: four batches, window 2.
    let out = Layout::compact(&[6]).unwrap();
    let indices = Layout::compact(&[4, 1]).unwrap();
    let updates = Layout::compact(&[4, 2]).unwrap();
    let plan = ScatterPlan {
        window_dims: vec![0],
        update_window_dims: vec![1],
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let launch = plan_scatter_add(
        DType::F32,
        DType::I64,
        &out,
        6,
        &indices,
        4,
        &updates,
        8,
        &plan,
    )
    .unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);

    // The batch extents come from the updates non-window axes; a mismatch is a
    // shape error rather than a silent reinterpretation.
    let wrong_updates = Layout::compact(&[3, 2]).unwrap();
    assert_eq!(
        plan_scatter_add(
            DType::F32,
            DType::I64,
            &out,
            6,
            &indices,
            4,
            &wrong_updates,
            6,
            &plan
        ),
        Err(Error::ShapeMismatch)
    );
    // A window larger than the operand axis is allowed: the kernel skips those
    // windows element by element.
    let big_window = Layout::compact(&[4, 9]).unwrap();
    assert!(plan_scatter_add(
        DType::F32,
        DType::I64,
        &out,
        6,
        &indices,
        4,
        &big_window,
        36,
        &plan
    )
    .is_ok());
    // Integer and boolean data are not additive-scatter types.
    assert_eq!(
        plan_scatter_add(
            DType::I32,
            DType::I64,
            &out,
            6,
            &indices,
            4,
            &updates,
            8,
            &plan
        ),
        Err(Error::UnsupportedDType)
    );
    // Index tensors must be compact.
    let offset_indices = Layout::new(&[4, 1], &[1, 2], 1).unwrap();
    assert_eq!(
        plan_scatter_add(
            DType::F32,
            DType::I64,
            &out,
            6,
            &offset_indices,
            8,
            &updates,
            8,
            &plan
        ),
        Err(Error::NotCompact)
    );
}

#[test]
fn gather_and_scatter_mirrors_have_the_documented_layout() {
    let (_, _, _, plan) = gather_case();
    let mirror = CGatherPlan::new(&plan, 2).unwrap();
    assert_eq!(mirror.operand_rank, 2);
    assert_eq!(mirror.out_rank, 2);
    assert_eq!(mirror.window_rank, 1);
    assert_eq!(mirror.start_map_len, 1);
    assert_eq!(mirror.index_vector_dim, 1);
    assert_eq!(&mirror.window_dims[..2], &[1, 0]);
    assert_eq!(&mirror.offset_dims[..2], &[1, 0]);
    assert_eq!(&mirror.slice_sizes[..3], &[1, 3, 0]);
    assert_eq!(std::mem::size_of::<CGatherPlan>(), 824);

    let scatter = ScatterPlan {
        window_dims: vec![0],
        update_window_dims: vec![1],
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let mirror = CScatterPlan::new(1, 2, &scatter).unwrap();
    assert_eq!(mirror.window_rank, 1);
    assert_eq!(mirror.scatter_map_len, 1);
    assert_eq!(std::mem::size_of::<CScatterPlan>(), 624);
}

#[test]
fn window_dims_helper_drops_collapsed_axes() {
    assert_eq!(window_dims(3, &[1]), vec![0, 2]);
    assert_eq!(window_dims(2, &[]), vec![0, 1]);
    assert_eq!(window_dims(1, &[0]), Vec::<u32>::new());
}

#[test]
fn gather_requires_unit_slices_on_collapsed_axes() {
    // Operand [5]: a start map on axis 0 with a collapsed (non-window) axis must
    // still carry slice size 1, or the kernel would read outside the operand.
    let operand = Layout::compact(&[5]).unwrap();
    let indices = Layout::compact(&[1]).unwrap();
    let out = Layout::compact(&[]).unwrap();
    let bad = GatherPlan {
        window_dims: vec![],
        offset_dims: vec![],
        start_index_map: vec![0],
        slice_sizes: vec![0],
        index_vector_dim: 0,
    };
    assert_eq!(
        plan_gather(
            DType::F32,
            DType::I64,
            &out,
            1,
            &operand,
            5,
            &indices,
            5,
            &bad
        ),
        Err(Error::ShapeMismatch)
    );
    let good = GatherPlan {
        slice_sizes: vec![1],
        ..bad
    };
    assert!(plan_gather(
        DType::F32,
        DType::I64,
        &out,
        1,
        &operand,
        5,
        &indices,
        5,
        &good
    )
    .is_ok());
    // Gather moves Bool data.
    assert_eq!(Entry::Gather.supported_dtypes(), &DType::ALL);
}

#[test]
fn scatter_with_an_empty_destination_plans_nothing() {
    let out = Layout::compact(&[0]).unwrap();
    let indices = Layout::compact(&[1]).unwrap();
    let updates = Layout::compact(&[1]).unwrap();
    let plan = ScatterPlan {
        window_dims: vec![],
        update_window_dims: vec![],
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let launch = plan_scatter_add(
        DType::F32,
        DType::I64,
        &out,
        0,
        &indices,
        1,
        &updates,
        1,
        &plan,
    )
    .unwrap();
    assert!(launch.is_empty());
}

// --- revision 5: conversions ------------------------------------------------

use t4a_cuda_kernels::plan_convert;

#[test]
fn convert_accepts_every_unequal_pair_and_rejects_identity() {
    let mut accepted = 0;
    for dst in DType::ALL {
        for src in DType::ALL {
            let plan = plan_convert(dst, src, 257);
            if dst == src {
                assert_eq!(plan, Err(Error::ShapeMismatch), "{dst:?} -> {src:?}");
            } else {
                let plan = plan.unwrap();
                assert_eq!(plan.grid, [2, 1, 1]);
                assert_eq!(plan.block, [256, 1, 1]);
                accepted += 1;
            }
        }
    }
    assert_eq!(accepted, 42, "all unequal pairs of the seven dtypes");
    assert_eq!(
        plan_convert(DType::F32, DType::F64, -1),
        Err(Error::NegativeCount)
    );
    assert_eq!(
        plan_convert(DType::F32, DType::F64, 0).unwrap(),
        Launch::EMPTY
    );
    let too_many = i64::from(i32::MAX) * i64::from(FLAT_BLOCK) + 1;
    assert_eq!(
        plan_convert(DType::F32, DType::F64, too_many),
        Err(Error::LaunchLimit)
    );
    assert_eq!(Entry::Convert.supported_dtypes(), &DType::ALL);
}

// --- revision 6: elementwise, comparison and strided combination -----------

use t4a_cuda_kernels::{
    plan_binary, plan_clamp, plan_combined_strided, plan_compare, plan_select, plan_unary,
    BinaryOp, CompareOp, ScalarSide, StridedOp, UnaryOp,
};

const UNARY_OPS: [UnaryOp; 14] = [
    UnaryOp::Neg,
    UnaryOp::Exp,
    UnaryOp::Log,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Tanh,
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Expm1,
    UnaryOp::Log1p,
    UnaryOp::Erf,
    UnaryOp::Abs,
    UnaryOp::Sign,
    UnaryOp::Conj,
];

const BINARY_OPS: [BinaryOp; 14] = [
    BinaryOp::Max,
    BinaryOp::Min,
    BinaryOp::Pow,
    BinaryOp::Rem,
    BinaryOp::Mul,
    BinaryOp::DivComplex,
    BinaryOp::DivChecked,
    BinaryOp::RemChecked,
    BinaryOp::PowChecked,
    BinaryOp::MixedAdd,
    BinaryOp::MixedSub,
    BinaryOp::MixedMul,
    BinaryOp::MixedDiv,
    BinaryOp::Div,
];

const SIDES: [ScalarSide; 3] = [ScalarSide::Both, ScalarSide::Left, ScalarSide::Right];

#[test]
fn revision_six_tags_are_stable_and_unique() {
    for (tag, op) in UNARY_OPS.iter().enumerate() {
        assert_eq!(op.tag(), tag as i32, "{op:?}");
    }
    for (tag, op) in BINARY_OPS.iter().enumerate() {
        assert_eq!(op.tag(), tag as i32, "{op:?}");
    }
    assert_eq!(StridedOp::Mul.tag(), 0);
    assert_eq!(StridedOp::Axpby.tag(), 1);
    assert_eq!(ScalarSide::Both.tag(), 0);
    assert_eq!(ScalarSide::Left.tag(), 1);
    assert_eq!(ScalarSide::Right.tag(), 2);
    let compares = [
        (CompareOp::Eq, 0),
        (CompareOp::Lt, 1),
        (CompareOp::Le, 2),
        (CompareOp::Gt, 3),
        (CompareOp::Ge, 4),
    ];
    for (op, tag) in compares {
        assert_eq!(op.tag(), tag);
    }
}

#[test]
fn unary_accepts_exactly_the_documented_pairs() {
    let pairs = |op: UnaryOp| {
        let mut accepted = DType::ALL
            .iter()
            .flat_map(|dst| DType::ALL.iter().map(move |src| (*dst, *src)))
            .filter(|(dst, src)| plan_unary(op, *dst, *src, 3).is_ok())
            .collect::<Vec<_>>();
        accepted.sort_by_key(|(dst, src)| (dst.tag(), src.tag()));
        accepted
    };
    let same = |dtypes: &[DType]| {
        let mut pairs = dtypes
            .iter()
            .map(|dtype| (*dtype, *dtype))
            .collect::<Vec<_>>();
        pairs.sort_by_key(|(dst, src)| (dst.tag(), src.tag()));
        pairs
    };

    let real_or_complex = [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::C32,
        DType::C64,
    ];
    for op in [UnaryOp::Neg, UnaryOp::Sign] {
        assert_eq!(pairs(op), same(&real_or_complex), "{op:?}");
    }
    for op in [
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tanh,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Expm1,
        UnaryOp::Log1p,
        UnaryOp::Erf,
    ] {
        assert_eq!(pairs(op), same(&[DType::F32, DType::F64]), "{op:?}");
    }
    let mut magnitude = same(&[DType::F32, DType::F64, DType::I32, DType::I64])
        .into_iter()
        .chain([(DType::F32, DType::C32), (DType::F64, DType::C64)])
        .collect::<Vec<_>>();
    magnitude.sort_by_key(|(dst, src)| (dst.tag(), src.tag()));
    assert_eq!(
        pairs(UnaryOp::Abs),
        magnitude,
        "complex magnitude is the only unequal pair"
    );
    assert_eq!(pairs(UnaryOp::Conj), same(&[DType::C32, DType::C64]));
    // A same-dtype complex ABS is not an operation.
    assert_eq!(
        plan_unary(UnaryOp::Abs, DType::C32, DType::C32, 4),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_unary(UnaryOp::Neg, DType::Bool, DType::Bool, 4),
        Err(Error::UnsupportedOp)
    );
    let launch = plan_unary(UnaryOp::Exp, DType::F32, DType::F32, 513).unwrap();
    assert_eq!(launch.grid, [3, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert!(plan_unary(UnaryOp::Exp, DType::F32, DType::F32, 0)
        .unwrap()
        .is_empty());
    assert_eq!(
        plan_unary(UnaryOp::Exp, DType::F32, DType::F32, -1),
        Err(Error::NegativeCount)
    );
}

#[test]
fn binary_accepts_exactly_the_documented_op_dtype_side_triples() {
    let mut accepted = Vec::new();
    for op in BINARY_OPS {
        for dtype in DType::ALL {
            for side in SIDES {
                if plan_binary(op, dtype, side, 7).is_ok() {
                    accepted.push((op.tag(), dtype.tag(), side.tag()));
                }
            }
        }
    }
    let expected: Vec<(i32, i32, i32)> = vec![
        // MAX / MIN over the ordered dtypes, every side.
        (0, 0, 0),
        (0, 0, 1),
        (0, 0, 2),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
        (0, 2, 0),
        (0, 2, 1),
        (0, 2, 2),
        (0, 3, 0),
        (0, 3, 1),
        (0, 3, 2),
        (1, 0, 0),
        (1, 0, 1),
        (1, 0, 2),
        (1, 1, 0),
        (1, 1, 1),
        (1, 1, 2),
        (1, 2, 0),
        (1, 2, 1),
        (1, 2, 2),
        (1, 3, 0),
        (1, 3, 1),
        (1, 3, 2),
        // POW / REM over the floats, every side.
        (2, 0, 0),
        (2, 0, 1),
        (2, 0, 2),
        (2, 1, 0),
        (2, 1, 1),
        (2, 1, 2),
        (3, 0, 0),
        (3, 0, 1),
        (3, 0, 2),
        (3, 1, 0),
        (3, 1, 1),
        (3, 1, 2),
        // MUL with one scalar side.
        (4, 0, 1),
        (4, 0, 2),
        (4, 1, 1),
        (4, 1, 2),
        (4, 2, 1),
        (4, 2, 2),
        (4, 3, 1),
        (4, 3, 2),
        (4, 5, 1),
        (4, 5, 2),
        (4, 6, 1),
        (4, 6, 2),
        // DIV_COMPLEX, both elementwise.
        (5, 5, 0),
        (5, 6, 0),
        // Checked integer ops, every side.
        (6, 2, 0),
        (6, 2, 1),
        (6, 2, 2),
        (6, 3, 0),
        (6, 3, 1),
        (6, 3, 2),
        (7, 2, 0),
        (7, 2, 1),
        (7, 2, 2),
        (7, 3, 0),
        (7, 3, 1),
        (7, 3, 2),
        (8, 2, 0),
        (8, 2, 1),
        (8, 2, 2),
        (8, 3, 0),
        (8, 3, 1),
        (8, 3, 2),
        // Mixed real/complex with the real operand named by the side.
        (9, 0, 1),
        (9, 0, 2),
        (9, 1, 1),
        (9, 1, 2),
        (10, 0, 1),
        (10, 0, 2),
        (10, 1, 1),
        (10, 1, 2),
        (11, 0, 1),
        (11, 0, 2),
        (11, 1, 1),
        (11, 1, 2),
        (12, 0, 1),
        (12, 0, 2),
        (12, 1, 1),
        (12, 1, 2),
        // Float division with one scalar side.
        (13, 0, 1),
        (13, 0, 2),
        (13, 1, 1),
        (13, 1, 2),
    ];
    assert_eq!(accepted, expected);

    // The both-elementwise forms of multiplication and float division stay with
    // the revision-1 entries; a complex scalar side is never meaningful.
    assert_eq!(
        plan_binary(BinaryOp::Mul, DType::F32, ScalarSide::Both, 4),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_binary(BinaryOp::Div, DType::F64, ScalarSide::Both, 4),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_binary(BinaryOp::DivComplex, DType::C32, ScalarSide::Left, 4),
        Err(Error::UnsupportedOp)
    );
    // A component-length tag must not overflow the doubled buffer length.
    let too_long = i64::MAX / 2 + 1;
    assert_eq!(
        plan_binary(BinaryOp::DivComplex, DType::C64, ScalarSide::Both, too_long),
        Err(Error::Overflow)
    );
    assert_eq!(
        plan_binary(BinaryOp::Mul, DType::C64, ScalarSide::Left, 1000)
            .unwrap()
            .grid,
        [4, 1, 1],
        "a whole-value complex operation does not double the length"
    );
    assert_eq!(
        plan_binary(BinaryOp::Max, DType::F32, ScalarSide::Both, -2),
        Err(Error::NegativeCount)
    );
    assert!(plan_binary(BinaryOp::Max, DType::F32, ScalarSide::Both, 0)
        .unwrap()
        .is_empty());
}

#[test]
fn compare_select_and_clamp_reject_complex_and_bool() {
    for dtype in [DType::C32, DType::C64, DType::Bool] {
        assert_eq!(plan_compare(dtype, 4), Err(Error::UnsupportedDType));
        assert_eq!(plan_select(dtype, 4), Err(Error::UnsupportedDType));
        assert_eq!(plan_clamp(dtype, 4), Err(Error::UnsupportedDType));
    }
    for dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        assert_eq!(plan_compare(dtype, 300).unwrap().grid, [2, 1, 1]);
        assert_eq!(plan_select(dtype, 300).unwrap().grid, [2, 1, 1]);
    }
    assert_eq!(
        plan_clamp(DType::F64, 256).unwrap().grid,
        [1, 1, 1],
        "one block exactly"
    );
    assert_eq!(plan_clamp(DType::F64, 257).unwrap().grid, [2, 1, 1]);
    assert!(plan_compare(DType::F32, 0).unwrap().is_empty());
    assert_eq!(plan_select(DType::F32, -1), Err(Error::NegativeCount));
    assert_eq!(plan_clamp(DType::F32, -1), Err(Error::NegativeCount));
}

#[test]
fn combined_strided_validates_the_shared_domain_and_spans() {
    let out = Layout::compact(&[3, 4]).unwrap();
    // a broadcasts axis 1, b is axis 0 reversed (negative stride, shifted offset).
    let a = Layout::new(&[3, 4], &[1, 0], 0).unwrap();
    let b = Layout::new(&[3, 4], &[4, -1], 3).unwrap();
    let launch =
        plan_combined_strided(StridedOp::Axpby, DType::F32, &out, 12, &a, 3, &b, 12).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);

    // The domain comes from the destination, so a different operand shape is a
    // shape mismatch rather than a silently truncated loop.
    let wrong = Layout::new(&[3, 3], &[1, 0], 0).unwrap();
    assert_eq!(
        plan_combined_strided(StridedOp::Mul, DType::F32, &out, 12, &wrong, 3, &a, 3),
        Err(Error::ShapeMismatch)
    );
    // A broadcast destination would race two threads onto one element.
    assert_eq!(
        plan_combined_strided(StridedOp::Mul, DType::F32, &a, 3, &out, 12, &out, 12),
        Err(Error::BroadcastDestination)
    );
    // Spans are checked against the caller's allocation lengths.
    assert_eq!(
        plan_combined_strided(StridedOp::Mul, DType::F32, &out, 12, &a, 3, &out, 11),
        Err(Error::OffsetOutOfSpan)
    );
    assert_eq!(
        plan_combined_strided(StridedOp::Mul, DType::F32, &out, 12, &a, 2, &out, 12),
        Err(Error::OffsetOutOfSpan)
    );
    // AXPBY is real/complex only; the wrapping integer multiply is MUL.
    assert_eq!(
        plan_combined_strided(StridedOp::Axpby, DType::I32, &out, 12, &out, 12, &out, 12),
        Err(Error::UnsupportedOp)
    );
    assert!(
        plan_combined_strided(StridedOp::Mul, DType::I64, &out, 12, &out, 12, &out, 12).is_ok()
    );
    assert_eq!(
        plan_combined_strided(StridedOp::Mul, DType::Bool, &out, 12, &out, 12, &out, 12),
        Err(Error::UnsupportedOp)
    );
    // An empty domain needs no span.
    let empty = Layout::new(&[0, 4], &[4, 1], 0).unwrap();
    assert!(
        plan_combined_strided(StridedOp::Mul, DType::F32, &empty, 0, &empty, 0, &empty, 0)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn revision_six_entries_are_in_the_manifest() {
    for (entry, name) in [
        (Entry::Unary, "t4a_cuda_unary"),
        (Entry::Binary, "t4a_cuda_binary"),
        (Entry::Compare, "t4a_cuda_compare"),
        (Entry::Select, "t4a_cuda_select"),
        (Entry::Clamp, "t4a_cuda_clamp"),
        (Entry::CombinedStrided, "t4a_cuda_combined_strided"),
    ] {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
    }
    assert!(Entry::Unary.is_elementwise());
    assert!(Entry::Binary.is_elementwise());
    assert!(Entry::Compare.is_elementwise());
    assert!(Entry::Select.is_elementwise());
    assert!(Entry::Clamp.is_elementwise());
    assert!(!Entry::CombinedStrided.is_elementwise());
    assert_eq!(Entry::Clamp.supported_dtypes(), &[DType::F32, DType::F64]);
    assert_eq!(
        Entry::Compare.supported_dtypes(),
        &[DType::F32, DType::F64, DType::I32, DType::I64]
    );
    assert_eq!(Entry::CombinedStrided.supported_dtypes().len(), 6);
}

#[test]
fn a_split_reduction_exposes_its_partials_layout() {
    let input = Layout::compact(&[1_000_000]).unwrap();
    let out = Layout::compact(&[1]).unwrap();
    let plan =
        plan_reduction(DType::F64, ReduceOp::Sum, &out, 1, &input, 1_000_000, 0, 32).unwrap();
    match plan {
        ReductionPlan::Split { split, .. } => {
            let partials = reduction_partials_layout(&input, 0, split.splits).unwrap();
            assert_eq!(partials.extents(), &[split.splits]);
            assert_eq!(partials.element_count().unwrap(), split.splits);
        }
        ReductionPlan::Direct { .. } => panic!("a million-element sum must split"),
    }
}

#[test]
fn structural_extras_are_expressible_with_revision_one_entries() {
    // broadcast_in_dim: source [2,3] broadcast into output [2,4,3] on axes (0,2).
    // The expanded source read layout carries the output extents, the source
    // strides on the mapped axes and stride zero on inserted axes.
    let broadcast = Layout::new(&[2, 4, 3], &[3, 0, 1], 0).unwrap();
    assert_eq!(broadcast.element_count().unwrap(), 24);
    let launch = plan_materialize_strided(DType::F32, &broadcast, 6).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);

    // reverse: reverse axis 2 of [2,3,4]; the axis flips to a negative stride and
    // its offset moves to the far end of that axis.
    let reversed = Layout::new(&[2, 3, 4], &[1, 2, -6], 18).unwrap();
    assert_eq!(reversed.element_count().unwrap(), 24);
    assert!(plan_materialize_strided(DType::F32, &reversed, 24).is_ok());
    assert!(plan_strided_to_strided(
        DType::F32,
        &reversed,
        24,
        &Layout::compact(&[2, 3, 4]).unwrap(),
        24
    )
    .is_ok());

    // concatenate_copy: write a compact [2,3] operand at axis_offset 4 of a
    // compact [6,3] output. The destination is the shifted *view*, so its extents
    // equal the input's and the revision-1 strided copy serves it.
    let output = Layout::compact(&[6, 3]).unwrap();
    let shifted = Layout::new(&[2, 3], output.strides(), 4 * output.strides()[0]).unwrap();
    assert!(plan_strided_to_strided(
        DType::F32,
        &Layout::compact(&[2, 3]).unwrap(),
        6,
        &shifted,
        18
    )
    .is_ok());
    // A shifted view that leaves the buffer is still refused.
    assert_eq!(
        plan_strided_to_strided(
            DType::F32,
            &Layout::compact(&[2, 3]).unwrap(),
            6,
            &shifted,
            17
        ),
        Err(Error::OffsetOutOfSpan)
    );

    // scale_in_place is the binary scalar multiply with out == lhs.
    let scaled = plan_binary(BinaryOp::Mul, DType::C64, ScalarSide::Right, 9).unwrap();
    assert_eq!(scaled.grid, [1, 1, 1]);
}

// --- revision 7: linalg auxiliaries -----------------------------------------

use t4a_cuda_kernels::{
    plan_fill_one, plan_householder_assemble, plan_householder_explicit_v, plan_identity_shifted,
    plan_lu_apply_pivots, plan_lu_extract_outputs, plan_lu_parity, plan_matrix_adjoint,
    plan_qr_apply_phase, plan_qr_phase, plan_upper_trapezoidal_violation,
};

#[test]
fn revision_seven_entries_are_in_the_manifest() {
    for (entry, name) in [
        (Entry::FillOne, "t4a_cuda_fill_one"),
        (Entry::MatrixAdjoint, "t4a_cuda_matrix_adjoint"),
        (
            Entry::HouseholderExplicitV,
            "t4a_cuda_householder_explicit_v",
        ),
        (Entry::IdentityShifted, "t4a_cuda_identity_shifted"),
        (Entry::QrPhase, "t4a_cuda_qr_phase"),
        (Entry::QrApplyPhase, "t4a_cuda_qr_apply_phase"),
        (
            Entry::UpperTrapezoidalViolation,
            "t4a_cuda_upper_trapezoidal_violation",
        ),
        (Entry::HouseholderAssemble, "t4a_cuda_householder_assemble"),
        (Entry::LuExtractOutputs, "t4a_cuda_lu_extract_outputs"),
        (Entry::LuParity, "t4a_cuda_lu_parity"),
        (Entry::LuApplyPivots, "t4a_cuda_lu_apply_pivots"),
    ] {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
    }
    assert_eq!(Entry::FillOne.supported_dtypes(), &DType::ALL);
    assert!(Entry::FillOne.is_elementwise());
    assert!(!Entry::MatrixAdjoint.is_elementwise());
    assert_eq!(
        Entry::QrPhase.supported_dtypes(),
        &[DType::F32, DType::F64, DType::C32, DType::C64]
    );
    assert_eq!(Entry::LuApplyPivots.supported_dtypes().len(), 6);
    assert_eq!(
        Entry::UpperTrapezoidalViolation.supported_dtypes(),
        &DType::ALL
    );
}

#[test]
fn fill_one_is_a_layout_fill() {
    let view = Layout::new(&[2, 3], &[1, 2], 1).unwrap();
    let launch = plan_fill_one(DType::F64, &view, 7).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert!(plan_fill_one(DType::Bool, &view, 7).is_ok());
    assert_eq!(
        plan_fill_one(DType::F64, &view, 6),
        Err(Error::OffsetOutOfSpan)
    );
    assert_eq!(
        plan_fill_one(DType::F64, &Layout::new(&[2, 3], &[1, 0], 0).unwrap(), 2),
        Err(Error::BroadcastDestination)
    );
}

#[test]
fn matrix_adjoint_swaps_the_first_two_axes() {
    let v = Layout::compact(&[2, 3, 4]).unwrap();
    let out = Layout::compact(&[3, 2, 4]).unwrap();
    assert!(plan_matrix_adjoint(DType::C64, &out, 24, &v, 24).is_ok());
    assert!(plan_matrix_adjoint(DType::I64, &out, 24, &v, 24).is_ok());
    // Same extents is not a transpose.
    assert_eq!(
        plan_matrix_adjoint(DType::F32, &v, 24, &v, 24),
        Err(Error::ShapeMismatch)
    );
    // Batch axes must match.
    let wrong_batch = Layout::compact(&[3, 2, 5]).unwrap();
    assert_eq!(
        plan_matrix_adjoint(DType::F32, &wrong_batch, 30, &v, 24),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_matrix_adjoint(DType::Bool, &out, 24, &v, 24),
        Err(Error::UnsupportedDType)
    );
    let vector = Layout::compact(&[2]).unwrap();
    assert_eq!(
        plan_matrix_adjoint(DType::F32, &vector, 2, &vector, 2),
        Err(Error::RankOutOfRange)
    );
}

#[test]
fn explicit_v_may_be_narrower_than_the_packed_factors() {
    let packed = Layout::compact(&[4, 6]).unwrap();
    let narrow = Layout::compact(&[4, 3]).unwrap();
    assert!(plan_householder_explicit_v(DType::F64, &narrow, 12, &packed, 24).is_ok());
    let wide = Layout::compact(&[4, 7]).unwrap();
    assert_eq!(
        plan_householder_explicit_v(DType::F64, &wide, 28, &packed, 24),
        Err(Error::ShapeMismatch)
    );
    let short = Layout::compact(&[3, 3]).unwrap();
    assert_eq!(
        plan_householder_explicit_v(DType::F64, &short, 9, &packed, 24),
        Err(Error::ShapeMismatch)
    );
    // Rank 2 only: the baseline reads row and column and never a batch axis.
    let batched = Layout::compact(&[4, 3, 2]).unwrap();
    assert_eq!(
        plan_householder_explicit_v(DType::F64, &batched, 24, &packed, 24),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn identity_shifted_allows_zero_complement_columns() {
    // rows = 3, start = 2, columns = 2: the second column is entirely zero, which is
    // the baseline's complement-column behaviour.
    let out = Layout::compact(&[3, 2]).unwrap();
    assert!(plan_identity_shifted(DType::F64, &out, 6, 2).is_ok());
    assert_eq!(
        plan_identity_shifted(DType::F64, &out, 6, -1),
        Err(Error::NegativeCount)
    );
    assert_eq!(
        plan_identity_shifted(DType::F64, &out, 6, i64::MAX),
        Err(Error::Overflow)
    );
    // The RRQR identity is the batched start = 0 case.
    let batched = Layout::compact(&[4, 3, 2]).unwrap();
    assert!(plan_identity_shifted(DType::C32, &batched, 24, 0).is_ok());
}

#[test]
fn qr_phase_bounds_the_diagonal_it_reads() {
    let r = Layout::compact(&[3, 3, 2]).unwrap();
    let phase = Layout::compact(&[3, 2]).unwrap();
    let launch = plan_qr_phase(DType::F64, &phase, 6, &r, 18).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    // More phase entries than the R diagonal.
    let too_long = Layout::compact(&[4, 2]).unwrap();
    assert_eq!(
        plan_qr_phase(DType::F64, &too_long, 8, &r, 18),
        Err(Error::ShapeMismatch)
    );
    // Phase rank must be the matrix rank minus one.
    let same_rank = Layout::compact(&[3, 3, 2]).unwrap();
    assert_eq!(
        plan_qr_phase(DType::F64, &same_rank, 18, &r, 18),
        Err(Error::ShapeMismatch)
    );
    // Batch extents must match.
    let wrong_batch = Layout::compact(&[3, 5]).unwrap();
    assert_eq!(
        plan_qr_phase(DType::F64, &wrong_batch, 15, &r, 18),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_qr_phase(DType::I32, &phase, 6, &r, 18),
        Err(Error::UnsupportedDType)
    );
}

#[test]
fn qr_apply_phase_checks_the_r_rows_and_the_start() {
    let r = Layout::compact(&[3, 3, 2]).unwrap();
    let q = Layout::compact(&[3, 4, 2]).unwrap();
    let phase = Layout::compact(&[3, 2]).unwrap();
    let launch = plan_qr_apply_phase(DType::F64, &q, 24, &r, 18, &phase, 6, 0).unwrap();
    assert_eq!(launch.grid, [1, 1, 1], "the domain is max(q, r) = 24");
    assert!(plan_qr_apply_phase(DType::F64, &q, 24, &r, 18, &phase, 6, 1).is_ok());
    // R rows beyond the phase entries would read past the phase array.
    let tall = Layout::compact(&[5, 3, 2]).unwrap();
    assert_eq!(
        plan_qr_apply_phase(DType::F64, &q, 24, &tall, 30, &phase, 6, 0),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_qr_apply_phase(DType::F64, &q, 24, &r, 18, &phase, 6, -1),
        Err(Error::NegativeCount)
    );
    assert_eq!(
        plan_qr_apply_phase(DType::F64, &q, 24, &r, 18, &phase, 6, i64::MAX - 1),
        Err(Error::Overflow)
    );
}

#[test]
fn violation_matrix_is_i32_whatever_the_input_dtype() {
    let input = Layout::compact(&[3, 4]).unwrap();
    let violation = Layout::compact(&[3, 4]).unwrap();
    // The payload is four bytes per element even for a C64 input.
    let launch = plan_upper_trapezoidal_violation(DType::C64, &violation, 12, &input, 12).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert!(plan_upper_trapezoidal_violation(DType::Bool, &violation, 12, &input, 12).is_ok());
    let wrong = Layout::compact(&[4, 3]).unwrap();
    assert_eq!(
        plan_upper_trapezoidal_violation(DType::F32, &wrong, 12, &input, 12),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn assemble_requires_only_the_regions_its_branches_read() {
    let out = Layout::compact(&[4, 6]).unwrap();
    let narrow_r = Layout::compact(&[2, 6]).unwrap();
    let narrow_q = Layout::compact(&[4, 2]).unwrap();
    // factor_width = 2 reads folded_r rows 0..2 and packed_q columns 0..2.
    assert!(
        plan_householder_assemble(DType::F64, &out, 24, 2, &narrow_q, 8, &narrow_r, 12, 2, 2)
            .is_ok()
    );
    // One row short of the branch's reach.
    let too_short = Layout::compact(&[1, 6]).unwrap();
    assert_eq!(
        plan_householder_assemble(DType::F64, &out, 24, 2, &narrow_q, 8, &too_short, 6, 2, 2),
        Err(Error::ShapeMismatch)
    );
    // factor_width = 0 never touches the sources, so nothing is required of them.
    let empty = Layout::compact(&[0, 0]).unwrap();
    assert!(plan_householder_assemble(DType::F64, &out, 24, 2, &empty, 0, &empty, 0, 0, 0).is_ok());
    assert_eq!(
        plan_householder_assemble(DType::F64, &out, 24, 2, &narrow_q, 8, &narrow_r, 12, 2, -1),
        Err(Error::NegativeCount)
    );
    // The coefficient prefix must exist in the source.
    assert_eq!(
        plan_householder_assemble(DType::F64, &out, 24, 4, &narrow_q, 8, &narrow_r, 12, 1, 2),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn lu_extract_checks_the_pinned_shape_relationships() {
    let work = Layout::compact(&[5, 3, 2]).unwrap();
    let p = Layout::compact(&[5, 5, 2]).unwrap();
    let l = Layout::compact(&[5, 3, 2]).unwrap();
    let u = Layout::compact(&[3, 3, 2]).unwrap();
    let launch =
        plan_lu_extract_outputs(DType::F64, &p, 50, &l, 30, &u, 18, &work, 30, 6, 3, 2, 2).unwrap();
    assert_eq!(
        launch.grid,
        [1, 1, 1],
        "the domain is max(P, L, U, parity) = 50"
    );
    // A non-square P cannot be a permutation matrix.
    let p_bad = Layout::compact(&[5, 4, 2]).unwrap();
    assert_eq!(
        plan_lu_extract_outputs(
            DType::F64,
            &p_bad,
            40,
            &l,
            30,
            &u,
            18,
            &work,
            30,
            6,
            3,
            2,
            2
        ),
        Err(Error::ShapeMismatch)
    );
    // L must be exactly [m, k] and U exactly [k, n]; vary one at a time with a
    // valid P so a rejection cannot come from the other operand.
    let l_wide = Layout::compact(&[5, 4, 2]).unwrap();
    assert_eq!(
        plan_lu_extract_outputs(
            DType::F64,
            &p,
            50,
            &l_wide,
            40,
            &u,
            18,
            &work,
            30,
            6,
            3,
            2,
            2
        ),
        Err(Error::ShapeMismatch)
    );
    let l_narrow = Layout::compact(&[5, 2, 2]).unwrap();
    assert_eq!(
        plan_lu_extract_outputs(
            DType::F64,
            &p,
            50,
            &l_narrow,
            20,
            &u,
            18,
            &work,
            30,
            6,
            3,
            2,
            2
        ),
        Err(Error::ShapeMismatch)
    );
    let u_short = Layout::compact(&[2, 3, 2]).unwrap();
    assert_eq!(
        plan_lu_extract_outputs(
            DType::F64,
            &p,
            50,
            &l,
            30,
            &u_short,
            12,
            &work,
            30,
            6,
            3,
            2,
            2
        ),
        Err(Error::ShapeMismatch)
    );
    let u_bad = Layout::compact(&[4, 3, 2]).unwrap();
    assert_eq!(
        plan_lu_extract_outputs(
            DType::F64,
            &p,
            50,
            &l,
            30,
            &u_bad,
            24,
            &work,
            30,
            6,
            3,
            2,
            2
        ),
        Err(Error::ShapeMismatch)
    );
    // The pivot array must hold k * batches pivots.
    assert_eq!(
        plan_lu_extract_outputs(DType::F64, &p, 50, &l, 30, &u, 18, &work, 30, 5, 3, 2, 2),
        Err(Error::ShapeMismatch)
    );
    // k must be the factorisation step count, or a U row could leave `work`.
    assert_eq!(
        plan_lu_extract_outputs(DType::F64, &p, 50, &l, 30, &u, 18, &work, 30, 3, 2, 2, 2),
        Err(Error::ShapeMismatch)
    );
    // batches must be the batch extent product, and parity must hold them.
    assert_eq!(
        plan_lu_extract_outputs(DType::F64, &p, 50, &l, 30, &u, 18, &work, 30, 9, 3, 3, 2),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_lu_extract_outputs(DType::F64, &p, 50, &l, 30, &u, 18, &work, 30, 6, 3, 2, 1),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_lu_extract_outputs(DType::I32, &p, 50, &l, 30, &u, 18, &work, 30, 6, 3, 2, 2),
        Err(Error::UnsupportedDType)
    );
    // The standalone parity entry needs only the batch count.
    assert_eq!(
        plan_lu_parity(DType::C64, 21, 7, 3).unwrap().grid,
        [1, 1, 1]
    );
    // A pivot array that cannot hold k * batches pivots, or an overflowing count.
    assert_eq!(
        plan_lu_parity(DType::C64, 20, 7, 3),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_lu_parity(DType::C64, i64::MAX, 2, i64::MAX),
        Err(Error::Overflow)
    );
    // An element count is not enough: the pivot byte span must fit a device address.
    assert_eq!(
        plan_lu_parity(DType::C64, i64::MAX, 1, i64::MAX),
        Err(Error::Overflow)
    );
    assert_eq!(
        plan_lu_parity(DType::C64, 0, -1, 3),
        Err(Error::NegativeCount)
    );
}

#[test]
fn lu_apply_pivots_needs_matching_extents_and_a_bounded_k() {
    let input = Layout::compact(&[4, 3]).unwrap();
    let out = Layout::compact(&[4, 3]).unwrap();
    assert!(plan_lu_apply_pivots(DType::F32, &out, 12, &input, 12, 3, 3).is_ok());
    // One pivot per step per batch: a shorter array is refused even though the
    // dimensions agree.
    assert_eq!(
        plan_lu_apply_pivots(DType::F32, &out, 12, &input, 12, 2, 3),
        Err(Error::ShapeMismatch)
    );
    let batched = Layout::compact(&[2, 1, 2]).unwrap();
    assert_eq!(
        plan_lu_apply_pivots(DType::F32, &batched, 4, &batched, 4, 1, 1),
        Err(Error::ShapeMismatch)
    );
    assert!(plan_lu_apply_pivots(DType::F32, &batched, 4, &batched, 4, 2, 1).is_ok());
    assert_eq!(
        plan_lu_apply_pivots(DType::F32, &out, 12, &input, 12, 3, 5),
        Err(Error::ShapeMismatch)
    );
    let other = Layout::compact(&[3, 4]).unwrap();
    assert_eq!(
        plan_lu_apply_pivots(DType::F32, &out, 12, &other, 12, 3, 3),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_lu_apply_pivots(DType::F32, &out, 12, &input, 12, 3, -1),
        Err(Error::NegativeCount)
    );
    assert!(plan_lu_apply_pivots(DType::I64, &out, 12, &input, 12, 0, 0).is_ok());
}

// --- revision 8: rank-revealing QR primitives ------------------------------

use t4a_cuda_kernels::{
    plan_apply_reflector, plan_column_norms, plan_extract_r, plan_initialize_permutation,
    plan_prefix_rank, plan_reflector, plan_select_pivot, plan_swap_columns, PLANE_BLOCK,
};

fn plane_grid(tasks: i64) -> [u32; 3] {
    [tasks as u32, 1, 1]
}

#[test]
fn revision_eight_entries_are_in_the_manifest() {
    for (entry, name) in [
        (
            Entry::InitializePermutation,
            "t4a_cuda_initialize_permutation",
        ),
        (Entry::ColumnNorms, "t4a_cuda_column_norms"),
        (Entry::SelectPivot, "t4a_cuda_select_pivot"),
        (Entry::SwapColumns, "t4a_cuda_swap_columns"),
        (Entry::Reflector, "t4a_cuda_reflector"),
        (Entry::ApplyReflector, "t4a_cuda_apply_reflector"),
        (Entry::ExtractR, "t4a_cuda_extract_r"),
        (Entry::PrefixRank, "t4a_cuda_prefix_rank"),
    ] {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
    }
    assert_eq!(
        Entry::SelectPivot.supported_dtypes(),
        &[DType::F32, DType::F64]
    );
    assert_eq!(Entry::SwapColumns.supported_dtypes().len(), 6);
    assert_eq!(
        Entry::ColumnNorms.supported_dtypes(),
        &[DType::F32, DType::F64, DType::C32, DType::C64]
    );
    assert_eq!(Entry::InitializePermutation.supported_dtypes(), &DType::ALL);
}

#[test]
fn initialize_permutation_is_the_modulo_image() {
    let launch = plan_initialize_permutation(4, 10).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert_eq!(
        plan_initialize_permutation(0, 10),
        Err(Error::NegativeCount)
    );
    assert_eq!(
        plan_initialize_permutation(4, -1),
        Err(Error::NegativeCount)
    );
    assert!(plan_initialize_permutation(4, 0).unwrap().is_empty());
}

#[test]
fn column_norms_maps_one_task_per_trailing_column() {
    let work = Layout::compact(&[5, 4, 2]).unwrap();
    let norms = Layout::compact(&[4, 2]).unwrap();
    // step 1 leaves three columns per batch, so six tasks.
    let launch = plan_column_norms(DType::C32, &work, 40, &norms, 8, 1).unwrap();
    assert_eq!(launch.grid, plane_grid(6));
    assert_eq!(launch.block, [PLANE_BLOCK, 1, 1]);
    // The norms array carries the component type, so a shorter capacity is caught.
    assert_eq!(
        plan_column_norms(DType::C64, &work, 40, &norms, 7, 1),
        Err(Error::OffsetOutOfSpan)
    );
    // The shorter operand rule: the norms must drop exactly the row axis.
    let square = Layout::compact(&[4, 2]).unwrap();
    assert!(plan_column_norms(DType::F64, &work, 40, &square, 8, 0).is_ok());
    let same_rank = Layout::compact(&[5, 4, 2]).unwrap();
    assert_eq!(
        plan_column_norms(DType::F64, &work, 40, &same_rank, 40, 0),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_column_norms(DType::F64, &work, 40, &norms, 8, 5),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_column_norms(DType::F64, &work, 40, &norms, 8, -1),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_column_norms(DType::I32, &work, 40, &norms, 8, 0),
        Err(Error::UnsupportedDType)
    );
    // A step past the rows would leave every lane without an accumulator.
    let flat = Layout::compact(&[2, 3]).unwrap();
    let norms = Layout::compact(&[3]).unwrap();
    assert_eq!(
        plan_column_norms(DType::F32, &flat, 6, &norms, 3, 2),
        Err(Error::ShapeMismatch)
    );
    assert!(plan_column_norms(DType::F32, &flat, 6, &norms, 3, 3)
        .unwrap()
        .is_empty());
}

#[test]
fn select_pivot_requires_matching_arrays_and_capacities() {
    let norms = Layout::compact(&[6, 2]).unwrap();
    let permutation = Layout::compact(&[6, 2]).unwrap();
    let launch = plan_select_pivot(DType::F32, &norms, 12, &permutation, 12, 2, 2, 1).unwrap();
    assert_eq!(launch.grid, plane_grid(2));
    assert_eq!(launch.block, [PLANE_BLOCK, 1, 1]);
    // The flat pivot and status arrays need one word per batch.
    assert_eq!(
        plan_select_pivot(DType::F32, &norms, 12, &permutation, 12, 1, 2, 1),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_select_pivot(DType::F32, &norms, 12, &permutation, 12, 2, 1, 1),
        Err(Error::ShapeMismatch)
    );
    // The permutation is int64 whatever the norm type is.
    assert_eq!(
        plan_select_pivot(DType::F64, &norms, 12, &permutation, 11, 2, 2, 1),
        Err(Error::OffsetOutOfSpan)
    );
    let other = Layout::compact(&[6, 3]).unwrap();
    assert_eq!(
        plan_select_pivot(DType::F32, &norms, 12, &other, 18, 2, 2, 1),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_select_pivot(DType::F32, &norms, 12, &permutation, 12, 2, 2, 7),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_select_pivot(DType::C64, &norms, 12, &permutation, 12, 2, 2, 1),
        Err(Error::UnsupportedDType)
    );
}

#[test]
fn swap_columns_bounds_the_step_and_the_permutation() {
    let work = Layout::compact(&[4, 3, 2]).unwrap();
    let permutation = Layout::compact(&[3, 2]).unwrap();
    let launch = plan_swap_columns(DType::F64, &work, 24, &permutation, 6, 2, 1).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    // rows * batches above one block: 20 rows times 20 batches.
    let big = Layout::compact(&[20, 20, 20]).unwrap();
    let big_permutation = Layout::compact(&[20, 20]).unwrap();
    assert_eq!(
        plan_swap_columns(DType::F64, &big, 8000, &big_permutation, 400, 20, 3)
            .unwrap()
            .grid,
        [2, 1, 1],
        "400 threads at 256 per block"
    );
    assert_eq!(
        plan_swap_columns(DType::F64, &work, 24, &permutation, 6, 2, 3),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_swap_columns(DType::F64, &work, 24, &permutation, 6, 2, -1),
        Err(Error::ShapeMismatch)
    );
    let short = Layout::compact(&[2, 2]).unwrap();
    assert_eq!(
        plan_swap_columns(DType::F64, &work, 24, &short, 4, 2, 0),
        Err(Error::ShapeMismatch)
    );
    // One pivot word per batch, or a batched swap reads past its array.
    assert_eq!(
        plan_swap_columns(DType::F64, &work, 24, &permutation, 6, 1, 1),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn reflector_bounds_the_step_and_the_coefficients() {
    let work = Layout::compact(&[5, 4, 2]).unwrap();
    let coeff = Layout::compact(&[4, 2]).unwrap();
    let launch = plan_reflector(DType::C64, &work, 40, &coeff, 8, 3).unwrap();
    assert_eq!(launch.grid, plane_grid(2));
    assert_eq!(launch.block, [PLANE_BLOCK, 1, 1]);
    // step must stay below the coefficient extent as well as the matrix.
    let short_coeff = Layout::compact(&[2, 2]).unwrap();
    assert_eq!(
        plan_reflector(DType::C64, &work, 40, &short_coeff, 4, 2),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_reflector(DType::C64, &work, 40, &coeff, 8, 4),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_reflector(DType::C64, &work, 40, &coeff, 8, -1),
        Err(Error::ShapeMismatch)
    );
    let batched_coeff = Layout::compact(&[4]).unwrap();
    assert_eq!(
        plan_reflector(DType::C64, &work, 40, &batched_coeff, 4, 0),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn apply_reflector_checks_the_target_window() {
    let packed = Layout::compact(&[5, 4, 2]).unwrap();
    let coeff = Layout::compact(&[4, 2]).unwrap();
    let target = Layout::compact(&[5, 6, 2]).unwrap();
    let launch =
        plan_apply_reflector(DType::F64, &packed, 40, &target, 60, &coeff, 8, 1, 2, 3).unwrap();
    assert_eq!(
        launch.grid,
        plane_grid(6),
        "two batches times three columns"
    );
    // The window must stay inside the target's columns.
    assert_eq!(
        plan_apply_reflector(DType::F64, &packed, 40, &target, 60, &coeff, 8, 1, 4, 3),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_apply_reflector(DType::F64, &packed, 40, &target, 60, &coeff, 8, 1, -1, 3),
        Err(Error::NegativeCount)
    );
    assert_eq!(
        plan_apply_reflector(DType::F64, &packed, 40, &target, 60, &coeff, 8, 1, 0, -3),
        Err(Error::NegativeCount)
    );
    // Rows and batch axes must agree.
    let short = Layout::compact(&[4, 6, 2]).unwrap();
    assert_eq!(
        plan_apply_reflector(DType::F64, &packed, 40, &short, 48, &coeff, 8, 1, 0, 1),
        Err(Error::ShapeMismatch)
    );
    // The coefficient slot must exist for this step.
    assert_eq!(
        plan_apply_reflector(DType::F64, &packed, 40, &target, 60, &coeff, 8, 4, 0, 1),
        Err(Error::ShapeMismatch)
    );
    // The reflector vector lives in packed column `step`, so a step inside the rows
    // but outside the columns is refused.
    let narrow = Layout::compact(&[5, 1, 2]).unwrap();
    let coeff_narrow = Layout::compact(&[4, 2]).unwrap();
    let target_narrow = Layout::compact(&[5, 2, 2]).unwrap();
    assert_eq!(
        plan_apply_reflector(
            DType::F64,
            &narrow,
            10,
            &target_narrow,
            20,
            &coeff_narrow,
            8,
            1,
            0,
            1
        ),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn extract_r_copies_the_upper_triangle_only() {
    let work = Layout::compact(&[5, 4, 2]).unwrap();
    let r = Layout::compact(&[3, 4, 2]).unwrap();
    assert_eq!(
        plan_extract_r(DType::C32, &work, 40, &r, 24).unwrap().grid,
        [1, 1, 1]
    );
    let too_many_rows = Layout::compact(&[6, 4, 2]).unwrap();
    assert_eq!(
        plan_extract_r(DType::C32, &work, 40, &too_many_rows, 48),
        Err(Error::ShapeMismatch)
    );
    let wrong_columns = Layout::compact(&[3, 5, 2]).unwrap();
    assert_eq!(
        plan_extract_r(DType::C32, &work, 40, &wrong_columns, 30),
        Err(Error::ShapeMismatch)
    );
}

#[test]
fn prefix_rank_bounds_the_diagonal_domain() {
    let r = Layout::compact(&[3, 4, 2]).unwrap();
    let launch = plan_prefix_rank(DType::F64, &r, 24, 2, 2, 1e-12, 0.0).unwrap();
    assert_eq!(launch.grid, plane_grid(2));
    assert_eq!(launch.block, [PLANE_BLOCK, 1, 1]);
    // One rank and one status word per batch.
    assert_eq!(
        plan_prefix_rank(DType::F64, &r, 24, 1, 2, 1e-12, 0.0),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_prefix_rank(DType::F64, &r, 24, 2, 1, 1e-12, 0.0),
        Err(Error::ShapeMismatch)
    );
    // More rows than columns would read past the matrix on the diagonal.
    let tall = Layout::compact(&[5, 3, 2]).unwrap();
    assert_eq!(
        plan_prefix_rank(DType::F64, &tall, 30, 2, 2, 1e-12, 0.0),
        Err(Error::ShapeMismatch)
    );
    let empty = Layout::compact(&[0, 3]).unwrap();
    assert_eq!(
        plan_prefix_rank(DType::F64, &empty, 0, 1, 1, 1e-12, 0.0),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_prefix_rank(DType::I64, &r, 24, 2, 2, 1e-12, 0.0),
        Err(Error::UnsupportedDType)
    );
}

// --- Revision 9: dynamic rank -------------------------------------------------

fn wide(extents: &[i64], strides: &[i64], offset: i64) -> WideLayout {
    WideLayout::new(extents.to_vec(), strides.to_vec(), offset).unwrap()
}

fn compact_wide(extents: &[i64]) -> WideLayout {
    WideLayout::compact(extents.to_vec()).unwrap()
}

#[test]
fn general_path_accepts_ranks_above_the_cap() {
    // 26 is the first rank above `MAX_RANK`; only the first axes are non-unit so the
    // element counts stay small.
    for rank in [MAX_RANK + 1, 32] {
        let extents: Vec<i64> = (0..rank)
            .map(|axis| if axis < 4 { 2 + axis as i64 % 3 } else { 1 })
            .collect();
        let layout = compact_wide(&extents);
        let len = layout.element_count().unwrap();

        let launch = plan_fill_zero_view(DType::F64, &layout, len).unwrap();
        assert_eq!(launch.variant, RankVariant::General);
        let launch = plan_materialize_strided(DType::F64, &layout, len).unwrap();
        assert_eq!(launch.variant, RankVariant::General);
        let launch = plan_contiguous_to_view(DType::F64, &layout, len).unwrap();
        assert_eq!(launch.variant, RankVariant::General);
        let launch = plan_strided_to_strided(DType::F64, &layout, len, &layout, len).unwrap();
        assert_eq!(launch.variant, RankVariant::General);

        // Windowing: the output is the first half of every axis.
        let out: Vec<i64> = extents.iter().map(|extent| (extent / 2).max(1)).collect();
        let out_layout = compact_wide(&out);
        let out_len = out_layout.element_count().unwrap();
        let starts = vec![0i64; rank];
        let steps = vec![1i64; rank];
        let launch = plan_slice(
            DType::F64,
            &out_layout,
            out_len,
            &layout,
            len,
            &starts,
            &steps,
        )
        .unwrap();
        assert_eq!(launch.variant, RankVariant::General);

        // Diagonal over the first two axes.
        let mut diagonal_out = extents.clone();
        diagonal_out.remove(1);
        diagonal_out[0] = extents[0].min(extents[1]);
        let diagonal_layout = compact_wide(&diagonal_out);
        let diagonal_len = diagonal_layout.element_count().unwrap();
        let launch = plan_extract_diagonal(
            DType::F64,
            &layout,
            len,
            &diagonal_layout,
            diagonal_len,
            0,
            1,
        )
        .unwrap();
        assert_eq!(launch.variant, RankVariant::General);

        // A reduction keeps the input rank with one unit axis.
        let mut out_extents = extents.clone();
        out_extents[2] = 1;
        let reduce_out = compact_wide(&out_extents);
        let reduce_out_len = reduce_out.element_count().unwrap();
        let launch = plan_reduce(
            DType::F64,
            ReduceOp::Sum,
            ReduceStrategy::Unit,
            &reduce_out,
            reduce_out_len,
            &layout,
            len,
            2,
            32,
        )
        .unwrap();
        assert_eq!(launch.variant, RankVariant::General);

        // The split reduction plans both passes at the same rank.
        let partials = reduction_partials_layout(&layout, 2, 4).unwrap();
        assert_eq!(partials.rank() as usize, rank);
        assert_eq!(partials.extents()[2], 4);
    }
}

#[test]
fn fast_variants_still_report_the_fast_policy() {
    let layout = Layout::compact(&[2, 3, 4]).unwrap();
    let len = layout.element_count().unwrap();
    for launch in [
        plan_materialize_strided(DType::F32, &layout, len).unwrap(),
        plan_contiguous_to_view(DType::F32, &layout, len).unwrap(),
        plan_fill_zero_view(DType::F32, &layout, len).unwrap(),
    ] {
        assert_eq!(launch.variant, RankVariant::Fast);
    }
    // A rank-8 layout in the owned general-path type still selects the fast
    // symbol: the variant follows the ranks, not the host storage type.
    let wide = compact_wide(&[2, 3, 4, 1, 1, 1, 1, 1]);
    assert_eq!(wide.rank(), 8);
    assert_eq!(
        plan_materialize_strided(DType::F32, &wide, wide.element_count().unwrap())
            .unwrap()
            .variant,
        RankVariant::Fast
    );
}

#[test]
fn the_variant_is_general_when_any_participating_rank_is() {
    let out = Layout::compact(&[2, 2]).unwrap();
    let operand = compact_wide(&[vec![2, 2], vec![1; 23], vec![3]].concat());
    let out_len = out.element_count().unwrap();
    let operand_len = operand.element_count().unwrap();
    let launch = plan_materialize_strided(DType::F32, &operand, operand_len).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    assert_eq!(
        RankVariant::select(&[out.as_ref(), operand.as_ref()], &[]),
        RankVariant::General
    );
    assert_eq!(RankVariant::select(&[out.as_ref()], &[]), RankVariant::Fast);
    assert_eq!(RankVariant::select(&[], &[26]), RankVariant::General);
    // A strided-to-strided plan whose two layouts share extents still takes the
    // general symbol when the shared rank is above the fast bound.
    let launch =
        plan_strided_to_strided(DType::F32, &operand, operand_len, &operand, operand_len).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    let _ = out_len;
}

#[test]
fn geometry_packing_follows_the_documented_order() {
    let layout = wide(&[2, 3, 4], &[1, 2, 6], 5);
    assert_eq!(layout.as_ref().pack(), vec![2, 3, 4, 1, 2, 6]);

    let plan = GatherPlan {
        window_dims: vec![0, 2],
        offset_dims: vec![1, 3],
        start_index_map: vec![1],
        slice_sizes: vec![1, 2, 3, 4],
        index_vector_dim: 1,
    };
    assert_eq!(pack_gather_plan(&plan), vec![0, 2, 1, 3, 1, 1, 2, 3, 4]);

    let plan = ScatterPlan {
        window_dims: vec![0, 2],
        update_window_dims: vec![0, 1],
        scatter_dims: vec![1],
        index_vector_dim: 2,
    };
    assert_eq!(pack_scatter_plan(&plan), vec![0, 2, 0, 1, 1]);
}

#[test]
fn general_geometry_rejects_an_unrepresentable_rank_or_length() {
    // The `_any` ABI carries the rank as an `int`; a length that does not fit is
    // refused instead of truncated.
    let dummy = 0i64;
    assert!(matches!(
        CAxisValuesAny::new(usize::MAX, &dummy),
        Err(Error::Overflow)
    ));
    // An extent product that leaves i64 is refused by the layout itself.
    let huge = WideLayout::new(vec![1i64 << 40, 1i64 << 40], vec![1, 1], 0).unwrap();
    assert!(matches!(huge.element_count(), Err(Error::Overflow)));
    assert_eq!(huge.rank(), 2);
}

#[test]
fn general_entries_mirror_their_fast_dtype_matrix() {
    for entry in GeneralEntry::ALL {
        assert_eq!(
            entry.fast(),
            Entry::ALL
                .iter()
                .copied()
                .find(|fast| fast.name() == entry.fast().name())
                .unwrap()
        );
        for dtype in entry.fast().supported_dtypes() {
            assert!(entry.supports(*dtype), "{} {dtype:?}", entry.name());
        }
    }
}

// --- Revision 10: the remaining families and the inventory proof --------------

/// Pinned row count of `tests/data/tenferro-cuda-inventory.tsv`: the number of
/// `#[cube(launch_unchecked)]` entries in `tenferro-rs@14bc1ab9`'s CUDA kernel
/// library. A change here means the pinned inventory moved, not that the mapping
/// shrank.
const PINNED_INVENTORY_ROWS: usize = 173;

/// Named vendor routes: operations tenferro serves from a library call rather than a
/// CubeCL kernel, so they never appear in the kernel inventory but must be
/// resolvable when a caller maps an operation.
const VENDOR_ROUTES: [&str; 5] = ["cuBLAS", "cuBLASLt", "cuTENSOR", "cuSOLVER", "cuFFT"];

fn exported_names() -> Vec<&'static str> {
    Entry::ALL
        .iter()
        .map(|entry| entry.name())
        .chain(GeneralEntry::ALL.iter().map(|entry| entry.name()))
        .collect()
}

#[test]
fn every_pinned_tenferro_cuda_kernel_resolves_to_an_entry() {
    // The pinned source document is the authority for kind, source file and line.
    let document = include_str!("../docs/kernel-inventory.md");
    let mut documented: Vec<(String, String, String, u32)> = Vec::new();
    let mut source = String::new();
    for line in document.lines() {
        if let Some(rest) = line.strip_prefix("## ") {
            // The section heading is a path; the file name is the stable identity.
            source = rest.trim().rsplit('/').next().unwrap_or(rest).to_string();
            continue;
        }
        if !line.starts_with("| `") {
            continue;
        }
        let mut parts = line.split('|');
        let _leading = parts.next();
        let name = parts.next().unwrap_or_default().trim().trim_matches('`');
        let kind = parts.next().unwrap_or_default().trim();
        assert!(!name.is_empty(), "malformed inventory row: {line}");
        if !matches!(kind, "entry" | "macro_entry") {
            continue;
        }
        let cell = parts.next().unwrap_or_default();
        let pinned_line: u32 = cell
            .split("[L")
            .nth(1)
            .and_then(|rest| rest.split(']').next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("{name}: the pinned row has no line number"));
        assert!(
            pinned_line > 0,
            "{name}: the pinned line number must be positive"
        );
        documented.push((
            name.to_string(),
            kind.to_string(),
            source.clone(),
            pinned_line,
        ));
    }
    documented.sort();
    documented.dedup();
    assert!(
        !documented.is_empty(),
        "docs/kernel-inventory.md was not parsed"
    );

    let names = exported_names();
    let inventory = include_str!("data/tenferro-cuda-inventory.tsv");
    let mut rows = 0;
    let mut symbols: Vec<String> = Vec::new();
    for (index, line) in inventory.lines().enumerate() {
        if line.starts_with('#') || line.is_empty() || line.starts_with("symbol\t") {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 6, "line {index}: malformed inventory row");
        let (symbol, kind, source, line_no, target) =
            (fields[0], fields[1], fields[2], fields[3], fields[4]);
        assert!(!fields[5].is_empty(), "{symbol}: the mapping needs a note");
        assert!(
            matches!(kind, "entry" | "macro_entry"),
            "{symbol}: kind {kind} is not a launch, so it cannot be silently dropped"
        );
        let parsed_line: u32 = line_no
            .parse()
            .unwrap_or_else(|_| panic!("{symbol}: line number malformed"));
        assert!(parsed_line > 0, "{symbol}: line number must be pinned");
        let pinned = documented
            .iter()
            .find(|(name, ..)| name == symbol)
            .unwrap_or_else(|| panic!("{symbol}: not in docs/kernel-inventory.md"));
        assert_eq!(
            pinned.1, kind,
            "{symbol}: kind disagrees with the pinned inventory"
        );
        assert_eq!(
            pinned.2, source,
            "{symbol}: source disagrees with the pinned inventory"
        );
        assert_eq!(
            pinned.3, parsed_line,
            "{symbol}: line disagrees with the pinned inventory"
        );
        if let Some(route) = target.strip_prefix("vendor:") {
            assert!(
                VENDOR_ROUTES.contains(&route),
                "{symbol}: unknown vendor route {route}"
            );
        } else {
            let symbol_name = format!("t4a_cuda_{target}");
            assert!(
                names.contains(&symbol_name.as_str()),
                "{symbol}: target {target} is not an exported entry"
            );
        }
        rows += 1;
        symbols.push(symbol.to_string());
    }
    assert_eq!(
        rows, PINNED_INVENTORY_ROWS,
        "the pinned inventory row count changed"
    );
    symbols.sort();
    symbols.dedup();
    assert_eq!(
        symbols.len(),
        PINNED_INVENTORY_ROWS,
        "the pinned inventory has duplicate symbols"
    );
    let documented_names: Vec<String> = documented.iter().map(|row| row.0.clone()).collect();
    assert_eq!(
        documented_names, symbols,
        "docs/kernel-inventory.md and the pinned mapping disagree"
    );

    // Reverse direction: every fast entry is either mapped from the pinned baseline
    // inventory or introduced by later ABI revisions. Revision 11's entries are
    // ABI-introduced: the pinned inventory is tenferro's historical kernel list and
    // does not name a layout-taking triangle view or a window write. Revision 15's
    // layout-taking elementwise entries, revision 16's tiled twins, and revision 18's
    // softmax/norm row families are ABI-introduced too.
    let without_baseline = [
        "t4a_cuda_tril_view",
        "t4a_cuda_triu_view",
        "t4a_cuda_dynamic_update_slice",
        "t4a_cuda_strided_unary",
        "t4a_cuda_strided_binary",
        "t4a_cuda_strided_compare",
        "t4a_cuda_strided_select",
        "t4a_cuda_tiled_unary",
        "t4a_cuda_tiled_binary",
        "t4a_cuda_softmax_forward",
        "t4a_cuda_softmax_forward_partials",
        "t4a_cuda_softmax_forward_combine",
        "t4a_cuda_softmax_vjp",
        "t4a_cuda_softmax_vjp_partials",
        "t4a_cuda_softmax_vjp_combine",
        "t4a_cuda_norm_forward",
        "t4a_cuda_norm_forward_partials",
        "t4a_cuda_norm_forward_combine",
        "t4a_cuda_norm_vjp_input",
        "t4a_cuda_norm_vjp_input_partials",
        "t4a_cuda_norm_vjp_input_combine",
        "t4a_cuda_norm_vjp_params_partials",
        "t4a_cuda_norm_vjp_params_combine",
    ];
    for entry in Entry::ALL {
        let name = entry.name();
        let target = name.strip_prefix("t4a_cuda_").unwrap();
        let used = inventory
            .lines()
            .filter(|line| !line.starts_with('#'))
            .any(|line| line.split('\t').nth(4) == Some(target));
        assert!(
            used || without_baseline.contains(&name),
            "{} has no baseline kernel mapping and is not listed as ABI-introduced",
            entry.name()
        );
    }
}

#[test]
fn every_inventory_symbol_is_mapped_ported_or_excluded() {
    let document = include_str!("../docs/kernel-inventory.md");
    let json = include_str!("../docs/kernel-inventory.json");
    let names = exported_names();
    let header = t4a_cuda_kernels::source::ABI_HEADER;
    let all_sources: String = t4a_cuda_kernels::source::MODULES
        .iter()
        .map(|module| module.source)
        .collect();

    let mut total = 0usize;
    let mut entries = 0usize;
    let mut helpers = 0usize;
    let mut ported = 0usize;
    let mut excluded = 0usize;
    let mut md_rows: Vec<(String, String, String)> = Vec::new();

    for line in document.lines() {
        if !line.starts_with("| `") {
            continue;
        }
        let cols: Vec<&str> = line.split('|').map(str::trim).collect();
        // Leading empty + 5 columns + trailing empty.
        assert!(
            cols.len() >= 7,
            "inventory row missing Status or Target/Reason columns: {line}"
        );
        let symbol = cols[1].trim_matches('`');
        let kind = cols[2];
        let status = cols[4];
        let detail = cols[5];
        assert!(
            matches!(kind, "entry" | "macro_entry" | "helper"),
            "{symbol}: unexpected kind {kind}"
        );
        assert!(
            matches!(status, "ported" | "excluded"),
            "{symbol}: status must be `ported` or `excluded`, got {status:?}"
        );
        assert!(
            !detail.is_empty(),
            "{symbol}: Target / Reason must not be empty"
        );
        // Every `t4a_cuda_*` symbol referenced in the target/reason must exist in the crate
        // (exported CUDA entry, `_any` twin, ABI header helper, or kernel translation unit).
        for token in detail.split('`').skip(1).step_by(2) {
            if let Some(base) = token.strip_prefix("t4a_cuda_") {
                let ident: String = base
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                let full = format!("t4a_cuda_{ident}");
                assert!(
                    names.contains(&full.as_str())
                        || header.contains(&full)
                        || all_sources.contains(&full),
                    "{symbol}: referenced CUDA symbol `{full}` does not exist in crate sources"
                );
            }
        }
        total += 1;
        if kind == "helper" {
            helpers += 1;
        } else {
            entries += 1;
        }
        if status == "ported" {
            ported += 1;
        } else {
            excluded += 1;
        }
        md_rows.push((symbol.to_string(), kind.to_string(), status.to_string()));
    }

    assert_eq!(entries, PINNED_INVENTORY_ROWS);
    assert_eq!(helpers, 40);
    assert_eq!(total, 213);
    assert_eq!(ported, 208);
    assert_eq!(excluded, 5);

    // Cross-check docs/kernel-inventory.json against docs/kernel-inventory.md without
    // adding a JSON parser dependency: extract each function object's (name, kind, status).
    let mut json_rows: Vec<(String, String, String)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_kind: Option<String> = None;
    for raw in json.lines() {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("\"name\": \"") {
            cur_name = Some(rest.trim_end_matches([',', '"']).to_string());
        } else if let Some(rest) = trimmed.strip_prefix("\"kind\": \"") {
            cur_kind = Some(rest.trim_end_matches([',', '"']).to_string());
        } else if let Some(rest) = trimmed.strip_prefix("\"status\": \"") {
            if let (Some(name), Some(kind)) = (cur_name.take(), cur_kind.take()) {
                let status = rest.trim_end_matches([',', '"']).to_string();
                json_rows.push((name, kind, status));
            }
        }
    }
    assert_eq!(
        json_rows, md_rows,
        "docs/kernel-inventory.json and docs/kernel-inventory.md must agree on every symbol"
    );
}

#[test]
fn readme_lists_every_supported_entry() {
    let readme = include_str!("../README.md");
    for entry in Entry::ALL {
        let symbol = entry.name();
        assert!(
            readme.contains(&format!("`{symbol}`")),
            "README.md does not list CUDA entry `{symbol}`"
        );
    }
    assert!(
        readme.contains(&format!("`{}`", t4a_cuda_kernels::FUSION_ENTRY)),
        "README.md does not list fusion entry `{}`",
        t4a_cuda_kernels::FUSION_ENTRY
    );
    for &(_, symbol) in t4a_cuda_kernels::metal::SYMBOLS {
        assert!(
            readme.contains(&format!("`{symbol}`")),
            "README.md does not list Metal entry `{symbol}`"
        );
    }
}

#[test]
fn broadcast_in_dim_plans_the_rank_map() {
    let out = Layout::compact(&[2, 3]).unwrap();
    let input = Layout::compact(&[2]).unwrap();
    // input axis 0 lands on destination axis 0 (extents agree); on axis 1 the input
    // extent 2 would face destination extent 3, which is refused below.
    let launch = plan_broadcast_in_dim(DType::F64, &out, 6, &input, 2, &[0]).unwrap();
    assert_eq!(launch.variant, RankVariant::Fast);
    // Out-of-range destination axis.
    assert!(matches!(
        plan_broadcast_in_dim(DType::F64, &out, 6, &input, 2, &[2]),
        Err(Error::InvalidAxis)
    ));
    // A repeated destination axis (extents agree, so only the duplicate can fail).
    let input2 = Layout::compact(&[2, 2]).unwrap();
    assert!(matches!(
        plan_broadcast_in_dim(DType::F64, &out, 6, &input2, 4, &[0, 0]),
        Err(Error::DuplicateAxis)
    ));
    // An input extent that is neither the destination extent nor one.
    assert!(matches!(
        plan_broadcast_in_dim(DType::F64, &out, 6, &input, 2, &[1]),
        Err(Error::ShapeMismatch)
    ));
    let input3 = Layout::compact(&[3]).unwrap();
    assert!(plan_broadcast_in_dim(DType::F64, &out, 6, &input3, 3, &[1]).is_ok());
    // The map must name one axis per input axis.
    assert!(matches!(
        plan_broadcast_in_dim(DType::F64, &out, 6, &input2, 4, &[0]),
        Err(Error::RankLength)
    ));
    // A scalar input (rank 0) broadcasts to every destination element.
    let scalar = Layout::compact(&[]).unwrap();
    assert!(plan_broadcast_in_dim(DType::F64, &out, 6, &scalar, 1, &[]).is_ok());
    // Rank 26 (one above the cap) takes the general path.
    let wide_out = WideLayout::compact([vec![2; 8], vec![1; 18]].concat()).unwrap();
    let wide_in = WideLayout::compact([vec![2; 8], vec![1; 18]].concat()).unwrap();
    let dims: Vec<i64> = (0..26).collect();
    let len = wide_out.element_count().unwrap();
    let launch = plan_broadcast_in_dim(DType::F64, &wide_out, len, &wide_in, len, &dims).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    // An extent product that leaves i64 is refused: the compactness walk or the
    // element count overflows first, and both are typed errors.
    let huge = WideLayout::new(vec![1i64 << 40, 1i64 << 40], vec![1, 1i64 << 40], 0).unwrap();
    let huge_in = WideLayout::compact(vec![1, 1]).unwrap();
    assert!(matches!(
        plan_broadcast_in_dim(DType::F64, &huge, 1, &huge_in, 1, &[0, 1]),
        Err(Error::Overflow) | Err(Error::NotCompact)
    ));
}

#[test]
fn concatenate_copy_plans_the_axis_offset() {
    let out = Layout::compact(&[2, 5]).unwrap();
    let input = Layout::compact(&[2, 3]).unwrap();
    let launch = plan_concatenate_copy(DType::F64, &out, 10, &input, 6, 1, 2).unwrap();
    assert_eq!(launch.variant, RankVariant::Fast);
    // The shifted input must fit the destination axis.
    assert!(matches!(
        plan_concatenate_copy(DType::F64, &out, 10, &input, 6, 1, 3),
        Err(Error::ShapeMismatch)
    ));
    // A negative offset, an axis outside the rank, and a differing other axis.
    assert!(matches!(
        plan_concatenate_copy(DType::F64, &out, 10, &input, 6, 1, -1),
        Err(Error::NegativeCount)
    ));
    assert!(matches!(
        plan_concatenate_copy(DType::F64, &out, 10, &input, 6, 2, 0),
        Err(Error::InvalidAxis)
    ));
    let other = Layout::compact(&[3, 3]).unwrap();
    assert!(matches!(
        plan_concatenate_copy(DType::F64, &out, 10, &other, 9, 1, 0),
        Err(Error::ShapeMismatch)
    ));
    // Rank 26 is general and fits when the shifted axis has room.
    let wide_out = WideLayout::compact([vec![2; 4], vec![1; 22]].concat()).unwrap();
    let wide_in = WideLayout::compact([vec![2; 4], vec![1; 22]].concat()).unwrap();
    let len = wide_in.element_count().unwrap();
    let out_len = wide_out.element_count().unwrap();
    let launch =
        plan_concatenate_copy(DType::F64, &wide_out, out_len, &wide_in, len, 3, 0).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    // Overflow of the shifted end.
    let edge = wide(&[i64::MAX / 2, 2], &[1, i64::MAX / 2], 0);
    let edge_in = wide(&[i64::MAX / 2, 2], &[1, i64::MAX / 2], 0);
    assert!(matches!(
        plan_concatenate_copy(DType::F64, &edge, 1, &edge_in, 1, 0, 1),
        Err(Error::Overflow) | Err(Error::ShapeMismatch)
    ));
}

#[test]
fn a_reversed_layout_is_a_strided_movement_plan() {
    // Reversal: offset' += (extent - 1) * stride, then stride = -stride.
    let extents = [3i64, 4];
    let strides = [1i64, 3];
    let offset = 0i64;
    let mut reversed_strides = strides;
    let mut reversed_offset = offset;
    for axis in 0..extents.len() {
        reversed_offset += (extents[axis] - 1) * strides[axis];
        reversed_strides[axis] = -strides[axis];
    }
    let compact = Layout::new(&extents, &strides, offset).unwrap();
    let reversed = Layout::new(&extents, &reversed_strides, reversed_offset).unwrap();
    let len = compact.element_count().unwrap();
    assert!(plan_materialize_strided(DType::F64, &reversed, len).is_ok());
    assert!(plan_contiguous_to_view(DType::F64, &reversed, len).is_ok());
    // The reversed view visits the compact elements in reverse order per axis.
    let indices = |layout: &Layout| -> Vec<i64> {
        let count = layout.element_count().unwrap();
        (0..count)
            .map(|flat| {
                let mut rest = flat;
                let mut index = layout.offset();
                for axis in 0..layout.rank() as usize {
                    let coordinate = rest % layout.extents()[axis];
                    rest /= layout.extents()[axis];
                    index += coordinate * layout.strides()[axis];
                }
                index
            })
            .collect()
    };
    let visited: Vec<i64> = indices(&reversed);
    let forward: Vec<i64> = indices(&compact);
    assert_eq!(visited.len(), forward.len());
    let mut sorted = visited.clone();
    sorted.sort();
    assert_eq!(
        sorted, forward,
        "a reversal is a permutation of the same elements"
    );
    assert_ne!(visited, forward);
}

// --- Exposed kernel sources ---------------------------------------------------

#[test]
fn the_random_header_is_exposed_and_includes_nothing() {
    use t4a_cuda_kernels::source::CBRNG_HEADER;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::read_to_string(root.join("cuda/include/t4a/cbrng.cuh")).expect("header");
    assert_eq!(CBRNG_HEADER, file, "the embedded header must be the file");
    // The same text must compile under NVRTC, where standard headers are not
    // guaranteed, and it does not depend on the ABI header.
    assert!(
        !CBRNG_HEADER
            .lines()
            .any(|l| l.trim_start().starts_with("#include")),
        "the random header includes nothing"
    );
    assert!(!CBRNG_HEADER.contains("t4a/abi.cuh>"));
}

#[test]
fn the_exposed_sources_match_the_files() {
    use std::fs;
    use t4a_cuda_kernels::source::{compose, module_of, ABI_HEADER, MODULES};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let header = fs::read_to_string(root.join("cuda/include/t4a/abi.cuh")).expect("header");
    assert_eq!(ABI_HEADER, header, "the embedded header must be the file");

    let mut files: Vec<String> = fs::read_dir(root.join("cuda/src"))
        .expect("cuda/src")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension()? == "cu").then(|| path.file_stem()?.to_str().map(str::to_string))?
        })
        .collect();
    files.sort();
    let mut modules: Vec<String> = MODULES
        .iter()
        .map(|module| module.name.to_string())
        .collect();
    modules.sort();
    assert_eq!(
        modules, files,
        "every translation unit is exposed exactly once"
    );

    for module in MODULES {
        let file = fs::read_to_string(root.join(format!("cuda/src/{}.cu", module.name)))
            .expect("module source");
        assert_eq!(module.source, file, "{} differs from its file", module.name);
        let composed = compose(module);
        assert!(composed.starts_with(ABI_HEADER));
        assert!(!composed.contains(t4a_cuda_kernels::source::INCLUDE_LINE));
        // Everything except the include line is carried over verbatim.
        for line in module.source.lines() {
            if line.trim() == t4a_cuda_kernels::source::INCLUDE_LINE {
                continue;
            }
            assert!(composed.contains(line), "{} lost a line", module.name);
        }
        assert!(!module.source.is_empty());
    }

    // Every entry resolves to the module that exports it, and only that one.
    for entry in Entry::ALL {
        let module = module_of(entry).unwrap_or_else(|| panic!("{} has no module", entry.name()));
        let declaration = format!("{}(", entry.name());
        assert!(module.source.contains(&declaration));
        let owners: Vec<&str> = MODULES
            .iter()
            .filter(|candidate| candidate.source.contains(&declaration))
            .map(|candidate| candidate.name)
            .collect();
        assert_eq!(
            owners,
            vec![module.name],
            "{} is exported twice",
            entry.name()
        );
    }
}

// --- revision 11: triangle views and the window write -----------------------

use t4a_cuda_kernels::{
    plan_dynamic_update_slice, plan_tril_view, plan_triu_view, GeneralEntry as GeneralTwin,
};

#[test]
fn revision_eleven_entries_are_in_the_manifest() {
    for (entry, name, general) in [
        (
            Entry::TrilView,
            "t4a_cuda_tril_view",
            "t4a_cuda_tril_view_any",
        ),
        (
            Entry::TriuView,
            "t4a_cuda_triu_view",
            "t4a_cuda_triu_view_any",
        ),
        (
            Entry::DynamicUpdateSlice,
            "t4a_cuda_dynamic_update_slice",
            "t4a_cuda_dynamic_update_slice_any",
        ),
    ] {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
        // The layout-taking and window entries are whole-view/whole-update
        // bodies, not flat element-wise ones.
        assert!(!entry.is_elementwise());
        assert_eq!(entry.supported_dtypes(), &DType::ALL);
        let twin = entry.general().expect("a general-path twin");
        assert_eq!(twin.name(), general);
        assert!(GeneralTwin::ALL.contains(twin));
        assert_eq!(twin.fast(), entry);
    }
}

/// A compact `Layout` of `extents` at offset zero, for the small-rank cases.
fn compact(extents: &[i64]) -> Layout {
    Layout::compact(extents).unwrap()
}

/// A rank-9 compact `WideLayout` of `extents`, so the planner must select the
/// general path.
fn wide_compact(extents: &[i64]) -> WideLayout {
    WideLayout::compact(extents.to_vec()).unwrap()
}

#[test]
fn triangular_views_read_through_the_input_layout() {
    // A compact input: the whole output is planned, one block per 256 elements.
    let input = compact(&[3, 4]);
    let launch = plan_tril_view(DType::F32, 12, &input, 12).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert_eq!(launch.variant, RankVariant::Fast);

    // Transposed, offset, negative-stride and zero-stride inputs are read
    // through their own layout, so only the reachable span has to fit.
    for (extents, strides, offset, in_len) in [
        (vec![3i64, 4], vec![1i64, 3], 0i64, 12i64),
        (vec![3, 4], vec![4, -1], 3, 12),
        (vec![2, 3], vec![1, 0], 0, 3),
        (vec![4, 4], vec![1, 4], 5, 21),
    ] {
        let strided = Layout::new(&extents, &strides, offset).unwrap();
        let count = strided.element_count().unwrap();
        assert!(
            plan_triu_view(DType::C64, count, &strided, in_len).is_ok(),
            "{extents:?} {strides:?} {offset}"
        );
    }

    // The output is the compact form of the input's extents, so a shorter
    // output allocation is refused and a longer one is the caller's slack.
    assert_eq!(
        plan_tril_view(DType::F32, 11, &input, 12),
        Err(Error::OffsetOutOfSpan)
    );
    assert!(plan_tril_view(DType::F32, 13, &input, 12).is_ok());
    // An input span outside its allocation is refused.
    assert_eq!(
        plan_tril_view(DType::F32, 12, &input, 11),
        Err(Error::OffsetOutOfSpan)
    );
    // The mask needs axes 0 and 1.
    let vector = compact(&[4]);
    let scalar = Layout::new(&[], &[], 0).unwrap();
    assert_eq!(
        plan_tril_view(DType::F32, 4, &vector, 4),
        Err(Error::RankOutOfRange)
    );
    assert_eq!(
        plan_triu_view(DType::F32, 1, &scalar, 1),
        Err(Error::RankOutOfRange)
    );
    // An empty input plans no launch.
    let empty = compact(&[0, 4]);
    assert!(plan_tril_view(DType::Bool, 0, &empty, 0)
        .unwrap()
        .is_empty());

    // Every dtype, Bool and complex included.
    for dtype in DType::ALL {
        assert!(plan_triu_view(dtype, 12, &input, 12).is_ok(), "{dtype:?}");
    }

    // The launch is derived from the element count, not a constant: 1 vs ~1e6.
    let one = compact(&[1, 1]);
    assert_eq!(
        plan_tril_view(DType::F64, 1, &one, 1).unwrap().grid,
        [1, 1, 1]
    );
    let million = wide_compact(&[1000, 1000]);
    assert_eq!(
        plan_tril_view(DType::F64, 1_000_000, &million, 1_000_000)
            .unwrap()
            .grid,
        [3907, 1, 1]
    );
    // Rank 26 selects the general symbol; rank 25 still selects the fast one.
    let nine = wide_compact(&[vec![2; 8], vec![3], vec![1; 17]].concat());
    assert_eq!(nine.element_count().unwrap(), 768);
    let launch = plan_triu_view(DType::F32, 768, &nine, 768).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    let eight = wide_compact(&[vec![2; 7], vec![3], vec![1; 17]].concat());
    assert_eq!(
        plan_triu_view(DType::F32, 384, &eight, 384)
            .unwrap()
            .variant,
        RankVariant::Fast
    );
}

#[test]
fn dynamic_update_slice_plans_the_update_domain() {
    let out = compact(&[6, 5]);
    let update = Layout::new(&[2, 3], &[1, 2], 1).unwrap();
    let launch =
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &update, 8, 2).unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);

    // Every index route, and Bool is not one of them.
    for index_dtype in [DType::F32, DType::F64, DType::I32, DType::I64] {
        assert!(
            plan_dynamic_update_slice(DType::I32, index_dtype, &out, 30, &update, 8, 2).is_ok(),
            "{index_dtype:?}"
        );
    }
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::Bool, &out, 30, &update, 8, 2),
        Err(Error::UnsupportedDType)
    );
    // Every data dtype, Bool included.
    for dtype in DType::ALL {
        assert!(
            plan_dynamic_update_slice(dtype, DType::F32, &out, 30, &update, 8, 2).is_ok(),
            "{dtype:?}"
        );
    }

    // The destination must be compact; the update keeps its signed strides.
    let strided_out = Layout::new(&[6, 5], &[1, 7], 0).unwrap();
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &strided_out, 30, &update, 8, 2),
        Err(Error::NotCompact)
    );
    let transposed = Layout::new(&[3, 2], &[1, 3], 0).unwrap();
    assert!(plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &transposed, 6, 2).is_ok());
    let broadcast = Layout::new(&[1, 1], &[0, 0], 0).unwrap();
    assert!(plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &broadcast, 1, 2).is_ok());

    // Ranks and window extents must agree with the destination.
    let rank_three = Layout::compact(&[2, 3, 1]).unwrap();
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &rank_three, 6, 3),
        Err(Error::RankLength)
    );
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &update, 8, 3),
        Err(Error::RankLength)
    );
    let too_wide = Layout::compact(&[2, 6]).unwrap();
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &too_wide, 12, 2),
        Err(Error::ShapeMismatch)
    );

    // Both spans are checked against the caller's allocation lengths.
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 29, &update, 8, 2),
        Err(Error::OffsetOutOfSpan)
    );
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &update, 5, 2),
        Err(Error::OffsetOutOfSpan)
    );

    // An empty update writes nothing and plans no launch, whatever the operand.
    let empty = Layout::compact(&[0, 3]).unwrap();
    assert!(
        plan_dynamic_update_slice(DType::F64, DType::I64, &out, 30, &empty, 0, 2)
            .unwrap()
            .is_empty()
    );
    // A rank-0 update writes one element and needs no start.
    let scalar = Layout::new(&[], &[], 0).unwrap();
    assert_eq!(
        plan_dynamic_update_slice(DType::F64, DType::F64, &scalar, 1, &scalar, 1, 0)
            .unwrap()
            .grid,
        [1, 1, 1]
    );

    // Rank 26 selects the general symbol and its geometry is carried in device
    // memory; the update extent is checked on the non-unit high axis.
    let mut nine_extents = vec![2i64; 8];
    nine_extents[7] = 3;
    nine_extents.extend(vec![1i64; 18]);
    let nine = wide_compact(&nine_extents);
    let mut update_extents = vec![1i64; 26];
    update_extents[7] = 2;
    let update_nine = wide_compact(&update_extents);
    let launch =
        plan_dynamic_update_slice(DType::F32, DType::I32, &nine, 384, &update_nine, 2, 26).unwrap();
    assert_eq!(launch.variant, RankVariant::General);
    assert_eq!(launch.grid, [1, 1, 1]);
    let mut too_wide_extents = vec![1i64; 26];
    too_wide_extents[7] = 4;
    let too_wide_nine = wide_compact(&too_wide_extents);
    assert_eq!(
        plan_dynamic_update_slice(DType::F32, DType::I32, &nine, 384, &too_wide_nine, 4, 26),
        Err(Error::ShapeMismatch)
    );

    // The grid follows the update count: 1 vs ~1e6 elements.
    let big_out = wide_compact(&[1000, 1000]);
    let one = Layout::compact(&[1, 1]).unwrap();
    assert_eq!(
        plan_dynamic_update_slice(DType::F32, DType::I64, &big_out, 1_000_000, &one, 1, 2)
            .unwrap()
            .grid,
        [1, 1, 1]
    );
    assert_eq!(
        plan_dynamic_update_slice(
            DType::F32,
            DType::I64,
            &big_out,
            1_000_000,
            &big_out,
            1_000_000,
            2
        )
        .unwrap()
        .grid,
        [3907, 1, 1]
    );
}

#[test]
fn combine_pass_widens_only_for_long_partials_and_not_for_prod() {
    // One output, so the combine pass folds exactly `splits` partials.
    let out_layout = Layout::compact(&[1]).unwrap();
    for (len, want_splits, want_block) in [
        (8_448i64, 33i64, 32u32), // 33 partials: baseline geometry
        (16_384, 64, 64),         // the narrowest wide block
        (1_048_576, 4096, 512),   // the widest block the policy reaches
    ] {
        let in_layout = Layout::compact(&[len]).unwrap();
        for op in [
            ReduceOp::Sum,
            ReduceOp::Max,
            ReduceOp::Min,
            ReduceOp::SumSquares,
        ] {
            let plan =
                plan_reduction(DType::F64, op, &out_layout, 1, &in_layout, len, 0, 32).unwrap();
            let ReductionPlan::Split {
                split,
                combine_strategy,
                pass2,
                ..
            } = plan
            else {
                panic!("len {len} must split");
            };
            assert_eq!(split.splits, want_splits, "len {len} {op:?}");
            assert_eq!(combine_strategy, ReduceStrategy::Plane, "len {len} {op:?}");
            assert_eq!(pass2.block, [want_block, 1, 1], "len {len} {op:?}");
        }
        // Prod keeps the baseline split count and combine geometry.
        let plan = plan_reduction(
            DType::F64,
            ReduceOp::Prod,
            &out_layout,
            1,
            &in_layout,
            len,
            0,
            32,
        )
        .unwrap();
        let ReductionPlan::Split { pass2, .. } = plan else {
            panic!("len {len} must split Prod");
        };
        assert_eq!(
            pass2.block,
            [32, 1, 1],
            "Prod keeps the baseline combine block"
        );
    }
}

#[test]
fn wide_combine_widths_are_plane_only_and_bounded() {
    let out_layout = Layout::compact(&[1]).unwrap();
    let in_layout = Layout::compact(&[1024]).unwrap();
    // A wide Plane block is a valid planning request (the combine pass uses one) ...
    assert!(plan_reduce(
        DType::F64,
        ReduceOp::Sum,
        ReduceStrategy::Plane,
        &out_layout,
        1,
        &in_layout,
        1024,
        0,
        512,
    )
    .is_ok());
    // ... but never for Unit, and never above the widest documented block.
    assert!(plan_reduce(
        DType::F64,
        ReduceOp::Sum,
        ReduceStrategy::Unit,
        &out_layout,
        1,
        &in_layout,
        1024,
        0,
        64,
    )
    .is_err());
    assert!(plan_reduce(
        DType::F64,
        ReduceOp::Sum,
        ReduceStrategy::Plane,
        &out_layout,
        1,
        &in_layout,
        1024,
        0,
        1024,
    )
    .is_err());
}

/// The body of the first function in `source` whose signature contains `signature`.
fn function_body<'a>(source: &'a str, signature: &str) -> &'a str {
    let start = source.find(signature).expect("function signature");
    let open = start + source[start..].find('{').expect("function body");
    let mut depth = 0usize;
    for (offset, byte) in source[open..].bytes().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[open..=open + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated function body");
}

#[test]
fn pass1_checks_the_axis_stride_before_forming_a_chunk_pointer() {
    // `in + in_base + start` is only an address inside the input when the axis is
    // contiguous: with a broadcast (stride 0) or reversed (stride -1) axis of a split
    // reduction, `start` is a logical position, and the pointer can land outside the
    // allocation (for example `in + 256` for a one-element input broadcast to 512). Forming
    // such a pointer is undefined behaviour even if it is never dereferenced, so the pass-1
    // dispatch must form the chunk pointer only once the stride is known to be 1.
    //
    // The device cannot observe that UB, and a text check passes a hoisted pointer. So this
    // test executes the dispatch itself: the actual `t4a_cuda_partials_walk` definition from
    // `reduce.cu`, compiled as host C++ with only its `in` parameter retyped to a pointer that
    // records every `+` landing outside its allocation and every conversion back to a raw
    // `const T*`. Its callees are stubs that report which walk was chosen. The two review
    // witnesses must form no out-of-range pointer, convert `in` to no raw pointer at all (raw
    // arithmetic after a conversion would escape the bounds check: `const T* base = in +
    // in_base; const T* chunk = base + start;`), and take the serial walk; a contiguous chunk
    // must take the vector walk.
    let source = include_str!("../cuda/src/reduce.cu");
    let signature = "template <typename Fold, typename T>\n\
                     __device__ __forceinline__ T t4a_cuda_partials_walk(";
    let start = source
        .find(signature)
        .expect("the pass-1 dispatch definition");
    let body = function_body(&source[start..], signature);
    let end = source[start..]
        .find(body)
        .expect("body inside the definition")
        + body.len();
    let definition = &source[start..start + end];
    assert_eq!(
        definition.matches("const T* in,").count(),
        1,
        "the dispatch takes `const T* in`:\n{definition}"
    );
    let definition = definition
        .replacen("__device__ __forceinline__", "inline", 1)
        .replacen("const T* in,", "CheckedPtr<T> in,", 1);

    let (ok, output) = run_pointer_guard_probe(&definition, "dispatch");
    assert!(
        ok,
        "the pass-1 dispatch forms an out-of-range chunk pointer, derives a raw pointer on a \
         non-contiguous axis, or picks the wrong walk:\n{output}"
    );

    // The probe must also catch the mutants the reviews used to defeat earlier versions of
    // this test, so they are rebuilt and run here on every test run.
    let guard = "    if (axis_stride == 1 && t4a_cuda_vector_walk_applies<T>(end - start, plane_width)) {\n";
    let guarded_pointer = "      const T* chunk = in + in_base + start;\n";
    let guarded = format!("{guard}{guarded_pointer}");
    assert_eq!(
        definition.matches(&guarded).count(),
        1,
        "the guard and the chunk pointer moved; update the mutants below:\n{definition}"
    );
    let mutants = [
        // 14:25Z review: the pointer hoisted above a `contiguous` flag.
        (
            "hoist",
            "    const bool contiguous = axis_stride == 1;\n    const T* chunk = in + in_base + start;\n    if (contiguous &&\n        t4a_cuda_vector_walk_applies<T>(end - start, plane_width)) {\n".to_string(),
        ),
        // 14:28Z review: the whole guard folded into the flag.
        (
            "hoist-folded-guard",
            "    const bool contiguous =\n        axis_stride == 1 &&\n        t4a_cuda_vector_walk_applies<T>(end - start, plane_width);\n    const T* chunk = in + in_base + start;\n    if (contiguous) {\n".to_string(),
        ),
        // 15:30Z review: a negated condition that still contains `axis_stride == 1`.
        (
            "negated-guard",
            format!("    if (!(false && axis_stride == 1 &&\n          t4a_cuda_vector_walk_applies<T>(end - start, plane_width))) {{\n{guarded_pointer}"),
        ),
        // Review of head 09196de: raw arithmetic after a conversion that is still in range.
        (
            "raw-base",
            format!("    const T* base = in + in_base;\n    const T* chunk = base + start;\n{guard}"),
        ),
    ];
    for (name, replacement) in mutants {
        let mutant = definition.replacen(&guarded, &replacement, 1);
        let (ok, output) = run_pointer_guard_probe(&mutant, name);
        assert!(
            !ok,
            "the probe accepts the `{name}` mutant, which forms an unchecked pointer:\n{output}"
        );
    }
}

/// Compiles the pointer-guard probe around `definition` with the host C++ compiler and runs
/// it. Returns whether it exited 0 and its output. A probe that does not compile panics, so a
/// mutant cannot pass by breaking the build.
fn run_pointer_guard_probe(definition: &str, name: &str) -> (bool, String) {
    let program = format!(
        r#"#include <cstdio>
static int violations = 0;
static int conversions = 0;
template <typename T> struct CheckedPtr {{
  const T* base;
  long long len;
  long long offset;
  CheckedPtr operator+(long long n) const {{
    CheckedPtr next{{base, len, offset + n}};
    if (next.offset < 0 || next.offset > len) {{
      ++violations;
      std::printf("formed in + %lld over an allocation of %lld\n", next.offset, len);
    }}
    return next;
  }}
  // The only way out of the bounds check, so every use is counted: on a non-contiguous axis
  // the dispatch must not derive any raw pointer from `in`.
  operator const T*() const {{
    ++conversions;
    return offset < 0 || offset > len ? nullptr : base + offset;
  }}
}};
struct Fold {{}};
template <typename F, typename T> constexpr bool t4a_cuda_vector_walk_enabled() {{ return true; }}
template <typename T> bool t4a_cuda_vector_walk_applies(long long, int) {{ return true; }}
template <typename F, typename T, bool A, typename... Args>
T t4a_cuda_partials_walk_vector(Args...) {{ return T(1); }}
template <typename F, typename T, typename... Args>
T t4a_cuda_partials_walk_scalar(Args...) {{ return T(2); }}

{definition}

int main() {{
  float one[1] = {{0.0f}};
  float many[512] = {{}};
  int wrong = 0;
  // extents=[512], strides=[0] over one element; second of two splits.
  if (t4a_cuda_partials_walk<Fold, float>(CheckedPtr<float>{{one, 1, 0}}, 0, 0, 256, 512, 32,
                                          0, Fold{{}}) != 2.0f) {{
    std::printf("broadcast axis did not take the serial walk\n");
    ++wrong;
  }}
  // extents=[512], strides=[-1], offset=511; second of two splits.
  if (t4a_cuda_partials_walk<Fold, float>(CheckedPtr<float>{{many, 512, 0}}, 511, -1, 256, 512,
                                          32, 0, Fold{{}}) != 2.0f) {{
    std::printf("reversed axis did not take the serial walk\n");
    ++wrong;
  }}
  if (conversions != 0) {{
    std::printf("raw pointers derived from `in` on a non-contiguous axis: %d\n", conversions);
    ++wrong;
  }}
  // A contiguous chunk takes the vector walk and forms its chunk pointer, so the probe is not
  // vacuous.
  if (t4a_cuda_partials_walk<Fold, float>(CheckedPtr<float>{{many, 512, 0}}, 0, 1, 256, 512, 32,
                                          0, Fold{{}}) != 1.0f) {{
    std::printf("contiguous chunk did not take the vector walk\n");
    ++wrong;
  }}
  if (conversions == 0) {{
    std::printf("the contiguous chunk formed no chunk pointer\n");
    ++wrong;
  }}
  std::printf("out-of-range pointers formed: %d\n", violations);
  return wrong != 0 || violations != 0;
}}
"#
    );

    let dir = std::env::temp_dir().join(format!(
        "t4a-pass1-pointer-guard-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    let cpp = dir.join("probe.cpp");
    let exe = dir.join("probe");
    std::fs::write(&cpp, &program).expect("write the probe");
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let compiled = std::process::Command::new(&cxx)
        .args(["-std=c++17", "-o"])
        .arg(&exe)
        .arg(&cpp)
        .output()
        .unwrap_or_else(|err| panic!("{cxx} (a host C++ compiler) is required: {err}"));
    assert!(
        compiled.status.success(),
        "the dispatch probe does not compile:\n{}\n{program}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let ran = std::process::Command::new(&exe)
        .output()
        .expect("run the dispatch probe");
    let _ = std::fs::remove_dir_all(&dir);
    (
        ran.status.success(),
        String::from_utf8_lossy(&ran.stdout).into_owned(),
    )
}

/// Revision 14: split pass 1 packs `PARTIALS_PLANES_PER_BLOCK` 32-lane planes (one cube per
/// warp) into a one-dimensional block, rounding the grid up; 8- and 16-lane planes keep one
/// plane per block. Consumers launch `grid[0]` x `block[0]` (tenferro reads only `[0]`), so
/// the extra planes must live in `block[0]`, never in `block[1]`.
#[test]
fn pass1_packs_whole_warps_into_one_dimensional_blocks() {
    use t4a_cuda_kernels::{plan_reduce_partials, ReduceOp, Split, PARTIALS_PLANES_PER_BLOCK};
    let planes = PARTIALS_PLANES_PER_BLOCK;
    assert!(planes >= 1 && 32 * planes <= 1024);
    // 3 outputs x 390 splits = 1170 cubes: not a multiple of any planes > 1, and a block
    // straddles two outputs.
    for (width, expect_planes) in [(32u32, planes), (16, 1), (8, 1)] {
        let splits = 390i64;
        let axis_len = splits * i64::from(width) * 8 + 3;
        let input = Layout::compact(&[3, axis_len]).unwrap();
        let partials = Layout::compact(&[3, splits]).unwrap();
        let launch = plan_reduce_partials(
            DType::F64,
            ReduceOp::Sum,
            &partials,
            3 * splits,
            &input,
            3 * axis_len,
            1,
            Split {
                splits,
                chunk_len: axis_len / splits,
            },
            width,
        )
        .unwrap();
        let cubes = 3 * splits as u32;
        assert_eq!(launch.block, [width * expect_planes, 1, 1], "width {width}");
        assert_eq!(
            launch.grid,
            [cubes.div_ceil(expect_planes), 1, 1],
            "width {width}"
        );
        assert_eq!(launch.shared_bytes, 0);
    }
}

/// Multi-warp pass-1 blocks only where they measured faster: at most
/// `PARTIALS_MULTIWARP_MAX_CUBES` cubes and chunks of at most `PARTIALS_MULTIWARP_MAX_CHUNK`
/// elements. Outside that range the revision-13 one-plane block is planned.
#[test]
fn pass1_plans_multi_warp_blocks_only_for_few_short_cubes() {
    use t4a_cuda_kernels::{
        plan_reduce_partials, ReduceOp, Split, PARTIALS_MULTIWARP_MAX_CHUNK,
        PARTIALS_MULTIWARP_MAX_CUBES, PARTIALS_PLANES_PER_BLOCK,
    };
    let planes = PARTIALS_PLANES_PER_BLOCK;
    let plan = |outputs: i64, splits: i64, chunk: i64| {
        let axis_len = splits * chunk;
        let input = Layout::compact(&[axis_len, outputs]).unwrap();
        let partials = Layout::compact(&[splits, outputs]).unwrap();
        plan_reduce_partials(
            DType::F32,
            ReduceOp::Sum,
            &partials,
            splits * outputs,
            &input,
            axis_len * outputs,
            0,
            Split {
                splits,
                chunk_len: chunk,
            },
            32,
        )
        .unwrap()
    };
    let max_cubes = PARTIALS_MULTIWARP_MAX_CUBES;
    let max_chunk = PARTIALS_MULTIWARP_MAX_CHUNK;
    // At the cube bound (`[513, 4096]`-like: 2 splits per output) and above it.
    let at = plan(max_cubes / 2, 2, 256);
    assert_eq!(at.block, [32 * planes, 1, 1]);
    assert_eq!(at.grid, [(max_cubes as u32).div_ceil(planes), 1, 1]);
    let above = plan(max_cubes / 2 + 1, 2, 256);
    assert_eq!(above.block, [32, 1, 1]);
    assert_eq!(above.grid, [max_cubes as u32 + 2, 1, 1]);
    // At the chunk bound (one output, 4096 splits) and above it.
    let short = plan(1, 4096, max_chunk);
    assert_eq!(short.block, [32 * planes, 1, 1]);
    assert_eq!(short.grid, [4096u32.div_ceil(planes), 1, 1]);
    let long = plan(1, 4096, max_chunk + 1);
    assert_eq!(long.block, [32, 1, 1]);
    assert_eq!(long.grid, [4096, 1, 1]);
}

#[test]
fn revision_15_layout_taking_elementwise_planners() {
    use t4a_cuda_kernels::{
        plan_strided_binary, plan_strided_compare, plan_strided_select, plan_strided_unary,
        BinaryOp, CompareOp, ScalarSide, StridedBinaryOp, UnaryOp,
    };
    let out = Layout::compact(&[4, 3]).unwrap();
    // A transposed view and a broadcast (stride zero) view of the same extents.
    let transposed = Layout::new(&[4, 3], &[3, 1], 0).unwrap();
    let broadcast = Layout::new(&[4, 3], &[1, 0], 0).unwrap();
    let reversed = Layout::new(&[4, 3], &[-1, 4], 3).unwrap();

    let launch = plan_strided_unary(
        UnaryOp::Exp,
        DType::F64,
        DType::F64,
        &out,
        12,
        &transposed,
        12,
    )
    .unwrap();
    assert_eq!(launch.grid, [1, 1, 1]);
    assert_eq!(launch.variant, RankVariant::Fast);
    assert!(plan_strided_unary(
        UnaryOp::Abs,
        DType::F64,
        DType::C64,
        &out,
        12,
        &broadcast,
        4
    )
    .is_ok());
    assert_eq!(
        plan_strided_unary(
            UnaryOp::Exp,
            DType::I32,
            DType::I32,
            &out,
            12,
            &transposed,
            12
        ),
        Err(Error::UnsupportedOp)
    );
    // The broadcast operand needs only its four distinct elements; three are too few.
    assert!(plan_strided_unary(
        UnaryOp::Neg,
        DType::F32,
        DType::F32,
        &out,
        12,
        &broadcast,
        3
    )
    .is_err());
    // A broadcast destination is not a destination.
    assert!(plan_strided_unary(
        UnaryOp::Neg,
        DType::F32,
        DType::F32,
        &broadcast,
        12,
        &out,
        12
    )
    .is_err());
    let other = Layout::compact(&[3, 4]).unwrap();
    assert_eq!(
        plan_strided_unary(UnaryOp::Neg, DType::F32, DType::F32, &out, 12, &other, 12),
        Err(Error::ShapeMismatch)
    );

    for (op, dtype, ok) in [
        (StridedBinaryOp::Add, DType::C64, true),
        (StridedBinaryOp::Div, DType::C32, true),
        (StridedBinaryOp::Div, DType::I64, false),
        (StridedBinaryOp::Max, DType::C64, false),
        (StridedBinaryOp::Pow, DType::I32, false),
        (StridedBinaryOp::DivChecked, DType::I32, true),
        (StridedBinaryOp::DivChecked, DType::F64, false),
        (StridedBinaryOp::Mul, DType::Bool, false),
    ] {
        assert_eq!(op.accepts(dtype), ok, "{op:?} {dtype:?}");
        let plan = plan_strided_binary(op, dtype, &out, 12, &reversed, 12, &broadcast, 4);
        assert_eq!(plan.is_ok(), ok, "{op:?} {dtype:?}");
    }
    assert!(StridedBinaryOp::RemChecked.uses_status());
    assert!(!StridedBinaryOp::Add.uses_status());
    assert!(plan_strided_compare(
        CompareOp::Lt,
        DType::I64,
        &out,
        12,
        &transposed,
        12,
        &broadcast,
        4
    )
    .is_ok());
    assert_eq!(
        plan_strided_compare(
            CompareOp::Lt,
            DType::C64,
            &out,
            12,
            &transposed,
            12,
            &broadcast,
            4
        ),
        Err(Error::UnsupportedDType)
    );
    assert!(plan_strided_select(
        DType::F32,
        &out,
        12,
        &broadcast,
        4,
        &transposed,
        12,
        &reversed,
        12
    )
    .is_ok());
    assert!(plan_strided_select(
        DType::C32,
        &out,
        12,
        &broadcast,
        4,
        &transposed,
        12,
        &reversed,
        12
    )
    .is_err());

    // Rank 26 selects the general symbol.
    let extents = [vec![2i64; 9], vec![1i64; 17]].concat();
    let mut stride = 1;
    let strides: Vec<i64> = extents
        .iter()
        .map(|&e| {
            let s = stride;
            stride *= e;
            s
        })
        .collect();
    let wide = WideLayout::new(extents, strides, 0).unwrap();
    let plan = plan_strided_binary(
        StridedBinaryOp::Sub,
        DType::F64,
        &wide,
        512,
        &wide,
        512,
        &wide,
        512,
    )
    .unwrap();
    assert_eq!(plan.variant, RankVariant::General);
    for name in [
        "t4a_cuda_strided_unary_any",
        "t4a_cuda_strided_binary_any",
        "t4a_cuda_strided_compare_any",
        "t4a_cuda_strided_select_any",
    ] {
        assert!(GeneralEntry::ALL.iter().any(|entry| entry.name() == name));
    }

    // Scalar-side Add / Sub on the flat binary entry.
    for op in [BinaryOp::Add, BinaryOp::Sub] {
        for dtype in [
            DType::F32,
            DType::F64,
            DType::I32,
            DType::I64,
            DType::C32,
            DType::C64,
        ] {
            assert!(op.accepts(dtype, ScalarSide::Left) && op.accepts(dtype, ScalarSide::Right));
            assert!(!op.accepts(dtype, ScalarSide::Both));
            assert!(!op.uses_component_length());
        }
        assert!(!op.accepts(DType::Bool, ScalarSide::Right));
    }
    assert_eq!((BinaryOp::Add.tag(), BinaryOp::Sub.tag()), (14, 15));
}

#[test]
fn revision_16_tiled_elementwise_planners() {
    use t4a_cuda_kernels::{
        plan_tiled_binary, plan_tiled_unary, select_tile_axes, LayoutRef, StridedBinaryOp,
        TileAxes, UnaryOp, ELEMENTWISE_TILE, ELEMENTWISE_TILE_ROWS,
    };
    let tile_bytes = |size: u32| ELEMENTWISE_TILE * (ELEMENTWISE_TILE + 1) * size;
    let out = Layout::compact(&[1024, 1024]).unwrap();
    let transposed = Layout::new(&[1024, 1024], &[1024, 1], 0).unwrap();
    let axes = TileAxes { x: 0, y: 1 };

    // The benchmark's transposed f64 read: one staged operand, a 32 x 32 tile grid.
    assert_eq!(
        select_tile_axes(&out, &[LayoutRef::from(&transposed)]),
        Some(axes)
    );
    let launch = plan_tiled_unary(
        UnaryOp::Neg,
        DType::F64,
        DType::F64,
        &out,
        1 << 20,
        &transposed,
        1 << 20,
        axes,
    )
    .unwrap();
    assert_eq!(launch.grid, [32 * 32, 1, 1]);
    assert_eq!(launch.block, [ELEMENTWISE_TILE, ELEMENTWISE_TILE_ROWS, 1]);
    assert_eq!(launch.shared_bytes, tile_bytes(8));
    assert_eq!(launch.variant, RankVariant::Fast);

    // The complex modulus stages the complex source: the shared tile is sized by `src`.
    let launch = plan_tiled_unary(
        UnaryOp::Abs,
        DType::F64,
        DType::C64,
        &out,
        1 << 20,
        &transposed,
        1 << 20,
        axes,
    )
    .unwrap();
    assert_eq!(launch.shared_bytes, tile_bytes(16));

    // Binary: one tile per staged operand; a compact or broadcast operand is read directly.
    let broadcast = Layout::new(&[1024, 1024], &[0, 1], 0).unwrap();
    for (lhs, rhs, staged) in [
        (&transposed, &transposed, 2),
        (&transposed, &out, 1),
        (&out, &transposed, 1),
        (&broadcast, &transposed, 1),
        (&out, &out, 0),
    ] {
        let launch = plan_tiled_binary(
            StridedBinaryOp::Add,
            DType::C64,
            &out,
            1 << 20,
            lhs,
            1 << 20,
            rhs,
            1 << 20,
            axes,
        )
        .unwrap();
        assert_eq!(launch.shared_bytes, staged * tile_bytes(16));
    }
    assert!(u64::from(2 * tile_bytes(16)) <= DEFAULT_SHARED_BYTES);

    // A batch: rank 3 with the tile on axes 0 and 2, partial edge tiles.
    let out3 = Layout::compact(&[33, 5, 40]).unwrap();
    let perm3 = Layout::new(&[33, 5, 40], &[200, 40, 1], 0).unwrap();
    let axes3 = select_tile_axes(&out3, &[LayoutRef::from(&perm3)]).unwrap();
    assert_eq!(axes3, TileAxes { x: 0, y: 2 });
    let launch = plan_tiled_binary(
        StridedBinaryOp::Mul,
        DType::F32,
        &out3,
        6600,
        &perm3,
        6600,
        &out3,
        6600,
        axes3,
    )
    .unwrap();
    assert_eq!(launch.grid, [2 * 2 * 5, 1, 1]);
    assert_eq!(launch.shared_bytes, tile_bytes(4));

    // The policy declines layouts the layout-taking entry already reads coalesced,
    // small tile extents, rank one and a destination with no unit-stride axis.
    assert_eq!(select_tile_axes(&out, &[LayoutRef::from(&out)]), None);
    assert_eq!(select_tile_axes(&out, &[LayoutRef::from(&broadcast)]), None);
    let thin_out = Layout::compact(&[8, 4096]).unwrap();
    let thin = Layout::new(&[8, 4096], &[4096, 1], 0).unwrap();
    assert_eq!(select_tile_axes(&thin_out, &[LayoutRef::from(&thin)]), None);
    let vector = Layout::compact(&[64]).unwrap();
    let reversed = Layout::new(&[64], &[-1], 63).unwrap();
    assert_eq!(
        select_tile_axes(&vector, &[LayoutRef::from(&reversed)]),
        None
    );
    let strided_out = Layout::new(&[64, 64], &[2, 128], 0).unwrap();
    let t64 = Layout::new(&[64, 64], &[64, 1], 0).unwrap();
    assert_eq!(
        select_tile_axes(&strided_out, &[LayoutRef::from(&t64)]),
        None
    );

    // Validation: the strided planners' refusals, plus the axes.
    assert_eq!(
        plan_tiled_unary(
            UnaryOp::Exp,
            DType::I32,
            DType::I32,
            &out,
            1 << 20,
            &transposed,
            1 << 20,
            axes
        ),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_tiled_unary(
            UnaryOp::Neg,
            DType::F64,
            DType::F64,
            &out,
            1 << 20,
            &transposed,
            (1 << 20) - 1,
            axes
        ),
        Err(Error::OffsetOutOfSpan)
    );
    for (bad, error) in [
        (TileAxes { x: 0, y: 2 }, Error::InvalidAxis),
        (TileAxes { x: 1, y: 1 }, Error::DuplicateAxis),
    ] {
        assert_eq!(
            plan_tiled_unary(
                UnaryOp::Neg,
                DType::F64,
                DType::F64,
                &out,
                1 << 20,
                &transposed,
                1 << 20,
                bad
            ),
            Err(error)
        );
    }
    assert_eq!(
        plan_tiled_binary(
            StridedBinaryOp::Pow,
            DType::I64,
            &out,
            1 << 20,
            &transposed,
            1 << 20,
            &out,
            1 << 20,
            axes
        ),
        Err(Error::UnsupportedOp)
    );
    let wide = WideLayout::compact([vec![2; 9], vec![1; MAX_RANK + 1 - 9]].concat()).unwrap();
    assert_eq!(
        plan_tiled_unary(
            UnaryOp::Neg,
            DType::F32,
            DType::F32,
            &wide,
            512,
            &wide,
            512,
            axes
        ),
        Err(Error::RankOutOfRange)
    );
    // Every operand has exactly the destination's extents (the kernel decodes batch and tile
    // coordinates through `out`'s extents): an extent-1 operand axis with a non-zero stride is
    // refused, a broadcast axis must be stride 0 at the full extent.
    let row = Layout::new(&[1, 1024], &[1024, 1], 0).unwrap();
    assert_eq!(
        plan_tiled_unary(
            UnaryOp::Neg,
            DType::F64,
            DType::F64,
            &out,
            1 << 20,
            &row,
            1024,
            axes
        ),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        plan_tiled_binary(
            StridedBinaryOp::Add,
            DType::F64,
            &out,
            1 << 20,
            &transposed,
            1 << 20,
            &row,
            1024,
            axes
        ),
        Err(Error::ShapeMismatch)
    );

    // An empty domain is a validated empty launch.
    let empty = Layout::compact(&[7, 0]).unwrap();
    let launch = plan_tiled_unary(
        UnaryOp::Neg,
        DType::F32,
        DType::F32,
        &empty,
        0,
        &empty,
        0,
        axes,
    )
    .unwrap();
    assert!(launch.is_empty());

    // The tiled entries are exported from the elementwise module, have no `_any` twin,
    // and are listed as ABI-introduced.
    for entry in [Entry::TiledUnary, Entry::TiledBinary] {
        assert!(Entry::ALL.contains(&entry));
        assert!(entry.general().is_none());
        assert_eq!(
            t4a_cuda_kernels::source::module_of(entry).unwrap().name,
            "elementwise"
        );
    }
}

// --- ABI revision 17: MAX_RANK = 25 -----------------------------------------------

#[test]
fn the_rank_cap_is_25_and_the_mirror_is_416_bytes() {
    assert_eq!(MAX_RANK, 25);
    assert_eq!(ABI_REVISION, 19);
    assert_eq!(std::mem::size_of::<CLayout>(), 16 + 2 * 8 * 25);
    // Largest by-value kernel parameter block across all `__global__` entries is
    // `t4a_cuda_gather` (cuda/src/gather_scatter.cu:454): three 64-bit pointers,
    // two 32-bit tags, three `t4a_cuda_layout`s, one `t4a_cuda_gather_plan` and
    // one 64-bit length. Must stay well below the 4 KiB CUDA parameter limit.
    let gather_param_bytes =
        3 * 8 + 2 * 4 + 3 * std::mem::size_of::<CLayout>() + std::mem::size_of::<CGatherPlan>() + 8;
    assert_eq!(gather_param_bytes, 2112);
    assert!(gather_param_bytes < 4096);
}

#[test]
fn rank_25_is_accepted_on_the_by_value_path() {
    let extents = [1i64; 25];
    let strides: Vec<i64> = (0..25).collect();
    let layout = Layout::new(&extents, &strides, 3).unwrap();
    let mirror = CLayout::new(&layout);
    assert_eq!(mirror.rank, 25);
    assert_eq!(&mirror.strides[..], &strides[..]);
    let wide = WideLayout::new(extents.to_vec(), strides.clone(), 3).unwrap();
    assert_eq!(CLayout::from_wide(&wide).unwrap(), mirror);
    assert_eq!(CAxisValues::new(&[7; 25]).unwrap().rank, 25);
}

#[test]
fn rank_26_is_refused_and_the_message_names_the_cap() {
    let extents = [1i64; 26];
    let strides = [1i64; 26];
    assert_eq!(
        Layout::new(&extents, &strides, 0),
        Err(Error::RankOutOfRange)
    );
    let wide = WideLayout::new(extents.to_vec(), strides.to_vec(), 0).unwrap();
    let refusal = CLayout::from_wide(&wide).unwrap_err();
    assert_eq!(refusal, Error::RankOutOfRange);
    assert!(
        refusal.to_string().contains("25"),
        "refusal must name the cap: {refusal}"
    );
    assert_eq!(CAxisValues::new(&[0; 26]), Err(Error::RankOutOfRange));
    // The general `_any` path is not capped: rank 26 selects it.
    assert_eq!(
        RankVariant::select(&[wide.as_ref()], &[]),
        RankVariant::General
    );
    let at_cap = WideLayout::new(vec![1; 25], vec![1; 25], 0).unwrap();
    assert_eq!(
        RankVariant::select(&[at_cap.as_ref()], &[]),
        RankVariant::Fast
    );
}

// --- ABI revision 18: softmax and normalization row families -----------------

use t4a_cuda_kernels::{
    plan_norm_forward, plan_norm_forward_split, plan_norm_vjp_input, plan_norm_vjp_input_split,
    plan_norm_vjp_params, plan_softmax_forward, plan_softmax_forward_split, plan_softmax_vjp,
    plan_softmax_vjp_split, select_row_split, CMaskMap, NormFlags, RowSchedule, RowShape, RowSplit,
    SoftmaxFlags, NORM_PARAM_ROW_CHUNK, ROW_CHUNK, ROW_MAX_BLOCK, ROW_SHARED_BUDGET,
    ROW_SPLIT_MAX_ROWS,
};

#[test]
fn revision_18_entries_and_abi_constants_match_header() {
    assert_eq!(ABI_REVISION, 19);
    assert_eq!(Entry::ALL.len(), 78);
    assert_eq!(std::mem::size_of::<CMaskMap>(), 40);
    assert_eq!(std::mem::align_of::<CMaskMap>(), 8);
    assert_eq!(ROW_SHARED_BUDGET, 32 * 1024);

    let header = include_str!("../cuda/include/t4a/abi.cuh");
    assert!(header.contains("#define T4A_CUDA_ROW_SHARED_BUDGET (32 * 1024)"));
    assert!(header.contains("T4A_CUDA_SOFTMAX_LOG = 1 << 0"));
    assert!(header.contains("T4A_CUDA_SOFTMAX_MASKED = 1 << 1"));
    assert!(header.contains("T4A_CUDA_SOFTMAX_MASK_DY = 1 << 2"));
    assert!(header.contains("T4A_CUDA_NORM_CENTER = 1 << 0"));
    assert!(header.contains("T4A_CUDA_NORM_HAS_WEIGHT = 1 << 1"));
    assert!(header.contains("T4A_CUDA_NORM_HAS_BIAS = 1 << 2"));
    assert!(header.contains("T4A_CUDA_NORM_EMIT_STATS = 1 << 3"));

    assert_eq!(SoftmaxFlags::default().bits(), 0);
    assert_eq!(
        SoftmaxFlags {
            log: true,
            masked: true,
            mask_dy: true,
        }
        .bits(),
        0b111
    );
    assert_eq!(NormFlags::default().bits(), 0);
    assert_eq!(
        NormFlags {
            center: true,
            has_weight: true,
            has_bias: true,
            emit_stats: true,
        }
        .bits(),
        0b1111
    );

    let map = CMaskMap::linear(1, 4, 32);
    assert_eq!(map.inner_stride, 1);
    assert_eq!(map.axis_stride, 4);
    assert_eq!(map.outer_stride, 32);
    assert!(map.inner_table.is_null());
    assert!(map.outer_table.is_null());

    let softmax_entries = [
        (Entry::SoftmaxForward, "t4a_cuda_softmax_forward"),
        (
            Entry::SoftmaxForwardPartials,
            "t4a_cuda_softmax_forward_partials",
        ),
        (
            Entry::SoftmaxForwardCombine,
            "t4a_cuda_softmax_forward_combine",
        ),
        (Entry::SoftmaxVjp, "t4a_cuda_softmax_vjp"),
        (Entry::SoftmaxVjpPartials, "t4a_cuda_softmax_vjp_partials"),
        (Entry::SoftmaxVjpCombine, "t4a_cuda_softmax_vjp_combine"),
    ];
    for (entry, name) in softmax_entries {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
        assert!(!entry.is_elementwise());
        assert!(entry.general().is_none());
        assert_eq!(entry.supported_dtypes(), &[DType::F32, DType::F64]);
        assert_eq!(
            t4a_cuda_kernels::source::module_of(entry).unwrap().name,
            "softmax"
        );
    }

    let norm_entries = [
        (Entry::NormForward, "t4a_cuda_norm_forward"),
        (Entry::NormForwardPartials, "t4a_cuda_norm_forward_partials"),
        (Entry::NormForwardCombine, "t4a_cuda_norm_forward_combine"),
        (Entry::NormVjpInput, "t4a_cuda_norm_vjp_input"),
        (
            Entry::NormVjpInputPartials,
            "t4a_cuda_norm_vjp_input_partials",
        ),
        (
            Entry::NormVjpInputCombine,
            "t4a_cuda_norm_vjp_input_combine",
        ),
        (
            Entry::NormVjpParamsPartials,
            "t4a_cuda_norm_vjp_params_partials",
        ),
        (
            Entry::NormVjpParamsCombine,
            "t4a_cuda_norm_vjp_params_combine",
        ),
    ];
    for (entry, name) in norm_entries {
        assert_eq!(entry.name(), name);
        assert!(Entry::ALL.contains(&entry));
        assert!(!entry.is_elementwise());
        assert!(entry.general().is_none());
        assert_eq!(entry.supported_dtypes(), &[DType::F32, DType::F64]);
        assert_eq!(
            t4a_cuda_kernels::source::module_of(entry).unwrap().name,
            "norm"
        );
    }
}

#[test]
fn revision_18_softmax_planners() {
    // Contiguous short row stages in shared memory (`axis_len * size <= 32 KiB`).
    let short_shape = RowShape::new(1, 1024, 64).unwrap();
    assert_eq!(short_shape.schedule(), RowSchedule::Contiguous);
    assert_eq!(short_shape.rows().unwrap(), 64);
    assert_eq!(short_shape.element_count().unwrap(), 65_536);

    let flags = SoftmaxFlags {
        log: true,
        masked: true,
        mask_dy: false,
    };
    let launch = plan_softmax_forward(DType::F64, flags, short_shape).unwrap();
    assert_eq!(launch.grid, [64, 1, 1]);
    assert_eq!(launch.block, [ROW_MAX_BLOCK, 1, 1]);
    assert_eq!(launch.shared_bytes, 1024 * 8);
    assert_eq!(launch.variant, RankVariant::Fast);

    // Block width scales down for short axes so small rows don't idle 8 warps.
    let tiny = RowShape::new(1, 17, 5).unwrap();
    let launch = plan_softmax_forward(DType::F32, SoftmaxFlags::default(), tiny).unwrap();
    assert_eq!(launch.block, [32, 1, 1]);
    assert_eq!(launch.shared_bytes, 17 * 4);

    // Long contiguous row exceeds 32 KiB budget -> zero dynamic shared memory.
    let long_shape = RowShape::new(1, 16_384, 4).unwrap();
    let launch = plan_softmax_forward(DType::F32, SoftmaxFlags::default(), long_shape).unwrap();
    assert_eq!(launch.grid, [4, 1, 1]);
    assert_eq!(launch.block, [ROW_MAX_BLOCK, 1, 1]);
    assert_eq!(launch.shared_bytes, 0);

    // Tiled schedule (`inner > 1`): coalesced along `inner`, zero shared memory.
    let tiled_shape = RowShape::new(513, 128, 7).unwrap();
    assert_eq!(tiled_shape.schedule(), RowSchedule::Tiled);
    let launch = plan_softmax_forward(DType::F64, flags, tiled_shape).unwrap();
    assert_eq!(launch.grid, [3 * 7, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert_eq!(launch.shared_bytes, 0);

    // VJP shared memory stages both `y` and `dy` (`2 * axis_len * size <= 32 KiB`).
    let vjp_flags = SoftmaxFlags {
        log: false,
        masked: true,
        mask_dy: true,
    };
    let launch =
        plan_softmax_vjp(DType::F64, vjp_flags, RowShape::new(1, 2048, 8).unwrap()).unwrap();
    assert_eq!(launch.shared_bytes, 2 * 2048 * 8);
    let launch =
        plan_softmax_vjp(DType::F64, vjp_flags, RowShape::new(1, 2049, 8).unwrap()).unwrap();
    assert_eq!(launch.shared_bytes, 0);

    // Split long-row forward & VJP.
    let split_shape = RowShape::new(1, ROW_CHUNK * 3 + 5, 2).unwrap();
    assert_eq!(
        select_row_split(split_shape),
        Some(RowSplit {
            chunks: 4,
            chunk_len: ROW_CHUNK,
        })
    );
    assert_eq!(
        select_row_split(RowShape::new(1, ROW_CHUNK * 3, ROW_SPLIT_MAX_ROWS).unwrap()),
        None
    );
    assert_eq!(select_row_split(tiled_shape), None);

    let fwd_split = plan_softmax_forward_split(DType::F64, flags, split_shape, ROW_CHUNK).unwrap();
    assert_eq!(fwd_split.split.chunks, 4);
    assert_eq!(fwd_split.partials_elements, 2 * 4 * 2);
    assert_eq!(fwd_split.partials.grid, [8, 1, 1]);
    assert_eq!(fwd_split.combine.grid, [8, 1, 1]);
    assert_eq!(fwd_split.partials.shared_bytes, 0);

    let vjp_split = plan_softmax_vjp_split(DType::F32, vjp_flags, split_shape, ROW_CHUNK).unwrap();
    assert_eq!(vjp_split.split.chunks, 4);
    assert_eq!(vjp_split.partials_elements, 2 * 4);
    assert_eq!(vjp_split.partials.grid, [8, 1, 1]);

    // Empty shapes produce empty launches.
    let empty = RowShape::new(1, 0, 10).unwrap();
    assert!(
        plan_softmax_forward(DType::F32, SoftmaxFlags::default(), empty)
            .unwrap()
            .is_empty()
    );
    assert!(
        plan_softmax_forward_split(DType::F32, SoftmaxFlags::default(), empty, ROW_CHUNK)
            .unwrap()
            .partials
            .is_empty()
    );

    // Refusals.
    assert_eq!(
        plan_softmax_forward(DType::C32, SoftmaxFlags::default(), short_shape),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_softmax_forward(DType::F32, vjp_flags, short_shape),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_softmax_vjp(
            DType::F32,
            SoftmaxFlags {
                log: false,
                masked: false,
                mask_dy: true,
            },
            short_shape,
        ),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_softmax_forward_split(DType::F32, SoftmaxFlags::default(), tiled_shape, 32),
        Err(Error::StrategyMismatch)
    );
    assert_eq!(
        plan_softmax_forward_split(DType::F32, SoftmaxFlags::default(), short_shape, 1024),
        Err(Error::InvalidSplit)
    );
    assert_eq!(
        plan_softmax_forward_split(DType::F32, SoftmaxFlags::default(), short_shape, 0),
        Err(Error::InvalidSplit)
    );
    assert_eq!(RowShape::new(-1, 4, 2), Err(Error::NegativeExtent));
    assert_eq!(RowShape::new(i64::MAX, 2, 1), Err(Error::Overflow));
}

#[test]
fn revision_18_norm_planners() {
    let shape = RowShape::new(1, 512, 32).unwrap();
    let ln_flags = NormFlags {
        center: true,
        has_weight: true,
        has_bias: true,
        emit_stats: true,
    };
    let launch = plan_norm_forward(DType::F64, ln_flags, shape).unwrap();
    assert_eq!(launch.grid, [32, 1, 1]);
    assert_eq!(launch.block, [ROW_MAX_BLOCK, 1, 1]);
    assert_eq!(launch.shared_bytes, 512 * 8);

    // RMSNorm with bias (`center: false, has_bias: true`) is accepted.
    let rms_flags = NormFlags {
        center: false,
        has_weight: true,
        has_bias: true,
        emit_stats: false,
    };
    let tiled = RowShape::new(300, 64, 5).unwrap();
    let launch = plan_norm_forward(DType::F32, rms_flags, tiled).unwrap();
    assert_eq!(launch.grid, [2 * 5, 1, 1]);
    assert_eq!(launch.block, [FLAT_BLOCK, 1, 1]);
    assert_eq!(launch.shared_bytes, 0);

    // Input VJP accepts `emit_stats: false` and stages `xhat` + `g` for short rows.
    let vjp_flags = NormFlags {
        center: true,
        has_weight: true,
        has_bias: true,
        emit_stats: false,
    };
    let launch = plan_norm_vjp_input(DType::F32, vjp_flags, shape).unwrap();
    assert_eq!(launch.shared_bytes, 2 * 512 * 4);

    // Split long-row forward and input VJP.
    let long_shape = RowShape::new(1, ROW_CHUNK * 2 + 1, 3).unwrap();
    let fwd_split = plan_norm_forward_split(DType::F64, ln_flags, long_shape, ROW_CHUNK).unwrap();
    assert_eq!(fwd_split.split.chunks, 3);
    assert_eq!(fwd_split.partials_elements, 3 * 3 * 2);
    assert_eq!(fwd_split.partials.grid, [9, 1, 1]);

    let vjp_split =
        plan_norm_vjp_input_split(DType::F64, vjp_flags, long_shape, ROW_CHUNK).unwrap();
    assert_eq!(vjp_split.split.chunks, 3);
    assert_eq!(vjp_split.partials_elements, 3 * 3 * 2);

    // Parameter VJP: single-chunk skips combine; multi-chunk plans combine.
    let small_rows = RowShape::new(1, 512, 64).unwrap();
    let single =
        plan_norm_vjp_params(DType::F64, vjp_flags, small_rows, NORM_PARAM_ROW_CHUNK).unwrap();
    assert_eq!(single.split.chunks, 1);
    assert_eq!(single.partials_elements, 512);
    assert_eq!(single.partials.grid, [2, 1, 1]);
    assert!(single.combine.is_none());

    let many_rows = RowShape::new(1, 512, 300).unwrap();
    let multi =
        plan_norm_vjp_params(DType::F64, vjp_flags, many_rows, NORM_PARAM_ROW_CHUNK).unwrap();
    assert_eq!(multi.split.chunks, 3);
    assert_eq!(multi.partials_elements, 3 * 512);
    assert_eq!(multi.partials.grid, [2 * 3, 1, 1]);
    assert_eq!(multi.combine.unwrap().grid, [2, 1, 1]);

    // Tiled parameter VJP (`inner > 1`).
    let tiled_params =
        plan_norm_vjp_params(DType::F32, vjp_flags, tiled, NORM_PARAM_ROW_CHUNK).unwrap();
    // rows = 300 * 5 = 1500 -> ceil(1500 / 128) = 12 chunks.
    assert_eq!(tiled_params.split.chunks, 12);
    assert_eq!(tiled_params.partials_elements, 12 * 64);
    assert_eq!(tiled_params.partials.grid, [64 * 12, 1, 1]);
    assert_eq!(tiled_params.partials.block, [128, 1, 1]);
    assert_eq!(tiled_params.combine.unwrap().grid, [1, 1, 1]);

    // Empty shape.
    let empty = RowShape::new(0, 64, 4).unwrap();
    let empty_plan =
        plan_norm_vjp_params(DType::F32, vjp_flags, empty, NORM_PARAM_ROW_CHUNK).unwrap();
    assert!(empty_plan.partials.is_empty());
    assert!(empty_plan.combine.is_none());

    // Refusals.
    assert_eq!(
        plan_norm_forward(DType::I64, ln_flags, shape),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        plan_norm_vjp_input(DType::F32, ln_flags, shape),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_norm_vjp_params(DType::F32, ln_flags, shape, NORM_PARAM_ROW_CHUNK),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_norm_vjp_params(
            DType::F32,
            NormFlags {
                center: true,
                has_weight: false,
                has_bias: false,
                emit_stats: false,
            },
            shape,
            NORM_PARAM_ROW_CHUNK,
        ),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        plan_norm_vjp_params(DType::F32, vjp_flags, shape, 0),
        Err(Error::InvalidSplit)
    );
    assert_eq!(
        plan_norm_forward_split(DType::F32, ln_flags, tiled, 32),
        Err(Error::StrategyMismatch)
    );
}
