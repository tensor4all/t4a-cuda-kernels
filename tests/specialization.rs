//! Host-side tests for compiled-parameter classification and the runtime-value boundary.
//! Needs no CUDA installation or GPU.

use std::collections::{HashMap, HashSet};

use t4a_cuda_kernels::{
    artifact_key, emit_fusion, entry_classification, module_artifact_key, plan_broadcast_in_dim,
    plan_combined_strided, plan_fused, plan_gather, plan_materialize_strided, plan_norm_forward,
    plan_tiled_transpose, source, specialization_artifact_key, AlgorithmConfig, ArtifactKey,
    AxisMap, BinaryOp, CompareOp, CompiledParameter, DType, Entry, Error, FusionInstruction,
    FusionOp, FusionOperand, FusionPlan, GatherPlan, GeneralEntry, IndexWidth,
    KernelSpecialization, Layout, NormFlags, ParameterBoundary, RankVariant, ReduceOp,
    ReduceStrategy, RowSchedule, RowShape, RuntimeParameter, ScalarSide, ScatterPlan,
    SmallRankLayout, SoftmaxFlags, StridedBinaryOp, StridedOp, TileAxes, TransposeConfig, UnaryOp,
    WideLayout, MAX_RANK, PARAMETER_TABLE,
};

const OPTIONS: &str = "-std=c++17";
const TARGET: &str = "sm_80:cubin";
const COMPILER: &str = "nvrtc 12.6";

/// Minimal host-side artifact cache recording unique compiles vs cache hits.
#[derive(Default)]
struct ArtifactCache {
    artifacts: HashMap<ArtifactKey, usize>,
    compiles: usize,
    hits: usize,
}

impl ArtifactCache {
    fn get_or_compile(&mut self, key: ArtifactKey) -> usize {
        if let Some(&id) = self.artifacts.get(&key) {
            self.hits += 1;
            id
        } else {
            let id = self.compiles;
            self.compiles += 1;
            self.artifacts.insert(key, id);
            id
        }
    }
}

#[test]
fn parameter_table_classifies_every_compiled_and_runtime_class() {
    let mut names = HashSet::new();
    let mut compiled_seen = HashSet::new();
    let mut runtime_seen = HashSet::new();

    for record in PARAMETER_TABLE {
        assert!(
            names.insert(record.name),
            "duplicate parameter record: {}",
            record.name
        );
        assert!(!record.abi_examples.is_empty(), "{}", record.name);
        assert!(!record.treatment.is_empty(), "{}", record.name);
        assert_eq!(
            record.enters_artifact_key,
            record.boundary.enters_artifact_key(),
            "{}",
            record.name
        );
        match record.boundary {
            ParameterBoundary::Compiled(kind) => {
                assert!(record.enters_artifact_key);
                assert_eq!(record.name, kind.name());
                assert!(compiled_seen.insert(kind));
            }
            ParameterBoundary::Runtime(kind) => {
                assert!(!record.enters_artifact_key);
                assert_eq!(record.name, kind.name());
                assert!(runtime_seen.insert(kind));
            }
        }
    }

    for kind in CompiledParameter::ALL {
        assert!(
            compiled_seen.contains(&kind),
            "missing compiled parameter class: {kind:?}"
        );
    }
    for kind in RuntimeParameter::ALL {
        assert!(
            runtime_seen.contains(&kind),
            "missing runtime parameter class: {kind:?}"
        );
    }
    assert_eq!(
        PARAMETER_TABLE.len(),
        CompiledParameter::ALL.len() + RuntimeParameter::ALL.len()
    );
}

#[test]
fn same_specialization_reuses_artifact_across_shapes_strides_offsets_and_scalars() {
    let mut cache = ArtifactCache::default();

    // 1. Strided movement (MaterializeStrided): four distinct shapes, strides and offsets
    //    (compact, padded stride, broadcast stride 0, reversed negative stride with offset)
    //    reuse one artifact while Launch geometry follows each runtime layout.
    let movement_cases = [
        (Layout::compact(&[4, 8, 2]).unwrap(), 64),
        (Layout::new(&[16, 32, 4], &[1, 20, 700], 5).unwrap(), 3000),
        (Layout::new(&[3, 17, 11], &[0, 2, 40], 12).unwrap(), 600),
        (Layout::new(&[9, 5, 6], &[-1, 10, 60], 20).unwrap(), 500),
    ];
    let mut movement_ids = Vec::new();
    let mut movement_grids = Vec::new();
    for (layout, span) in &movement_cases {
        let launch = plan_materialize_strided(DType::F64, layout, *span).unwrap();
        movement_grids.push(launch.grid);
        let spec = KernelSpecialization::from_layouts(
            Entry::MaterializeStrided,
            DType::F64,
            &[layout.as_ref()],
            &[],
        );
        let key = specialization_artifact_key(&spec, OPTIONS, TARGET, COMPILER).unwrap();
        movement_ids.push(cache.get_or_compile(key));
    }
    assert!(movement_ids.iter().all(|&id| id == movement_ids[0]));
    assert_eq!(cache.compiles, 1);
    assert_eq!(cache.hits, 3);
    assert_ne!(movement_grids[0], movement_grids[1]);

    // 2. Fast-path layout POD across ranks 1..=MAX_RANK: the fixed-capacity POD
    //    carries the rank at run time, so every rank reuses the artifact above.
    let mut rank_ids = Vec::new();
    for rank in [1usize, 2, 3, 5, MAX_RANK] {
        let layout = Layout::compact(&vec![2; rank]).unwrap();
        let spec = KernelSpecialization::from_layouts(
            Entry::MaterializeStrided,
            DType::F64,
            &[layout.as_ref()],
            &[],
        );
        assert_eq!(spec.small_rank_layout, SmallRankLayout::ByValueFixedCap);
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        rank_ids.push(cache.get_or_compile(key));
    }
    assert!(rank_ids.iter().all(|&id| id == movement_ids[0]));
    assert_eq!(cache.compiles, 1);
    assert_eq!(cache.hits, 8);

    // 3. Tiled transpose: four distinct (M, N, batches, src_offset, batch_stride) tuples
    //    reuse one artifact at fixed dtype + TransposeConfig.
    let transpose_cases = [
        (32i64, 48i64, 1i64, 0i64),
        (17, 65, 3, 7),
        (128, 64, 4, 19),
        (257, 130, 2, 0),
    ];
    let mut transpose_ids = Vec::new();
    let mut transpose_grids = Vec::new();
    for &(m, n, batches, src_offset) in &transpose_cases {
        let batch_stride = m * n;
        let dst_len = batch_stride * batches;
        let src_len = src_offset + dst_len;
        let launch = plan_tiled_transpose(
            DType::F32,
            TransposeConfig::DEFAULT,
            src_offset,
            batch_stride,
            m,
            n,
            batches,
            src_len,
            dst_len,
        )
        .unwrap();
        transpose_grids.push(launch.grid);
        let width = IndexWidth::for_tiled_transpose(src_offset, batch_stride, batches, m, n);
        assert_eq!(width, IndexWidth::Bits32);
        let spec = KernelSpecialization::new(Entry::TiledTranspose, DType::F32)
            .with_axis_map(AxisMap::Permutation(vec![1, 0]))
            .with_algorithm(AlgorithmConfig::TiledTranspose {
                config: TransposeConfig::DEFAULT,
            });
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        transpose_ids.push(cache.get_or_compile(key));
    }
    assert!(transpose_ids.iter().all(|&id| id == transpose_ids[0]));
    assert_eq!(cache.compiles, 2);
    assert_eq!(cache.hits, 11);
    assert_ne!(transpose_grids[0], transpose_grids[3]);

    // 4. BroadcastInDim: fixed axis map dims=[0, 2] across four different shapes, strides, offsets.
    let broadcast_dims_i64 = [0i64, 2];
    let broadcast_dims = [0u32, 2];
    let broadcast_cases = [
        (
            Layout::compact(&[4, 3, 5]).unwrap(),
            Layout::new(&[4, 5], &[1, 4], 0).unwrap(),
            20,
        ),
        (
            Layout::compact(&[12, 7, 9]).unwrap(),
            Layout::new(&[12, 9], &[2, 24], 5).unwrap(),
            300,
        ),
        (
            Layout::compact(&[8, 2, 16]).unwrap(),
            Layout::new(&[1, 16], &[0, -1], 15).unwrap(),
            16,
        ),
        (
            Layout::compact(&[32, 4, 6]).unwrap(),
            Layout::new(&[32, 1], &[1, 0], 11).unwrap(),
            50,
        ),
    ];
    let mut broadcast_ids = Vec::new();
    for (out, input, in_span) in &broadcast_cases {
        let out_span = out.element_count().unwrap();
        let _launch = plan_broadcast_in_dim(
            DType::F64,
            out,
            out_span,
            input,
            *in_span,
            &broadcast_dims_i64,
        )
        .unwrap();
        let spec = KernelSpecialization::from_layouts(
            Entry::BroadcastInDim,
            DType::F64,
            &[out.as_ref(), input.as_ref()],
            &[broadcast_dims.len()],
        )
        .with_axis_map(AxisMap::BroadcastDims(broadcast_dims.to_vec()));
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        broadcast_ids.push(cache.get_or_compile(key));
    }
    assert!(broadcast_ids.iter().all(|&id| id == broadcast_ids[0]));
    assert_eq!(cache.compiles, 3);
    assert_eq!(cache.hits, 14);

    // 5. Gather: fixed axis maps across four different operand/output shapes, strides,
    //    offsets AND four different runtime `slice_sizes` window extents.
    let gather_cases = [
        (10i64, 6i64, 3i64, 4i64, 0i64),
        (40, 12, 8, 5, 2),
        (100, 16, 12, 9, 7),
        (25, 20, 1, 2, 3),
    ];
    let mut gather_ids = Vec::new();
    for &(rows, cols, win_cols, batch, op_offset) in &gather_cases {
        let operand = Layout::new(&[rows, cols], &[cols + 1, 1], op_offset).unwrap();
        let operand_span = operand.max_reachable_offset().unwrap() + 1;
        let indices = Layout::compact(&[batch, 1]).unwrap();
        let out = Layout::compact(&[batch, win_cols]).unwrap();
        let plan = GatherPlan {
            window_dims: vec![1],
            offset_dims: vec![1],
            start_index_map: vec![0],
            slice_sizes: vec![1, win_cols],
            index_vector_dim: 1,
        };
        let (_launch, _out_len) = plan_gather(
            DType::F32,
            DType::I64,
            &out,
            out.element_count().unwrap(),
            &operand,
            operand_span,
            &indices,
            indices.element_count().unwrap(),
            &plan,
        )
        .unwrap();
        let spec = KernelSpecialization::from_layouts(
            Entry::Gather,
            DType::F32,
            &[out.as_ref(), operand.as_ref(), indices.as_ref()],
            &[
                plan.window_dims.len(),
                plan.start_index_map.len(),
                plan.slice_sizes.len(),
            ],
        )
        .with_secondary_dtype(DType::I64)
        .with_axis_map(AxisMap::from_gather_plan(&plan));
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        gather_ids.push(cache.get_or_compile(key));
    }
    assert!(gather_ids.iter().all(|&id| id == gather_ids[0]));
    assert_eq!(cache.compiles, 4);
    assert_eq!(cache.hits, 17);

    // 6. CombinedStrided (Axpby) & NormForward: varying shapes AND runtime scalars
    //    (`alpha`/`beta`, `eps`) reuse the exact same specialization key.
    let scalar_cases: [(&[i64], f64, f64); 4] = [
        (&[4, 5], 1.0, 2.0),
        (&[16, 8], -0.5, 3.25),
        (&[3, 19], 0.0, 1.0),
        (&[64, 16], 42.0, -7.5),
    ];
    let mut axpby_ids = Vec::new();
    for &(extents, _alpha, _beta) in &scalar_cases {
        let out = Layout::compact(extents).unwrap();
        let a = Layout::compact(extents).unwrap();
        let b = Layout::compact(extents).unwrap();
        let span = out.element_count().unwrap();
        let _launch =
            plan_combined_strided(StridedOp::Axpby, DType::F64, &out, span, &a, span, &b, span)
                .unwrap();
        let spec = KernelSpecialization::from_layouts(
            Entry::CombinedStrided,
            DType::F64,
            &[out.as_ref(), a.as_ref(), b.as_ref()],
            &[],
        )
        .with_algorithm(AlgorithmConfig::CombinedStrided(StridedOp::Axpby));
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        axpby_ids.push(cache.get_or_compile(key));
    }
    assert!(axpby_ids.iter().all(|&id| id == axpby_ids[0]));
    assert_eq!(cache.compiles, 5);
    assert_eq!(cache.hits, 20);

    let norm_flags = NormFlags {
        center: true,
        has_weight: true,
        has_bias: false,
        emit_stats: true,
    };
    let norm_cases = [
        (RowShape::new(1, 32, 4).unwrap(), 1e-5_f64),
        (RowShape::new(1, 128, 16).unwrap(), 1e-6),
        (RowShape::new(1, 513, 3).unwrap(), 1e-8),
        (RowShape::new(1, 2048, 64).unwrap(), 0.0),
    ];
    let mut norm_ids = Vec::new();
    for &(shape, _eps) in &norm_cases {
        let _launch = plan_norm_forward(DType::F32, norm_flags, shape).unwrap();
        let spec = KernelSpecialization::new(Entry::NormForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Norm { flags: norm_flags });
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        norm_ids.push(cache.get_or_compile(key));
    }
    assert!(norm_ids.iter().all(|&id| id == norm_ids[0]));
    assert_eq!(cache.compiles, 6);
    assert_eq!(cache.hits, 23);

    // 7. Fused emitter (`t4a_fused_elementwise`): four distinct runtime lengths
    //    reuse the exact same emitted artifact key while `plan_fused` updates the grid.
    let fusion_plan = FusionPlan {
        dtype: DType::F32,
        inputs: 2,
        instructions: vec![FusionInstruction {
            op: FusionOp::Add,
            operands: vec![FusionOperand::Input(0), FusionOperand::Input(1)],
        }],
        outputs: vec![FusionOperand::Value(0)],
    };
    let mut fusion_ids = Vec::new();
    let mut fusion_grids = Vec::new();
    for len in [1i64, 256, 513, 65_536] {
        fusion_grids.push(plan_fused(len).unwrap().grid);
        let emitted = emit_fusion(&fusion_plan).unwrap();
        let key = artifact_key(&emitted, OPTIONS, TARGET, COMPILER);
        fusion_ids.push(cache.get_or_compile(key));
    }
    assert!(fusion_ids.iter().all(|&id| id == fusion_ids[0]));
    assert_eq!(cache.compiles, 7);
    assert_eq!(cache.hits, 26);
    assert_ne!(fusion_grids[0], fusion_grids[3]);
}

#[test]
fn changed_dtype_produces_new_key() {
    // Primary dtype changes produce pairwise distinct keys across all supported dtypes.
    let mut seen = HashSet::new();
    for dtype in DType::ALL {
        let spec = KernelSpecialization::new(Entry::MaterializeStrided, dtype);
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        assert!(seen.insert(key), "collision for primary dtype {dtype:?}");
    }

    // Secondary dtype changes (Convert, Gather index dtype, Unary Abs) produce distinct keys.
    let conv_f64 = KernelSpecialization::new(Entry::Convert, DType::F32)
        .with_secondary_dtype(DType::F64)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    let conv_i32 = KernelSpecialization::new(Entry::Convert, DType::F32)
        .with_secondary_dtype(DType::I32)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    assert_ne!(conv_f64, conv_i32);

    let gather_i32 = KernelSpecialization::new(Entry::Gather, DType::F32)
        .with_secondary_dtype(DType::I32)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    let gather_i64 = KernelSpecialization::new(Entry::Gather, DType::F32)
        .with_secondary_dtype(DType::I64)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    assert_ne!(gather_i32, gather_i64);

    let abs_real = KernelSpecialization::new(Entry::Unary, DType::F32)
        .with_secondary_dtype(DType::F32)
        .with_algorithm(AlgorithmConfig::Unary(UnaryOp::Abs))
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    let abs_complex = KernelSpecialization::new(Entry::Unary, DType::F32)
        .with_secondary_dtype(DType::C32)
        .with_algorithm(AlgorithmConfig::Unary(UnaryOp::Abs))
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    assert_ne!(abs_real, abs_complex);

    // Fused emitter dtype change also produces a distinct key.
    let fused_f32 = emit_fusion(&FusionPlan {
        dtype: DType::F32,
        inputs: 2,
        instructions: vec![FusionInstruction {
            op: FusionOp::Mul,
            operands: vec![FusionOperand::Input(0), FusionOperand::Input(1)],
        }],
        outputs: vec![FusionOperand::Value(0)],
    })
    .unwrap();
    let fused_f64 = emit_fusion(&FusionPlan {
        dtype: DType::F64,
        inputs: 2,
        instructions: vec![FusionInstruction {
            op: FusionOp::Mul,
            operands: vec![FusionOperand::Input(0), FusionOperand::Input(1)],
        }],
        outputs: vec![FusionOperand::Value(0)],
    })
    .unwrap();
    assert_ne!(
        artifact_key(&fused_f32, OPTIONS, TARGET, COMPILER),
        artifact_key(&fused_f64, OPTIONS, TARGET, COMPILER)
    );
}

#[test]
fn changed_rank_class_and_unrolled_small_rank_layout_produce_new_key() {
    let rank_3 = WideLayout::compact(vec![2, 3, 4]).unwrap();
    let rank_25 = WideLayout::compact(vec![1; MAX_RANK]).unwrap();
    let rank_26 = WideLayout::compact(vec![1; MAX_RANK + 1]).unwrap();

    // Rank 3 and rank 25 both stay in the Fast rank class (`ByValueFixedCap`).
    let fast_3 = KernelSpecialization::from_layouts(
        Entry::MaterializeStrided,
        DType::F32,
        &[rank_3.as_ref()],
        &[],
    );
    let fast_25 = KernelSpecialization::from_layouts(
        Entry::MaterializeStrided,
        DType::F32,
        &[rank_25.as_ref()],
        &[],
    );
    let general_26 = KernelSpecialization::from_layouts(
        Entry::MaterializeStrided,
        DType::F32,
        &[rank_26.as_ref()],
        &[],
    );

    assert_eq!(fast_3.symbol().unwrap(), "t4a_cuda_materialize_strided");
    assert_eq!(fast_25.symbol().unwrap(), "t4a_cuda_materialize_strided");
    assert_eq!(
        general_26.symbol().unwrap(),
        "t4a_cuda_materialize_strided_any"
    );
    assert_eq!(
        fast_3.artifact_key(OPTIONS, TARGET, COMPILER).unwrap(),
        fast_25.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()
    );
    assert_ne!(
        fast_3.artifact_key(OPTIONS, TARGET, COMPILER).unwrap(),
        general_26.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()
    );

    // The two layout transports (by-value fixed-capacity POD vs device `_any`
    // geometry) produce distinct keys; there is no per-rank transport.
    let fixed_cap = KernelSpecialization::new(Entry::MaterializeStrided, DType::F32)
        .with_small_rank_layout(SmallRankLayout::ByValueFixedCap)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    let dynamic_any = KernelSpecialization::new(Entry::MaterializeStrided, DType::F32)
        .with_rank_class(RankVariant::General)
        .artifact_key(OPTIONS, TARGET, COMPILER)
        .unwrap();
    assert_ne!(fixed_cap, dynamic_any);
}

#[test]
fn changed_axis_map_produces_new_key() {
    let key_for = |entry: Entry, axis_map: AxisMap| {
        KernelSpecialization::new(entry, DType::F64)
            .with_axis_map(axis_map)
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    };

    // Permutation.
    assert_ne!(
        key_for(Entry::TiledTranspose, AxisMap::Permutation(vec![1, 0])),
        key_for(Entry::TiledTranspose, AxisMap::Permutation(vec![0, 1]))
    );
    assert_ne!(
        key_for(
            Entry::MaterializeStrided,
            AxisMap::Permutation(vec![2, 0, 1])
        ),
        key_for(
            Entry::MaterializeStrided,
            AxisMap::Permutation(vec![1, 2, 0])
        )
    );

    // BroadcastDims.
    assert_ne!(
        key_for(Entry::BroadcastInDim, AxisMap::BroadcastDims(vec![0, 2])),
        key_for(Entry::BroadcastInDim, AxisMap::BroadcastDims(vec![1, 2]))
    );
    assert_ne!(
        key_for(Entry::BroadcastInDim, AxisMap::BroadcastDims(vec![0, 2])),
        key_for(Entry::BroadcastInDim, AxisMap::BroadcastDims(vec![2, 0]))
    );

    // ReduceAxis.
    assert_ne!(
        key_for(Entry::Reduce, AxisMap::ReduceAxis(0)),
        key_for(Entry::Reduce, AxisMap::ReduceAxis(1))
    );

    // DiagonalAxes.
    assert_ne!(
        key_for(
            Entry::ExtractDiagonal,
            AxisMap::DiagonalAxes {
                axis_a: 0,
                axis_b: 1
            }
        ),
        key_for(
            Entry::ExtractDiagonal,
            AxisMap::DiagonalAxes {
                axis_a: 0,
                axis_b: 2
            }
        )
    );

    // TileAxes.
    assert_ne!(
        key_for(
            Entry::TiledUnary,
            AxisMap::TileAxes(TileAxes { x: 0, y: 1 })
        ),
        key_for(
            Entry::TiledUnary,
            AxisMap::TileAxes(TileAxes { x: 1, y: 0 })
        )
    );

    // Gather dimension maps: changing any axis map field makes a new key,
    // while changing `slice_sizes` (runtime window extents) keeps the same key.
    let base_gather = GatherPlan {
        window_dims: vec![1],
        offset_dims: vec![1],
        start_index_map: vec![0],
        slice_sizes: vec![1, 4],
        index_vector_dim: 1,
    };
    let resized_gather = GatherPlan {
        slice_sizes: vec![1, 16],
        ..base_gather.clone()
    };
    let remapped_gather = GatherPlan {
        start_index_map: vec![1],
        window_dims: vec![0],
        ..base_gather.clone()
    };
    let shifted_offset_gather = GatherPlan {
        offset_dims: vec![0],
        ..base_gather.clone()
    };
    let k_base = key_for(Entry::Gather, AxisMap::from_gather_plan(&base_gather));
    assert_eq!(
        k_base,
        key_for(Entry::Gather, AxisMap::from_gather_plan(&resized_gather))
    );
    assert_ne!(
        k_base,
        key_for(Entry::Gather, AxisMap::from_gather_plan(&remapped_gather))
    );
    assert_ne!(
        k_base,
        key_for(
            Entry::Gather,
            AxisMap::from_gather_plan(&shifted_offset_gather)
        )
    );

    // Scatter dimension maps.
    let base_scatter = ScatterPlan {
        window_dims: vec![1],
        update_window_dims: vec![1],
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let alt_scatter = ScatterPlan {
        scatter_dims: vec![1],
        window_dims: vec![0],
        ..base_scatter.clone()
    };
    assert_ne!(
        key_for(Entry::ScatterAdd, AxisMap::from_scatter_plan(&base_scatter)),
        key_for(Entry::ScatterAdd, AxisMap::from_scatter_plan(&alt_scatter))
    );

    // StaticSliceSteps (distinct from runtime starts and tensor strides).
    assert_ne!(
        key_for(Entry::Slice, AxisMap::StaticSliceSteps(vec![1, 2])),
        key_for(Entry::Slice, AxisMap::StaticSliceSteps(vec![2, 1]))
    );

    // ConcatAxis (distinct from runtime axis_offset).
    assert_ne!(
        key_for(Entry::ConcatenateCopy, AxisMap::ConcatAxis(0)),
        key_for(Entry::ConcatenateCopy, AxisMap::ConcatAxis(1))
    );
}

#[test]
fn changed_algorithm_config_produces_new_key() {
    // TiledTranspose: changing tile, block_rows, padding or vector_width.
    let transpose_key = |tile, rows, pad, vec_w| {
        let config = TransposeConfig::new(tile, rows, pad, vec_w).unwrap();
        KernelSpecialization::new(Entry::TiledTranspose, DType::F32)
            .with_algorithm(AlgorithmConfig::TiledTranspose { config })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    };
    let transpose_keys: HashSet<ArtifactKey> = [
        transpose_key(16, 8, 1, 1),
        transpose_key(32, 8, 1, 1),
        transpose_key(16, 4, 1, 1),
        transpose_key(16, 8, 0, 1),
        transpose_key(16, 8, 1, 2),
    ]
    .into_iter()
    .collect();
    assert_eq!(transpose_keys.len(), 5);

    // Reduce op and strategy.
    let reduce_key = |op, strategy| {
        KernelSpecialization::new(Entry::Reduce, DType::F64)
            .with_algorithm(AlgorithmConfig::Reduce { op, strategy })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    };
    let reduce_keys: HashSet<ArtifactKey> = [
        reduce_key(ReduceOp::Sum, ReduceStrategy::Unit),
        reduce_key(ReduceOp::Sum, ReduceStrategy::Plane),
        reduce_key(ReduceOp::Prod, ReduceStrategy::Unit),
        reduce_key(ReduceOp::SumSquares, ReduceStrategy::Plane),
    ]
    .into_iter()
    .collect();
    assert_eq!(reduce_keys.len(), 4);

    // Unary, Binary, Compare, CombinedStrided, StridedBinary.
    assert_ne!(
        KernelSpecialization::new(Entry::Unary, DType::F32)
            .with_algorithm(AlgorithmConfig::Unary(UnaryOp::Exp))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::Unary, DType::F32)
            .with_algorithm(AlgorithmConfig::Unary(UnaryOp::Tanh))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );
    assert_ne!(
        KernelSpecialization::new(Entry::Binary, DType::F32)
            .with_algorithm(AlgorithmConfig::Binary {
                op: BinaryOp::Mul,
                side: ScalarSide::Left,
            })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::Binary, DType::F32)
            .with_algorithm(AlgorithmConfig::Binary {
                op: BinaryOp::Mul,
                side: ScalarSide::Right,
            })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );
    assert_ne!(
        KernelSpecialization::new(Entry::Compare, DType::F32)
            .with_algorithm(AlgorithmConfig::Compare(CompareOp::Lt))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::Compare, DType::F32)
            .with_algorithm(AlgorithmConfig::Compare(CompareOp::Ge))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );
    assert_ne!(
        KernelSpecialization::new(Entry::CombinedStrided, DType::F64)
            .with_algorithm(AlgorithmConfig::CombinedStrided(StridedOp::Mul))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::CombinedStrided, DType::F64)
            .with_algorithm(AlgorithmConfig::CombinedStrided(StridedOp::Axpby))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );
    assert_ne!(
        KernelSpecialization::new(Entry::StridedBinary, DType::F64)
            .with_algorithm(AlgorithmConfig::StridedBinary(StridedBinaryOp::Add))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::StridedBinary, DType::F64)
            .with_algorithm(AlgorithmConfig::StridedBinary(StridedBinaryOp::Div))
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );

    // Softmax and Norm mode flags.
    let sm_base = SoftmaxFlags {
        log: false,
        masked: false,
        mask_dy: false,
    };
    let sm_log = SoftmaxFlags {
        log: true,
        ..sm_base
    };
    let sm_keys: HashSet<ArtifactKey> = [
        KernelSpecialization::new(Entry::SoftmaxForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Softmax { flags: sm_base })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::SoftmaxForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Softmax { flags: sm_log })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
    ]
    .into_iter()
    .collect();
    assert_eq!(sm_keys.len(), 2);

    let norm_layer = NormFlags {
        center: true,
        has_weight: true,
        has_bias: true,
        emit_stats: false,
    };
    let norm_rms = NormFlags {
        center: false,
        ..norm_layer
    };
    assert_ne!(
        KernelSpecialization::new(Entry::NormForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Norm { flags: norm_layer })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap(),
        KernelSpecialization::new(Entry::NormForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Norm { flags: norm_rms })
            .artifact_key(OPTIONS, TARGET, COMPILER)
            .unwrap()
    );
}

#[test]
fn changed_compiler_identity_or_entry_produces_new_key() {
    let spec = KernelSpecialization::new(Entry::Add, DType::F64);
    let base = spec
        .artifact_key("-std=c++17", "sm_80:cubin", "nvrtc 12.6")
        .unwrap();

    assert_ne!(
        base,
        spec.artifact_key("-std=c++17 --fmad=false", "sm_80:cubin", "nvrtc 12.6")
            .unwrap()
    );
    assert_ne!(
        base,
        spec.artifact_key("-std=c++17", "sm_90:cubin", "nvrtc 12.6")
            .unwrap()
    );
    assert_ne!(
        base,
        spec.artifact_key("-std=c++17", "sm_80:ptx", "nvrtc 12.6")
            .unwrap()
    );
    assert_ne!(
        base,
        spec.artifact_key("-std=c++17", "sm_80:cubin", "nvrtc 12.8")
            .unwrap()
    );

    // Two entries in the same translation unit share one module artifact key
    // while having distinct specialization keys, and key spaces never collide.
    let sub_spec = KernelSpecialization::new(Entry::Sub, DType::F64);
    assert_eq!(spec.module().name, sub_spec.module().name);
    let mod_add = module_artifact_key(spec.module(), OPTIONS, TARGET, COMPILER);
    let mod_sub = module_artifact_key(sub_spec.module(), OPTIONS, TARGET, COMPILER);
    assert_eq!(mod_add, mod_sub);
    assert_ne!(
        base,
        sub_spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()
    );
    assert_ne!(base, mod_add);

    // Module keys differ across translation units and compiler identities.
    let movement_mod = source::module_of(Entry::MaterializeStrided).unwrap();
    assert_ne!(
        mod_add,
        module_artifact_key(movement_mod, OPTIONS, TARGET, COMPILER)
    );
    assert_ne!(
        mod_add,
        module_artifact_key(spec.module(), "--fmad=false", TARGET, COMPILER)
    );
}

#[test]
fn entry_classification_matches_cuda_sources_and_general_twins() {
    let mut general_count = 0usize;
    let mut layout_count = 0usize;

    for entry in Entry::ALL {
        let info = entry_classification(entry);
        let module = source::module_of(entry).expect("entry exported by a module");
        assert_eq!(info.entry, entry);
        assert_eq!(info.module_name, module.name);
        assert_eq!(info.has_general_rank_twin, entry.general().is_some());
        if info.has_general_rank_twin {
            general_count += 1;
        }
        if info.uses_unrolled_small_rank_layout {
            layout_count += 1;
        }

        // Verify the actual CUDA signature agrees with `uses_unrolled_small_rank_layout`.
        let signature = entry_signature(module.source, entry.name());
        let has_layout_param = signature.contains("t4a_cuda_layout ");
        assert_eq!(
            has_layout_param,
            info.uses_unrolled_small_rank_layout,
            "entry {} layout classification disagrees with signature: {signature}",
            entry.name()
        );

        // Every entry builds a valid default specialization whose key material embeds
        // the complete composed CUDA source (shared header + translation unit).
        let dtype = entry.supported_dtypes()[0];
        let spec = KernelSpecialization::new(entry, dtype);
        let key = spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
        let composed = source::compose(module);
        assert!(key.material().len() > composed.len());
        assert!(
            key.material()
                .windows(composed.len())
                .any(|window| window == composed.as_bytes()),
            "artifact key for {} must embed full composed source",
            entry.name()
        );
    }

    assert_eq!(general_count, GeneralEntry::ALL.len());
    assert_eq!(layout_count, GeneralEntry::ALL.len() + 2);
}

#[test]
fn cuda_sources_exclude_comptime_layout_twins() {
    // WebGPU/Metal *_comptime_layout_kernel baked-layout twins are explicitly excluded
    // from the CUDA port.
    assert!(!source::ABI_HEADER.contains("comptime_layout_kernel"));
    for module in source::MODULES {
        for line in module.source.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            assert!(
                !trimmed.contains("comptime_layout"),
                "module {} must not define a baked comptime_layout kernel: {trimmed}",
                module.name
            );
        }
    }
}

#[test]
fn specialization_validation_rejects_invalid_attributes() {
    // Unsupported dtype.
    assert_eq!(
        KernelSpecialization::new(Entry::Add, DType::Bool).validate(),
        Err(Error::UnsupportedDType)
    );
    // Identical Convert pair is a dtype error (the copy belongs to CopyExact).
    assert_eq!(
        KernelSpecialization::new(Entry::Convert, DType::F32)
            .with_secondary_dtype(DType::F32)
            .validate(),
        Err(Error::UnsupportedDType)
    );
    // Invalid Gather index dtype.
    assert_eq!(
        KernelSpecialization::new(Entry::Gather, DType::F32)
            .with_secondary_dtype(DType::Bool)
            .validate(),
        Err(Error::UnsupportedDType)
    );
    // Invalid Unary source dtype.
    assert_eq!(
        KernelSpecialization::new(Entry::Unary, DType::F32)
            .with_secondary_dtype(DType::Bool)
            .validate(),
        Err(Error::UnsupportedDType)
    );
    // General rank class on an entry without a `_any` twin.
    assert_eq!(
        KernelSpecialization::new(Entry::Add, DType::F32)
            .with_rank_class(RankVariant::General)
            .validate(),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::TiledUnary, DType::F32)
            .with_rank_class(RankVariant::General)
            .validate(),
        Err(Error::UnsupportedOp)
    );
    // Layout policy on a flat entry that takes no layout POD.
    assert_eq!(
        KernelSpecialization::new(Entry::Add, DType::F32)
            .with_small_rank_layout(SmallRankLayout::ByValueFixedCap)
            .validate(),
        Err(Error::UnsupportedOp)
    );
    // Mismatched SmallRankLayout vs RankVariant.
    assert_eq!(
        KernelSpecialization::new(Entry::MaterializeStrided, DType::F32)
            .with_small_rank_layout(SmallRankLayout::DeviceDynamicRank)
            .validate(),
        Err(Error::UnsupportedOp)
    );
    // Invalid AxisMaps.
    assert_eq!(
        KernelSpecialization::new(Entry::TiledTranspose, DType::F32)
            .with_axis_map(AxisMap::Permutation(vec![0, 2]))
            .validate(),
        Err(Error::InvalidAxis)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::TiledTranspose, DType::F32)
            .with_axis_map(AxisMap::Permutation(vec![1, 1]))
            .validate(),
        Err(Error::DuplicateAxis)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::BroadcastInDim, DType::F32)
            .with_axis_map(AxisMap::BroadcastDims(vec![1, 1]))
            .validate(),
        Err(Error::DuplicateAxis)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::ExtractDiagonal, DType::F32)
            .with_axis_map(AxisMap::DiagonalAxes {
                axis_a: 1,
                axis_b: 1,
            })
            .validate(),
        Err(Error::DuplicateAxis)
    );
    // EmbedDiagonalCopy allows axis_a == axis_b (insertion position).
    assert!(
        KernelSpecialization::new(Entry::EmbedDiagonalCopy, DType::F32)
            .with_axis_map(AxisMap::DiagonalAxes {
                axis_a: 1,
                axis_b: 1,
            })
            .validate()
            .is_ok()
    );
    assert_eq!(
        KernelSpecialization::new(Entry::Slice, DType::F32)
            .with_axis_map(AxisMap::StaticSliceSteps(vec![1, 0]))
            .validate(),
        Err(Error::InvalidStep)
    );
    // Invalid AlgorithmConfig combinations.
    assert_eq!(
        KernelSpecialization::new(Entry::Add, DType::F32)
            .with_algorithm(AlgorithmConfig::TiledTranspose {
                config: TransposeConfig::DEFAULT,
            })
            .validate(),
        Err(Error::UnsupportedOp)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::Reduce, DType::C64)
            .with_algorithm(AlgorithmConfig::Reduce {
                op: ReduceOp::SumSquares,
                strategy: ReduceStrategy::Plane,
            })
            .validate(),
        Err(Error::UnsupportedDType)
    );
    assert_eq!(
        KernelSpecialization::new(Entry::SoftmaxVjp, DType::F32)
            .with_algorithm(AlgorithmConfig::Softmax {
                flags: SoftmaxFlags {
                    log: false,
                    masked: false,
                    mask_dy: true,
                },
            })
            .validate(),
        Err(Error::UnsupportedOp)
    );
}

#[test]
fn index_width_guards_match_narrow_boundaries() {
    assert_eq!(IndexWidth::for_flat_len(0), IndexWidth::Bits32);
    assert_eq!(
        IndexWidth::for_flat_len(i64::from(i32::MAX)),
        IndexWidth::Bits32
    );
    assert_eq!(
        IndexWidth::for_flat_len(i64::from(i32::MAX) + 1),
        IndexWidth::Bits64
    );
    assert_eq!(IndexWidth::for_flat_len(-1), IndexWidth::Bits64);

    assert_eq!(
        IndexWidth::for_tiled_transpose(0, 1024, 4, 32, 32),
        IndexWidth::Bits32
    );
    // An extent of 2^31 with the other extent 1 has last_index = 2^31 - 1, yet the
    // extent itself does not fit signed 32-bit int and must select 64-bit indexing.
    assert_eq!(
        IndexWidth::for_tiled_transpose(0, 1i64 << 31, 1, 1i64 << 31, 1),
        IndexWidth::Bits64
    );
    // Reaching past INT32_MAX via src_offset selects 64-bit indexing.
    assert_eq!(
        IndexWidth::for_tiled_transpose(i64::from(i32::MAX), 4, 1, 2, 2),
        IndexWidth::Bits64
    );
}

/// Issue #83: the index width and the row schedule are chosen at launch from
/// runtime sizes inside one symbol, and the fast-path rank is a runtime POD field.
/// Calls on either side of each line must reuse one compiled variant.
#[test]
fn runtime_selected_choices_reuse_one_compiled_variant() {
    let mut cache = ArtifactCache::default();

    // Strided movement: `len` below and above 2^31 crosses the narrow/wide decode
    // line (`t4a_cuda_decode_fits_narrow`), at rank 1 and rank 3 (rank crosses too).
    let narrow_len = i64::from(i32::MAX);
    let wide_len = i64::from(i32::MAX) + 1;
    assert_eq!(IndexWidth::for_flat_len(narrow_len), IndexWidth::Bits32);
    assert_eq!(IndexWidth::for_flat_len(wide_len), IndexWidth::Bits64);
    let movement_layouts = [
        Layout::compact(&[narrow_len]).unwrap(),
        Layout::compact(&[wide_len]).unwrap(),
        Layout::compact(&[1, narrow_len, 1]).unwrap(),
        Layout::compact(&[2, 1i64 << 30, 2]).unwrap(),
    ];
    let mut movement_ids = Vec::new();
    for layout in &movement_layouts {
        let spec = KernelSpecialization::from_layouts(
            Entry::MaterializeStrided,
            DType::F32,
            &[layout.as_ref()],
            &[],
        );
        movement_ids
            .push(cache.get_or_compile(spec.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()));
    }
    assert!(movement_ids.iter().all(|&id| id == movement_ids[0]));

    // Tiled transpose: one narrow and one wide launch share the key.
    assert_eq!(
        IndexWidth::for_tiled_transpose(0, 1024, 4, 32, 32),
        IndexWidth::Bits32
    );
    assert_eq!(
        IndexWidth::for_tiled_transpose(i64::from(i32::MAX), 4, 1, 2, 2),
        IndexWidth::Bits64
    );
    let transpose = KernelSpecialization::new(Entry::TiledTranspose, DType::F32)
        .with_axis_map(AxisMap::Permutation(vec![1, 0]))
        .with_algorithm(AlgorithmConfig::TiledTranspose {
            config: TransposeConfig::DEFAULT,
        });
    let transpose_key = transpose.artifact_key(OPTIONS, TARGET, COMPILER).unwrap();
    let transpose_id = cache.get_or_compile(transpose_key.clone());
    assert_eq!(cache.get_or_compile(transpose_key), transpose_id);

    // Row families: `inner = 1` (contiguous schedule) and `inner = 4` (tiled).
    let contiguous = RowShape::new(1, 64, 8).unwrap();
    let tiled = RowShape::new(4, 64, 8).unwrap();
    assert_eq!(contiguous.schedule(), RowSchedule::Contiguous);
    assert_eq!(tiled.schedule(), RowSchedule::Tiled);
    let norm_flags = NormFlags {
        center: true,
        has_weight: true,
        has_bias: true,
        emit_stats: false,
    };
    let softmax_flags = SoftmaxFlags {
        log: false,
        masked: false,
        mask_dy: false,
    };
    let mut norm_ids = Vec::new();
    let mut softmax_ids = Vec::new();
    for shape in [contiguous, tiled] {
        // Both schedules plan a launch of the same entry; the key ignores `inner`.
        plan_norm_forward(DType::F32, norm_flags, shape).unwrap();
        let norm = KernelSpecialization::new(Entry::NormForward, DType::F32)
            .with_algorithm(AlgorithmConfig::Norm { flags: norm_flags });
        norm_ids.push(cache.get_or_compile(norm.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()));
        let softmax = KernelSpecialization::new(Entry::SoftmaxForward, DType::F32).with_algorithm(
            AlgorithmConfig::Softmax {
                flags: softmax_flags,
            },
        );
        softmax_ids
            .push(cache.get_or_compile(softmax.artifact_key(OPTIONS, TARGET, COMPILER).unwrap()));
    }
    assert_eq!(norm_ids[0], norm_ids[1]);
    assert_eq!(softmax_ids[0], softmax_ids[1]);

    // Movement, transpose, norm and softmax: four compiled variants in total.
    assert_eq!(cache.compiles, 4);
    assert_eq!(cache.hits, 3 + 1 + 1 + 1);
}

/// Extract the parameter list of `extern "C" __global__ ... <symbol>(...)` from a `.cu` source.
fn entry_signature(source: &str, symbol: &str) -> String {
    let needle = format!("{symbol}(");
    let start = source
        .find(&needle)
        .unwrap_or_else(|| panic!("symbol {symbol} not found"));
    let rest = &source[start + needle.len()..];
    let end = rest
        .find(')')
        .unwrap_or_else(|| panic!("unterminated parameter list for {symbol}"));
    rest[..end].to_string()
}
