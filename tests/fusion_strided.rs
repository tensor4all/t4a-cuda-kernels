//! Host-side tests of the strided fused entry: emission, ABI manifest, parameter
//! block, artifact key and runtime-layout planning. Needs no CUDA.

use t4a_cuda_kernels::{
    artifact_key, emit_fusion, emit_fusion_strided, plan_fused_strided, DType, EmittedFusion,
    Error, FusionInstruction, FusionLayout, FusionOp, FusionOperand, FusionParameterKind,
    FusionPlan, Launch, Layout, LayoutRef, FLAT_BLOCK, MAX_FUSION_PARAMETER_BYTES, MAX_RANK,
};

fn instruction(op: FusionOp, operands: &[FusionOperand]) -> FusionInstruction {
    FusionInstruction {
        op,
        operands: operands.to_vec(),
    }
}

/// `out0 = a * b + 1`, `out1 = b`: two outputs, two inputs.
fn plan(dtype: DType) -> FusionPlan {
    FusionPlan {
        dtype,
        inputs: 2,
        instructions: vec![
            instruction(
                FusionOp::Mul,
                &[FusionOperand::Input(0), FusionOperand::Input(1)],
            ),
            instruction(
                FusionOp::Add,
                &[FusionOperand::Value(0), FusionOperand::constant(1.0)],
            ),
        ],
        outputs: vec![FusionOperand::Value(1), FusionOperand::Input(1)],
    }
}

fn i64_at(bytes: &[u8], word: usize) -> i64 {
    i64::from_le_bytes(bytes[word * 8..word * 8 + 8].try_into().unwrap())
}

/// The address the device computes for operand `operand` at flat index `flat`, decoded
/// from the packed argument exactly as the generated struct declares it: `rank`
/// extents, then per operand an offset and `rank` strides.
fn device_address(bytes: &[u8], rank: usize, operand: usize, flat: i64) -> i64 {
    let base = rank + operand * (1 + rank);
    let mut rest = flat;
    let mut address = i64_at(bytes, base);
    for axis in 0..rank {
        let extent = i64_at(bytes, axis);
        let coordinate = if axis + 1 == rank {
            rest
        } else {
            rest % extent
        };
        rest /= extent;
        address += coordinate * i64_at(bytes, base + 1 + axis);
    }
    address
}

/// The address the crate's layout definition gives, by coordinates.
fn layout_address(layout: &Layout, flat: i64) -> i64 {
    let mut rest = flat;
    let mut address = layout.offset();
    for (extent, stride) in layout.extents().iter().zip(layout.strides()) {
        address += (rest % extent) * stride;
        rest /= extent;
    }
    address
}

#[test]
fn the_strided_entry_takes_the_layout_by_value_before_len() {
    let emitted = emit_fusion_strided(&plan(DType::F64), 3).unwrap();
    assert_eq!(emitted.layout(), FusionLayout::Strided { rank: 3 });
    let kinds: Vec<FusionParameterKind> = emitted.parameters().iter().map(|p| p.kind).collect();
    assert_eq!(
        kinds,
        [
            FusionParameterKind::Output,
            FusionParameterKind::Output,
            FusionParameterKind::Input,
            FusionParameterKind::Input,
            FusionParameterKind::Layout,
            FusionParameterKind::Length,
        ]
    );
    // 3 extents + 4 operands * (offset + 3 strides), eight bytes each.
    let layout = &emitted.parameters()[4];
    assert_eq!(layout.c_type, "t4a_fused_layout");
    assert_eq!(layout.size, 8 * (3 + 4 * 4));
    assert!(emitted.parameters().iter().all(|p| p.align == 8));
    assert_eq!(emitted.parameter_bytes(), 4 * 8 + 8 * (3 + 4 * 4) + 8);

    // The prototype in the header and the definition in the source agree exactly.
    let source = emitted.source();
    let prototype = emitted
        .header()
        .lines()
        .find(|line| line.starts_with("extern \"C\" __global__ void t4a_fused_elementwise("))
        .unwrap();
    let definition = format!("{} {{", prototype.strip_suffix(';').unwrap());
    assert!(source.lines().any(|line| line == definition));
    assert!(prototype.contains(
        "double* out0, double* out1, const double* in0, const double* in1, \
         t4a_fused_layout layout, long long len)"
    ));
    assert!(emitted
        .header()
        .contains("static_assert(sizeof(t4a_fused_layout) == 152"));
    // No extent, stride or offset is baked into the source: the addressing reads the
    // by-value argument, and the source mentions no other number for them.
    assert!(source.contains("rest % layout.extents[0]"));
    assert!(source.contains("c2 * layout.operand[3].strides[2]"));
    assert!(source.contains("out0[at0] = v3;"));
    assert!(source.contains("out1[at1] = v1;"));
    assert!(source.contains("const double v0 = in0[at2];"));

    let manifest = emitted.abi_manifest();
    assert!(manifest.contains("\"layout\": \"strided\""));
    assert!(manifest.contains("\"rank\": 3"));
    assert!(manifest.contains("\"parameter_bytes\": 192"));
    assert!(manifest.contains("\"includes\": []"));
    assert_eq!(emitted.manifest().block, FLAT_BLOCK);
}

#[test]
fn the_contiguous_entry_keeps_its_signature_and_gains_a_header() {
    let emitted = emit_fusion(&plan(DType::F32)).unwrap();
    assert_eq!(emitted.layout(), FusionLayout::Contiguous);
    assert_eq!(emitted.parameters().len(), 5);
    assert_eq!(emitted.parameter_bytes(), 40);
    assert!(!emitted.header().contains("t4a_fused_layout"));
    assert!(emitted.header().contains(
        "extern \"C\" __global__ void t4a_fused_elementwise(float* out0, float* out1, \
         const float* in0, const float* in1, long long len);"
    ));
    assert!(emitted.abi_manifest().contains("\"rank\": null"));
    assert!(emitted
        .abi_manifest()
        .contains("\"layout\": \"contiguous\""));
}

#[test]
fn the_rank_is_classified_and_the_runtime_layout_is_not() {
    let plan = plan(DType::F32);
    let key = |emitted: &EmittedFusion| artifact_key(emitted, "opts", "sm_80", "nvrtc 12.0");
    let rank2 = emit_fusion_strided(&plan, 2).unwrap();
    // Re-emission is deterministic.
    assert_eq!(key(&rank2), key(&emit_fusion_strided(&plan, 2).unwrap()));
    // The rank and the layout variant are part of the key.
    assert_ne!(key(&rank2), key(&emit_fusion_strided(&plan, 3).unwrap()));
    assert_ne!(key(&rank2), key(&emit_fusion(&plan).unwrap()));

    // Four different shapes/strides/offsets of rank 2 all plan against the same
    // emitted artifact; the source and key are not touched by planning.
    let before = key(&rank2);
    let shapes: [([i64; 2], [i64; 2], i64); 4] = [
        ([3, 5], [1, 3], 0),
        ([7, 2], [2, 14], 1),
        ([4, 4], [-1, 4], 3),
        ([1, 9], [0, 1], 0),
    ];
    let mut images = Vec::new();
    for (extents, strides, offset) in shapes {
        let out = Layout::compact(&extents).unwrap();
        let input = Layout::new(&extents, &strides, offset).unwrap();
        let span = 64;
        let launch = plan_fused_strided(
            &rank2,
            &[(LayoutRef::from(&out), span), (LayoutRef::from(&out), span)],
            &[
                (LayoutRef::from(&input), span),
                (LayoutRef::from(&out), span),
            ],
        )
        .unwrap();
        assert_eq!(launch.len(), extents[0] * extents[1]);
        images.push(launch.layout_bytes().to_vec());
    }
    assert_eq!(key(&rank2), before);
    images.dedup();
    assert_eq!(images.len(), 4, "each layout packs its own argument image");
}

#[test]
fn the_packed_layout_addresses_what_the_layout_definition_does() {
    let plan = plan(DType::C64);
    for rank in 0..=4usize {
        let emitted = emit_fusion_strided(&plan, rank as u32).unwrap();
        let extents: Vec<i64> = (0..rank as i64).map(|axis| 2 + axis).collect();
        let out0 = Layout::compact(&extents).unwrap();
        // Output 1 is reversed along every axis.
        let mut reversed_strides = out0.strides().to_vec();
        let mut reversed_offset = 0;
        for (axis, stride) in reversed_strides.iter_mut().enumerate() {
            reversed_offset += (extents[axis] - 1) * *stride;
            *stride = -*stride;
        }
        let out1 = Layout::new(&extents, &reversed_strides, reversed_offset).unwrap();
        // Input 0 is a transposed view with an offset, input 1 broadcasts axis 0.
        let mut transposed_strides = out0.strides().to_vec();
        transposed_strides.reverse();
        let in0 = Layout::new(&extents, &transposed_strides, 5).unwrap();
        let mut broadcast_strides = out0.strides().to_vec();
        if rank > 0 {
            broadcast_strides[0] = 0;
        }
        let in1 = Layout::new(&extents, &broadcast_strides, 2).unwrap();
        let span = 1000;
        let launch = plan_fused_strided(
            &emitted,
            &[
                (LayoutRef::from(&out0), span),
                (LayoutRef::from(&out1), span),
            ],
            &[(LayoutRef::from(&in0), span), (LayoutRef::from(&in1), span)],
        )
        .unwrap();
        assert_eq!(
            launch.layout_bytes().len(),
            emitted.parameters()[4].size as usize
        );
        let len = out0.element_count().unwrap();
        assert_eq!(launch.len(), len);
        for flat in 0..len {
            for (operand, layout) in [out0, out1, in0, in1].iter().enumerate() {
                assert_eq!(
                    device_address(launch.layout_bytes(), rank, operand, flat),
                    layout_address(layout, flat),
                    "rank {rank}, operand {operand}, flat {flat}"
                );
            }
        }
    }
}

#[test]
fn runtime_layouts_are_validated() {
    let emitted = emit_fusion_strided(&plan(DType::F32), 2).unwrap();
    let compact = Layout::compact(&[3, 4]).unwrap();
    let c = LayoutRef::from(&compact);
    let ok = plan_fused_strided(&emitted, &[(c, 12), (c, 12)], &[(c, 12), (c, 12)]);
    assert!(ok.is_ok());

    // Operand counts must match the manifest.
    assert_eq!(
        plan_fused_strided(&emitted, &[(c, 12)], &[(c, 12), (c, 12)]),
        Err(Error::FusionOperand)
    );
    assert_eq!(
        plan_fused_strided(&emitted, &[(c, 12), (c, 12)], &[(c, 12)]),
        Err(Error::FusionOperand)
    );
    // A contiguous entry has no layout argument to plan.
    let contiguous = emit_fusion(&plan(DType::F32)).unwrap();
    assert_eq!(
        plan_fused_strided(&contiguous, &[(c, 12), (c, 12)], &[(c, 12), (c, 12)]),
        Err(Error::FusionOperand)
    );
    // Another rank.
    let rank3 = Layout::compact(&[3, 4, 1]).unwrap();
    assert_eq!(
        plan_fused_strided(
            &emitted,
            &[(c, 12), (c, 12)],
            &[(LayoutRef::from(&rank3), 12), (c, 12)]
        ),
        Err(Error::RankLength)
    );
    // Other extents.
    let other = Layout::compact(&[4, 3]).unwrap();
    assert_eq!(
        plan_fused_strided(
            &emitted,
            &[(c, 12), (c, 12)],
            &[(c, 12), (LayoutRef::from(&other), 12)]
        ),
        Err(Error::ShapeMismatch)
    );
    // A broadcast output; a broadcast input is fine.
    let broadcast = Layout::new(&[3, 4], &[0, 1], 0).unwrap();
    let b = LayoutRef::from(&broadcast);
    assert_eq!(
        plan_fused_strided(&emitted, &[(c, 12), (b, 12)], &[(c, 12), (c, 12)]),
        Err(Error::BroadcastDestination)
    );
    assert!(plan_fused_strided(&emitted, &[(c, 12), (c, 12)], &[(b, 4), (c, 12)]).is_ok());
    // Out of the allocation, below zero or above its end.
    assert_eq!(
        plan_fused_strided(&emitted, &[(c, 11), (c, 12)], &[(c, 12), (c, 12)]),
        Err(Error::OffsetOutOfSpan)
    );
    let negative = Layout::new(&[3, 4], &[-1, 3], 1).unwrap();
    assert_eq!(
        plan_fused_strided(
            &emitted,
            &[(c, 12), (c, 12)],
            &[(LayoutRef::from(&negative), 12), (c, 12)]
        ),
        Err(Error::OffsetOutOfSpan)
    );
    assert_eq!(
        plan_fused_strided(&emitted, &[(c, -1), (c, 12)], &[(c, 12), (c, 12)]),
        Err(Error::NegativeCount)
    );
    // Address arithmetic that leaves `long long`: the largest reachable offset of a
    // stride-`i64::MAX` axis plus the offset overflows.
    let square = Layout::compact(&[2, 2]).unwrap();
    let s = LayoutRef::from(&square);
    let huge_stride = Layout::new(&[2, 2], &[i64::MAX, 1], 1).unwrap();
    assert_eq!(
        plan_fused_strided(
            &emitted,
            &[(s, 4), (s, 4)],
            &[(LayoutRef::from(&huge_stride), i64::MAX), (s, 4)]
        ),
        Err(Error::Overflow)
    );
    // The element offset fits, but its byte offset at eight bytes per element does not.
    let emitted_f64 = emit_fusion_strided(&plan(DType::F64), 2).unwrap();
    let far = Layout::new(&[2, 2], &[1, 2], i64::MAX / 4).unwrap();
    assert_eq!(
        plan_fused_strided(
            &emitted_f64,
            &[(s, 4), (s, 4)],
            &[(LayoutRef::from(&far), i64::MAX), (s, 4)]
        ),
        Err(Error::Overflow)
    );
    // A logical shape whose flat launch exceeds the grid limit.
    let vast = Layout::compact(&[1 << 20, 1 << 20]).unwrap();
    let v = LayoutRef::from(&vast);
    assert_eq!(
        plan_fused_strided(
            &emitted,
            &[(v, 1 << 40), (v, 1 << 40)],
            &[(v, 1 << 40), (v, 1 << 40)]
        ),
        Err(Error::LaunchLimit)
    );
    // An empty shape is a validated empty launch, whatever the allocation.
    let empty = Layout::compact(&[0, 4]).unwrap();
    let e = LayoutRef::from(&empty);
    let launch = plan_fused_strided(&emitted, &[(e, 0), (e, 0)], &[(e, 0), (e, 0)]).unwrap();
    assert!(launch.is_empty());
    assert_eq!(launch.launch(), Launch::EMPTY);
}

#[test]
fn empty_extent_returns_empty_launch_before_overflow() {
    let emitted = emit_fusion_strided(&plan(DType::F32), 3).unwrap();
    let empty = Layout::new(&[i64::MAX, 2, 0], &[1, i64::MAX, 0], 0).unwrap();
    let e = LayoutRef::from(&empty);
    let launch = plan_fused_strided(&emitted, &[(e, 1), (e, 1)], &[(e, 1), (e, 1)]).unwrap();
    assert_eq!(launch.launch(), Launch::EMPTY);
    assert!(launch.is_empty());
    assert_eq!(launch.len(), 0);
}

#[test]
fn rank_and_parameter_budget_bounds() {
    let plan = plan(DType::F64);
    assert!(emit_fusion_strided(&plan, MAX_RANK as u32).is_ok());
    assert_eq!(
        emit_fusion_strided(&plan, MAX_RANK as u32 + 1),
        Err(Error::RankOutOfRange)
    );
    // Many operands at a high rank exceed CUDA's kernel-parameter budget.
    let wide = FusionPlan {
        dtype: DType::F32,
        inputs: 18,
        instructions: vec![],
        outputs: vec![FusionOperand::Input(0)],
    };
    // 19 operands at rank 25: 8 * (25 + 19 * 26) + 20 * 8 = 4312 bytes.
    const _: () = assert!(8 * (25 + 19 * 26) + 20 * 8 > MAX_FUSION_PARAMETER_BYTES);
    assert_eq!(emit_fusion_strided(&wide, 25), Err(Error::FusionTooLarge));
    assert!(emit_fusion_strided(&wide, 4).is_ok());
    let emitted = emit_fusion_strided(&wide, 10).unwrap();
    assert!(emitted.parameter_bytes() <= MAX_FUSION_PARAMETER_BYTES);
}
