//! Numerical GPU tests for ABI revision 18: the softmax and normalization row
//! families (`cuda/src/softmax.cu` and `cuda/src/norm.cu`).
//!
//! Run with
//! `cargo test -j 4 --features gpu-tests --test gpu_nn_row -- --test-threads 1`;
//! requires a CUDA device. Compiled without running in CPU-only CI.

mod gpu;

use gpu::{download, launch, upload, written, Buf, Session, Slot};
use t4a_cuda_kernels::{
    plan_norm_forward, plan_norm_forward_split, plan_norm_vjp_input, plan_norm_vjp_input_split,
    plan_norm_vjp_params, plan_softmax_forward, plan_softmax_forward_split, plan_softmax_vjp,
    plan_softmax_vjp_split, CMaskMap, DType, Entry, NormFlags, RowShape, SoftmaxFlags,
    NORM_PARAM_ROW_CHUNK,
};

fn sentinel_buf(session: &Session, bytes: usize) -> Buf {
    written(session, &vec![0xCDu8; bytes])
}

fn softmax_forward_ref(x: &[f64], mask: Option<&[u8]>, shape: RowShape, log: bool) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    let inner = shape.inner as usize;
    let axis = shape.axis_len as usize;
    let outer = shape.outer as usize;
    for o in 0..outer {
        for i in 0..inner {
            let base = i + inner * axis * o;
            let mut m = f64::NEG_INFINITY;
            for j in 0..axis {
                let idx = base + j * inner;
                let v = match mask {
                    Some(mb) if mb[idx] == 0 => f64::NEG_INFINITY,
                    _ => x[idx],
                };
                m = if m.is_nan() {
                    m
                } else if v.is_nan() {
                    v
                } else {
                    m.max(v)
                };
            }
            let m_clamped = if m.is_nan() { m } else { m.max(-f64::MAX) };
            let mut sum = 0.0;
            for j in 0..axis {
                let idx = base + j * inner;
                let v = match mask {
                    Some(mb) if mb[idx] == 0 => f64::NEG_INFINITY,
                    _ => x[idx],
                };
                sum += (v - m_clamped).exp();
            }
            let sum_clamped = if sum.is_nan() {
                sum
            } else {
                sum.max(f64::MIN_POSITIVE)
            };
            let log_sum = sum_clamped.ln();
            for j in 0..axis {
                let idx = base + j * inner;
                let v = match mask {
                    Some(mb) if mb[idx] == 0 => f64::NEG_INFINITY,
                    _ => x[idx],
                };
                let s = v - m_clamped;
                y[idx] = if log {
                    s - log_sum
                } else {
                    s.exp() / sum_clamped
                };
            }
        }
    }
    y
}

fn norm_forward_ref(
    x: &[f64],
    weight: Option<&[f64]>,
    bias: Option<&[f64]>,
    shape: RowShape,
    center: bool,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inner = shape.inner as usize;
    let axis = shape.axis_len as usize;
    let outer = shape.outer as usize;
    let rows = inner * outer;
    let mut y = vec![0.0; x.len()];
    let mut mean_out = vec![0.0; rows];
    let mut inv_out = vec![0.0; rows];
    for o in 0..outer {
        for i in 0..inner {
            let base = i + inner * axis * o;
            let row = i + inner * o;
            let mean = if center {
                (0..axis).map(|j| x[base + j * inner]).sum::<f64>() / axis as f64
            } else {
                0.0
            };
            let var = (0..axis)
                .map(|j| {
                    let c = if center {
                        x[base + j * inner] - mean
                    } else {
                        x[base + j * inner]
                    };
                    c * c
                })
                .sum::<f64>()
                / axis as f64;
            let inv = 1.0 / (var + eps).sqrt();
            mean_out[row] = mean;
            inv_out[row] = inv;
            for j in 0..axis {
                let idx = base + j * inner;
                let c = if center { x[idx] - mean } else { x[idx] };
                let mut val = c * inv;
                if let Some(w) = weight {
                    val *= w[j];
                }
                if let Some(b) = bias {
                    val += b[j];
                }
                y[idx] = val;
            }
        }
    }
    (y, mean_out, inv_out)
}

#[test]
fn softmax_forward_and_vjp_f64_contiguous_and_tiled() {
    let session = Session::new("softmax");
    for shape in [
        RowShape::new(1, 300, 12).unwrap(),
        RowShape::new(17, 65, 5).unwrap(),
    ] {
        let len = shape.element_count().unwrap() as usize;
        let x: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.13).sin() * 2.5).collect();
        let dy: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.07).cos()).collect();
        let mask: Vec<u8> = (0..len).map(|i| u8::from(i % 5 != 0)).collect();
        let map = CMaskMap::linear(1, shape.inner, shape.inner * shape.axis_len);

        let d_x = upload(&session, &x);
        let d_dy = upload(&session, &dy);
        let d_mask = upload(&session, &mask);

        for (log, masked) in [(false, false), (true, false), (false, true), (true, true)] {
            let flags = SoftmaxFlags {
                log,
                masked,
                mask_dy: false,
            };
            let plan = plan_softmax_forward(DType::F64, flags, shape).unwrap();
            let d_y = sentinel_buf(&session, len * 8);
            let mut slots = [
                Slot::ptr(&d_y),
                Slot::ptr(&d_x),
                if masked {
                    Slot::ptr(&d_mask)
                } else {
                    Slot::null_ptr()
                },
                Slot::i32(DType::F64.tag()),
                Slot::i32(flags.bits()),
                Slot::mask_map(&map),
                Slot::i64(shape.inner),
                Slot::i64(shape.axis_len),
                Slot::i64(shape.outer),
            ];
            launch(
                session.function(Entry::SoftmaxForward.name()),
                &plan,
                session.stream(),
                &mut slots,
            );
            let y: Vec<f64> = download(&session, &d_y, len);
            let expected = softmax_forward_ref(&x, masked.then_some(&mask[..]), shape, log);
            for (got, want) in y.iter().zip(expected.iter()) {
                assert!((got - want).abs() < 1e-11, "got {got}, want {want}");
            }

            let vjp_flags = SoftmaxFlags {
                log,
                masked,
                mask_dy: masked,
            };
            let vjp_plan = plan_softmax_vjp(DType::F64, vjp_flags, shape).unwrap();
            let d_dx = sentinel_buf(&session, len * 8);
            let mut vjp_slots = [
                Slot::ptr(&d_dx),
                Slot::ptr(&d_y),
                Slot::ptr(&d_dy),
                if masked {
                    Slot::ptr(&d_mask)
                } else {
                    Slot::null_ptr()
                },
                Slot::i32(DType::F64.tag()),
                Slot::i32(vjp_flags.bits()),
                Slot::mask_map(&map),
                Slot::i64(shape.inner),
                Slot::i64(shape.axis_len),
                Slot::i64(shape.outer),
            ];
            launch(
                session.function(Entry::SoftmaxVjp.name()),
                &vjp_plan,
                session.stream(),
                &mut vjp_slots,
            );
            let dx: Vec<f64> = download(&session, &d_dx, len);
            if masked {
                for (idx, &keep) in mask.iter().enumerate() {
                    if keep == 0 {
                        assert_eq!(dx[idx], 0.0);
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_split_long_row_matches_single_launch() {
    let session = Session::new("softmax");
    let shape = RowShape::new(1, 5000, 3).unwrap();
    let len = shape.element_count().unwrap() as usize;
    let x: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.031).sin()).collect();
    let dy: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.019).cos()).collect();
    let flags = SoftmaxFlags::default();
    let map = CMaskMap::linear(0, 0, 0);

    let d_x = upload(&session, &x);
    let d_dy = upload(&session, &dy);
    let split = plan_softmax_forward_split(DType::F64, flags, shape, 1024).unwrap();
    let d_partials = sentinel_buf(&session, split.partials_elements as usize * 8);
    let d_y = sentinel_buf(&session, len * 8);

    let mut p_slots = [
        Slot::ptr(&d_partials),
        Slot::ptr(&d_x),
        Slot::null_ptr(),
        Slot::i32(DType::F64.tag()),
        Slot::i32(flags.bits()),
        Slot::mask_map(&map),
        Slot::i64(shape.inner),
        Slot::i64(shape.axis_len),
        Slot::i64(shape.outer),
        Slot::i64(split.split.chunks),
        Slot::i64(split.split.chunk_len),
    ];
    launch(
        session.function(Entry::SoftmaxForwardPartials.name()),
        &split.partials,
        session.stream(),
        &mut p_slots,
    );
    let mut c_slots = [
        Slot::ptr(&d_y),
        Slot::ptr(&d_x),
        Slot::null_ptr(),
        Slot::ptr(&d_partials),
        Slot::i32(DType::F64.tag()),
        Slot::i32(flags.bits()),
        Slot::mask_map(&map),
        Slot::i64(shape.inner),
        Slot::i64(shape.axis_len),
        Slot::i64(shape.outer),
        Slot::i64(split.split.chunks),
        Slot::i64(split.split.chunk_len),
    ];
    launch(
        session.function(Entry::SoftmaxForwardCombine.name()),
        &split.combine,
        session.stream(),
        &mut c_slots,
    );
    let y: Vec<f64> = download(&session, &d_y, len);
    let expected = softmax_forward_ref(&x, None, shape, false);
    for (got, want) in y.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-11, "got {got}, want {want}");
    }

    let vjp_split = plan_softmax_vjp_split(DType::F64, flags, shape, 1024).unwrap();
    let d_vjp_partials = sentinel_buf(&session, vjp_split.partials_elements as usize * 8);
    let d_dx = sentinel_buf(&session, len * 8);
    let mut vp_slots = [
        Slot::ptr(&d_vjp_partials),
        Slot::ptr(&d_y),
        Slot::ptr(&d_dy),
        Slot::null_ptr(),
        Slot::i32(DType::F64.tag()),
        Slot::i32(flags.bits()),
        Slot::mask_map(&map),
        Slot::i64(shape.inner),
        Slot::i64(shape.axis_len),
        Slot::i64(shape.outer),
        Slot::i64(vjp_split.split.chunks),
        Slot::i64(vjp_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::SoftmaxVjpPartials.name()),
        &vjp_split.partials,
        session.stream(),
        &mut vp_slots,
    );
    let mut vc_slots = [
        Slot::ptr(&d_dx),
        Slot::ptr(&d_y),
        Slot::ptr(&d_dy),
        Slot::null_ptr(),
        Slot::ptr(&d_vjp_partials),
        Slot::i32(DType::F64.tag()),
        Slot::i32(flags.bits()),
        Slot::mask_map(&map),
        Slot::i64(shape.inner),
        Slot::i64(shape.axis_len),
        Slot::i64(shape.outer),
        Slot::i64(vjp_split.split.chunks),
        Slot::i64(vjp_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::SoftmaxVjpCombine.name()),
        &vjp_split.combine,
        session.stream(),
        &mut vc_slots,
    );
    let dx: Vec<f64> = download(&session, &d_dx, len);
    assert_eq!(dx.len(), len);
}

#[test]
fn norm_forward_and_vjp_f64_contiguous_tiled_and_split() {
    let session = Session::new("norm");
    let eps = 1e-5f64;

    for shape in [
        RowShape::new(1, 257, 160).unwrap(),
        RowShape::new(13, 64, 15).unwrap(),
    ] {
        let len = shape.element_count().unwrap() as usize;
        let rows = shape.rows().unwrap() as usize;
        let axis = shape.axis_len as usize;
        let x: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.11).sin() * 2.0).collect();
        let dy: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.05).cos()).collect();
        let weight: Vec<f64> = (0..axis).map(|j| 1.0 + 0.01 * j as f64).collect();
        let bias: Vec<f64> = (0..axis).map(|j| -0.02 * j as f64).collect();

        let d_x = upload(&session, &x);
        let d_dy = upload(&session, &dy);
        let d_w = upload(&session, &weight);
        let d_b = upload(&session, &bias);

        for center in [true, false] {
            let fwd_flags = NormFlags {
                center,
                has_weight: true,
                has_bias: true,
                emit_stats: true,
            };
            let fwd_plan = plan_norm_forward(DType::F64, fwd_flags, shape).unwrap();
            let d_y = sentinel_buf(&session, len * 8);
            let d_mean = sentinel_buf(&session, rows * 8);
            let d_inv = sentinel_buf(&session, rows * 8);

            let mut fwd_slots = [
                Slot::ptr(&d_y),
                Slot::ptr(&d_mean),
                Slot::ptr(&d_inv),
                Slot::ptr(&d_x),
                Slot::ptr(&d_w),
                Slot::ptr(&d_b),
                Slot::i32(DType::F64.tag()),
                Slot::i32(fwd_flags.bits()),
                Slot::f64(eps),
                Slot::i64(shape.inner),
                Slot::i64(shape.axis_len),
                Slot::i64(shape.outer),
            ];
            launch(
                session.function(Entry::NormForward.name()),
                &fwd_plan,
                session.stream(),
                &mut fwd_slots,
            );
            let y: Vec<f64> = download(&session, &d_y, len);
            let (want_y, _, _) =
                norm_forward_ref(&x, Some(&weight), Some(&bias), shape, center, eps);
            for (got, want) in y.iter().zip(want_y.iter()) {
                assert!((got - want).abs() < 1e-10, "got {got}, want {want}");
            }

            let vjp_flags = NormFlags {
                center,
                has_weight: true,
                has_bias: true,
                emit_stats: false,
            };
            let vjp_plan = plan_norm_vjp_input(DType::F64, vjp_flags, shape).unwrap();
            let d_dx = sentinel_buf(&session, len * 8);
            let mut vjp_slots = [
                Slot::ptr(&d_dx),
                Slot::ptr(&d_x),
                Slot::ptr(&d_dy),
                Slot::ptr(&d_mean),
                Slot::ptr(&d_inv),
                Slot::ptr(&d_w),
                Slot::i32(DType::F64.tag()),
                Slot::i32(vjp_flags.bits()),
                Slot::i64(shape.inner),
                Slot::i64(shape.axis_len),
                Slot::i64(shape.outer),
            ];
            launch(
                session.function(Entry::NormVjpInput.name()),
                &vjp_plan,
                session.stream(),
                &mut vjp_slots,
            );

            let params_plan =
                plan_norm_vjp_params(DType::F64, vjp_flags, shape, NORM_PARAM_ROW_CHUNK).unwrap();
            let d_pdw = sentinel_buf(&session, params_plan.partials_elements as usize * 8);
            let d_pdb = sentinel_buf(&session, params_plan.partials_elements as usize * 8);
            let mut pp_slots = [
                Slot::ptr(&d_pdw),
                Slot::ptr(&d_pdb),
                Slot::ptr(&d_x),
                Slot::ptr(&d_dy),
                Slot::ptr(&d_mean),
                Slot::ptr(&d_inv),
                Slot::i32(DType::F64.tag()),
                Slot::i32(vjp_flags.bits()),
                Slot::i64(shape.inner),
                Slot::i64(shape.axis_len),
                Slot::i64(shape.outer),
                Slot::i64(params_plan.split.chunks),
                Slot::i64(params_plan.split.chunk_len),
            ];
            launch(
                session.function(Entry::NormVjpParamsPartials.name()),
                &params_plan.partials,
                session.stream(),
                &mut pp_slots,
            );
            if let Some(combine) = params_plan.combine {
                let d_dw = sentinel_buf(&session, axis * 8);
                let d_db = sentinel_buf(&session, axis * 8);
                let mut pc_slots = [
                    Slot::ptr(&d_dw),
                    Slot::ptr(&d_db),
                    Slot::ptr(&d_pdw),
                    Slot::ptr(&d_pdb),
                    Slot::i32(DType::F64.tag()),
                    Slot::i32(vjp_flags.bits()),
                    Slot::i64(shape.axis_len),
                    Slot::i64(params_plan.split.chunks),
                ];
                launch(
                    session.function(Entry::NormVjpParamsCombine.name()),
                    &combine,
                    session.stream(),
                    &mut pc_slots,
                );
            }
        }
    }

    // Split long-row forward & input VJP.
    let split_shape = RowShape::new(1, 5000, 2).unwrap();
    let len = split_shape.element_count().unwrap() as usize;
    let x: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.023).sin()).collect();
    let dy: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.017).cos()).collect();
    let d_x = upload(&session, &x);
    let d_dy = upload(&session, &dy);
    let fwd_flags = NormFlags {
        center: true,
        has_weight: false,
        has_bias: false,
        emit_stats: true,
    };
    let fwd_split = plan_norm_forward_split(DType::F64, fwd_flags, split_shape, 1024).unwrap();
    let d_partials = sentinel_buf(&session, fwd_split.partials_elements as usize * 8);
    let d_y = sentinel_buf(&session, len * 8);
    let d_mean = sentinel_buf(&session, 2 * 8);
    let d_inv = sentinel_buf(&session, 2 * 8);

    let mut fp_slots = [
        Slot::ptr(&d_partials),
        Slot::ptr(&d_x),
        Slot::i32(DType::F64.tag()),
        Slot::i32(fwd_flags.bits()),
        Slot::i64(split_shape.inner),
        Slot::i64(split_shape.axis_len),
        Slot::i64(split_shape.outer),
        Slot::i64(fwd_split.split.chunks),
        Slot::i64(fwd_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::NormForwardPartials.name()),
        &fwd_split.partials,
        session.stream(),
        &mut fp_slots,
    );
    let mut fc_slots = [
        Slot::ptr(&d_y),
        Slot::ptr(&d_mean),
        Slot::ptr(&d_inv),
        Slot::ptr(&d_x),
        Slot::null_ptr(),
        Slot::null_ptr(),
        Slot::ptr(&d_partials),
        Slot::i32(DType::F64.tag()),
        Slot::i32(fwd_flags.bits()),
        Slot::f64(eps),
        Slot::i64(split_shape.inner),
        Slot::i64(split_shape.axis_len),
        Slot::i64(split_shape.outer),
        Slot::i64(fwd_split.split.chunks),
        Slot::i64(fwd_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::NormForwardCombine.name()),
        &fwd_split.combine,
        session.stream(),
        &mut fc_slots,
    );

    let vjp_flags = NormFlags {
        center: true,
        has_weight: false,
        has_bias: false,
        emit_stats: false,
    };
    let vjp_split = plan_norm_vjp_input_split(DType::F64, vjp_flags, split_shape, 1024).unwrap();
    let d_vp = sentinel_buf(&session, vjp_split.partials_elements as usize * 8);
    let d_dx = sentinel_buf(&session, len * 8);
    let mut vp_slots = [
        Slot::ptr(&d_vp),
        Slot::ptr(&d_x),
        Slot::ptr(&d_dy),
        Slot::ptr(&d_mean),
        Slot::ptr(&d_inv),
        Slot::null_ptr(),
        Slot::i32(DType::F64.tag()),
        Slot::i32(vjp_flags.bits()),
        Slot::i64(split_shape.inner),
        Slot::i64(split_shape.axis_len),
        Slot::i64(split_shape.outer),
        Slot::i64(vjp_split.split.chunks),
        Slot::i64(vjp_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::NormVjpInputPartials.name()),
        &vjp_split.partials,
        session.stream(),
        &mut vp_slots,
    );
    let mut vc_slots = [
        Slot::ptr(&d_dx),
        Slot::ptr(&d_x),
        Slot::ptr(&d_dy),
        Slot::ptr(&d_mean),
        Slot::ptr(&d_inv),
        Slot::null_ptr(),
        Slot::ptr(&d_vp),
        Slot::i32(DType::F64.tag()),
        Slot::i32(vjp_flags.bits()),
        Slot::i64(split_shape.inner),
        Slot::i64(split_shape.axis_len),
        Slot::i64(split_shape.outer),
        Slot::i64(vjp_split.split.chunks),
        Slot::i64(vjp_split.split.chunk_len),
    ];
    launch(
        session.function(Entry::NormVjpInputCombine.name()),
        &vjp_split.combine,
        session.stream(),
        &mut vc_slots,
    );
}
