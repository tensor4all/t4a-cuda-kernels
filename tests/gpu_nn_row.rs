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

fn assert_close_f64(got: &[f64], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{label}[{idx}]: expected NaN, got {g}");
        } else if w.is_infinite() {
            assert_eq!(g, w, "{label}[{idx}]: expected {w}, got {g}");
        } else {
            let diff = (g - w).abs();
            let scale = w.abs().max(1.0);
            assert!(
                diff <= tol * scale,
                "{label}[{idx}]: got {g}, want {w} (diff {diff})"
            );
        }
    }
}

fn assert_close_f32(got: &[f32], want: &[f64], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let wf = w as f32;
        if wf.is_nan() {
            assert!(g.is_nan(), "{label}[{idx}]: expected NaN, got {g}");
        } else if wf.is_infinite() {
            assert_eq!(g, wf, "{label}[{idx}]: expected {wf}, got {g}");
        } else {
            let diff = (g - wf).abs();
            let scale = wf.abs().max(1.0);
            assert!(
                diff <= tol * scale,
                "{label}[{idx}]: got {g}, want {wf} (diff {diff})"
            );
        }
    }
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

fn softmax_vjp_ref(
    y: &[f64],
    dy: &[f64],
    mask: Option<&[u8]>,
    shape: RowShape,
    log: bool,
    mask_dy: bool,
) -> Vec<f64> {
    let mut dx = vec![0.0; y.len()];
    let inner = shape.inner as usize;
    let axis = shape.axis_len as usize;
    let outer = shape.outer as usize;
    for o in 0..outer {
        for i in 0..inner {
            let base = i + inner * axis * o;
            let mut dot = 0.0;
            for j in 0..axis {
                let idx = base + j * inner;
                let keep_dy = !mask_dy || mask.is_none_or(|mb| mb[idx] != 0);
                if keep_dy {
                    dot += if log { dy[idx] } else { y[idx] * dy[idx] };
                }
            }
            for j in 0..axis {
                let idx = base + j * inner;
                let keep = mask.is_none_or(|mb| mb[idx] != 0);
                dx[idx] = if !keep {
                    0.0
                } else if log {
                    dy[idx] - y[idx].exp() * dot
                } else {
                    y[idx] * (dy[idx] - dot)
                };
            }
        }
    }
    dx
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

fn norm_vjp_ref(
    x: &[f64],
    dy: &[f64],
    mean: &[f64],
    inv: &[f64],
    weight: Option<&[f64]>,
    shape: RowShape,
    center: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inner = shape.inner as usize;
    let axis = shape.axis_len as usize;
    let outer = shape.outer as usize;
    let mut dx = vec![0.0; x.len()];
    let mut dw = vec![0.0; axis];
    let mut db = vec![0.0; axis];
    for o in 0..outer {
        for i in 0..inner {
            let base = i + inner * axis * o;
            let row = i + inner * o;
            let m = if center { mean[row] } else { 0.0 };
            let r = inv[row];
            let mut sum_g = 0.0;
            let mut sum_gx = 0.0;
            for j in 0..axis {
                let idx = base + j * inner;
                let c = if center { x[idx] - m } else { x[idx] };
                let xhat = c * r;
                let g = match weight {
                    Some(w) => dy[idx] * w[j],
                    None => dy[idx],
                };
                if center {
                    sum_g += g;
                }
                sum_gx += g * xhat;
                dw[j] += dy[idx] * xhat;
                db[j] += dy[idx];
            }
            let c0 = if center { sum_g / axis as f64 } else { 0.0 };
            let c1 = sum_gx / axis as f64;
            for j in 0..axis {
                let idx = base + j * inner;
                let c = if center { x[idx] - m } else { x[idx] };
                let xhat = c * r;
                let g = match weight {
                    Some(w) => dy[idx] * w[j],
                    None => dy[idx],
                };
                let term = if center {
                    g - c0 - xhat * c1
                } else {
                    g - xhat * c1
                };
                dx[idx] = r * term;
            }
        }
    }
    (dx, dw, db)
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
            assert_close_f64(&y, &expected, 1e-11, "softmax_forward_f64");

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
            let want_dx = softmax_vjp_ref(
                &expected,
                &dy,
                masked.then_some(&mask[..]),
                shape,
                log,
                vjp_flags.mask_dy,
            );
            assert_close_f64(&dx, &want_dx, 1e-11, "softmax_vjp_f64");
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
fn softmax_f32_and_special_values() {
    let session = Session::new("softmax");
    // 3 rows of length 8: normal with masked NaN/+inf, all-masked, all--inf.
    let shape = RowShape::new(1, 8, 3).unwrap();
    let len = shape.element_count().unwrap() as usize;
    let x: Vec<f32> = vec![
        f32::NAN,
        1.0,
        f32::INFINITY,
        -0.5,
        2.0,
        0.25,
        -1.0,
        0.0,
        // Row 1: all masked out with non-finite values.
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        // Row 2: unmasked all--inf.
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mask: Vec<u8> = vec![
        0, 1, 0, 1, 1, 1, 1, 1, // Row 0 masks out NaN and +inf
        0, 0, 0, 0, 0, 0, 0, 0, // Row 1 all masked
        1, 1, 1, 1, 1, 1, 1, 1, // Row 2 unmasked
    ];
    let dy: Vec<f32> = vec![100.0; len];
    let map = CMaskMap::linear(1, 1, 8);
    let d_x = upload(&session, &x);
    let d_mask = upload(&session, &mask);
    let d_dy = upload(&session, &dy);

    let flags = SoftmaxFlags {
        log: false,
        masked: true,
        mask_dy: false,
    };
    let plan = plan_softmax_forward(DType::F32, flags, shape).unwrap();
    let d_y = sentinel_buf(&session, len * 4);
    let mut slots = [
        Slot::ptr(&d_y),
        Slot::ptr(&d_x),
        Slot::ptr(&d_mask),
        Slot::i32(DType::F32.tag()),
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
    let y: Vec<f32> = download(&session, &d_y, len);
    let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let want_y = softmax_forward_ref(&x_f64, Some(&mask), shape, false);
    assert_close_f32(&y, &want_y, 1e-5, "softmax_special_f32");
    // All-masked row and all--inf row yield exact 0.0.
    for &v in &y[8..24] {
        assert_eq!(v, 0.0);
    }

    let vjp_flags = SoftmaxFlags {
        log: false,
        masked: true,
        mask_dy: true,
    };
    let vjp_plan = plan_softmax_vjp(DType::F32, vjp_flags, shape).unwrap();
    let d_dx = sentinel_buf(&session, len * 4);
    let mut vjp_slots = [
        Slot::ptr(&d_dx),
        Slot::ptr(&d_y),
        Slot::ptr(&d_dy),
        Slot::ptr(&d_mask),
        Slot::i32(DType::F32.tag()),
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
    let dx: Vec<f32> = download(&session, &d_dx, len);
    // All-masked and all--inf rows yield exact 0.0 gradient even for large dy.
    for &v in &dx[8..24] {
        assert_eq!(v, 0.0);
    }
}

#[test]
fn softmax_split_long_row_matches_reference() {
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
    assert_close_f64(&y, &expected, 1e-11, "softmax_forward_split");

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
    let want_dx = softmax_vjp_ref(&expected, &dy, None, shape, false, false);
    assert_close_f64(&dx, &want_dx, 1e-11, "softmax_vjp_split");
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
            let inv: Vec<f64> = download(&session, &d_inv, rows);
            let (want_y, want_mean, want_inv) =
                norm_forward_ref(&x, Some(&weight), Some(&bias), shape, center, eps);
            assert_close_f64(&y, &want_y, 1e-10, "norm_forward_y");
            assert_close_f64(&inv, &want_inv, 1e-10, "norm_forward_inv");
            if center {
                let mean: Vec<f64> = download(&session, &d_mean, rows);
                assert_close_f64(&mean, &want_mean, 1e-10, "norm_forward_mean");
            }

            let (want_dx, want_dw, want_db) =
                norm_vjp_ref(&x, &dy, &want_mean, &want_inv, Some(&weight), shape, center);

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
            let dx: Vec<f64> = download(&session, &d_dx, len);
            assert_close_f64(&dx, &want_dx, 1e-10, "norm_vjp_input");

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
            let (dw, db): (Vec<f64>, Vec<f64>) = if let Some(combine) = params_plan.combine {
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
                (
                    download(&session, &d_dw, axis),
                    download(&session, &d_db, axis),
                )
            } else {
                (
                    download(&session, &d_pdw, axis),
                    download(&session, &d_pdb, axis),
                )
            };
            assert_close_f64(&dw, &want_dw, 1e-10, "norm_vjp_dweight");
            assert_close_f64(&db, &want_db, 1e-10, "norm_vjp_dbias");
        }
    }

    // Split long-row forward & input VJP (both layer_norm and rms_norm).
    let split_shape = RowShape::new(1, 5000, 2).unwrap();
    let len = split_shape.element_count().unwrap() as usize;
    let x: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.023).sin()).collect();
    let dy: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.017).cos()).collect();
    let d_x = upload(&session, &x);
    let d_dy = upload(&session, &dy);
    for center in [true, false] {
        let fwd_flags = NormFlags {
            center,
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
        let y: Vec<f64> = download(&session, &d_y, len);
        let (want_y, want_mean, want_inv) =
            norm_forward_ref(&x, None, None, split_shape, center, eps);
        assert_close_f64(&y, &want_y, 1e-10, "norm_forward_split_y");

        let vjp_flags = NormFlags {
            center,
            has_weight: false,
            has_bias: false,
            emit_stats: false,
        };
        let vjp_split =
            plan_norm_vjp_input_split(DType::F64, vjp_flags, split_shape, 1024).unwrap();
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
        let dx: Vec<f64> = download(&session, &d_dx, len);
        let (want_dx, _, _) =
            norm_vjp_ref(&x, &dy, &want_mean, &want_inv, None, split_shape, center);
        assert_close_f64(&dx, &want_dx, 1e-10, "norm_vjp_input_split");
    }
}
