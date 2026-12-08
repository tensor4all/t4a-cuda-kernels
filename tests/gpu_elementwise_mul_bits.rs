//! The elementwise MUL against the host product, bit for bit, for F32 and F64.
//!
//! Revision 15's bit-identity promise was pinned for the complex dtypes only
//! (#60 review): `t4a_cuda_mul_unfused<T>` returned the contractible `lhs * rhs`
//! for `float` and `double`, so an F32/F64 MUL was still "as `--fmad` decides".
//! The header now returns `__fmul_rn` / `__dmul_rn` there. This test pins the
//! result from the outside: every entry that promises bit identity — the flat
//! `t4a_cuda_mul`, the `t4a_cuda_binary` MUL arm, `t4a_cuda_strided_binary`, its
//! `_any` form and `t4a_cuda_tiled_binary` — must return exactly the Rust product
//! `a * b` (a single IEEE multiply, never contracted by rustc), bit for bit.
//!
//! The operands include the pair `tests/gpu_fusion.rs` uses to separate the fused
//! emitter from the entry path: `FLT_MAX * 2.0` is `+inf` as a single product and
//! `FLT_MAX` when a consumer fuses `FLT_MAX * 2.0 + (-FLT_MAX)`. The host product
//! asserted here is the unfused one, so a MUL that a consumer could contract into
//! an addition cannot pass.
//!
//! Parallelism: the domain is 3417 elements (67 * 51, 11 blocks of 256 at the
//! tiled grid, not a multiple of 256), every entry covers its whole domain, and
//! all five entries must agree with each other and with the host.
//!
//! Run with `cargo test -j 16 --features gpu-tests --test gpu_elementwise_mul_bits`;
//! requires a CUDA device.

mod gpu;

use gpu::{launch, read_bytes, upload, written, Buf, Session, Slot};
use t4a_cuda_kernels::{
    plan_binary, plan_elementwise, plan_strided_binary, plan_tiled_binary, BinaryOp, CLayout,
    CLayoutAny, DType, Entry, Layout, ScalarSide, StridedBinaryOp, TileAxes, WideLayout, MAX_RANK,
};

const EXTENTS: [i64; 2] = [67, 51];
const AXES: TileAxes = TileAxes { x: 0, y: 1 };
const SENTINEL: u8 = 0xCD;

fn count(extents: &[i64]) -> i64 {
    extents.iter().product()
}

/// The compact layout of `EXTENTS`, with axis 0 fastest, as the entries see it.
fn wide() -> WideLayout {
    let strides = vec![1, EXTENTS[0]];
    WideLayout::new(EXTENTS.to_vec(), strides, 0).unwrap()
}

/// The by-value and the device-resident form of the compact layout.
struct Geometry {
    fast: CLayout,
    general: CLayoutAny,
    _buffers: [Buf; 2],
}

fn geometry(session: &Session, layout: &WideLayout) -> Geometry {
    let fast = if layout.extents().len() <= MAX_RANK {
        CLayout::new(&Layout::new(layout.extents(), layout.strides(), layout.offset()).unwrap())
    } else {
        CLayout::new(&Layout::new(&[], &[], 0).unwrap())
    };
    let extents = upload(session, layout.extents());
    let strides = upload(session, layout.strides());
    let general = CLayoutAny::new(layout.as_ref(), extents.as_ptr(), strides.as_ptr()).unwrap();
    Geometry {
        fast,
        general,
        _buffers: [extents, strides],
    }
}

fn slot(geometry: &Geometry, general: bool) -> Slot {
    if general {
        Slot::layout_any(&geometry.general)
    } else {
        Slot::layout(&geometry.fast)
    }
}

fn ne_bytes<T: Copy>(values: &[T]) -> Vec<u8> {
    gpu::as_bytes(values).to_vec()
}

/// Run every entry that promises bit identity for `dtype` on the same two compact
/// operands, and return what each one wrote. `lhs` and `rhs` are `ne_bytes` images
/// of `count(&EXTENTS)` values of `dtype`.
fn every_entry(
    session: &Session,
    dtype: DType,
    lhs: &[u8],
    rhs: &[u8],
) -> Vec<(&'static str, Vec<u8>)> {
    let len = count(&EXTENTS);
    assert_eq!(lhs.len() as i64, len * dtype.size() as i64);
    let layout = wide();
    let geometry = geometry(session, &layout);
    let lhs_buf = written(session, lhs);
    let rhs_buf = written(session, rhs);
    let mut out = Vec::new();

    // The flat entries: `t4a_cuda_mul` (the arithmetic module) and the
    // `t4a_cuda_binary` MUL arm.
    for (name, slots_for) in [("t4a_cuda_mul", 0u8), ("t4a_cuda_binary", 1u8)] {
        let buffer = written(session, &vec![SENTINEL; lhs.len()]);
        let word = written(session, &0u32.to_ne_bytes());
        let mut slots = vec![
            Slot::ptr(&buffer),
            Slot::ptr(&lhs_buf),
            Slot::ptr(&rhs_buf),
            Slot::i32(dtype.tag()),
        ];
        let plan = if slots_for == 0 {
            slots.push(Slot::i64(len));
            plan_elementwise(Entry::Mul, dtype, len).unwrap()
        } else {
            slots.push(Slot::i32(BinaryOp::Mul.tag()));
            slots.push(Slot::i32(ScalarSide::Both.tag()));
            slots.push(Slot::i64(len));
            slots.push(Slot::ptr(&word));
            plan_binary(BinaryOp::Mul, dtype, ScalarSide::Both, len).unwrap()
        };
        launch(session.function(name), &plan, session.stream(), &mut slots);
        out.push((name, read_bytes(session, &buffer)));
    }

    // The layout-taking entries, on the compact layout: the fast strided form on
    // both layouts, the general (`_any`) form, and the tiled form.
    for (name, general, tiled) in [
        ("t4a_cuda_strided_binary", false, false),
        ("t4a_cuda_strided_binary_any", true, false),
        ("t4a_cuda_tiled_binary", false, true),
    ] {
        let buffer = written(session, &vec![SENTINEL; lhs.len()]);
        let word = written(session, &0u32.to_ne_bytes());
        let mut slots = vec![
            Slot::ptr(&buffer),
            Slot::ptr(&lhs_buf),
            Slot::ptr(&rhs_buf),
            slot(&geometry, general),
            slot(&geometry, general),
            slot(&geometry, general),
            Slot::i32(dtype.tag()),
            Slot::i32(StridedBinaryOp::Mul.tag()),
        ];
        let plan = if tiled {
            slots.push(Slot::i32(AXES.x as i32));
            slots.push(Slot::i32(AXES.y as i32));
            plan_tiled_binary(
                StridedBinaryOp::Mul,
                dtype,
                &layout,
                len,
                &layout,
                len,
                &layout,
                len,
                AXES,
            )
            .unwrap()
        } else {
            slots.push(Slot::i64(len));
            plan_strided_binary(
                StridedBinaryOp::Mul,
                dtype,
                &layout,
                len,
                &layout,
                len,
                &layout,
                len,
            )
            .unwrap()
        };
        slots.push(Slot::ptr(&word));
        launch(session.function(name), &plan, session.stream(), &mut slots);
        out.push((name, read_bytes(session, &buffer)));
    }
    out
}

/// The F32 operand pairs, and the F64 ones. The first pair is the fused-emitter
/// counterexample of `tests/gpu_fusion.rs`: as a single product it overflows.
const LHS32: [f32; 6] = [
    f32::MAX,
    1.0 + f32::EPSILON,
    1.0 / 3.0,
    0.1,
    f32::MIN_POSITIVE,
    -0.0,
];
const RHS32: [f32; 6] = [2.0, 1.0 - f32::EPSILON, 2.0 / 3.0, 0.2, 0.5, 3.0];
const LHS64: [f64; 6] = [
    f64::MAX,
    1.0 + f64::EPSILON,
    1.0 / 3.0,
    0.1,
    f64::MIN_POSITIVE,
    -0.0,
];
const RHS64: [f64; 6] = [2.0, 1.0 - f64::EPSILON, 2.0 / 3.0, 0.2, 0.5, 3.0];

#[test]
fn real_mul_is_the_host_product_bit_for_bit() {
    let session = Session::with_modules(&["elementwise", "arithmetic"]);
    let len = count(&EXTENTS) as usize;

    // The operands cover the whole domain by repeating the six pairs, and so does
    // the host product, which rustc never contracts. The value a fused consumer of
    // `a * b + (-a)` would produce is asserted separately, so the assertion below is
    // known to separate the two.
    let lhs32: Vec<f32> = (0..len).map(|index| LHS32[index % LHS32.len()]).collect();
    let rhs32: Vec<f32> = (0..len).map(|index| RHS32[index % RHS32.len()]).collect();
    let host32: Vec<f32> = lhs32.iter().zip(&rhs32).map(|(a, b)| a * b).collect();
    let lhs64: Vec<f64> = (0..len).map(|index| LHS64[index % LHS64.len()]).collect();
    let rhs64: Vec<f64> = (0..len).map(|index| RHS64[index % RHS64.len()]).collect();
    let host64: Vec<f64> = lhs64.iter().zip(&rhs64).map(|(a, b)| a * b).collect();

    let fused32 = lhs32[0].mul_add(rhs32[0], -lhs32[0]);
    assert_eq!(host32[0].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(fused32, f32::MAX, "the fused consumer's value");
    assert_ne!(host32[0].to_bits(), fused32.to_bits());
    let fused64 = lhs64[0].mul_add(rhs64[0], -lhs64[0]);
    assert_eq!(host64[0].to_bits(), f64::INFINITY.to_bits());
    assert_eq!(fused64, f64::MAX, "the fused consumer's value");
    assert_ne!(host64[0].to_bits(), fused64.to_bits());

    for (dtype, lhs, rhs, host) in [
        (
            DType::F32,
            ne_bytes(&lhs32),
            ne_bytes(&rhs32),
            ne_bytes(&host32),
        ),
        (
            DType::F64,
            ne_bytes(&lhs64),
            ne_bytes(&rhs64),
            ne_bytes(&host64),
        ),
    ] {
        for (name, got) in every_entry(&session, dtype, &lhs, &rhs) {
            assert_eq!(
                got, host,
                "{name} Mul {dtype:?}: the host product, bit for bit \
                 (element 0: single product +inf, fused consumer FLT_MAX/DBL_MAX)"
            );
        }
    }
}
