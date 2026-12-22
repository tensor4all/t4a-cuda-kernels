// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked transpose bandwidth for #70. Route labels describe Hybrid3 even
//! when running the same harness against the fully specialized baseline.
//! cargo run --release --locked --features gpu-tests --example bench_tiled_transpose_70

#[path = "../tests/gpu/mod.rs"]
mod gpu;

use gpu::{launch_async, pub_sync, read_bytes, upload, written, Session, Slot};
use std::time::Instant;
use t4a_cuda_kernels::{plan_tiled_transpose, DType, TransposeConfig};

fn bench(
    session: &Session,
    dtype: DType,
    (t, r, p, v): (u32, u32, u32, u32),
    (m, n, batches, offset): (usize, usize, usize, usize),
) {
    let config = TransposeConfig::new(t, r, p, v).unwrap();
    let stride = m * n;
    let total = stride * batches;
    let size = dtype.size();
    let plan = plan_tiled_transpose(
        dtype,
        config,
        offset as i64,
        stride as i64,
        m as i64,
        n as i64,
        batches as i64,
        (offset + total) as i64,
        total as i64,
    )
    .unwrap();
    // A unique first word for every element, including the offset prefix.
    let words: Vec<u32> = (0..(offset + total) * size / 4)
        .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
        .collect();
    let src = upload(session, &words);
    let dst = written(session, &vec![0xcd; total * size]);
    let function = session.function("t4a_cuda_tiled_transpose");
    let mut slots = [
        Slot::ptr(&dst),
        Slot::ptr(&src),
        Slot::i32(dtype.tag()),
        Slot::i64(offset as i64),
        Slot::i64(stride as i64),
        Slot::i64(m as i64),
        Slot::i64(n as i64),
        Slot::config(&config.into()),
    ];
    let mut run = || launch_async(function, &plan, session.stream(), &mut slots);
    run();
    let got = read_bytes(session, &dst);
    let input = gpu::as_bytes(&words);
    for (k, actual) in got.chunks_exact(size).enumerate() {
        let base = k / stride * stride;
        let from = (offset + base + (k % m) * n + (k - base) / m) * size;
        assert_eq!(
            actual,
            &input[from..from + size],
            "{dtype:?} {config:?} {batches}x{m}x{n} offset={offset} index={k}"
        );
    }

    for _ in 0..20 {
        run();
    }
    pub_sync(session.stream());
    let mut times = [0.0; 21];
    for us in &mut times {
        let start = Instant::now();
        for _ in 0..50 {
            run();
        }
        pub_sync(session.stream());
        *us = start.elapsed().as_secs_f64() * 1e6 / 50.0;
    }
    times.sort_by(f64::total_cmp);
    let median = times[10];
    let gbs = (2 * total * size) as f64 / (median * 1000.0);
    let route = match (t, r, p, v) {
        (16, 8, 1, 1 | 2) | (32, 8, 1, 1) => "specialized",
        _ => "generic",
    };
    let name = format!("{dtype:?}").to_ascii_lowercase();
    println!("case={batches}x{m}x{n}_off{offset} dtype={name} config={t}x{r}_p{p}_v{v} route={route} median_us={median:.4} min_us={:.4} gbs={gbs:.4} check=ok",times[0]);
}

fn main() {
    let session = Session::new("movement");
    let default = (16, 8, 1, 1);
    let generic = (32, 8, 1, 2);
    for config in [
        default,
        (32, 8, 1, 1),
        (16, 8, 1, 2),
        generic,
        (32, 8, 1, 4),
        (8, 4, 0, 1),
        (16, 4, 0, 2),
    ] {
        for dtype in [DType::F32, DType::F64, DType::C64] {
            bench(&session, dtype, config, (4096, 4096, 1, 0));
        }
    }
    for config in [default, generic] {
        bench(&session, DType::F32, config, (4093, 4099, 1, 0));
    }
    bench(&session, DType::F32, default, (4099, 4093, 1, 0));
    bench(&session, DType::F32, default, (4096, 4096, 1, 64));
    for dtype in [DType::F32, DType::F64] {
        bench(&session, dtype, default, (256, 256, 64, 0));
    }
}
