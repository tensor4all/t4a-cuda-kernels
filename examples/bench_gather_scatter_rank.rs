//! Rank sweep of the fixed-array gather and additive-scatter entries
//! (tenferro-rs#3021): execution time at ranks 1, 2, 4, 8, 9, 16, 25 for f64 and
//! c64, so the runtime axis loop of 0.5.1 can be compared with the unrolled walk
//! of 0.5.0 (and with 0.4.x for the ranks its MAX_RANK = 8 admits).
//!
//! Shapes: a row gather / row scatter. Operand axis 0 is indexed (one index per
//! row, `index_vector_dim = 1`); the other `rank - 1` axes are the window, the
//! first 16 of them of extent 2 and the rest of extent 1 (an extent-1 axis still
//! walks every loop). The leading extent is chosen so that each launch moves
//! about 2^22 elements whatever the rank. Scatter indices are a permutation, so
//! the atomic adds never collide and the result is exact.
//!
//! Each case is checked once against a host reference, then timed: 10 warm-up
//! launches, then 7 batches of 20 launches with a stream sync around each batch;
//! the median per-launch time over the batches is printed.
//!
//! Usage:
//!   cargo run --release --features gpu-tests --example bench_gather_scatter_rank [ranks...]
//!
//! Output, one line per case:
//!   case=gather rank=<r> dtype=<f64|c64> elems=<n> median_us=<t> min_us=<t> check=ok

#![allow(clippy::needless_range_loop)]

#[path = "../tests/gpu/mod.rs"]
mod gpu;

use std::time::Instant;

use gpu::{download, launch_async, pub_sync, upload, Session, Slot};
use t4a_cuda_kernels::{
    plan_gather, plan_scatter_add, CGatherPlan, CLayout, CScatterPlan, DType, Entry, GatherPlan,
    Layout, ScatterPlan, MAX_RANK,
};

const TARGET_ELEMS: i64 = 1 << 22;
const WARMUPS: usize = 10;
const BATCHES: usize = 7;
const PER_BATCH: usize = 20;

fn compact_strides(extents: &[i64]) -> Vec<i64> {
    let mut strides = vec![0i64; extents.len()];
    let mut stride = 1i64;
    for (axis, &extent) in extents.iter().enumerate() {
        strides[axis] = stride;
        stride *= extent;
    }
    strides
}

fn layout(extents: &[i64]) -> Layout {
    Layout::new(extents, &compact_strides(extents), 0).expect("layout")
}

/// Window extents for `rank - 1` window axes.
fn window_extents(rank: usize) -> Vec<i64> {
    (0..rank - 1)
        .map(|axis| if axis < 16 { 2 } else { 1 })
        .collect()
}

fn time_launches(session: &Session, run: &mut dyn FnMut()) -> (f64, f64) {
    for _ in 0..WARMUPS {
        run();
    }
    pub_sync(session.stream());
    let mut per_launch = Vec::with_capacity(BATCHES);
    for _ in 0..BATCHES {
        let start = Instant::now();
        for _ in 0..PER_BATCH {
            run();
        }
        pub_sync(session.stream());
        per_launch.push(start.elapsed().as_secs_f64() * 1e6 / PER_BATCH as f64);
    }
    per_launch.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (per_launch[BATCHES / 2], per_launch[0])
}

/// Element of the sweep: one f64 or one c64 stored as two f64.
fn values(count: usize, width: usize) -> Vec<f64> {
    (0..count * width)
        .map(|index| (index % 1021) as f64 - 510.0)
        .collect()
}

fn bench_gather(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::Gather.name());
    let window = window_extents(rank);
    let window_len: i64 = window.iter().product();
    let n = (TARGET_ELEMS / window_len).max(1);
    let rows = 4096i64;
    let mut operand_extents = vec![rows];
    operand_extents.extend_from_slice(&window);
    let mut out_extents = vec![n];
    out_extents.extend_from_slice(&window);
    let operand_layout = layout(&operand_extents);
    let out_layout = layout(&out_extents);
    let indices_layout = layout(&[n, 1]);
    let axes: Vec<u32> = (1..rank as u32).collect();
    let mut slice_sizes = vec![1i64];
    slice_sizes.extend_from_slice(&window);
    let plan = GatherPlan {
        window_dims: axes.clone(),
        offset_dims: axes,
        start_index_map: vec![0],
        slice_sizes,
        index_vector_dim: 1,
    };
    let operand_len = rows * window_len;
    let out_len_expected = n * window_len;
    let (launch, out_len) = plan_gather(
        dtype,
        DType::I32,
        &out_layout,
        out_len_expected,
        &operand_layout,
        operand_len,
        &indices_layout,
        n,
        &plan,
    )
    .expect("plan_gather");
    let host_operand = values(operand_len as usize, width);
    let host_indices: Vec<i32> = (0..n).map(|i| ((i * 7919) % rows) as i32).collect();
    let operand = upload(session, &host_operand);
    let indices = upload(session, &host_indices);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let operand_c = CLayout::new(&operand_layout);
    let indices_c = CLayout::new(&indices_layout);
    let plan_c = CGatherPlan::new(&plan, rank as u32).expect("CGatherPlan");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&operand),
            Slot::ptr(&indices),
            Slot::i32(dtype.tag()),
            Slot::i32(DType::I32.tag()),
            Slot::layout(&out_c),
            Slot::layout(&operand_c),
            Slot::layout(&indices_c),
            Slot::gather_plan(&plan_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for w in 0..window_len as usize {
        for i in 0..n as usize {
            let out = (i + n as usize * w) * width;
            let src = (host_indices[i] as usize + rows as usize * w) * width;
            if got[out..out + width] != host_operand[src..src + width] {
                ok = false;
            }
        }
    }
    let (median, min) = time_launches(session, &mut run);
    println!(
        "case=gather rank={rank} dtype={} elems={out_len} median_us={median:.2} min_us={min:.2} check={}",
        if width == 1 { "f64" } else { "c64" },
        if ok { "ok" } else { "MISMATCH" }
    );
}

fn bench_scatter(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::ScatterAdd.name());
    let window = window_extents(rank);
    let window_len: i64 = window.iter().product();
    let n = (TARGET_ELEMS / window_len).max(1);
    let mut extents = vec![n];
    extents.extend_from_slice(&window);
    let out_layout = layout(&extents);
    let updates_layout = layout(&extents);
    let indices_layout = layout(&[n, 1]);
    let axes: Vec<u32> = (1..rank as u32).collect();
    let plan = ScatterPlan {
        window_dims: axes.clone(),
        update_window_dims: axes,
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let len = n * window_len;
    let launch = plan_scatter_add(
        dtype,
        DType::I32,
        &out_layout,
        len,
        &indices_layout,
        n,
        &updates_layout,
        len,
        &plan,
    )
    .expect("plan_scatter_add");
    let host_updates = values(len as usize, width);
    let host_indices: Vec<i32> = (0..n).map(|i| (n - 1 - i) as i32).collect();
    let updates = upload(session, &host_updates);
    let indices = upload(session, &host_indices);
    let dst = upload(session, &vec![0.0f64; len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let indices_c = CLayout::new(&indices_layout);
    let updates_c = CLayout::new(&updates_layout);
    let plan_c = CScatterPlan::new(rank as u32, rank as u32, &plan).expect("CScatterPlan");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&indices),
            Slot::ptr(&updates),
            Slot::i32(dtype.tag()),
            Slot::i32(DType::I32.tag()),
            Slot::layout(&out_c),
            Slot::layout(&indices_c),
            Slot::layout(&updates_c),
            Slot::scatter_plan(&plan_c),
            Slot::i64(len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, len as usize * width);
    let mut ok = true;
    for w in 0..window_len as usize {
        for i in 0..n as usize {
            let out = ((n as usize - 1 - i) + n as usize * w) * width;
            let src = (i + n as usize * w) * width;
            if got[out..out + width] != host_updates[src..src + width] {
                ok = false;
            }
        }
    }
    let (median, min) = time_launches(session, &mut run);
    println!(
        "case=scatter_add rank={rank} dtype={} elems={len} median_us={median:.2} min_us={min:.2} check={}",
        if width == 1 { "f64" } else { "c64" },
        if ok { "ok" } else { "MISMATCH" }
    );
}

fn main() {
    let mut ranks: Vec<usize> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().expect("rank"))
        .collect();
    if ranks.is_empty() {
        ranks = vec![1, 2, 4, 8, 9, 16, 25];
    }
    let session = Session::with_modules(&["gather_scatter"]);
    for &rank in &ranks {
        if rank == 0 || rank > MAX_RANK {
            println!("case=* rank={rank} skipped=rank_above_MAX_RANK_{MAX_RANK}");
            continue;
        }
        for (dtype, width) in [(DType::F64, 1usize), (DType::C64, 2usize)] {
            bench_gather(&session, rank, dtype, width);
            bench_scatter(&session, rank, dtype, width);
        }
    }
}
