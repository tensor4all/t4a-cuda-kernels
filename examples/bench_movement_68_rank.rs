//! Rank sweep of the fixed-array movement, diagonal and window entries changed
//! for t4a-cuda-kernels#68: execution time at ranks 1, 2, 4, 8, 9, 16, 25 for
//! f64 and c64, so the runtime axis loops of 0.5.2 can be compared with the
//! unrolled walks of 0.5.1 (and with 0.4.x for the ranks its MAX_RANK = 8
//! admits).
//!
//! Covers every fixed-array entry modified by #68:
//! - `movement`: `broadcast_in_dim` (including rank-0 scalar input with `dims = []`
//!   into rank-1 output), `concatenate_copy`
//! - `diagonal`: `extract_diagonal` (both `(1, 0)` and `(0, 1)` axis orders),
//!   `embed_diagonal_copy` (`(0, 1)` and `(1, 0)`, with `(0, 0)` at rank 2 where
//!   `in_rank == 1`), `tril_view` (`k = 0`) and `triu_view` (`k = 1`)
//! - `window`: `slice`, `dynamic_slice`, `dynamic_update_slice`, `pad`
//!
//! Each case moves ~2^22 elements where possible (diagonal rank-2 uses a 2048^2
//! square matrix so memory stays modest), checks the output against a host
//! reference once, then times 10 warm-up launches followed by 7 batches of 20
//! launches with a stream sync around each batch; the median and min per-launch
//! times are printed.
//!
//! Usage:
//!   cargo run --release --features gpu-tests --example bench_movement_68_rank [ranks...]
//!
//! Output, one line per case:
//!   case=<op> rank=<r> dtype=<f64|c64> elems=<n> median_us=<t> min_us=<t> check=ok

#![allow(clippy::needless_range_loop)]

#[path = "../tests/gpu/mod.rs"]
mod gpu;

use std::time::Instant;

use gpu::{download, launch_async, pub_sync, upload, Session, Slot};
use t4a_cuda_kernels::{
    plan_broadcast_in_dim, plan_concatenate_copy, plan_dynamic_slice, plan_dynamic_update_slice,
    plan_embed_diagonal_copy, plan_extract_diagonal, plan_pad, plan_slice, plan_tril_view,
    plan_triu_view, CAxisValues, CLayout, DType, Entry, Layout, MAX_RANK,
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

/// Tail extents for `count` trailing axes: first `active` axes have extent 2,
/// the rest have extent 1 (an extent-1 axis still runs every loop iteration).
fn tail_extents(count: usize, active: usize) -> Vec<i64> {
    (0..count)
        .map(|axis| if axis < active { 2 } else { 1 })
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

fn dtype_label(width: usize) -> &'static str {
    if width == 1 {
        "f64"
    } else {
        "c64"
    }
}

fn report(case: &str, rank: usize, width: usize, elems: i64, median: f64, min: f64, ok: bool) {
    println!(
        "case={case} rank={rank} dtype={} elems={elems} median_us={median:.2} min_us={min:.2} check={}",
        dtype_label(width),
        if ok { "ok" } else { "MISMATCH" }
    );
}

fn bench_broadcast_in_dim(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::BroadcastInDim.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut out_extents = vec![lead];
    out_extents.extend_from_slice(&tail);
    let dims: Vec<i64> = (0..rank).map(|src| ((src + 1) % rank) as i64).collect();
    let in_extents: Vec<i64> = dims
        .iter()
        .map(|&dst| {
            if dst == 0 {
                1
            } else {
                out_extents[dst as usize]
            }
        })
        .collect();
    let out_len = lead * tail_len;
    let in_len: i64 = in_extents.iter().product();
    let out_layout = layout(&out_extents);
    let in_layout = layout(&in_extents);
    let launch = plan_broadcast_in_dim(dtype, &out_layout, out_len, &in_layout, in_len, &dims)
        .expect("plan_broadcast_in_dim");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let dims_c = CAxisValues::new(&dims).expect("CAxisValues");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::axis_values(&dims_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for f in 0..out_len as usize {
        let src_flat = f / lead as usize;
        if got[f * width..(f + 1) * width] != host_in[src_flat * width..(src_flat + 1) * width] {
            ok = false;
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report("broadcast_in_dim", rank, width, out_len, median, min, ok);
}

fn bench_broadcast_in_dim_scalar(session: &Session, dtype: DType, width: usize) {
    let function = session.function(Entry::BroadcastInDim.name());
    let out_extents = [TARGET_ELEMS];
    let out_len = TARGET_ELEMS;
    let in_len = 1i64;
    let dims: [i64; 0] = [];
    let out_layout = layout(&out_extents);
    let in_layout = layout(&[]);
    let launch = plan_broadcast_in_dim(dtype, &out_layout, out_len, &in_layout, in_len, &dims)
        .expect("plan_broadcast_in_dim_scalar");
    let host_in = values(1, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let dims_c = CAxisValues::new(&dims).expect("CAxisValues");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::axis_values(&dims_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for f in 0..out_len as usize {
        if got[f * width..(f + 1) * width] != host_in[..width] {
            ok = false;
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report(
        "broadcast_in_dim_scalar",
        1,
        width,
        out_len,
        median,
        min,
        ok,
    );
}

fn bench_concatenate_copy(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::ConcatenateCopy.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut in_extents = vec![lead];
    in_extents.extend_from_slice(&tail);
    let mut out_extents = vec![lead * 2];
    out_extents.extend_from_slice(&tail);
    let in_len = lead * tail_len;
    let out_len = in_len * 2;
    let in_layout = layout(&in_extents);
    let out_layout = layout(&out_extents);
    let launch = plan_concatenate_copy(dtype, &out_layout, out_len, &in_layout, in_len, 0, lead)
        .expect("plan_concatenate_copy");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![0.0f64; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::i32(0),
            Slot::i64(lead),
            Slot::i64(in_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for t in 0..tail_len as usize {
        for i in 0..lead as usize {
            let src_flat = (i + lead as usize * t) * width;
            let dst_flat = (i + lead as usize + (2 * lead as usize) * t) * width;
            let untouched = (i + (2 * lead as usize) * t) * width;
            if got[dst_flat..dst_flat + width] != host_in[src_flat..src_flat + width]
                || got[untouched..untouched + width].iter().any(|&v| v != 0.0)
            {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report("concatenate_copy", rank, width, in_len, median, min, ok);
}

fn bench_extract_diagonal(
    session: &Session,
    rank: usize,
    dtype: DType,
    width: usize,
    axis_a: u32,
    axis_b: u32,
    case: &str,
) {
    let function = session.function(Entry::ExtractDiagonal.name());
    let (d, bulk, tail) = if rank == 2 {
        (2048i64, 1i64, Vec::new())
    } else {
        let tail = tail_extents(rank - 3, 14);
        let tail_len: i64 = tail.iter().product();
        let d = 4i64;
        let bulk = (TARGET_ELEMS / (d * tail_len)).max(1);
        (d, bulk, tail)
    };
    let mut in_extents = vec![d, d];
    let mut out_extents = vec![d];
    if rank >= 3 {
        in_extents.push(bulk);
        in_extents.extend_from_slice(&tail);
        out_extents.push(bulk);
        out_extents.extend_from_slice(&tail);
    }
    let in_len: i64 = in_extents.iter().product();
    let out_len: i64 = out_extents.iter().product();
    let in_layout = layout(&in_extents);
    let out_layout = layout(&out_extents);
    let launch = plan_extract_diagonal(
        dtype,
        &in_layout,
        in_len,
        &out_layout,
        out_len,
        axis_a,
        axis_b,
    )
    .expect("plan_extract_diagonal");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::i32(axis_a as i32),
            Slot::i32(axis_b as i32),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let outer_len = (out_len / d) as usize;
    let d_u = d as usize;
    let mut ok = true;
    for o in 0..outer_len {
        for i in 0..d_u {
            let out_flat = (i + d_u * o) * width;
            let in_flat = (i + d_u * i + d_u * d_u * o) * width;
            if got[out_flat..out_flat + width] != host_in[in_flat..in_flat + width] {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report(case, rank, width, out_len, median, min, ok);
}

fn bench_embed_diagonal_copy(
    session: &Session,
    rank: usize,
    dtype: DType,
    width: usize,
    axis_a: u32,
    axis_b: u32,
    case: &str,
) {
    let function = session.function(Entry::EmbedDiagonalCopy.name());
    let (d, bulk, tail) = if rank == 2 {
        (2048i64, 1i64, Vec::new())
    } else {
        let tail = tail_extents(rank - 3, 14);
        let tail_len: i64 = tail.iter().product();
        let d = 4i64;
        let bulk = (TARGET_ELEMS / (d * tail_len)).max(1);
        (d, bulk, tail)
    };
    let swapped = axis_a == 1 && axis_b == 0;
    let (in_extents, out_extents) = if swapped {
        let mut in_ext = vec![bulk, d];
        in_ext.extend_from_slice(&tail);
        let mut out_ext = vec![d, bulk, d];
        out_ext.extend_from_slice(&tail);
        (in_ext, out_ext)
    } else {
        let mut in_ext = vec![d];
        let mut out_ext = vec![d, d];
        if rank >= 3 {
            in_ext.push(bulk);
            in_ext.extend_from_slice(&tail);
            out_ext.push(bulk);
            out_ext.extend_from_slice(&tail);
        }
        (in_ext, out_ext)
    };
    let in_len: i64 = in_extents.iter().product();
    let out_len: i64 = out_extents.iter().product();
    let in_layout = layout(&in_extents);
    let out_layout = layout(&out_extents);
    let launch = plan_embed_diagonal_copy(
        dtype,
        &in_layout,
        in_len,
        &out_layout,
        out_len,
        axis_a,
        axis_b,
    )
    .expect("plan_embed_diagonal_copy");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![0.0f64; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::i32(axis_a as i32),
            Slot::i32(axis_b as i32),
            Slot::i64(in_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let d_u = d as usize;
    let mut ok = true;
    if swapped {
        let bulk_u = bulk as usize;
        let tail_len: usize = tail.iter().product::<i64>() as usize;
        for t in 0..tail_len {
            for b in 0..bulk_u {
                let off_diag = (1 + d_u * (b + bulk_u * (d_u * t))) * width;
                if got[off_diag..off_diag + width].iter().any(|&v| v != 0.0) {
                    ok = false;
                    break;
                }
                for i in 0..d_u {
                    let in_flat = (b + bulk_u * (i + d_u * t)) * width;
                    let out_flat = (i + d_u * (b + bulk_u * (i + d_u * t))) * width;
                    if got[out_flat..out_flat + width] != host_in[in_flat..in_flat + width] {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                break;
            }
        }
    } else {
        let outer_len = (in_len / d) as usize;
        for o in 0..outer_len {
            for i in 0..d_u {
                let in_flat = (i + d_u * o) * width;
                let out_flat = (i + d_u * i + d_u * d_u * o) * width;
                if got[out_flat..out_flat + width] != host_in[in_flat..in_flat + width] {
                    ok = false;
                    break;
                }
            }
            let off_diag = (1 + d_u * d_u * o) * width;
            if got[off_diag..off_diag + width].iter().any(|&v| v != 0.0) {
                ok = false;
            }
            if !ok {
                break;
            }
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report(case, rank, width, in_len, median, min, ok);
}

#[allow(clippy::too_many_arguments)]
fn bench_triangular_view(
    session: &Session,
    rank: usize,
    dtype: DType,
    width: usize,
    entry: Entry,
    k: i64,
    keep_below: bool,
    case: &str,
) {
    let function = session.function(entry.name());
    let tail = tail_extents(rank - 2, 14);
    let tail_len: i64 = tail.iter().product();
    let (rows, cols) = if rank == 2 {
        (1024i64, 4096i64)
    } else {
        let rows = 64i64;
        let cols = (TARGET_ELEMS / (rows * tail_len)).max(64);
        (rows, cols)
    };
    let mut extents = vec![rows, cols];
    extents.extend_from_slice(&tail);
    // Transposed axes 0 and 1 so the view path exercises non-compact input strides.
    let mut strides = vec![cols, 1];
    let mut stride = rows * cols;
    for &extent in &tail {
        strides.push(stride);
        stride *= extent;
    }
    let len = stride;
    let in_layout = Layout::new(&extents, &strides, 0).expect("in_layout");
    let launch = if keep_below {
        plan_tril_view(dtype, len, &in_layout, len).expect("plan_tril_view")
    } else {
        plan_triu_view(dtype, len, &in_layout, len).expect("plan_triu_view")
    };
    let host_in = values(len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; len as usize * width]);
    let in_c = CLayout::new(&in_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&in_c),
            Slot::i64(k),
            Slot::i64(len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, len as usize * width);
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let mut ok = true;
    for t in 0..tail_len as usize {
        for c in 0..cols_u {
            for r in 0..rows_u {
                let out_flat = (r + rows_u * (c + cols_u * t)) * width;
                let offset = c as i64 - r as i64;
                let keep = if keep_below { offset <= k } else { offset >= k };
                let expected = if keep {
                    let in_flat = (c + cols_u * (r + rows_u * t)) * width;
                    &host_in[in_flat..in_flat + width]
                } else {
                    &[0.0, 0.0][..width]
                };
                if &got[out_flat..out_flat + width] != expected {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report(case, rank, width, len, median, min, ok);
}

fn bench_slice(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::Slice.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut out_extents = vec![lead];
    out_extents.extend_from_slice(&tail);
    let mut in_extents = vec![lead + 2];
    in_extents.extend_from_slice(&tail);
    let mut starts = vec![0i64; rank];
    starts[0] = 1;
    let steps = vec![1i64; rank];
    let out_len = lead * tail_len;
    let in_len = (lead + 2) * tail_len;
    let out_layout = layout(&out_extents);
    let in_layout = layout(&in_extents);
    let launch = plan_slice(
        dtype,
        &out_layout,
        out_len,
        &in_layout,
        in_len,
        &starts,
        &steps,
    )
    .expect("plan_slice");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let starts_c = CAxisValues::new(&starts).expect("CAxisValues");
    let steps_c = CAxisValues::new(&steps).expect("CAxisValues");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::axis_values(&starts_c),
            Slot::axis_values(&steps_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for t in 0..tail_len as usize {
        for i in 0..lead as usize {
            let out_flat = (i + lead as usize * t) * width;
            let in_flat = ((i + 1) + (lead as usize + 2) * t) * width;
            if got[out_flat..out_flat + width] != host_in[in_flat..in_flat + width] {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report("slice", rank, width, out_len, median, min, ok);
}

fn bench_dynamic_slice(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::DynamicSlice.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut out_extents = vec![lead];
    out_extents.extend_from_slice(&tail);
    let mut in_extents = vec![lead + 2];
    in_extents.extend_from_slice(&tail);
    let mut host_starts = vec![0i32; rank];
    host_starts[0] = 1;
    let out_len = lead * tail_len;
    let in_len = (lead + 2) * tail_len;
    let out_layout = layout(&out_extents);
    let in_layout = layout(&in_extents);
    let launch = plan_dynamic_slice(
        dtype,
        DType::I32,
        &out_layout,
        out_len,
        &in_layout,
        in_len,
        rank as u32,
    )
    .expect("plan_dynamic_slice");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let starts = upload(session, &host_starts);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::ptr(&starts),
            Slot::i32(dtype.tag()),
            Slot::i32(DType::I32.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for t in 0..tail_len as usize {
        for i in 0..lead as usize {
            let out_flat = (i + lead as usize * t) * width;
            let in_flat = ((i + 1) + (lead as usize + 2) * t) * width;
            if got[out_flat..out_flat + width] != host_in[in_flat..in_flat + width] {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report("dynamic_slice", rank, width, out_len, median, min, ok);
}

fn bench_dynamic_update_slice(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::DynamicUpdateSlice.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut update_extents = vec![lead];
    update_extents.extend_from_slice(&tail);
    let mut out_extents = vec![lead + 2];
    out_extents.extend_from_slice(&tail);
    let mut host_starts = vec![0i32; rank];
    host_starts[0] = 1;
    let update_len = lead * tail_len;
    let out_len = (lead + 2) * tail_len;
    let update_layout = layout(&update_extents);
    let out_layout = layout(&out_extents);
    let launch = plan_dynamic_update_slice(
        dtype,
        DType::I32,
        &out_layout,
        out_len,
        &update_layout,
        update_len,
        rank as u32,
    )
    .expect("plan_dynamic_update_slice");
    let host_update = values(update_len as usize, width);
    let update = upload(session, &host_update);
    let starts = upload(session, &host_starts);
    let dst = upload(session, &vec![0.0f64; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let update_c = CLayout::new(&update_layout);
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&update),
            Slot::ptr(&starts),
            Slot::i32(dtype.tag()),
            Slot::i32(DType::I32.tag()),
            Slot::layout(&out_c),
            Slot::layout(&update_c),
            Slot::i64(update_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for t in 0..tail_len as usize {
        let low_border = ((lead as usize + 2) * t) * width;
        let high_border = ((lead as usize + 1) + (lead as usize + 2) * t) * width;
        if got[low_border..low_border + width]
            .iter()
            .any(|&v| v != 0.0)
            || got[high_border..high_border + width]
                .iter()
                .any(|&v| v != 0.0)
        {
            ok = false;
            break;
        }
        for i in 0..lead as usize {
            let upd_flat = (i + lead as usize * t) * width;
            let out_flat = ((i + 1) + (lead as usize + 2) * t) * width;
            if got[out_flat..out_flat + width] != host_update[upd_flat..upd_flat + width] {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report(
        "dynamic_update_slice",
        rank,
        width,
        update_len,
        median,
        min,
        ok,
    );
}

fn bench_pad(session: &Session, rank: usize, dtype: DType, width: usize) {
    let function = session.function(Entry::Pad.name());
    let tail = tail_extents(rank - 1, 16);
    let tail_len: i64 = tail.iter().product();
    let lead = (TARGET_ELEMS / tail_len).max(1);
    let mut in_extents = vec![lead];
    in_extents.extend_from_slice(&tail);
    let mut out_extents = vec![lead + 2];
    out_extents.extend_from_slice(&tail);
    let mut edge_low = vec![0i64; rank];
    let mut edge_high = vec![0i64; rank];
    edge_low[0] = 1;
    edge_high[0] = 1;
    let interior = vec![0i64; rank];
    let in_len = lead * tail_len;
    let out_len = (lead + 2) * tail_len;
    let in_layout = layout(&in_extents);
    let out_layout = layout(&out_extents);
    let launch = plan_pad(
        dtype,
        &out_layout,
        out_len,
        &in_layout,
        in_len,
        &edge_low,
        &edge_high,
        &interior,
    )
    .expect("plan_pad");
    let host_in = values(in_len as usize, width);
    let src = upload(session, &host_in);
    let dst = upload(session, &vec![f64::NAN; out_len as usize * width]);
    let out_c = CLayout::new(&out_layout);
    let in_c = CLayout::new(&in_layout);
    let low_c = CAxisValues::new(&edge_low).expect("CAxisValues");
    let high_c = CAxisValues::new(&edge_high).expect("CAxisValues");
    let interior_c = CAxisValues::new(&interior).expect("CAxisValues");
    let mut run = || {
        let mut slots = [
            Slot::ptr(&dst),
            Slot::ptr(&src),
            Slot::i32(dtype.tag()),
            Slot::layout(&out_c),
            Slot::layout(&in_c),
            Slot::axis_values(&low_c),
            Slot::axis_values(&high_c),
            Slot::axis_values(&interior_c),
            Slot::i64(out_len),
        ];
        launch_async(function, &launch, session.stream(), &mut slots);
    };
    run();
    pub_sync(session.stream());
    let got: Vec<f64> = download(session, &dst, out_len as usize * width);
    let mut ok = true;
    for t in 0..tail_len as usize {
        for i in 0..(lead as usize + 2) {
            let out_flat = (i + (lead as usize + 2) * t) * width;
            let expected = if i == 0 || i == lead as usize + 1 {
                &[0.0, 0.0][..width]
            } else {
                let in_flat = ((i - 1) + lead as usize * t) * width;
                &host_in[in_flat..in_flat + width]
            };
            if &got[out_flat..out_flat + width] != expected {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
    }
    let (median, min) = time_launches(session, &mut run);
    report("pad", rank, width, out_len, median, min, ok);
}

fn main() {
    let mut ranks: Vec<usize> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().expect("rank"))
        .collect();
    if ranks.is_empty() {
        ranks = vec![1, 2, 4, 8, 9, 16, 25];
    }
    let session = Session::with_modules(&["movement", "diagonal", "window"]);
    for &rank in &ranks {
        if rank == 0 || rank > MAX_RANK {
            println!("case=* rank={rank} skipped=rank_above_MAX_RANK_{MAX_RANK}");
            continue;
        }
        for (dtype, width) in [(DType::F64, 1usize), (DType::C64, 2usize)] {
            bench_broadcast_in_dim(&session, rank, dtype, width);
            if rank == 1 {
                bench_broadcast_in_dim_scalar(&session, dtype, width);
            }
            bench_concatenate_copy(&session, rank, dtype, width);
            if rank >= 2 {
                bench_extract_diagonal(&session, rank, dtype, width, 1, 0, "extract_diagonal_1_0");
                bench_extract_diagonal(&session, rank, dtype, width, 0, 1, "extract_diagonal_0_1");
                bench_embed_diagonal_copy(
                    &session,
                    rank,
                    dtype,
                    width,
                    0,
                    1,
                    "embed_diagonal_copy_0_1",
                );
                if rank == 2 {
                    bench_embed_diagonal_copy(
                        &session,
                        rank,
                        dtype,
                        width,
                        0,
                        0,
                        "embed_diagonal_copy_0_0",
                    );
                } else {
                    bench_embed_diagonal_copy(
                        &session,
                        rank,
                        dtype,
                        width,
                        1,
                        0,
                        "embed_diagonal_copy_1_0",
                    );
                }
                bench_triangular_view(
                    &session,
                    rank,
                    dtype,
                    width,
                    Entry::TrilView,
                    0,
                    true,
                    "tril_view",
                );
                bench_triangular_view(
                    &session,
                    rank,
                    dtype,
                    width,
                    Entry::TriuView,
                    1,
                    false,
                    "triu_view",
                );
            } else {
                println!(
                    "case=extract_diagonal_1_0,extract_diagonal_0_1,embed_diagonal_copy_0_1,embed_diagonal_copy_1_0,tril_view,triu_view rank={rank} dtype={} skipped=requires_rank_ge_2",
                    dtype_label(width)
                );
            }
            bench_slice(&session, rank, dtype, width);
            bench_dynamic_slice(&session, rank, dtype, width);
            bench_dynamic_update_slice(&session, rank, dtype, width);
            bench_pad(&session, rank, dtype, width);
        }
    }
}
