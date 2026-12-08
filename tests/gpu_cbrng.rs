//! GPU tests of the counter-based random number block functions and operation
//! templates in `cuda/include/t4a/cbrng.cuh` (tenferro-rs#2714, step 2).
//!
//! The reference is the scalar Rust crate `cbrng`: every device result is
//! compared **bit for bit** with it, over whole outputs (thousands of
//! elements, far beyond one block; about 10^6 in the launch-independence test), not with a second table of expected values.
//! The only literals are the published Random123 known-answer vectors, which
//! anchor the reference itself; the test also asserts that the reference still
//! produces them, so the table cannot drift from the crate.
//!
//! A sample is a pure function of `(algorithm, key, element index)`; the
//! launch-independence tests run the same key and index range at several block
//! sizes (none a multiple of the words per block), grid shapes (1-D and 3-D,
//! undersubscribed and oversubscribed) and in chunks, and require the same bits.
//!
//! Run with
//! `cargo test -j 4 --features gpu-tests --test gpu_cbrng -- --test-threads 1 --nocapture`;
//! requires a CUDA device. The tests print the device words of the known-answer
//! vectors.

mod gpu;

use cbrng::{CounterRng, Philox4x32_10, Threefry2x32_20};
use gpu::{download, upload, Buf, Session, Slot};
use t4a_cuda_kernels::{Launch, RankVariant};

const SOURCE: &str = "tests/cuda/cbrng_kernels.cu";
/// Words past the end of every output, prefilled with a sentinel, so a write
/// past `n` is visible.
const GUARD: usize = 64;
const SENTINEL_WORD: u32 = 0xCDCD_CDCD;

#[derive(Clone, Copy, Debug)]
enum Alg {
    Philox,
    Threefry,
}

const ALGS: [Alg; 2] = [Alg::Philox, Alg::Threefry];

impl Alg {
    fn name(self) -> &'static str {
        match self {
            Alg::Philox => "philox",
            Alg::Threefry => "threefry",
        }
    }

    fn words_per_block(self) -> usize {
        match self {
            Alg::Philox => Philox4x32_10::WORDS_PER_BLOCK,
            Alg::Threefry => Threefry2x32_20::WORDS_PER_BLOCK,
        }
    }

    fn block(self, key: [u32; 2], counter: u64) -> Vec<u32> {
        let mut out = vec![0u32; self.words_per_block()];
        match self {
            Alg::Philox => Philox4x32_10::block(key, counter, &mut out),
            Alg::Threefry => Threefry2x32_20::block(key, counter, &mut out),
        }
        out
    }

    fn split(self, key: [u32; 2], n: usize) -> Vec<[u32; 2]> {
        let mut out = vec![[0u32; 2]; n];
        match self {
            Alg::Philox => Philox4x32_10::split(key, n, &mut out),
            Alg::Threefry => Threefry2x32_20::split(key, n, &mut out),
        }
        out
    }

    fn fold_in(self, key: [u32; 2], data: u32) -> [u32; 2] {
        match self {
            Alg::Philox => Philox4x32_10::fold_in(key, data),
            Alg::Threefry => Threefry2x32_20::fold_in(key, data),
        }
    }

    fn bits(self, key: [u32; 2], index: u64) -> u32 {
        match self {
            Alg::Philox => cbrng::bits::<Philox4x32_10>(key, index),
            Alg::Threefry => cbrng::bits::<Threefry2x32_20>(key, index),
        }
    }

    fn uniform_f32(self, key: [u32; 2], index: u64) -> f32 {
        match self {
            Alg::Philox => cbrng::uniform::<Philox4x32_10, f32>(key, index),
            Alg::Threefry => cbrng::uniform::<Threefry2x32_20, f32>(key, index),
        }
    }

    fn uniform_f64(self, key: [u32; 2], index: u64) -> f64 {
        match self {
            Alg::Philox => cbrng::uniform::<Philox4x32_10, f64>(key, index),
            Alg::Threefry => cbrng::uniform::<Threefry2x32_20, f64>(key, index),
        }
    }

    fn integer_i32(self, key: [u32; 2], index: u64, lo: i32, hi: i32) -> i32 {
        match self {
            Alg::Philox => cbrng::integer::<Philox4x32_10, i32>(key, index, lo, hi),
            Alg::Threefry => cbrng::integer::<Threefry2x32_20, i32>(key, index, lo, hi),
        }
    }

    fn integer_i64(self, key: [u32; 2], index: u64, lo: i64, hi: i64) -> i64 {
        match self {
            Alg::Philox => cbrng::integer::<Philox4x32_10, i64>(key, index, lo, hi),
            Alg::Threefry => cbrng::integer::<Threefry2x32_20, i64>(key, index, lo, hi),
        }
    }

    /// Scalar `e` of a pair-draw tensor: the reference's `uniform_complex`
    /// draw `e / 2`, component `e % 2`.
    fn pair_f32(self, key: [u32; 2], e: u64) -> f32 {
        let pair = match self {
            Alg::Philox => cbrng::uniform_complex::<Philox4x32_10, f32>(key, e / 2),
            Alg::Threefry => cbrng::uniform_complex::<Threefry2x32_20, f32>(key, e / 2),
        };
        pair[(e % 2) as usize]
    }

    fn pair_f64(self, key: [u32; 2], e: u64) -> f64 {
        let pair = match self {
            Alg::Philox => cbrng::uniform_complex::<Philox4x32_10, f64>(key, e / 2),
            Alg::Threefry => cbrng::uniform_complex::<Threefry2x32_20, f64>(key, e / 2),
        };
        pair[(e % 2) as usize]
    }
}

/// A launch shape: grid and block, each up to three-dimensional.
#[derive(Clone, Copy, Debug)]
struct Shape {
    grid: [u32; 3],
    block: [u32; 3],
}

impl Shape {
    fn launch(self) -> Launch {
        Launch {
            grid: self.grid,
            block: self.block,
            shared_bytes: 0,
            variant: RankVariant::Fast,
        }
    }
}

/// Launch shapes that differ in block size (none a multiple of 4 except the
/// last), grid dimensionality and subscription: one block of one 33-thread
/// warp-plus (every thread loops), a 3-D grid of 3-D blocks, the usual 1-D
/// shape, and a grid far larger than the output.
const SHAPES: [Shape; 5] = [
    Shape {
        grid: [1, 1, 1],
        block: [33, 1, 1],
    },
    Shape {
        grid: [3, 5, 2],
        block: [7, 3, 1],
    },
    Shape {
        grid: [97, 1, 1],
        block: [256, 1, 1],
    },
    Shape {
        grid: [11, 2, 3],
        block: [4, 4, 2],
    },
    Shape {
        grid: [1 << 16, 1, 1],
        block: [128, 1, 1],
    },
];

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn lcg32(state: &mut u64) -> u32 {
    (lcg(state) >> 32) as u32
}

fn key_buf(session: &Session, key: [u32; 2]) -> Buf {
    upload(session, &key)
}

/// An output of `n` elements of `T` followed by a sentinel guard slab.
fn guarded_out<T: Copy>(session: &Session, n: usize) -> Buf {
    let element = std::mem::size_of::<T>();
    let words = (n * element).div_ceil(4) + GUARD;
    upload(session, &vec![SENTINEL_WORD; words])
}

/// Read `n` elements back and assert the guard slab after them is untouched.
fn read_guarded<T: Copy>(session: &Session, buf: &Buf, n: usize) -> Vec<T> {
    let element = std::mem::size_of::<T>();
    let payload_words = (n * element).div_ceil(4);
    let words: Vec<u32> = download(session, buf, payload_words + GUARD);
    let guard = &words[payload_words..];
    assert!(
        guard.iter().all(|&w| w == SENTINEL_WORD),
        "a kernel wrote past the end of its output"
    );
    let bytes = gpu::as_bytes(&words[..payload_words]);
    gpu::from_bytes(&bytes[..n * element])
}

fn u64_slot(value: u64) -> Slot {
    Slot::i64(value as i64)
}

fn launch(session: &Session, name: &str, shape: Shape, slots: &mut [Slot]) {
    let function = session.function(name);
    gpu::launch(function, &shape.launch(), session.stream(), slots);
}

// ---------------------------------------------------------------------------
// Known answers.
// ---------------------------------------------------------------------------

/// The Random123 `kat_vectors` for the full-counter block functions (also
/// asserted in the reference crate's own tests), run on the device.
#[test]
fn random123_known_answers_on_the_device() {
    let session = Session::new(SOURCE);
    let philox: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
        (
            [0; 4],
            [0; 2],
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
        ),
        (
            [0xffff_ffff; 4],
            [0xffff_ffff; 2],
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
        ),
        (
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0],
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
        ),
    ];
    let threefry: [([u32; 2], [u32; 2], [u32; 2]); 3] = [
        ([0; 2], [0; 2], [0x6b20_0159, 0x99ba_4efe]),
        (
            [0xffff_ffff; 2],
            [0xffff_ffff; 2],
            [0x1cb9_96fc, 0xbb00_2be7],
        ),
        (
            [0x243f_6a88, 0x85a3_08d3],
            [0x1319_8a2e, 0x0370_7344],
            [0xc492_3a9c, 0x483d_f7a0],
        ),
    ];
    let shape = Shape {
        grid: [1, 1, 1],
        block: [32, 1, 1],
    };

    let counters: Vec<u32> = philox.iter().flat_map(|v| v.0).collect();
    let keys: Vec<u32> = philox.iter().flat_map(|v| v.1).collect();
    let (c, k) = (upload(&session, &counters), upload(&session, &keys));
    let out = guarded_out::<u32>(&session, 12);
    launch(
        &session,
        "cbrng_raw_philox",
        shape,
        &mut [Slot::ptr(&c), Slot::ptr(&k), Slot::ptr(&out), u64_slot(3)],
    );
    let device: Vec<u32> = read_guarded(&session, &out, 12);
    for (i, (counter, key, expected)) in philox.iter().enumerate() {
        let got = &device[4 * i..4 * i + 4];
        println!("philox4x32-10   ctr {counter:08x?} key {key:08x?} -> device {got:08x?}");
        assert_eq!(got, expected, "device philox vector {i}");
        assert_eq!(
            &Philox4x32_10::raw_block(*counter, *key),
            expected,
            "reference philox vector {i}"
        );
    }

    let counters: Vec<u32> = threefry.iter().flat_map(|v| v.0).collect();
    let keys: Vec<u32> = threefry.iter().flat_map(|v| v.1).collect();
    let (c, k) = (upload(&session, &counters), upload(&session, &keys));
    let out = guarded_out::<u32>(&session, 6);
    launch(
        &session,
        "cbrng_raw_threefry",
        shape,
        &mut [Slot::ptr(&c), Slot::ptr(&k), Slot::ptr(&out), u64_slot(3)],
    );
    let device: Vec<u32> = read_guarded(&session, &out, 6);
    for (i, (counter, key, expected)) in threefry.iter().enumerate() {
        let got = &device[2 * i..2 * i + 2];
        println!("threefry2x32-20 ctr {counter:08x?} key {key:08x?} -> device {got:08x?}");
        assert_eq!(got, expected, "device threefry vector {i}");
        assert_eq!(
            &Threefry2x32_20::raw_block(*counter, *key),
            expected,
            "reference threefry vector {i}"
        );
    }
}

/// The raw block on a hundred thousand pseudo-random full counters and keys,
/// against the reference.
#[test]
fn raw_blocks_match_the_reference_on_random_inputs() {
    let session = Session::new(SOURCE);
    let n = 100_003usize;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let shape = SHAPES[2];

    let ctr: Vec<u32> = (0..4 * n).map(|_| lcg32(&mut state)).collect();
    let keys: Vec<u32> = (0..2 * n).map(|_| lcg32(&mut state)).collect();
    let out = guarded_out::<u32>(&session, 4 * n);
    launch(
        &session,
        "cbrng_raw_philox",
        shape,
        &mut [
            Slot::ptr(&upload(&session, &ctr)),
            Slot::ptr(&upload(&session, &keys)),
            Slot::ptr(&out),
            u64_slot(n as u64),
        ],
    );
    let device: Vec<u32> = read_guarded(&session, &out, 4 * n);
    for i in 0..n {
        let c = [ctr[4 * i], ctr[4 * i + 1], ctr[4 * i + 2], ctr[4 * i + 3]];
        let k = [keys[2 * i], keys[2 * i + 1]];
        assert_eq!(
            device[4 * i..4 * i + 4],
            Philox4x32_10::raw_block(c, k),
            "philox {i}"
        );
    }

    let ctr: Vec<u32> = (0..2 * n).map(|_| lcg32(&mut state)).collect();
    let out = guarded_out::<u32>(&session, 2 * n);
    launch(
        &session,
        "cbrng_raw_threefry",
        shape,
        &mut [
            Slot::ptr(&upload(&session, &ctr)),
            Slot::ptr(&upload(&session, &keys)),
            Slot::ptr(&out),
            u64_slot(n as u64),
        ],
    );
    let device: Vec<u32> = read_guarded(&session, &out, 2 * n);
    for i in 0..n {
        let c = [ctr[2 * i], ctr[2 * i + 1]];
        let k = [keys[2 * i], keys[2 * i + 1]];
        assert_eq!(
            device[2 * i..2 * i + 2],
            Threefry2x32_20::raw_block(c, k),
            "threefry {i}"
        );
    }
}

/// The 64-bit block counter layout (`block`), across the 32-bit boundary and
/// the wrap at 2^64.
#[test]
fn block_counter_layout_matches_the_reference() {
    let session = Session::new(SOURCE);
    let key = [0xa409_3822, 0x299f_31d0];
    let starts = [0u64, 0xffff_ffd0, 0x1_0000_0000 - 8, u64::MAX - 40, 1 << 63];
    for alg in ALGS {
        let wpb = alg.words_per_block();
        for first in starts {
            let n = 100usize;
            let out = guarded_out::<u32>(&session, n * wpb);
            launch(
                &session,
                &format!("cbrng_block_{}", alg.name()),
                SHAPES[1],
                &mut [
                    Slot::ptr(&key_buf(&session, key)),
                    u64_slot(first),
                    u64_slot(n as u64),
                    Slot::ptr(&out),
                ],
            );
            let device: Vec<u32> = read_guarded(&session, &out, n * wpb);
            for i in 0..n {
                let expected = alg.block(key, first.wrapping_add(i as u64));
                assert_eq!(
                    &device[i * wpb..(i + 1) * wpb],
                    &expected[..],
                    "{alg:?} counter {first:#x} + {i}"
                );
            }
        }
    }
}

#[test]
fn split_and_fold_in_match_the_reference() {
    let session = Session::new(SOURCE);
    let key = [0xdead_beef, 0x0123_4567];
    let n = 5_001usize;
    for alg in ALGS {
        let expected = alg.split(key, n);
        // Interleaved: key j at words 2j, 2j + 1.
        let out = guarded_out::<u32>(&session, 2 * n);
        launch(
            &session,
            &format!("cbrng_split_{}", alg.name()),
            SHAPES[3],
            &mut [
                Slot::ptr(&key_buf(&session, key)),
                Slot::i64(1),
                u64_slot(n as u64),
                Slot::ptr(&out),
                Slot::i64(2),
                Slot::i64(1),
            ],
        );
        let device: Vec<u32> = read_guarded(&session, &out, 2 * n);
        for (j, e) in expected.iter().enumerate() {
            assert_eq!([device[2 * j], device[2 * j + 1]], *e, "{alg:?} split {j}");
        }
        // Column-major I32[n, 2]: key j word c at j + c * n.
        let out = guarded_out::<u32>(&session, 2 * n);
        launch(
            &session,
            &format!("cbrng_split_{}", alg.name()),
            SHAPES[0],
            &mut [
                Slot::ptr(&key_buf(&session, key)),
                Slot::i64(1),
                u64_slot(n as u64),
                Slot::ptr(&out),
                Slot::i64(1),
                Slot::i64(n as i64),
            ],
        );
        let device: Vec<u32> = read_guarded(&session, &out, 2 * n);
        for (j, e) in expected.iter().enumerate() {
            assert_eq!([device[j], device[n + j]], *e, "{alg:?} column-major {j}");
        }
        // A longer split extends a shorter one (the reference's property).
        assert_eq!(alg.split(key, 10)[..], expected[..10]);

        for data in [0u32, 1, 2, 7, 0x8000_0000, u32::MAX] {
            let out = guarded_out::<u32>(&session, 2);
            launch(
                &session,
                &format!("cbrng_fold_in_{}", alg.name()),
                SHAPES[1],
                &mut [
                    Slot::ptr(&key_buf(&session, key)),
                    Slot::i64(1),
                    Slot::ptr(&upload(&session, &[data])),
                    Slot::ptr(&out),
                ],
            );
            let device: Vec<u32> = read_guarded(&session, &out, 2);
            println!("{} fold_in({data:#x}) -> device {device:08x?}", alg.name());
            assert_eq!(device, alg.fold_in(key, data), "{alg:?} fold_in {data:#x}");
        }
    }
}

// ---------------------------------------------------------------------------
// Operation templates against the reference, on a few thousand elements.
// ---------------------------------------------------------------------------

const KEY: [u32; 2] = [0x2026_1129, 0x0cbc_0001];
/// The default output length of the reference comparisons. 4 099 is prime, so
/// it is not a multiple of any thread count per block in `SHAPES` (33, 21, 256,
/// 32, 128), of a warp (32), or of the words per block (4, 2): the last block,
/// warp and counter block are partial. It spans 17 blocks of 256 threads and
/// the chunk cuts at 7 and 2 049; it is small enough for a fast host check.
const N: usize = 4_099;
/// The output length of the launch-independence test: prime, like `N`, and
/// large enough (about 10^6) that the one-block shape loops some 30 000 times
/// per thread, while `SHAPES[4]` (2^16 blocks of 128 threads, about 8.4 * 10^6
/// threads) still has more threads than elements and is compared against the
/// whole output.
const N_LARGE: usize = 1_000_003;
/// Above 2^32, so the 64-bit counter arithmetic is exercised; odd, so a
/// draw starts mid-block.
const FIRST_HIGH: u64 = (1 << 32) + 5;

fn check_fill<T, F>(
    session: &Session,
    alg: Alg,
    kernel: &str,
    first: u64,
    n: usize,
    shape: Shape,
    expected: F,
) where
    T: Copy + PartialEq + std::fmt::Debug,
    F: Fn(u64) -> T,
{
    let out = guarded_out::<T>(session, n);
    launch(
        session,
        &format!("{kernel}_{}", alg.name()),
        shape,
        &mut [
            Slot::ptr(&key_buf(session, KEY)),
            Slot::i64(1),
            u64_slot(first),
            u64_slot(n as u64),
            Slot::ptr(&out),
        ],
    );
    let device: Vec<T> = read_guarded(session, &out, n);
    for (i, d) in device.iter().enumerate() {
        let want = expected(first + i as u64);
        assert_eq!(*d, want, "{alg:?} {kernel} element {}", first + i as u64);
    }
}

#[test]
fn bits_match_the_reference() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        for first in [0, FIRST_HIGH] {
            check_fill::<u32, _>(&session, alg, "cbrng_bits", first, N, SHAPES[2], |i| {
                alg.bits(KEY, i)
            });
        }
    }
}

#[test]
fn uniform_matches_the_reference_bit_for_bit() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        for first in [0, FIRST_HIGH] {
            check_fill::<u32, _>(
                &session,
                alg,
                "cbrng_uniform_f32",
                first,
                N,
                SHAPES[2],
                |i| alg.uniform_f32(KEY, i).to_bits(),
            );
            check_fill::<u64, _>(
                &session,
                alg,
                "cbrng_uniform_f64",
                first,
                N,
                SHAPES[2],
                |i| alg.uniform_f64(KEY, i).to_bits(),
            );
        }
    }
}

/// The word-stream shape of the normal samples: scalar `e` is draw `e / 2`,
/// component `e % 2`, of two units. The transform itself is step 4's.
#[test]
fn pair_draws_match_the_reference() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        for first in [0, FIRST_HIGH] {
            check_fill::<u32, _>(&session, alg, "cbrng_pair_f32", first, N, SHAPES[2], |e| {
                alg.pair_f32(KEY, e).to_bits()
            });
            check_fill::<u64, _>(&session, alg, "cbrng_pair_f64", first, N, SHAPES[2], |e| {
                alg.pair_f64(KEY, e).to_bits()
            });
        }
    }
}

#[test]
fn integers_match_the_reference() {
    let session = Session::new(SOURCE);
    let ranges_i32: [(i32, i32); 6] = [
        (-5, 7),
        (0, 1),
        (i32::MIN, i32::MAX),
        (3, 3),
        (7, -7),
        (-1_000_000, 1_000_000),
    ];
    let ranges_i64: [(i64, i64); 6] = [
        (-5, 7),
        (i64::MIN, i64::MAX),
        (-(1 << 40), 1 << 40),
        (9, 9),
        (i64::MAX, i64::MIN),
        (i64::MIN, 0),
    ];
    for alg in ALGS {
        for first in [0, FIRST_HIGH] {
            for (lo, hi) in ranges_i32 {
                let out = guarded_out::<i32>(&session, N);
                launch(
                    &session,
                    &format!("cbrng_integer_i32_{}", alg.name()),
                    SHAPES[2],
                    &mut [
                        Slot::ptr(&key_buf(&session, KEY)),
                        Slot::i64(1),
                        Slot::ptr(&upload(&session, &[lo])),
                        Slot::ptr(&upload(&session, &[hi])),
                        u64_slot(first),
                        u64_slot(N as u64),
                        Slot::ptr(&out),
                    ],
                );
                let device: Vec<i32> = read_guarded(&session, &out, N);
                for (i, d) in device.iter().enumerate() {
                    let want = alg.integer_i32(KEY, first + i as u64, lo, hi);
                    assert_eq!(*d, want, "{alg:?} i32 [{lo}, {hi}) element {i}");
                }
            }
            for (lo, hi) in ranges_i64 {
                let out = guarded_out::<i64>(&session, N);
                launch(
                    &session,
                    &format!("cbrng_integer_i64_{}", alg.name()),
                    SHAPES[2],
                    &mut [
                        Slot::ptr(&key_buf(&session, KEY)),
                        Slot::i64(1),
                        Slot::ptr(&upload(&session, &[lo])),
                        Slot::ptr(&upload(&session, &[hi])),
                        u64_slot(first),
                        u64_slot(N as u64),
                        Slot::ptr(&out),
                    ],
                );
                let device: Vec<i64> = read_guarded(&session, &out, N);
                for (i, d) in device.iter().enumerate() {
                    let want = alg.integer_i64(KEY, first + i as u64, lo, hi);
                    assert_eq!(*d, want, "{alg:?} i64 [{lo}, {hi}) element {i}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Launch independence.
// ---------------------------------------------------------------------------

fn fill_with<T: Copy>(
    session: &Session,
    alg: Alg,
    kernel: &str,
    first: u64,
    n: usize,
    shape: Shape,
) -> Vec<T> {
    let out = guarded_out::<T>(session, n);
    launch(
        session,
        &format!("{kernel}_{}", alg.name()),
        shape,
        &mut [
            Slot::ptr(&key_buf(session, KEY)),
            Slot::i64(1),
            u64_slot(first),
            u64_slot(n as u64),
            Slot::ptr(&out),
        ],
    );
    read_guarded(session, &out, n)
}

/// The same key and index range (`N_LARGE` elements) at five block sizes and
/// grid shapes gives the same bits, and those bits are the reference's. The
/// shapes include one 33-thread block (every thread loops over some 30 000
/// elements), 3-D grids and blocks, and a grid with far more threads than
/// elements (`SHAPES[4]`, over the whole output).
#[test]
fn the_result_is_independent_of_the_launch_configuration() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        for first in [0u64, FIRST_HIGH] {
            let baseline_f32: Vec<u32> = fill_with(
                &session,
                alg,
                "cbrng_uniform_f32",
                first,
                N_LARGE,
                SHAPES[0],
            );
            let baseline_pair: Vec<u64> =
                fill_with(&session, alg, "cbrng_pair_f64", first, N_LARGE, SHAPES[0]);
            let baseline_bits: Vec<u32> =
                fill_with(&session, alg, "cbrng_bits", first, N_LARGE, SHAPES[0]);
            for shape in &SHAPES[1..] {
                let again: Vec<u32> =
                    fill_with(&session, alg, "cbrng_uniform_f32", first, N_LARGE, *shape);
                assert!(again == baseline_f32, "{alg:?} uniform f32 at {shape:?}");
                let again: Vec<u64> =
                    fill_with(&session, alg, "cbrng_pair_f64", first, N_LARGE, *shape);
                assert!(again == baseline_pair, "{alg:?} pair f64 at {shape:?}");
                let again: Vec<u32> =
                    fill_with(&session, alg, "cbrng_bits", first, N_LARGE, *shape);
                assert!(again == baseline_bits, "{alg:?} bits at {shape:?}");
            }
            // ... and the baseline is the reference.
            for (i, w) in baseline_f32.iter().enumerate() {
                assert_eq!(*w, alg.uniform_f32(KEY, first + i as u64).to_bits());
            }
            for (i, w) in baseline_bits.iter().enumerate() {
                assert_eq!(*w, alg.bits(KEY, first + i as u64));
            }
        }
    }
}

/// An index range is independent of how it is cut: three uneven launches over
/// `[first, first + n)` write what one launch does, so a tensor larger than a
/// launch (or a shard of one) gets the same samples.
#[test]
fn chunked_launches_concatenate_to_one_launch() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        let whole: Vec<u64> =
            fill_with(&session, alg, "cbrng_uniform_f64", FIRST_HIGH, N, SHAPES[2]);
        let cuts = [0usize, 7, 2_049, N];
        let mut joined: Vec<u64> = Vec::with_capacity(N);
        for (c, shape) in cuts.windows(2).zip([SHAPES[0], SHAPES[3], SHAPES[1]]) {
            joined.extend(fill_with::<u64>(
                &session,
                alg,
                "cbrng_uniform_f64",
                FIRST_HIGH + c[0] as u64,
                c[1] - c[0],
                shape,
            ));
        }
        assert!(whole == joined, "{alg:?} chunked fill differs");
        // The odd start also checks the pair draws: a chunk may begin on the
        // second scalar of a draw.
        let whole: Vec<u32> = fill_with(&session, alg, "cbrng_pair_f32", FIRST_HIGH, N, SHAPES[2]);
        let mut joined: Vec<u32> = Vec::with_capacity(N);
        for (c, shape) in cuts.windows(2).zip([SHAPES[1], SHAPES[0], SHAPES[3]]) {
            joined.extend(fill_with::<u32>(
                &session,
                alg,
                "cbrng_pair_f32",
                FIRST_HIGH + c[0] as u64,
                c[1] - c[0],
                shape,
            ));
        }
        assert!(whole == joined, "{alg:?} chunked pair fill differs");
    }
}

/// With the same output, the 1-block shape and the 2^16-block shape both write
/// every element of the range and nothing past `n` (the guard slab is intact),
/// and an empty range writes nothing. This does not show that work is spread
/// over threads; launch independence is the other tests' business.
#[test]
fn an_empty_range_writes_nothing_and_every_element_is_written() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        let out = guarded_out::<u32>(&session, 0);
        launch(
            &session,
            &format!("cbrng_bits_{}", alg.name()),
            SHAPES[2],
            &mut [
                Slot::ptr(&key_buf(&session, KEY)),
                Slot::i64(1),
                u64_slot(0),
                u64_slot(0),
                Slot::ptr(&out),
            ],
        );
        let _: Vec<u32> = read_guarded(&session, &out, 0);
        // A prefilled output: no element may keep the sentinel by luck of the
        // threads, so compare against the reference over the whole range.
        let device: Vec<u32> = fill_with(&session, alg, "cbrng_bits", 0, 4096, SHAPES[4]);
        for (i, w) in device.iter().enumerate() {
            assert_eq!(*w, alg.bits(KEY, i as u64));
        }
    }
}

// ---------------------------------------------------------------------------
// Source checks that need the toolchain.
// ---------------------------------------------------------------------------

/// The header, with the instantiation file, compiles under NVRTC (the consumer's
/// path) with `--fmad=false` for the compute capabilities named.
#[test]
fn the_header_compiles_under_nvrtc() {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
    let kernels =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(SOURCE))
            .expect("tests/cuda/cbrng_kernels.cu");
    let source = kernels.replace(
        "#include <t4a/cbrng.cuh>",
        t4a_cuda_kernels::source::CBRNG_HEADER,
    );
    assert!(
        !source.contains("#include"),
        "the header must include nothing"
    );
    for arch in ["compute_70", "compute_80", "compute_90"] {
        let options = CompileOptions {
            arch: Some(arch),
            fmad: Some(false),
            ..Default::default()
        };
        compile_ptx_with_opts(source.clone(), options)
            .unwrap_or_else(|error| panic!("{arch}: {error}"));
    }
}

/// The header's fast-math guard still fires, and it is the guard that fails the
/// compile: the same source and options must compile without `--use_fast_math`
/// (the positive control, which also proves the flag is passed through) and
/// must fail on the guard's `#error` with it, not on a rejected flag.
#[test]
fn the_header_rejects_fast_math_under_nvrtc() {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileError, CompileOptions};
    let kernels =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(SOURCE))
            .expect("tests/cuda/cbrng_kernels.cu");
    let source = kernels.replace(
        "#include <t4a/cbrng.cuh>",
        t4a_cuda_kernels::source::CBRNG_HEADER,
    );
    for arch in ["compute_70", "compute_80"] {
        let ieee = CompileOptions {
            arch: Some(arch),
            fmad: Some(false),
            ..Default::default()
        };
        // Positive control: the same source and options, without the flag, must
        // compile. A silently dropped option then fails here instead of quietly
        // turning the rejection below into a pass for the wrong reason.
        compile_ptx_with_opts(source.clone(), ieee.clone()).unwrap_or_else(|error| {
            panic!("{arch}: control compile without --use_fast_math failed: {error}")
        });

        let fast_math = CompileOptions {
            // cudarc's `use_fast_math` field emits `--fmad=true`, not
            // `--use_fast_math`, so pass the real flag through `options`.
            options: vec!["--use_fast_math".to_string()],
            ..ieee
        };
        let error = compile_ptx_with_opts(source.clone(), fast_math)
            .expect_err(&format!("{arch}: --use_fast_math must be rejected"));
        let CompileError::CompileError { options, log, .. } = &error else {
            panic!("{arch}: failed before NVRTC compiled the source: {error}");
        };
        assert!(
            options.iter().any(|option| option == "--use_fast_math"),
            "{arch}: the flag never reached NVRTC: {options:?}"
        );
        let log = log.to_string_lossy();
        // The failure must be the header's #error at its own line, not a flag
        // NVRTC rejected (which would make the old presence-only test pass).
        assert!(
            log.contains("#error")
                && log.contains("t4a/cbrng.cuh")
                && log.contains("need IEEE arithmetic"),
            "{arch}: not the guard's #error: {log}"
        );
        for flag_error in ["use_fast_math", "invalid option", "unknown option"] {
            assert!(
                !log.to_lowercase().contains(flag_error),
                "{arch}: --use_fast_math was rejected as an option, so the guard was not exercised: {log}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Strided keys: key j of a column-major I32[n, 2] split.
// ---------------------------------------------------------------------------

const SPLIT_N: usize = 37;
const KEY_J: usize = 5;

/// The value written over the word at offset +1 of key `KEY_J`'s first word
/// (the first word of key `KEY_J + 1`), where a reader with
/// `key_word_stride = 1` would look for the second. `split_column_major`
/// asserts that it differs from both words of key `KEY_J`, so a stride-1 read
/// yields a key other than `KEY_J`. Nothing is claimed about the other keys of
/// the split: the test's power comes from overwriting a real key word, not
/// from the value being unique.
const POISON: u32 = 0xDEAD_C0DE;

/// Splits `KEY` into a column-major `[SPLIT_N, 2]` tensor on the device,
/// checks it against the reference, then re-uploads it with `POISON` at offset
/// +1 of key `KEY_J` (that word belongs to key `KEY_J + 1` and is not read by
/// a correct stride-`SPLIT_N` load). Returns the buffer and the host key
/// `KEY_J`.
fn split_column_major(session: &Session, alg: Alg) -> (Buf, [u32; 2]) {
    let split = guarded_out::<u32>(session, 2 * SPLIT_N);
    launch(
        session,
        &format!("cbrng_split_{}", alg.name()),
        SHAPES[0],
        &mut [
            Slot::ptr(&key_buf(session, KEY)),
            Slot::i64(1),
            u64_slot(SPLIT_N as u64),
            Slot::ptr(&split),
            Slot::i64(1),
            Slot::i64(SPLIT_N as i64),
        ],
    );
    let mut device: Vec<u32> = read_guarded(session, &split, 2 * SPLIT_N);
    let expected = alg.split(KEY, SPLIT_N);
    for (j, e) in expected.iter().enumerate() {
        assert_eq!([device[j], device[SPLIT_N + j]], *e, "{alg:?} split {j}");
    }
    let key = expected[KEY_J];
    assert_ne!(POISON, key[0]);
    assert_ne!(POISON, key[1]);
    device[KEY_J + 1] = POISON;
    (upload(session, &device), key)
}

/// Samples through `split + KEY_J` with `key_word_stride = SPLIT_N` equal the
/// reference on the split's key `KEY_J`, for both algorithms and for every
/// sampling kernel that takes `key_word_stride`: bits, uniform (f32, f64),
/// pair draws (f32, f64) and integers (i32, i64). The key pointer is the split buffer
/// advanced by `KEY_J` words, and the word at offset +1 is poisoned, so a
/// stride of 1 would read the poison as the key's second word.
#[test]
fn strided_key_sampling_matches_the_reference_on_the_split_key() {
    let session = Session::new(SOURCE);
    for alg in ALGS {
        let (split, key) = split_column_major(&session, alg);
        let n = 301usize;
        let first = FIRST_HIGH;
        let key_ptr = || Slot::ptr_offset(&split, KEY_J * 4);

        let out = guarded_out::<u32>(&session, n);
        launch(
            &session,
            &format!("cbrng_bits_{}", alg.name()),
            SHAPES[1],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<u32> = read_guarded(&session, &out, n);
        for (i, w) in device.iter().enumerate() {
            assert_eq!(*w, alg.bits(key, first + i as u64), "{alg:?} bits {i}");
        }

        let out = guarded_out::<u32>(&session, n);
        launch(
            &session,
            &format!("cbrng_uniform_f32_{}", alg.name()),
            SHAPES[2],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<u32> = read_guarded(&session, &out, n);
        for (i, w) in device.iter().enumerate() {
            let want = alg.uniform_f32(key, first + i as u64).to_bits();
            assert_eq!(*w, want, "{alg:?} uniform f32 {i}");
        }

        let out = guarded_out::<u64>(&session, n);
        launch(
            &session,
            &format!("cbrng_uniform_f64_{}", alg.name()),
            SHAPES[3],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<u64> = read_guarded(&session, &out, n);
        for (i, w) in device.iter().enumerate() {
            let want = alg.uniform_f64(key, first + i as u64).to_bits();
            assert_eq!(*w, want, "{alg:?} uniform f64 {i}");
        }

        let out = guarded_out::<u32>(&session, n);
        launch(
            &session,
            &format!("cbrng_pair_f32_{}", alg.name()),
            SHAPES[0],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<u32> = read_guarded(&session, &out, n);
        for (i, w) in device.iter().enumerate() {
            let want = alg.pair_f32(key, first + i as u64).to_bits();
            assert_eq!(*w, want, "{alg:?} pair f32 {i}");
        }

        let out = guarded_out::<u64>(&session, n);
        launch(
            &session,
            &format!("cbrng_pair_f64_{}", alg.name()),
            SHAPES[2],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<u64> = read_guarded(&session, &out, n);
        for (i, w) in device.iter().enumerate() {
            let want = alg.pair_f64(key, first + i as u64).to_bits();
            assert_eq!(*w, want, "{alg:?} pair f64 {i}");
        }

        // Integers: the dtype slots (`lo`, `hi`) come after `key_word_stride`.
        let (lo, hi) = (-5i32, 7i32);
        let out = guarded_out::<i32>(&session, n);
        launch(
            &session,
            &format!("cbrng_integer_i32_{}", alg.name()),
            SHAPES[1],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                Slot::ptr(&upload(&session, &[lo])),
                Slot::ptr(&upload(&session, &[hi])),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<i32> = read_guarded(&session, &out, n);
        for (i, d) in device.iter().enumerate() {
            let want = alg.integer_i32(key, first + i as u64, lo, hi);
            assert_eq!(*d, want, "{alg:?} integer i32 {i}");
        }

        let (lo, hi) = (-(1i64 << 40), 1i64 << 40);
        let out = guarded_out::<i64>(&session, n);
        launch(
            &session,
            &format!("cbrng_integer_i64_{}", alg.name()),
            SHAPES[3],
            &mut [
                key_ptr(),
                Slot::i64(SPLIT_N as i64),
                Slot::ptr(&upload(&session, &[lo])),
                Slot::ptr(&upload(&session, &[hi])),
                u64_slot(first),
                u64_slot(n as u64),
                Slot::ptr(&out),
            ],
        );
        let device: Vec<i64> = read_guarded(&session, &out, n);
        for (i, d) in device.iter().enumerate() {
            let want = alg.integer_i64(key, first + i as u64, lo, hi);
            assert_eq!(*d, want, "{alg:?} integer i64 {i}");
        }
    }
}
