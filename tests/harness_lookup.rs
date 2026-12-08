//! The GPU harness's kernel-name resolution (`tests/gpu/lookup.rs`), checked on the
//! host: no CUDA, no device.
//!
//! It also recounts the 255 `compute-sanitizer --tool memcheck` errors of
//! `gpu_strided_elementwise` (t4a-cuda-kernels#55). Each was a
//! `CUDA_ERROR_NOT_FOUND` from the previous harness, which tried
//! `cuModuleGetFunction` on every loaded module in order: in a session of
//! `["elementwise", "arithmetic"]`, every lookup of an `arithmetic` symbol first
//! missed in `elementwise`. The module symbol sets are read from the kernel sources,
//! and the lookups are the ones `gpu_strided_elementwise.rs` makes; a tripwire pins
//! the lines of that file the model follows, so changing them fails here until the
//! model (and the expected count) is updated with it.

#[path = "gpu/lookup.rs"]
mod lookup;

use std::collections::HashSet;
use std::ffi::CString;
use std::panic;
use std::path::Path;

use t4a_cuda_kernels::{DType, StridedBinaryOp};

fn names(list: &[&str]) -> HashSet<String> {
    list.iter().map(|name| name.to_string()).collect()
}

fn panic_message(result: std::thread::Result<usize>) -> String {
    let payload = result.expect_err("expected a panic");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .expect("a string panic payload")
}

#[test]
fn resolve_picks_the_module_that_defines_the_name() {
    let modules = [names(&["k_a", "k_shared"]), names(&["k_b", "k_shared"])];
    assert_eq!(lookup::resolve(&modules, "k_a"), 0);
    assert_eq!(lookup::resolve(&modules, "k_b"), 1);
    // A name in two modules resolves to the first, as the probing walk did.
    assert_eq!(lookup::resolve(&modules, "k_shared"), 0);
    // Exact names only: no prefix or substring match.
    let message = panic_message(panic::catch_unwind(|| lookup::resolve(&modules, "k")));
    assert_eq!(message, lookup::not_found("k"));
}

#[test]
fn an_absent_name_panics_with_the_previous_message() {
    let modules = [names(&["k_a"]), names(&["k_b"])];
    let message = panic_message(panic::catch_unwind(|| {
        lookup::resolve(&modules, "t4a_cuda_missing")
    }));
    assert_eq!(
        message,
        "cuModuleGetFunction: t4a_cuda_missing not found in the loaded modules"
    );
    let empty: [HashSet<String>; 0] = [];
    let message = panic_message(panic::catch_unwind(|| lookup::resolve(&empty, "k_a")));
    assert_eq!(message, lookup::not_found("k_a"));
}

#[test]
fn driver_name_reads_the_nul_terminated_string() {
    let name = CString::new("t4a_cuda_tiled_binary").unwrap();
    // SAFETY: a live NUL-terminated string.
    assert_eq!(
        unsafe { lookup::driver_name(name.as_ptr()) },
        "t4a_cuda_tiled_binary"
    );
    let result = panic::catch_unwind(|| unsafe { lookup::driver_name(std::ptr::null()) });
    assert!(result.is_err(), "a null name must not be read");
}

#[test]
fn legacy_misses_count_the_modules_before_the_defining_one() {
    let modules = [names(&["k_a"]), names(&["k_b"]), names(&["k_c"])];
    assert_eq!(lookup::legacy_probe_misses(&modules, "k_a"), 0);
    assert_eq!(lookup::legacy_probe_misses(&modules, "k_b"), 1);
    assert_eq!(lookup::legacy_probe_misses(&modules, "k_c"), 2);
}

// --- the 255 memcheck errors of gpu_strided_elementwise ---------------------------

fn read(relative: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(relative))
        .unwrap_or_else(|error| panic!("{relative}: {error}"))
}

/// The `extern "C" __global__` entry names a kernel source defines, which is what
/// its cubin exports (no other `__global__` exists in these sources: checked below).
fn kernel_names(source: &str) -> HashSet<String> {
    let marker = "extern \"C\" __global__";
    let mut out = HashSet::new();
    for (start, _) in source.match_indices(marker) {
        let mut rest = source[start + marker.len()..].trim_start();
        loop {
            if let Some(after) = rest.strip_prefix("void") {
                rest = after.trim_start();
            } else if let Some(after) = rest.strip_prefix("__launch_bounds__") {
                let close = after.find(')').expect("__launch_bounds__(...)");
                rest = after[close + 1..].trim_start();
            } else {
                break;
            }
        }
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .expect("an entry name");
        out.insert(rest[..end].to_string());
    }
    assert_eq!(
        out.len(),
        source.matches("__global__").count(),
        "every __global__ of the source is an extern \"C\" entry"
    );
    out
}

/// `flat_of` in gpu_strided_elementwise.rs: the flat entry a strided tag mirrors.
fn flat_name(op: StridedBinaryOp, dtype: DType) -> &'static str {
    let complex = matches!(dtype, DType::C32 | DType::C64);
    match op {
        StridedBinaryOp::Add => "t4a_cuda_add",
        StridedBinaryOp::Sub => "t4a_cuda_sub",
        StridedBinaryOp::Mul => "t4a_cuda_mul",
        StridedBinaryOp::Div if !complex => "t4a_cuda_div",
        _ => "t4a_cuda_binary",
    }
}

const NUMERIC: [DType; 6] = [
    DType::F32,
    DType::F64,
    DType::I32,
    DType::I64,
    DType::C32,
    DType::C64,
];

const STRIDED_BINARY: [StridedBinaryOp; 11] = [
    StridedBinaryOp::Add,
    StridedBinaryOp::Sub,
    StridedBinaryOp::Mul,
    StridedBinaryOp::Div,
    StridedBinaryOp::Max,
    StridedBinaryOp::Min,
    StridedBinaryOp::Pow,
    StridedBinaryOp::Rem,
    StridedBinaryOp::DivChecked,
    StridedBinaryOp::RemChecked,
    StridedBinaryOp::PowChecked,
];

/// The lines of gpu_strided_elementwise.rs the model below follows. If one of
/// them changes, the lookups change: update the model and the expected count.
const TRIPWIRE: &[(&str, usize)] = &[
    // The sessions with a second module; every other session loads one module
    // and cannot miss.
    (
        "Session::with_modules(&[\"elementwise\", \"arithmetic\"])",
        9,
    ),
    // Arithmetic-module names appear only in flat_of and the scalar-side test.
    ("\"t4a_cuda_add\"", 2),
    ("\"t4a_cuda_sub\"", 2),
    ("\"t4a_cuda_mul\"", 1),
    ("\"t4a_cuda_div\"", 1),
    // flat_of: its definition and its two callers, run_binary and flat_binary_on.
    ("flat_of(", 3),
    // run_binary: definition + strided_binary (loop and BIG), the checked
    // zero-divisor test, and the general-symbols test.
    ("run_binary(", 5),
    // flat_binary_on: definition + checked status word, complex division, complex
    // multiply.
    ("flat_binary_on(", 4),
    ("const NUMERIC: [DType; 6] = [", 1),
    ("const STRIDED_BINARY: [StridedBinaryOp; 11] = [", 1),
    ("const BINARY_KINDS: [(Kind, Kind, Kind); 5] = [", 1),
    ("for seed in 0..6u64 {", 1),
    ("for side in [ScalarSide::Left, ScalarSide::Right] {", 1),
    ("for extents in [EXTENTS.to_vec(), rank26] {", 1),
    (
        "            StridedBinaryOp::Add,\n            StridedBinaryOp::Div,\n            StridedBinaryOp::PowChecked,\n        ] {\n            for dtype in [DType::C64, DType::F32, DType::I64] {",
        1,
    ),
    (
        "(BinaryOp::Add, Entry::Add, \"t4a_cuda_add\"),\n        (BinaryOp::Sub, Entry::Sub, \"t4a_cuda_sub\"),",
        1,
    ),
    (
        "for (dtype, lhs, rhs, host) in [\n        (DType::C64, lhs64, rhs64, ne_bytes(&host64)),\n        (DType::C32, lhs32, rhs32, ne_bytes(&host32)),",
        1,
    ),
];

#[test]
fn gpu_strided_elementwise_made_255_lookup_misses_under_the_probing_harness() {
    let test = read("tests/gpu_strided_elementwise.rs");
    for &(line, count) in TRIPWIRE {
        assert_eq!(
            test.matches(line).count(),
            count,
            "gpu_strided_elementwise.rs changed where this count models it: {line:?}"
        );
    }

    // The two modules in load order, with the names their cubins export.
    let modules = [
        kernel_names(&read("cuda/src/elementwise.cu")),
        kernel_names(&read("cuda/src/arithmetic.cu")),
    ];
    assert_eq!(modules[0].len(), 17);
    assert_eq!(
        modules[1],
        names(&[
            "t4a_cuda_add",
            "t4a_cuda_sub",
            "t4a_cuda_mul",
            "t4a_cuda_div"
        ])
    );
    assert!(modules[0].is_disjoint(&modules[1]));

    let mut lookups: Vec<(&str, &'static str)> = Vec::new();
    // strided_binary_is_bit_identical_to_the_flat_entry: 5 layout triples per
    // accepted (op, dtype), then one BIG F64 Add.
    for op in STRIDED_BINARY {
        for dtype in NUMERIC {
            if op.accepts(dtype) {
                for _ in 0..5 {
                    lookups.push(("strided_binary", flat_name(op, dtype)));
                }
            }
        }
    }
    lookups.push((
        "strided_binary",
        flat_name(StridedBinaryOp::Add, DType::F64),
    ));
    // checked_integer_division_reports_a_zero_divisor.
    lookups.push((
        "zero_divisor",
        flat_name(StridedBinaryOp::DivChecked, DType::I32),
    ));
    // general_symbols_agree_at_low_rank_and_serve_rank_above_cap: two extents.
    for _ in 0..2 {
        for op in [
            StridedBinaryOp::Add,
            StridedBinaryOp::Div,
            StridedBinaryOp::PowChecked,
        ] {
            for dtype in [DType::C64, DType::F32, DType::I64] {
                if op.accepts(dtype) {
                    lookups.push(("general", flat_name(op, dtype)));
                }
            }
        }
    }
    // scalar_side_add_and_sub_match_the_elementwise_entries_on_a_splat: the flat
    // entry and t4a_cuda_binary per (op, dtype, side, scalar).
    for name in ["t4a_cuda_add", "t4a_cuda_sub"] {
        for _dtype in NUMERIC {
            for _side in 0..2 {
                for _seed in 0..6 {
                    lookups.push(("scalar_side", name));
                    lookups.push(("scalar_side", "t4a_cuda_binary"));
                }
            }
        }
    }
    // checked_status_word_is_clear_on_valid_input_and_sticky_on_a_set_word.
    for op in [
        StridedBinaryOp::DivChecked,
        StridedBinaryOp::RemChecked,
        StridedBinaryOp::PowChecked,
    ] {
        lookups.push(("status_word", flat_name(op, DType::I32)));
    }
    // complex_division_extremes_match_the_flat_entry.
    for dtype in [DType::C64, DType::C32] {
        lookups.push(("complex_division", flat_name(StridedBinaryOp::Div, dtype)));
    }
    // complex_multiply_contraction_agrees_between_flat_and_strided.
    for dtype in [DType::C64, DType::C32] {
        lookups.push(("complex_multiply", flat_name(StridedBinaryOp::Mul, dtype)));
    }

    let misses = |test: &str| -> usize {
        lookups
            .iter()
            .filter(|(t, _)| *t == test)
            .map(|(_, name)| lookup::legacy_probe_misses(&modules, name))
            .sum()
    };
    let per_test = [
        ("strided_binary", 101),
        ("zero_divisor", 0),
        ("general", 8),
        ("scalar_side", 144),
        ("status_word", 0),
        ("complex_division", 0),
        ("complex_multiply", 2),
    ];
    for (test, expected) in per_test {
        assert_eq!(misses(test), expected, "{test}");
    }
    let total: usize = lookups
        .iter()
        .map(|(_, name)| lookup::legacy_probe_misses(&modules, name))
        .sum();
    println!("legacy cuModuleGetFunction misses in gpu_strided_elementwise: {total}");
    assert_eq!(total, 255, "the owner's memcheck ERROR SUMMARY on main");
}
