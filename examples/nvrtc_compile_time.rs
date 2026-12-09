//! NVRTC compile time and cubin size of one kernel translation unit.
//!
//! Measurement tool for tenferro-rs#3021 (the gather_scatter NVRTC compile that
//! took over 200 s). It reads the sources from a checkout directory given on the
//! command line instead of this crate's embedded copy, so the same binary measures
//! any version (0.4.x, 0.5.0, 0.5.1) the same way: the module is composed exactly
//! as `kernel_sources::compose` does (shared header prepended, the module's own
//! `#include <t4a/abi.cuh>` line dropped) and compiled once per repetition with
//! NVRTC straight to a real-architecture cubin.
//!
//! Usage:
//!   cargo run --release --features gpu-tests --example nvrtc_compile_time -- \
//!       <checkout-dir> [module=gather_scatter] [arch=sm_80] [reps=1]
//!
//! Output: one line per repetition and a summary line
//!   module=<m> arch=<a> rep=<i> compile_s=<seconds> cubin_bytes=<n>
//!
//! Needs the NVRTC shared library (libnvrtc) but no GPU.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cudarc::nvrtc::{result, sys};

const INCLUDE_LINE: &str = "#include <t4a/abi.cuh>";

fn compose(root: &Path, module: &str) -> String {
    let header = std::fs::read_to_string(root.join("cuda/include/t4a/abi.cuh"))
        .expect("read cuda/include/t4a/abi.cuh");
    let source = std::fs::read_to_string(root.join(format!("cuda/src/{module}.cu")))
        .unwrap_or_else(|error| panic!("read cuda/src/{module}.cu: {error}"));
    let mut text = String::with_capacity(header.len() + source.len() + 1);
    text.push_str(&header);
    text.push('\n');
    for line in source.lines() {
        if line.trim() == INCLUDE_LINE {
            continue;
        }
        text.push_str(line);
        text.push('\n');
    }
    text
}

fn compile_once(text: &str, module: &str, arch: &str) -> (f64, usize) {
    let src = CString::new(text).unwrap();
    let name = CString::new(format!("{module}.cu")).unwrap();
    let options = [
        format!("--gpu-architecture={arch}"),
        "--std=c++17".to_string(),
    ];
    let prog = result::create_program(&src, Some(&name)).expect("nvrtcCreateProgram");
    let start = Instant::now();
    let compiled = unsafe { result::compile_program(prog, &options) };
    let seconds = start.elapsed().as_secs_f64();
    if compiled.is_err() {
        let log = unsafe { result::get_program_log(prog) }.unwrap_or_default();
        let log: Vec<u8> = log.iter().map(|&c| c as u8).collect();
        panic!(
            "NVRTC compile of {module} failed:\n{}",
            String::from_utf8_lossy(&log)
        );
    }
    let mut size = 0usize;
    unsafe { sys::nvrtcGetCUBINSize(prog, &mut size) }
        .result()
        .expect("nvrtcGetCUBINSize");
    unsafe { result::destroy_program(prog) }.expect("nvrtcDestroyProgram");
    (seconds, size)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(
        args.first()
            .expect("usage: nvrtc_compile_time <checkout-dir> [module] [arch] [reps]"),
    );
    let module = args.get(1).map(String::as_str).unwrap_or("gather_scatter");
    let arch = args.get(2).map(String::as_str).unwrap_or("sm_80");
    let reps: usize = args.get(3).map(|r| r.parse().unwrap()).unwrap_or(1);
    let text = compose(&root, module);
    let mut times = Vec::with_capacity(reps);
    let mut cubin = 0usize;
    for rep in 0..reps {
        let (seconds, size) = compile_once(&text, module, arch);
        println!("module={module} arch={arch} rep={rep} compile_s={seconds:.3} cubin_bytes={size}");
        times.push(seconds);
        cubin = size;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "summary module={module} arch={arch} reps={reps} min_s={:.3} median_s={:.3} cubin_bytes={cubin}",
        times[0],
        times[times.len() / 2]
    );
}
