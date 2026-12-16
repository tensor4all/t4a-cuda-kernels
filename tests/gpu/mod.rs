//! GPU test harness: nvcc-compiled cubins, the raw CUDA driver API and
//! by-value argument marshalling. Deliberately independent of
//! `t4a-cuda-runtime`.
//!
//! Both GPU test binaries include this module and use different subsets.
#![allow(dead_code)]

mod lookup;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use cudarc::driver::result as drv;
use cudarc::driver::sys;
use t4a_cuda_kernels::{
    CAxisValues, CAxisValuesAny, CGatherPlan, CGatherPlanAny, CLayout, CLayoutAny, CMaskMap,
    CScatterPlan, CScatterPlanAny, CTransposeConfig, Launch,
};

thread_local! {
    static LAUNCHES: Cell<usize> = const { Cell::new(0) };
}

/// Physical kernel launches performed by the calling test thread, so parallel
/// tests do not observe each other's counts.
pub fn launches() -> usize {
    LAUNCHES.with(Cell::get)
}

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn cubin(source: &str) -> PathBuf {
    static CUBINS: OnceLock<Mutex<HashMap<String, PathBuf>>> = OnceLock::new();
    let cache = CUBINS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache.lock().unwrap();
    if let Some(path) = cache.get(source) {
        return path.clone();
    }
    let path = {
        let arch = std::env::var("T4A_CUDA_ARCH").unwrap_or_else(|_| "sm_80".to_string());
        let out = std::env::temp_dir().join(format!(
            "t4a-cuda-kernels-{}-{}.cubin",
            std::process::id(),
            source.replace('/', "_")
        ));
        // A source named `tests/...` is a test-only translation unit (the random
        // number instantiations); it is compiled with `--fmad=false`, the option
        // the design requires of the random number templates.
        let (file, extra): (PathBuf, &[&str]) = match source.strip_prefix("tests/") {
            Some(rest) => (repo_root().join("tests").join(rest), &["--fmad=false"]),
            None => (repo_root().join(format!("cuda/src/{source}.cu")), &[]),
        };
        let status = Command::new("nvcc")
            .arg("-std=c++17")
            .arg("-cubin")
            .arg(format!("-arch={arch}"))
            .args(extra)
            .arg("-I")
            .arg(repo_root().join("cuda/include"))
            .arg("-o")
            .arg(&out)
            .arg(&file)
            .status()
            .expect("nvcc not found: the GPU tests need the CUDA toolkit");
        assert!(status.success(), "nvcc failed for {}", file.display());
        out
    };
    cache.insert(source.to_string(), path.clone());
    path
}

/// One CUDA context, stream and loaded module, owned by the test.
pub struct Session {
    device: sys::CUdevice,
    modules: Vec<sys::CUmodule>,
    /// The kernel names each module defines, index-aligned with `modules`.
    symbols: Vec<HashSet<String>>,
    stream: sys::CUstream,
}

/// The names of every function a loaded module defines (CUDA 12.4+ driver API).
///
/// `Session::function` resolves a name against these sets (`lookup::resolve`) and
/// then calls `cuModuleGetFunction` only on the module that defines it, so a
/// multi-module session raises no `CUDA_ERROR_NOT_FOUND` (t4a-cuda-kernels#55; see
/// `lookup.rs`).
fn module_symbols(module: sys::CUmodule) -> HashSet<String> {
    let mut count = 0u32;
    unsafe { sys::cuModuleGetFunctionCount(&mut count, module) }
        .result()
        .expect("cuModuleGetFunctionCount");
    let mut functions: Vec<sys::CUfunction> = vec![std::ptr::null_mut(); count as usize];
    unsafe { sys::cuModuleEnumerateFunctions(functions.as_mut_ptr(), count, module) }
        .result()
        .expect("cuModuleEnumerateFunctions");
    functions
        .into_iter()
        .map(|function| {
            let mut name = std::ptr::null();
            unsafe { sys::cuFuncGetName(&mut name, function) }
                .result()
                .expect("cuFuncGetName");
            // SAFETY: on success the driver wrote a NUL-terminated name owned by
            // the loaded module, which outlives this call.
            unsafe { lookup::driver_name(name) }
        })
        .collect()
}

impl Session {
    pub fn new(source: &str) -> Session {
        Session::with_modules(&[source])
    }

    /// One context and stream with several kernel modules loaded, so a
    /// multi-entry composition stays stream-ordered.
    pub fn with_modules(sources: &[&str]) -> Session {
        drv::init().expect("cuInit failed");
        let device = drv::device::get(0).expect("no usable CUDA device");
        let context =
            unsafe { drv::primary_ctx::retain(device) }.expect("cuDevicePrimaryCtxRetain");
        unsafe { drv::ctx::set_current(context) }.expect("cuCtxSetCurrent");
        let stream =
            drv::stream::create(drv::stream::StreamKind::NonBlocking).expect("cuStreamCreate");
        let modules: Vec<sys::CUmodule> = sources
            .iter()
            .map(|source| {
                let image = std::fs::read(cubin(source)).expect("cubin");
                unsafe { drv::module::load_data(image.as_ptr().cast()) }.expect("cuModuleLoadData")
            })
            .collect();
        let symbols = modules
            .iter()
            .map(|&module| module_symbols(module))
            .collect();
        Session {
            device,
            modules,
            symbols,
            stream,
        }
    }

    pub fn function(&self, name: &str) -> sys::CUfunction {
        let index = lookup::resolve(&self.symbols, name);
        let symbol = CString::new(name).unwrap();
        unsafe { drv::module::get_function(self.modules[index], symbol) }
            .expect("cuModuleGetFunction")
    }

    pub fn stream(&self) -> sys::CUstream {
        self.stream
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { drv::stream::synchronize(self.stream) }.unwrap();
        for module in self.modules.drain(..) {
            unsafe { drv::module::unload(module) }.unwrap();
        }
        unsafe { drv::stream::destroy(self.stream) }.unwrap();
        unsafe { drv::primary_ctx::release(self.device) }.unwrap();
    }
}

/// Device allocation owned by the test; freed on drop.
pub struct Buf {
    ptr: sys::CUdeviceptr,
    bytes: usize,
}

impl Buf {
    /// Device address, for a launch argument that carries a pointer.
    pub fn as_ptr(&self) -> *const i64 {
        self.ptr as usize as *const i64
    }

    fn allocate(bytes: usize) -> Buf {
        let bytes = bytes.max(1);
        let ptr = unsafe { drv::malloc_sync(bytes) }.expect("cuMemAlloc");
        Buf { ptr, bytes }
    }
}

// Every transfer goes through the session's own non-blocking stream. A blocking
// default-stream memset/memcpy would not be ordered against that stream, and a
// concurrent transfer can then overwrite what the kernel wrote.
pub fn written(session: &Session, bytes: &[u8]) -> Buf {
    let buf = Buf::allocate(bytes.len());
    write(session, &buf, bytes);
    buf
}

pub fn write(session: &Session, buf: &Buf, bytes: &[u8]) {
    assert!(bytes.len() <= buf.bytes);
    unsafe { drv::memcpy_htod_async(buf.ptr, bytes, session.stream()) }.expect("cuMemcpyHtoDAsync");
    sync(session);
}

pub fn read_bytes(session: &Session, buf: &Buf) -> Vec<u8> {
    read_prefix(session, buf, buf.bytes)
}

pub fn read_prefix(session: &Session, buf: &Buf, bytes: usize) -> Vec<u8> {
    assert!(bytes <= buf.bytes);
    let mut host = vec![0u8; bytes];
    unsafe { drv::memcpy_dtoh_async(&mut host, buf.ptr, session.stream()) }
        .expect("cuMemcpyDtoHAsync");
    sync(session);
    host
}

fn sync(session: &Session) {
    unsafe { drv::stream::synchronize(session.stream()) }.expect("cuStreamSynchronize");
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { drv::free_sync(self.ptr) }.unwrap();
    }
}

pub fn as_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: `T: Copy` has no padding-free guarantee, but these tests build the
    // byte image from plain scalars and repr(C) pairs only.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

pub fn from_bytes<T: Copy>(bytes: &[u8]) -> Vec<T> {
    let element = std::mem::size_of::<T>();
    assert_eq!(bytes.len() % element, 0);
    let count = bytes.len() / element;
    // Copy into an aligned `Vec<T>` rather than reinterpreting the byte slice,
    // whose alignment is only 1. Every type used here is a plain scalar or a
    // repr(C) pair of scalars, so any bit pattern is a valid value.
    let mut values: Vec<T> = Vec::with_capacity(count);
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            values.as_mut_ptr().cast::<u8>(),
            bytes.len(),
        );
        values.set_len(count);
    }
    values
}

pub fn upload<T: Copy>(session: &Session, values: &[T]) -> Buf {
    written(session, as_bytes(values))
}

pub fn download<T: Copy>(session: &Session, buf: &Buf, count: usize) -> Vec<T> {
    from_bytes(&read_prefix(session, buf, count * std::mem::size_of::<T>()))
}

/// Bytes of the inline launch-argument buffer in a [`Slot`]. The driver copies
/// `size_of::<T>()` bytes for argument `i` from the pointer handed to
/// `cuLaunchKernel`, and 384 covers every by-value ABI-17 argument except the
/// three that outgrew it (`CLayout` 416 B, `CScatterPlan` 624 B,
/// `CGatherPlan` 824 B); those get their own storage instead of widening every
/// slot (see [`Slot::store`]).
const SLOT_BYTES: usize = 384;

/// One 16-byte chunk of per-argument storage, so a heap buffer keeps the
/// alignment the inline slab has.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Chunk([u8; 16]);

/// A 16-byte-aligned launch-argument slot. By-value arguments that fit the
/// 384-byte inline buffer live in it; a larger one (ABI 17's `CLayout`,
/// `CScatterPlan` and `CGatherPlan`) gets `size_of::<T>()` bytes allocated for
/// that argument alone.
#[repr(C, align(16))]
pub struct Slot {
    inline: [u8; SLOT_BYTES],
    large: Option<Vec<Chunk>>,
}

// The per-argument buffer only exists for the arguments that outgrew the inline
// slab; `CGatherPlan` is the one that brought it here (824 B at ABI 17).
const _: () = assert!(
    std::mem::size_of::<CGatherPlan>() > SLOT_BYTES,
    "CGatherPlan now fits the inline slab: Slot::store's per-argument buffer is unused"
);

impl Slot {
    fn store<T: Copy>(value: &T) -> Slot {
        assert!(std::mem::align_of::<T>() <= 16);
        Slot::bytes(as_bytes(std::slice::from_ref(value)))
    }

    /// Argument bytes for `cuLaunchKernel`'s `kernelParams`: the inline buffer,
    /// or this argument's own buffer when it did not fit.
    fn as_mut_ptr(&mut self) -> *mut c_void {
        match &mut self.large {
            Some(chunks) => chunks.as_mut_ptr().cast::<u8>().cast::<c_void>(),
            None => self.inline.as_mut_ptr().cast::<c_void>(),
        }
    }

    pub fn i32(value: i32) -> Slot {
        Slot::store(&value)
    }

    /// A by-value argument given as its exact bytes (an emitted struct such as the
    /// fused entry's `t4a_fused_layout`, which has no Rust mirror type). The
    /// storage is 16-byte aligned, which covers every emitted struct's alignment.
    pub fn bytes(bytes: &[u8]) -> Slot {
        if bytes.len() <= SLOT_BYTES {
            let mut slot = Slot {
                inline: [0u8; SLOT_BYTES],
                large: None,
            };
            slot.inline[..bytes.len()].copy_from_slice(bytes);
            return slot;
        }
        let mut chunks = vec![Chunk([0u8; 16]); bytes.len().div_ceil(16)];
        for (index, byte) in bytes.iter().enumerate() {
            chunks[index / 16].0[index % 16] = *byte;
        }
        Slot {
            inline: [0u8; SLOT_BYTES],
            large: Some(chunks),
        }
    }

    pub fn i64(value: i64) -> Slot {
        Slot::store(&value)
    }

    pub fn layout(value: &CLayout) -> Slot {
        Slot::store(value)
    }

    pub fn config(value: &CTransposeConfig) -> Slot {
        Slot::store(value)
    }

    pub fn layout_any(value: &CLayoutAny) -> Slot {
        Slot::store(value)
    }

    pub fn axis_values_any(value: &CAxisValuesAny) -> Slot {
        Slot::store(value)
    }

    pub fn gather_plan_any(value: &CGatherPlanAny) -> Slot {
        Slot::store(value)
    }

    pub fn scatter_plan_any(value: &CScatterPlanAny) -> Slot {
        Slot::store(value)
    }

    pub fn axis_values(value: &CAxisValues) -> Slot {
        Slot::store(value)
    }

    pub fn gather_plan(value: &CGatherPlan) -> Slot {
        Slot::store(value)
    }

    pub fn scatter_plan(value: &CScatterPlan) -> Slot {
        Slot::store(value)
    }

    pub fn mask_map(value: &CMaskMap) -> Slot {
        Slot::store(value)
    }

    pub fn null_ptr() -> Slot {
        Slot::store(&0u64)
    }

    pub fn f64(value: f64) -> Slot {
        Slot::store(&value)
    }

    pub fn ptr(value: &Buf) -> Slot {
        Slot::store(&value.ptr)
    }

    /// Device pointer advanced by `bytes`, for subspan alignment tests.
    pub fn ptr_offset(value: &Buf, bytes: usize) -> Slot {
        assert!(bytes < value.bytes);
        Slot::store(&(value.ptr + bytes as u64))
    }
}

/// Enqueue a launch without waiting, so a multi-pass operation can be submitted
/// as one stream-ordered unit. A validated empty plan is skipped, matching the
/// ABI contract, and counts as zero physical launches.
pub fn launch_async(
    function: sys::CUfunction,
    plan: &Launch,
    stream: sys::CUstream,
    slots: &mut [Slot],
) {
    if plan.is_empty() {
        return;
    }
    let mut params: Vec<*mut c_void> = slots.iter_mut().map(|slot| slot.as_mut_ptr()).collect();
    let grid = (plan.grid[0], plan.grid[1], plan.grid[2]);
    let block = (plan.block[0], plan.block[1], plan.block[2]);
    unsafe {
        drv::launch_kernel(
            function,
            grid,
            block,
            plan.shared_bytes,
            stream,
            &mut params,
        )
    }
    .expect("cuLaunchKernel");
    LAUNCHES.with(|count| count.set(count.get() + 1));
}

/// Launch and wait.
pub fn launch(function: sys::CUfunction, plan: &Launch, stream: sys::CUstream, slots: &mut [Slot]) {
    launch_async(function, plan, stream, slots);
    pub_sync(stream);
}

/// Wait for the stream's submitted work.
pub fn pub_sync(stream: sys::CUstream) {
    unsafe { drv::stream::synchronize(stream) }.expect("cuStreamSynchronize");
}
