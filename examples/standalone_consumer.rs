//! Standalone external consumer of `t4a-cuda-kernels`.
//!
//! Demonstrates using `t4a-cuda-kernels` strictly through its public API,
//! outside `tenferro`, `t4a-cuda-runtime`, CubeCL, CubeK, and internal test
//! harnesses:
//!
//! - Default (host-only, no CUDA toolkit or GPU required):
//!   ```bash
//!   cargo run --example standalone_consumer
//!   ```
//!   Validates layouts and launch geometry across every ported operation family,
//!   composes NVRTC translation units from `t4a_cuda_kernels::source`, emits a
//!   fused CUDA kernel with its canonical `ArtifactKey`, and verifies Metal
//!   planning.
//!
//! - CUDA execution mode (plain `cudarc` driver + NVRTC on a caller-owned
//!   context, non-blocking stream, device buffers, and module cache):
//!   ```bash
//!   cargo run --features gpu-tests --example standalone_consumer
//!   ```
//!   Compiles the crate's CUDA sources and emitted fusion kernel with NVRTC,
//!   launches representative kernels across ported families, and checks every
//!   output against host CPU references.

use t4a_cuda_kernels::{
    artifact_key, emit_fusion, metal, plan_binary, plan_broadcast_in_dim, plan_clamp,
    plan_combined_strided, plan_compare, plan_concatenate_copy, plan_convert, plan_copy_exact,
    plan_elementwise, plan_extract_diagonal, plan_fill_zero, plan_fused, plan_gather,
    plan_materialize_strided, plan_matrix_adjoint, plan_norm_forward, plan_pad, plan_qr_phase,
    plan_reduction, plan_scatter_add, plan_select, plan_slice, plan_softmax_forward,
    plan_strided_binary, plan_tiled_transpose, plan_tril, plan_unary, plan_validate_float_indices,
    reduction_partials_layout, source, BinaryOp, DType, Entry, FusionInstruction, FusionOp,
    FusionOperand, FusionPlan, GatherPlan, Layout, NormFlags, ReduceOp, ReductionPlan, RowShape,
    ScalarSide, ScatterPlan, SoftmaxFlags, StridedBinaryOp, StridedOp, TransposeConfig, UnaryOp,
    ABI_REVISION, PLANE_BLOCK,
};

fn build_fusion_plan() -> FusionPlan {
    // y[i] = exp(a[i] * b[i] + c[i])
    FusionPlan {
        dtype: DType::F32,
        inputs: 3,
        instructions: vec![
            FusionInstruction {
                op: FusionOp::Mul,
                operands: vec![FusionOperand::Input(0), FusionOperand::Input(1)],
            },
            FusionInstruction {
                op: FusionOp::Add,
                operands: vec![FusionOperand::Value(0), FusionOperand::Input(2)],
            },
            FusionInstruction {
                op: FusionOp::Exp,
                operands: vec![FusionOperand::Value(1)],
            },
        ],
        outputs: vec![FusionOperand::Value(2)],
    }
}

/// Host-only consumer flow: requires no CUDA toolkit and touches no GPU.
fn run_host_workflow() {
    // 1. Source manifest & composition: every exported CUDA Entry resolves to a module.
    for entry in Entry::ALL {
        let module = source::module_of(entry)
            .unwrap_or_else(|| panic!("no CUDA module found for {}", entry.name()));
        assert!(!module.source.is_empty());
    }
    let composed_movement =
        source::compose(source::module_of(Entry::MaterializeStrided).expect("movement module"));
    assert!(composed_movement.contains("T4A_CUDA_ABI_REVISION"));
    assert!(!composed_movement.contains(source::INCLUDE_LINE));

    // 2. Host launch/workspace planning across every ported family.
    let mut planned_launches = 0usize;

    let l_fill = plan_fill_zero(DType::F32, 64).expect("plan_fill_zero");
    assert!(!l_fill.is_empty());
    planned_launches += 1;

    let l_copy = plan_copy_exact(DType::F32, 64).expect("plan_copy_exact");
    assert!(!l_copy.is_empty());
    planned_launches += 1;

    // Reversed-layout materialization (replaces baseline `reverse_kernel`).
    let rev_src = Layout::new(&[8], &[-1], 7).expect("reversed layout");
    let l_rev = plan_materialize_strided(DType::F32, &rev_src, 8).expect("plan_materialize");
    assert!(!l_rev.is_empty());
    planned_launches += 1;

    let l_tr = plan_tiled_transpose(DType::F32, TransposeConfig::DEFAULT, 0, 12, 3, 4, 1, 12, 12)
        .expect("plan_tiled_transpose");
    assert!(!l_tr.is_empty());
    planned_launches += 1;

    let bcast_out = Layout::compact(&[2, 4]).expect("bcast_out");
    let bcast_in = Layout::compact(&[4]).expect("bcast_in");
    let l_bcast = plan_broadcast_in_dim(DType::F32, &bcast_out, 8, &bcast_in, 4, &[1])
        .expect("plan_broadcast_in_dim");
    assert!(!l_bcast.is_empty());
    planned_launches += 1;

    let cat_out = Layout::compact(&[6]).expect("cat_out");
    let cat_in = Layout::compact(&[3]).expect("cat_in");
    let l_cat = plan_concatenate_copy(DType::F32, &cat_out, 6, &cat_in, 3, 0, 3)
        .expect("plan_concatenate_copy");
    assert!(!l_cat.is_empty());
    planned_launches += 1;

    let _ = plan_elementwise(Entry::Add, DType::F32, 64).expect("plan_add");
    let _ = plan_elementwise(Entry::Mul, DType::F32, 64).expect("plan_mul");
    let _ = plan_elementwise(Entry::Div, DType::F32, 64).expect("plan_div");
    let _ = plan_unary(UnaryOp::Exp, DType::F32, DType::F32, 64).expect("plan_unary");
    let _ = plan_binary(BinaryOp::Max, DType::F32, ScalarSide::Both, 64).expect("plan_binary_max");
    let _ = plan_binary(BinaryOp::Mul, DType::F32, ScalarSide::Right, 64).expect("plan_scale");
    let _ = plan_binary(BinaryOp::DivComplex, DType::C32, ScalarSide::Both, 16)
        .expect("plan_div_complex");
    let _ = plan_compare(DType::F32, 64).expect("plan_compare");
    let _ = plan_select(DType::F32, 64).expect("plan_select");
    let _ = plan_clamp(DType::F32, 64).expect("plan_clamp");
    planned_launches += 10;

    let mat = Layout::compact(&[4, 4]).expect("4x4");
    let _ = plan_combined_strided(StridedOp::Axpby, DType::F32, &mat, 16, &mat, 16, &mat, 16)
        .expect("plan_combined_strided");
    let _ = plan_strided_binary(
        StridedBinaryOp::Add,
        DType::F32,
        &mat,
        16,
        &mat,
        16,
        &mat,
        16,
    )
    .expect("plan_strided_binary");
    planned_launches += 2;

    let diag_out = Layout::compact(&[4]).expect("diag_out");
    let _ = plan_extract_diagonal(DType::F32, &mat, 16, &diag_out, 4, 0, 1)
        .expect("plan_extract_diagonal");
    let _ = plan_tril(DType::F32, 4, 4, 16).expect("plan_tril");
    let slice_out = Layout::compact(&[2, 2]).expect("slice_out");
    let _ = plan_slice(DType::F32, &slice_out, 4, &mat, 16, &[1, 1], &[1, 1]).expect("plan_slice");
    let pad_out = Layout::compact(&[6, 6]).expect("pad_out");
    let _ = plan_pad(
        DType::F32,
        &pad_out,
        36,
        &mat,
        16,
        &[1, 1],
        &[1, 1],
        &[0, 0],
    )
    .expect("plan_pad");
    let _ = plan_validate_float_indices(DType::F32, 64).expect("plan_validate_float_indices");
    planned_launches += 5;

    // Two-pass split reduction planning with caller-sized partials workspace.
    let red_in = Layout::compact(&[4096]).expect("red_in");
    let red_out = Layout::compact(&[1]).expect("red_out");
    let red_plan = plan_reduction(
        DType::F32,
        ReduceOp::Sum,
        &red_out,
        1,
        &red_in,
        4096,
        0,
        PLANE_BLOCK,
    )
    .expect("plan_reduction");
    match red_plan {
        ReductionPlan::Split { split, .. } => {
            let partials = reduction_partials_layout(&red_in, 0, split.splits)
                .expect("reduction_partials_layout");
            assert_eq!(partials.element_count().unwrap(), split.splits);
        }
        ReductionPlan::Direct { .. } => panic!("expected split reduction for length 4096"),
    }
    planned_launches += 2;

    // Gather & additive scatter.
    let gather_out = Layout::compact(&[3]).expect("gather_out");
    let gather_in = Layout::compact(&[8]).expect("gather_in");
    let gather_idx = Layout::compact(&[3]).expect("gather_idx");
    let gather_plan = GatherPlan {
        window_dims: vec![],
        offset_dims: vec![],
        start_index_map: vec![0],
        slice_sizes: vec![1],
        index_vector_dim: 1,
    };
    let _ = plan_gather(
        DType::F32,
        DType::I32,
        &gather_out,
        3,
        &gather_in,
        8,
        &gather_idx,
        3,
        &gather_plan,
    )
    .expect("plan_gather");
    let scatter_plan = ScatterPlan {
        window_dims: vec![],
        update_window_dims: vec![],
        scatter_dims: vec![0],
        index_vector_dim: 1,
    };
    let _ = plan_scatter_add(
        DType::F32,
        DType::I32,
        &gather_in,
        8,
        &gather_idx,
        3,
        &gather_out,
        3,
        &scatter_plan,
    )
    .expect("plan_scatter_add");
    planned_launches += 2;

    // Convert, linalg aux, and revision-18 row families.
    let _ = plan_convert(DType::F64, DType::F32, 16).expect("plan_convert");
    let _ = plan_matrix_adjoint(DType::F32, &mat, 16, &mat, 16).expect("plan_matrix_adjoint");
    let _ = plan_qr_phase(DType::F32, &diag_out, 4, &mat, 16).expect("plan_qr_phase");
    let row_shape = RowShape {
        inner: 1,
        axis_len: 128,
        outer: 4,
    };
    let _ = plan_softmax_forward(DType::F32, SoftmaxFlags::default(), row_shape)
        .expect("plan_softmax_forward");
    let _ = plan_norm_forward(
        DType::F32,
        NormFlags {
            center: true,
            ..NormFlags::default()
        },
        row_shape,
    )
    .expect("plan_norm_forward");
    planned_launches += 5;

    // 3. Fused-expression source emission and artifact-key invariance across runtime lengths.
    let fusion_plan = build_fusion_plan();
    let emitted = emit_fusion(&fusion_plan).expect("emit_fusion");
    let key_a = artifact_key(
        &emitted,
        "--std=c++17",
        "nvrtc|ptx|sm_80",
        "nvrtc-host-check",
    );
    let key_b = artifact_key(
        &emitted,
        "--std=c++17",
        "nvrtc|ptx|sm_80",
        "nvrtc-host-check",
    );
    assert_eq!(key_a, key_b);
    let _ = plan_fused(64).expect("plan_fused(64)");
    let _ = plan_fused(513).expect("plan_fused(513)");
    planned_launches += 2;

    // 4. Metal source composition and planning (host-only, no Metal device needed).
    let metal_plan = metal::plan_elementwise(Entry::Add, DType::F32, 1024).expect("metal add");
    assert_eq!(metal_plan.bytes, 4096);
    let metal_src = metal::source::compose(
        metal::source::module_of(Entry::Add).expect("metal elementwise module"),
    );
    assert!(metal_src.contains("t4a_metal_add"));

    println!(
        "host workflow ok: CUDA ABI rev {}, {} CUDA entries ({} modules), {} Metal entries, {} launches planned, fused entry `{}` emitted ({} bytes)",
        ABI_REVISION,
        Entry::ALL.len(),
        source::MODULES.len(),
        metal::SYMBOLS.len(),
        planned_launches,
        emitted.manifest().entry,
        emitted.source().len(),
    );
}

#[cfg(feature = "gpu-tests")]
mod cuda_demo {
    use std::collections::HashMap;
    use std::ffi::{c_void, CString};

    use cudarc::driver::result as drv;
    use cudarc::driver::sys;
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

    use t4a_cuda_kernels::{
        artifact_key, emit_fusion, plan_binary, plan_broadcast_in_dim, plan_clamp,
        plan_combined_strided, plan_compare, plan_concatenate_copy, plan_convert, plan_copy_exact,
        plan_elementwise, plan_extract_diagonal, plan_fill_zero, plan_fused, plan_gather,
        plan_materialize_strided, plan_matrix_adjoint, plan_pad, plan_qr_phase, plan_reduction,
        plan_scatter_add, plan_select, plan_slice, plan_tiled_transpose, plan_tril, plan_unary,
        reduction_partials_layout, source, ArtifactKey, BinaryOp, CAxisValues, CGatherPlan,
        CLayout, CScatterPlan, CTransposeConfig, CompareOp, DType, Entry, GatherPlan, Layout,
        ReduceOp, ReduceStrategy, ReductionPlan, ScalarSide, ScatterPlan, StridedOp,
        TransposeConfig, UnaryOp, PLANE_BLOCK,
    };

    use super::build_fusion_plan;

    /// Raw CUDA kernel argument slot (by-value POD or device pointer).
    enum Arg {
        Ptr(sys::CUdeviceptr),
        I32(i32),
        I64(i64),
        Layout(CLayout),
        AxisValues(CAxisValues),
        GatherPlan(CGatherPlan),
        ScatterPlan(CScatterPlan),
        TransposeConfig(CTransposeConfig),
    }

    impl Arg {
        fn as_mut_ptr(&mut self) -> *mut c_void {
            match self {
                Arg::Ptr(v) => std::ptr::from_mut(v).cast(),
                Arg::I32(v) => std::ptr::from_mut(v).cast(),
                Arg::I64(v) => std::ptr::from_mut(v).cast(),
                Arg::Layout(v) => std::ptr::from_mut(v).cast(),
                Arg::AxisValues(v) => std::ptr::from_mut(v).cast(),
                Arg::GatherPlan(v) => std::ptr::from_mut(v).cast(),
                Arg::ScatterPlan(v) => std::ptr::from_mut(v).cast(),
                Arg::TransposeConfig(v) => std::ptr::from_mut(v).cast(),
            }
        }
    }

    /// Caller-owned device buffer freed on drop.
    struct DevBuf {
        ptr: sys::CUdeviceptr,
        bytes: usize,
    }

    impl DevBuf {
        fn alloc(bytes: usize) -> Self {
            let ptr = unsafe { drv::malloc_sync(bytes.max(1)) }.expect("cuMemAlloc");
            Self { ptr, bytes }
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            unsafe { drv::free_sync(self.ptr) }.expect("cuMemFree");
        }
    }

    /// Independent external CUDA consumer: owns its context, non-blocking stream,
    /// NVRTC module cache, and launch counters. Zero dependency on `t4a-cuda-runtime`.
    struct Consumer {
        device: sys::CUdevice,
        stream: sys::CUstream,
        arch: String,
        nvrtc_version: String,
        static_modules: HashMap<&'static str, sys::CUmodule>,
        fusion_modules: HashMap<ArtifactKey, (sys::CUmodule, sys::CUfunction)>,
        nvrtc_compiles: usize,
        physical_launches: usize,
    }

    impl Consumer {
        fn new() -> Self {
            drv::init().expect("cuInit failed (CUDA driver required)");
            let device = drv::device::get(0).expect("no usable CUDA device");
            let ctx =
                unsafe { drv::primary_ctx::retain(device) }.expect("cuDevicePrimaryCtxRetain");
            unsafe { drv::ctx::set_current(ctx) }.expect("cuCtxSetCurrent");
            let stream =
                drv::stream::create(drv::stream::StreamKind::NonBlocking).expect("cuStreamCreate");

            let arch = std::env::var("T4A_CUDA_ARCH").unwrap_or_else(|_| {
                let major = unsafe {
                    drv::device::get_attribute(
                        device,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    )
                }
                .expect("compute capability major");
                let minor = unsafe {
                    drv::device::get_attribute(
                        device,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    )
                }
                .expect("compute capability minor");
                format!("compute_{major}{minor}")
            });

            let (mut maj, mut min) = (0i32, 0i32);
            unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut maj, &mut min) }
                .result()
                .expect("nvrtcVersion");

            Self {
                device,
                stream,
                arch,
                nvrtc_version: format!("nvrtc {maj}.{min}"),
                static_modules: HashMap::new(),
                fusion_modules: HashMap::new(),
                nvrtc_compiles: 0,
                physical_launches: 0,
            }
        }

        fn compile_and_load(&mut self, text: &str) -> sys::CUmodule {
            self.nvrtc_compiles += 1;
            let opts = CompileOptions {
                options: vec![
                    "--std=c++17".to_string(),
                    format!("--gpu-architecture={}", self.arch),
                ],
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(text, opts)
                .unwrap_or_else(|err| panic!("NVRTC compile failed: {err:?}"));
            let bytes = ptx.as_bytes().expect("PTX bytes");
            unsafe { drv::module::load_data(bytes.as_ptr().cast()) }.expect("cuModuleLoadData")
        }

        fn function(&mut self, entry: Entry) -> sys::CUfunction {
            let module_desc = source::module_of(entry)
                .unwrap_or_else(|| panic!("no CUDA module for {}", entry.name()));
            let module = if let Some(&loaded) = self.static_modules.get(module_desc.name) {
                loaded
            } else {
                let text = source::compose(module_desc);
                let loaded = self.compile_and_load(&text);
                self.static_modules.insert(module_desc.name, loaded);
                loaded
            };
            let sym = CString::new(entry.name()).expect("symbol name");
            unsafe { drv::module::get_function(module, sym) }
                .unwrap_or_else(|err| panic!("cuModuleGetFunction({}): {err:?}", entry.name()))
        }

        fn prepare_fusion(&mut self, emitted: &t4a_cuda_kernels::EmittedFusion) -> sys::CUfunction {
            let options = format!("--std=c++17 --gpu-architecture={}", self.arch);
            let target = format!("nvrtc|ptx|{}", self.arch);
            let key = artifact_key(emitted, &options, &target, &self.nvrtc_version);
            if let Some(&(_, func)) = self.fusion_modules.get(&key) {
                return func;
            }
            let module = self.compile_and_load(emitted.source());
            let sym = CString::new(emitted.manifest().entry).expect("fusion entry");
            let func = unsafe { drv::module::get_function(module, sym) }
                .expect("cuModuleGetFunction(fusion)");
            self.fusion_modules.insert(key, (module, func));
            func
        }

        fn upload_slice<T>(&self, data: &[T]) -> DevBuf {
            let bytes = std::mem::size_of_val(data);
            let buf = DevBuf::alloc(bytes);
            if bytes > 0 {
                let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
                unsafe { drv::memcpy_htod_async(buf.ptr, raw, self.stream) }
                    .expect("cuMemcpyHtoDAsync");
            }
            buf
        }

        fn download_vec<T: Clone + Default>(&self, buf: &DevBuf, count: usize) -> Vec<T> {
            let mut out = vec![T::default(); count];
            let bytes = std::mem::size_of_val(out.as_slice());
            assert!(bytes <= buf.bytes);
            if bytes > 0 {
                let raw =
                    unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
                unsafe { drv::memcpy_dtoh_async(raw, buf.ptr, self.stream) }
                    .expect("cuMemcpyDtoHAsync");
            }
            unsafe { drv::stream::synchronize(self.stream) }.expect("cuStreamSynchronize");
            out
        }

        fn launch(
            &mut self,
            func: sys::CUfunction,
            plan: t4a_cuda_kernels::Launch,
            args: &mut [Arg],
        ) {
            if plan.is_empty() {
                return;
            }
            let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(Arg::as_mut_ptr).collect();
            unsafe {
                drv::launch_kernel(
                    func,
                    (plan.grid[0], plan.grid[1], plan.grid[2]),
                    (plan.block[0], plan.block[1], plan.block[2]),
                    plan.shared_bytes,
                    self.stream,
                    &mut ptrs,
                )
            }
            .expect("cuLaunchKernel");
            self.physical_launches += 1;
        }
    }

    impl Drop for Consumer {
        fn drop(&mut self) {
            let _ = unsafe { drv::stream::synchronize(self.stream) };
            for (_, module) in self.static_modules.drain() {
                let _ = unsafe { drv::module::unload(module) };
            }
            for (_, (module, _)) in self.fusion_modules.drain() {
                let _ = unsafe { drv::module::unload(module) };
            }
            let _ = unsafe { drv::stream::destroy(self.stream) };
            let _ = unsafe { drv::primary_ctx::release(self.device) };
        }
    }

    fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{label}[{i}]: got {a}, expected {e} (tol {tol})"
            );
        }
    }

    pub fn run_cuda_workflow() {
        let mut c = Consumer::new();

        // 1. Movement: fill_zero, copy_exact, reversed materialize_strided, tiled_transpose,
        //    broadcast_in_dim, concatenate_copy.
        {
            let buf = DevBuf::alloc(8 * 4);
            let func = c.function(Entry::FillZero);
            c.launch(
                func,
                plan_fill_zero(DType::F32, 8).unwrap(),
                &mut [Arg::Ptr(buf.ptr), Arg::I32(DType::F32.tag()), Arg::I64(8)],
            );
            assert_eq!(c.download_vec::<f32>(&buf, 8), vec![0.0; 8]);

            let src_host: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
            let d_src = c.upload_slice(&src_host);
            let d_dst = DevBuf::alloc(8 * 4);
            let func = c.function(Entry::CopyExact);
            c.launch(
                func,
                plan_copy_exact(DType::F32, 8).unwrap(),
                &mut [
                    Arg::Ptr(d_dst.ptr),
                    Arg::Ptr(d_src.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(8),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_dst, 8), src_host);

            // Reversed-layout materialization (replaces baseline `reverse_kernel`).
            let rev_layout = Layout::new(&[8], &[-1], 7).unwrap();
            let func = c.function(Entry::MaterializeStrided);
            c.launch(
                func,
                plan_materialize_strided(DType::F32, &rev_layout, 8).unwrap(),
                &mut [
                    Arg::Ptr(d_dst.ptr),
                    Arg::Ptr(d_src.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&rev_layout)),
                    Arg::I64(8),
                ],
            );
            let expected_rev: Vec<f32> = src_host.iter().rev().copied().collect();
            assert_eq!(c.download_vec::<f32>(&d_dst, 8), expected_rev);

            // Tiled transpose: M = 3 (dst_fast), N = 4 (src_fast).
            let tr_src: Vec<f32> = (0..12).map(|i| i as f32).collect();
            let d_tr_src = c.upload_slice(&tr_src);
            let d_tr_dst = DevBuf::alloc(12 * 4);
            let cfg = TransposeConfig::DEFAULT;
            let func = c.function(Entry::TiledTranspose);
            c.launch(
                func,
                plan_tiled_transpose(DType::F32, cfg, 0, 12, 3, 4, 1, 12, 12).unwrap(),
                &mut [
                    Arg::Ptr(d_tr_dst.ptr),
                    Arg::Ptr(d_tr_src.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(0),
                    Arg::I64(12),
                    Arg::I64(3),
                    Arg::I64(4),
                    Arg::TransposeConfig(CTransposeConfig::from(cfg)),
                ],
            );
            let mut expected_tr = vec![0.0f32; 12];
            for i in 0..3 {
                for j in 0..4 {
                    expected_tr[i + j * 3] = tr_src[i * 4 + j];
                }
            }
            assert_eq!(c.download_vec::<f32>(&d_tr_dst, 12), expected_tr);

            // Broadcast in dim: [4] -> [2, 4] along axis 1.
            let b_in_host = [10.0f32, 20.0, 30.0, 40.0];
            let d_b_in = c.upload_slice(&b_in_host);
            let d_b_out = DevBuf::alloc(8 * 4);
            let b_out_layout = Layout::compact(&[2, 4]).unwrap();
            let b_in_layout = Layout::compact(&[4]).unwrap();
            let dims = CAxisValues::new(&[1]).unwrap();
            let func = c.function(Entry::BroadcastInDim);
            c.launch(
                func,
                plan_broadcast_in_dim(DType::F32, &b_out_layout, 8, &b_in_layout, 4, &[1]).unwrap(),
                &mut [
                    Arg::Ptr(d_b_out.ptr),
                    Arg::Ptr(d_b_in.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&b_out_layout)),
                    Arg::Layout(CLayout::new(&b_in_layout)),
                    Arg::AxisValues(dims),
                    Arg::I64(8),
                ],
            );
            assert_eq!(
                c.download_vec::<f32>(&d_b_out, 8),
                vec![10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 40.0, 40.0]
            );

            // Concatenate copy: [1,2,3] ++ [4,5,6].
            let cat_a = c.upload_slice(&[1.0f32, 2.0, 3.0]);
            let cat_b = c.upload_slice(&[4.0f32, 5.0, 6.0]);
            let cat_out = DevBuf::alloc(6 * 4);
            let out_l = Layout::compact(&[6]).unwrap();
            let in_l = Layout::compact(&[3]).unwrap();
            let func = c.function(Entry::ConcatenateCopy);
            c.launch(
                func,
                plan_concatenate_copy(DType::F32, &out_l, 6, &in_l, 3, 0, 0).unwrap(),
                &mut [
                    Arg::Ptr(cat_out.ptr),
                    Arg::Ptr(cat_a.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&out_l)),
                    Arg::Layout(CLayout::new(&in_l)),
                    Arg::I32(0),
                    Arg::I64(0),
                    Arg::I64(3),
                ],
            );
            c.launch(
                func,
                plan_concatenate_copy(DType::F32, &out_l, 6, &in_l, 3, 0, 3).unwrap(),
                &mut [
                    Arg::Ptr(cat_out.ptr),
                    Arg::Ptr(cat_b.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&out_l)),
                    Arg::Layout(CLayout::new(&in_l)),
                    Arg::I32(0),
                    Arg::I64(3),
                    Arg::I64(3),
                ],
            );
            assert_eq!(
                c.download_vec::<f32>(&cat_out, 6),
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            );
        }

        // 2. Arithmetic & elementwise: add, mul, div, unary(Exp), binary(Max + scalar Mul),
        //    compare + select, clamp, combined_strided(Axpby).
        {
            let a_host = [1.0f32, 2.0, 3.0, 4.0];
            let b_host = [2.0f32, 1.0, 4.0, 2.0];
            let d_a = c.upload_slice(&a_host);
            let d_b = c.upload_slice(&b_host);
            let d_out = DevBuf::alloc(4 * 4);

            let func = c.function(Entry::Add);
            c.launch(
                func,
                plan_elementwise(Entry::Add, DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_b.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_out, 4), vec![3.0, 3.0, 7.0, 6.0]);

            let func = c.function(Entry::Unary);
            c.launch(
                func,
                plan_unary(UnaryOp::Exp, DType::F32, DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(UnaryOp::Exp.tag()),
                    Arg::I64(4),
                ],
            );
            let exp_ref: Vec<f32> = a_host.iter().map(|x| x.exp()).collect();
            assert_close_f32(&c.download_vec::<f32>(&d_out, 4), &exp_ref, 1e-5, "exp");

            let func = c.function(Entry::Binary);
            c.launch(
                func,
                plan_binary(BinaryOp::Max, DType::F32, ScalarSide::Both, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_b.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(BinaryOp::Max.tag()),
                    Arg::I32(ScalarSide::Both.tag()),
                    Arg::I64(4),
                    Arg::Ptr(0),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_out, 4), vec![2.0, 2.0, 4.0, 4.0]);

            // Compare (a > b) -> pred, then select(pred, a, b).
            let d_pred = DevBuf::alloc(4);
            let func_cmp = c.function(Entry::Compare);
            c.launch(
                func_cmp,
                plan_compare(DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_pred.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_b.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(CompareOp::Gt.tag()),
                    Arg::I64(4),
                ],
            );
            let func_sel = c.function(Entry::Select);
            c.launch(
                func_sel,
                plan_select(DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_pred.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_b.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_out, 4), vec![2.0, 2.0, 4.0, 4.0]);

            // Clamp to [1.5, 3.5].
            let d_lo = c.upload_slice(&[1.5f32; 4]);
            let d_hi = c.upload_slice(&[3.5f32; 4]);
            let func_clamp = c.function(Entry::Clamp);
            c.launch(
                func_clamp,
                plan_clamp(DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_lo.ptr),
                    Arg::Ptr(d_hi.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_out, 4), vec![1.5, 2.0, 3.0, 3.5]);

            // Combined strided Axpby: 2.0 * a + (-0.5) * b.
            let d_coeff = c.upload_slice(&[2.0f32, -0.5]);
            let vec_l = Layout::compact(&[4]).unwrap();
            let func_comb = c.function(Entry::CombinedStrided);
            c.launch(
                func_comb,
                plan_combined_strided(
                    StridedOp::Axpby,
                    DType::F32,
                    &vec_l,
                    4,
                    &vec_l,
                    4,
                    &vec_l,
                    4,
                )
                .unwrap(),
                &mut [
                    Arg::Ptr(d_out.ptr),
                    Arg::Ptr(d_a.ptr),
                    Arg::Ptr(d_b.ptr),
                    Arg::Ptr(d_coeff.ptr),
                    Arg::Layout(CLayout::new(&vec_l)),
                    Arg::Layout(CLayout::new(&vec_l)),
                    Arg::Layout(CLayout::new(&vec_l)),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(StridedOp::Axpby.tag()),
                    Arg::I64(4),
                ],
            );
            assert_close_f32(
                &c.download_vec::<f32>(&d_out, 4),
                &[1.0, 3.5, 4.0, 7.0],
                1e-6,
                "axpby",
            );
        }

        // 3. Diagonal & windowing: extract_diagonal, tril, slice, pad.
        {
            // Column-major 3x3 matrix: element (r, c) at r + 3 * c.
            let m_host: Vec<f32> = (1..=9).map(|x| x as f32).collect();
            let d_m = c.upload_slice(&m_host);
            let m_layout = Layout::compact(&[3, 3]).unwrap();
            let d_diag = DevBuf::alloc(3 * 4);
            let diag_layout = Layout::compact(&[3]).unwrap();
            let func = c.function(Entry::ExtractDiagonal);
            c.launch(
                func,
                plan_extract_diagonal(DType::F32, &m_layout, 9, &diag_layout, 3, 0, 1).unwrap(),
                &mut [
                    Arg::Ptr(d_diag.ptr),
                    Arg::Ptr(d_m.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&diag_layout)),
                    Arg::Layout(CLayout::new(&m_layout)),
                    Arg::I32(0),
                    Arg::I32(1),
                    Arg::I64(3),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_diag, 3), vec![1.0, 5.0, 9.0]);

            let d_tril = DevBuf::alloc(9 * 4);
            let func = c.function(Entry::Tril);
            c.launch(
                func,
                plan_tril(DType::F32, 3, 3, 9).unwrap(),
                &mut [
                    Arg::Ptr(d_tril.ptr),
                    Arg::Ptr(d_m.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(0),
                    Arg::I64(3),
                    Arg::I64(3),
                    Arg::I64(9),
                ],
            );
            assert_eq!(
                c.download_vec::<f32>(&d_tril, 9),
                vec![1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0]
            );

            // Slice rows 1..3, cols 0..2 from 3x3.
            let s_out = DevBuf::alloc(4 * 4);
            let s_layout = Layout::compact(&[2, 2]).unwrap();
            let func = c.function(Entry::Slice);
            c.launch(
                func,
                plan_slice(DType::F32, &s_layout, 4, &m_layout, 9, &[1, 0], &[1, 1]).unwrap(),
                &mut [
                    Arg::Ptr(s_out.ptr),
                    Arg::Ptr(d_m.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&s_layout)),
                    Arg::Layout(CLayout::new(&m_layout)),
                    Arg::AxisValues(CAxisValues::new(&[1, 0]).unwrap()),
                    Arg::AxisValues(CAxisValues::new(&[1, 1]).unwrap()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&s_out, 4), vec![2.0, 3.0, 5.0, 6.0]);

            // Pad 1D [1, 2] with edge_low=1, edge_high=1, interior=0 -> [0, 1, 2, 0].
            let p_in = c.upload_slice(&[1.0f32, 2.0]);
            let p_out = DevBuf::alloc(4 * 4);
            let p_in_l = Layout::compact(&[2]).unwrap();
            let p_out_l = Layout::compact(&[4]).unwrap();
            let func = c.function(Entry::Pad);
            c.launch(
                func,
                plan_pad(DType::F32, &p_out_l, 4, &p_in_l, 2, &[1], &[1], &[0]).unwrap(),
                &mut [
                    Arg::Ptr(p_out.ptr),
                    Arg::Ptr(p_in.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&p_out_l)),
                    Arg::Layout(CLayout::new(&p_in_l)),
                    Arg::AxisValues(CAxisValues::new(&[1]).unwrap()),
                    Arg::AxisValues(CAxisValues::new(&[1]).unwrap()),
                    Arg::AxisValues(CAxisValues::new(&[0]).unwrap()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&p_out, 4), vec![0.0, 1.0, 2.0, 0.0]);
        }

        // 4. Two-pass split reduction with caller-supplied partials workspace.
        {
            let n = 4096usize;
            let host: Vec<f32> = (0..n).map(|i| ((i % 7) as f32) * 0.25).collect();
            let expected: f32 = host.iter().sum();
            let d_in = c.upload_slice(&host);
            let d_out = DevBuf::alloc(4);
            let in_l = Layout::compact(&[n as i64]).unwrap();
            let out_l = Layout::compact(&[1]).unwrap();
            let plan = plan_reduction(
                DType::F32,
                ReduceOp::Sum,
                &out_l,
                1,
                &in_l,
                n as i64,
                0,
                PLANE_BLOCK,
            )
            .unwrap();
            match plan {
                ReductionPlan::Split {
                    split,
                    pass1,
                    combine_strategy,
                    combine_op,
                    pass2,
                } => {
                    let partials_w = reduction_partials_layout(&in_l, 0, split.splits).unwrap();
                    let partials_c = CLayout::from_wide(&partials_w).unwrap();
                    let d_partials = DevBuf::alloc((split.splits as usize) * 4);
                    let f_p1 = c.function(Entry::ReducePartials);
                    c.launch(
                        f_p1,
                        pass1,
                        &mut [
                            Arg::Ptr(d_partials.ptr),
                            Arg::Ptr(d_in.ptr),
                            Arg::I32(DType::F32.tag()),
                            Arg::I32(ReduceOp::Sum.tag()),
                            Arg::Layout(partials_c),
                            Arg::Layout(CLayout::new(&in_l)),
                            Arg::I32(0),
                            Arg::I64(1),
                            Arg::I64(split.splits),
                            Arg::I64(split.chunk_len),
                        ],
                    );
                    let f_p2 = c.function(Entry::Reduce);
                    c.launch(
                        f_p2,
                        pass2,
                        &mut [
                            Arg::Ptr(d_out.ptr),
                            Arg::Ptr(d_partials.ptr),
                            Arg::I32(DType::F32.tag()),
                            Arg::I32(combine_op.tag()),
                            Arg::I32(combine_strategy.tag()),
                            Arg::Layout(CLayout::new(&out_l)),
                            Arg::Layout(partials_c),
                            Arg::I32(0),
                            Arg::I64(1),
                        ],
                    );
                }
                ReductionPlan::Direct { strategy, launch } => {
                    let f = c.function(Entry::Reduce);
                    let strat_tag = match strategy {
                        ReduceStrategy::Unit => ReduceStrategy::Unit.tag(),
                        ReduceStrategy::Plane => ReduceStrategy::Plane.tag(),
                    };
                    c.launch(
                        f,
                        launch,
                        &mut [
                            Arg::Ptr(d_out.ptr),
                            Arg::Ptr(d_in.ptr),
                            Arg::I32(DType::F32.tag()),
                            Arg::I32(ReduceOp::Sum.tag()),
                            Arg::I32(strat_tag),
                            Arg::Layout(CLayout::new(&out_l)),
                            Arg::Layout(CLayout::new(&in_l)),
                            Arg::I32(0),
                            Arg::I64(1),
                        ],
                    );
                }
            }
            assert_close_f32(
                &c.download_vec::<f32>(&d_out, 1),
                &[expected],
                1e-3,
                "reduce",
            );
        }

        // 5. Gather and two-launch additive scatter (copy_exact + scatter_add with collisions).
        {
            let operand = [10.0f32, 20.0, 30.0, 40.0];
            let indices = [3i32, 1, 1];
            let updates = [1.5f32, 2.0, 3.0];
            let d_op = c.upload_slice(&operand);
            let d_idx = c.upload_slice(&indices);
            let d_upd = c.upload_slice(&updates);
            let d_gathered = DevBuf::alloc(3 * 4);
            let op_l = Layout::compact(&[4]).unwrap();
            let idx_l = Layout::compact(&[3]).unwrap();

            let g_plan = GatherPlan {
                window_dims: vec![],
                offset_dims: vec![],
                start_index_map: vec![0],
                slice_sizes: vec![1],
                index_vector_dim: 1,
            };
            let f_g = c.function(Entry::Gather);
            let (gather_launch, gather_len) = plan_gather(
                DType::F32,
                DType::I32,
                &idx_l,
                3,
                &op_l,
                4,
                &idx_l,
                3,
                &g_plan,
            )
            .unwrap();
            c.launch(
                f_g,
                gather_launch,
                &mut [
                    Arg::Ptr(d_gathered.ptr),
                    Arg::Ptr(d_op.ptr),
                    Arg::Ptr(d_idx.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(DType::I32.tag()),
                    Arg::Layout(CLayout::new(&idx_l)),
                    Arg::Layout(CLayout::new(&op_l)),
                    Arg::Layout(CLayout::new(&idx_l)),
                    Arg::GatherPlan(CGatherPlan::new(&g_plan, 1).unwrap()),
                    Arg::I64(gather_len),
                ],
            );
            assert_eq!(
                c.download_vec::<f32>(&d_gathered, 3),
                vec![40.0, 20.0, 20.0]
            );

            // Two-launch scatter: copy operand to destination, then scatter_add updates.
            let d_scat = DevBuf::alloc(4 * 4);
            let f_cp = c.function(Entry::CopyExact);
            c.launch(
                f_cp,
                plan_copy_exact(DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_scat.ptr),
                    Arg::Ptr(d_op.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(4),
                ],
            );
            let s_plan = ScatterPlan {
                window_dims: vec![],
                update_window_dims: vec![],
                scatter_dims: vec![0],
                index_vector_dim: 1,
            };
            let f_s = c.function(Entry::ScatterAdd);
            c.launch(
                f_s,
                plan_scatter_add(
                    DType::F32,
                    DType::I32,
                    &op_l,
                    4,
                    &idx_l,
                    3,
                    &idx_l,
                    3,
                    &s_plan,
                )
                .unwrap(),
                &mut [
                    Arg::Ptr(d_scat.ptr),
                    Arg::Ptr(d_idx.ptr),
                    Arg::Ptr(d_upd.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::I32(DType::I32.tag()),
                    Arg::Layout(CLayout::new(&op_l)),
                    Arg::Layout(CLayout::new(&idx_l)),
                    Arg::Layout(CLayout::new(&idx_l)),
                    Arg::ScatterPlan(CScatterPlan::new(1, 1, &s_plan).unwrap()),
                    Arg::I64(3),
                ],
            );
            assert_close_f32(
                &c.download_vec::<f32>(&d_scat, 4),
                &[10.0, 25.0, 30.0, 41.5],
                1e-6,
                "scatter_add",
            );
        }

        // 6. Dtype conversion (F32 -> F64) and linalg aux (matrix_adjoint, qr_phase).
        {
            let d_f32 = c.upload_slice(&[1.5f32, -2.25, 0.0, 4.0]);
            let d_f64 = DevBuf::alloc(4 * 8);
            let f_cvt = c.function(Entry::Convert);
            c.launch(
                f_cvt,
                plan_convert(DType::F64, DType::F32, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_f64.ptr),
                    Arg::Ptr(d_f32.ptr),
                    Arg::I32(DType::F64.tag()),
                    Arg::I32(DType::F32.tag()),
                    Arg::I64(4),
                ],
            );
            assert_eq!(c.download_vec::<f64>(&d_f64, 4), vec![1.5, -2.25, 0.0, 4.0]);

            // Matrix adjoint of 2x3 column-major matrix -> 3x2.
            let mat = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let d_in = c.upload_slice(&mat);
            let d_adj = DevBuf::alloc(6 * 4);
            let in_l = Layout::compact(&[2, 3]).unwrap();
            let out_l = Layout::compact(&[3, 2]).unwrap();
            let f_adj = c.function(Entry::MatrixAdjoint);
            c.launch(
                f_adj,
                plan_matrix_adjoint(DType::F32, &out_l, 6, &in_l, 6).unwrap(),
                &mut [
                    Arg::Ptr(d_adj.ptr),
                    Arg::Ptr(d_in.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&out_l)),
                    Arg::Layout(CLayout::new(&in_l)),
                ],
            );
            assert_eq!(
                c.download_vec::<f32>(&d_adj, 6),
                vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
            );

            // QR phase on a 2x2 matrix with diagonal [-3.0, 2.0] -> [-1.0, 1.0].
            let r_host = [-3.0f32, 0.0, 4.0, 2.0];
            let d_r = c.upload_slice(&r_host);
            let d_phase = DevBuf::alloc(2 * 4);
            let r_l = Layout::compact(&[2, 2]).unwrap();
            let p_l = Layout::compact(&[2]).unwrap();
            let f_qr = c.function(Entry::QrPhase);
            c.launch(
                f_qr,
                plan_qr_phase(DType::F32, &p_l, 2, &r_l, 4).unwrap(),
                &mut [
                    Arg::Ptr(d_phase.ptr),
                    Arg::Ptr(d_r.ptr),
                    Arg::I32(DType::F32.tag()),
                    Arg::Layout(CLayout::new(&p_l)),
                    Arg::Layout(CLayout::new(&r_l)),
                ],
            );
            assert_eq!(c.download_vec::<f32>(&d_phase, 2), vec![-1.0, 1.0]);
        }

        // 7. Fused-expression emitter: compile ONCE with NVRTC, run across two lengths
        //    with zero warm recompilation.
        {
            let emitted = emit_fusion(&build_fusion_plan()).unwrap();
            let compiles_before = c.nvrtc_compiles;
            let func_a = c.prepare_fusion(&emitted);
            let func_b = c.prepare_fusion(&emitted);
            assert_eq!(func_a, func_b);
            assert_eq!(
                c.nvrtc_compiles - compiles_before,
                1,
                "warm fusion prepare must not recompile"
            );

            for len in [64usize, 513usize] {
                let a: Vec<f32> = (0..len).map(|i| (i % 5) as f32 * 0.1).collect();
                let b: Vec<f32> = (0..len).map(|i| (i % 3) as f32 * 0.2).collect();
                let x: Vec<f32> = (0..len).map(|i| -0.5 + (i % 4) as f32 * 0.25).collect();
                let expected: Vec<f32> = (0..len).map(|i| (a[i] * b[i] + x[i]).exp()).collect();
                let d_a = c.upload_slice(&a);
                let d_b = c.upload_slice(&b);
                let d_x = c.upload_slice(&x);
                let d_y = DevBuf::alloc(len * 4);
                c.launch(
                    func_a,
                    plan_fused(len as i64).unwrap(),
                    &mut [
                        Arg::Ptr(d_y.ptr),
                        Arg::Ptr(d_a.ptr),
                        Arg::Ptr(d_b.ptr),
                        Arg::Ptr(d_x.ptr),
                        Arg::I64(len as i64),
                    ],
                );
                assert_close_f32(&c.download_vec::<f32>(&d_y, len), &expected, 1e-5, "fusion");
            }
            assert_eq!(
                c.nvrtc_compiles - compiles_before,
                1,
                "changing runtime len must reuse compiled fusion kernel"
            );
        }

        println!(
            "CUDA execution ok: arch={}, nvrtc={}, nvrtc_compiles={}, physical_launches={}",
            c.arch, c.nvrtc_version, c.nvrtc_compiles, c.physical_launches
        );
    }
}

fn main() {
    run_host_workflow();

    #[cfg(feature = "gpu-tests")]
    cuda_demo::run_cuda_workflow();

    #[cfg(not(feature = "gpu-tests"))]
    println!("hint: re-run with `--features gpu-tests` on a CUDA host to compile with NVRTC and execute on GPU");
}
