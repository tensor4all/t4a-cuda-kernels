//! Real-device smoke test for the four-pointer compact QR/LQ ABI.
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
use t4a_cuda_kernels::{small_qr::*, DType};

#[test]
fn mixed_compact_qr_lq() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let ptx = compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            options: OPTIONS.map(String::from).into(),
            ..Default::default()
        },
    )
    .unwrap();
    let module = ctx.load_module(ptx).unwrap();
    for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
        let kernel = module.load_function(symbol(dtype).unwrap()).unwrap();
        let complex = matches!(dtype, DType::C32 | DType::C64);
        let double = matches!(dtype, DType::F64 | DType::C64);
        let width = (if complex { 2 } else { 1 }) * (if double { 8 } else { 4 });
        let encode = |values: &[(f64, f64)]| {
            let mut out = Vec::new();
            for &(re, im) in values {
                for x in [re, im].into_iter().take(if complex { 2 } else { 1 }) {
                    if double {
                        out.extend(x.to_ne_bytes())
                    } else {
                        out.extend((x as f32).to_ne_bytes())
                    }
                }
            }
            out
        };
        for transpose in [0i64, 1] {
            // A 1x1 and a 300x1 column (stored as a row for LQ). The second
            // nonzero element is beyond the first CTA-width traversal.
            let mut input = vec![(0., 0.); 302];
            input[1] = (-2., 0.);
            input[2] = (3., 0.);
            input[301] = if complex { (0., 4.) } else { (4., 0.) };
            let mut expected = input.clone();
            expected[1].0 = -1.;
            expected[2] = (0.6, 0.);
            expected[301] = if complex { (0., 0.8) } else { (0.8, 0.) };
            let bytes = 256 + 302 * width;
            let words = [
                2, 30, bytes, transpose, 1, 1, 1, 1, 1, 0, 0, 0, 2, 300, 1, 2, 2, 0, 0, 0, 1, 0, 0,
                0,
            ];
            let table = stream.clone_htod(&words).unwrap();
            let src = stream.clone_htod(&encode(&input)).unwrap();
            let mut q = stream.alloc_zeros::<u8>(302 * width as usize).unwrap();
            let mut r = stream.alloc_zeros::<u8>(3 * width as usize).unwrap();
            let mut launch = stream.launch_builder(&kernel);
            launch.arg(&src).arg(&mut q).arg(&mut r).arg(&table);
            // SAFETY: the disjoint buffers cover the encoded offsets and lengths,
            // with one 256-thread block per job and scratch for the larger job.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (2, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: bytes as u32,
                })
            }
            .unwrap();
            let check = |got: Vec<u8>, want: Vec<u8>| {
                assert_eq!(got.len(), want.len());
                let size = if double { 8 } else { 4 };
                for (a, b) in got.chunks_exact(size).zip(want.chunks_exact(size)) {
                    let decode = |x: &[u8]| {
                        if double {
                            f64::from_ne_bytes(x.try_into().unwrap())
                        } else {
                            f32::from_ne_bytes(x.try_into().unwrap()) as f64
                        }
                    };
                    assert!((decode(a) - decode(b)).abs() < if double { 1e-13 } else { 1e-6 });
                }
            };
            check(stream.clone_dtoh(&q).unwrap(), encode(&expected));
            check(
                stream.clone_dtoh(&r).unwrap(),
                encode(&[(0., 0.), (2., 0.), (5., 0.)]),
            );
        }
    }
}
