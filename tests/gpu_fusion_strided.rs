//! GPU tests of the strided fused entry (`emit_fusion_strided`, issue #74): the emitted
//! source compiled with NVRTC and launched through the C ABI alone — device pointers,
//! the by-value `t4a_fused_layout` image from `plan_fused_strided`, and `len` — with
//! shape, stride and offset changing between launches of **one** compiled artifact.
//!
//! Every output buffer is larger than the elements the layout addresses and is
//! sentinel-filled, so a write outside the layout fails the test, as does a missing
//! write inside it. Inputs carry permuted strides, negative strides, broadcast
//! (stride-zero) axes and offsets.
//!
//! Run with `cargo test -j 16 --features gpu-tests --test gpu_fusion_strided`;
//! requires a CUDA device and NVRTC.

mod gpu;

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::CString;

use cudarc::driver::result as drv;
use cudarc::driver::sys;
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use gpu::{from_bytes, launch, launches, read_bytes, upload, written, Session, Slot};
use t4a_cuda_kernels::{
    artifact_key, emit_fusion_strided, plan_fused_strided, ArtifactKey, DType, EmittedFusion,
    FusionInstruction, FusionOp, FusionOperand, FusionPlan, Layout, LayoutRef,
};

/// A byte pattern no kernel writes.
const SENTINEL: u8 = 0xCD;

fn arch() -> &'static str {
    static ARCH: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    ARCH.get_or_init(|| {
        let arch = std::env::var("T4A_CUDA_ARCH").unwrap_or_else(|_| "sm_80".to_string());
        Box::leak(arch.into_boxed_str())
    })
}

thread_local! {
    static NVRTC_CALLS: Cell<usize> = const { Cell::new(0) };
    static MODULE_LOADS: Cell<usize> = const { Cell::new(0) };
}

fn nvrtc_calls() -> usize {
    NVRTC_CALLS.with(Cell::get)
}

fn module_loads() -> usize {
    MODULE_LOADS.with(Cell::get)
}

fn bump(counter: &'static std::thread::LocalKey<Cell<usize>>) {
    counter.with(|count| count.set(count.get() + 1));
}

/// A minimal external consumer: NVRTC compile on a key miss, load, bind, and a private
/// module cache keyed by the artifact key. It knows nothing about the crate beyond the
/// emitted source, the manifest and the packed launch arguments.
struct Consumer {
    session: Session,
    modules: Vec<sys::CUmodule>,
    cache: HashMap<ArtifactKey, sys::CUfunction>,
}

impl Consumer {
    fn new() -> Consumer {
        Consumer {
            session: Session::with_modules(&[]),
            modules: Vec::new(),
            cache: HashMap::new(),
        }
    }

    fn prepare(&mut self, emitted: &EmittedFusion) -> sys::CUfunction {
        let key = artifact_key(
            emitted,
            "-std=c++17",
            &format!("nvrtc|ptx|{}", arch()),
            "nvrtc",
        );
        if let Some(function) = self.cache.get(&key) {
            return *function;
        }
        bump(&NVRTC_CALLS);
        let options = CompileOptions {
            arch: Some(arch()),
            options: vec!["-std=c++17".to_string()],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(emitted.source(), options)
            .unwrap_or_else(|error| panic!("NVRTC rejected the emitted source: {error:?}"));
        let image = ptx.as_bytes().expect("NVRTC returned a PTX image");
        bump(&MODULE_LOADS);
        let module = unsafe { drv::module::load_data(image.as_ptr().cast()) }
            .expect("cuModuleLoadData on the NVRTC image");
        let symbol = CString::new(emitted.manifest().entry).unwrap();
        let function =
            unsafe { drv::module::get_function(module, symbol) }.expect("cuModuleGetFunction");
        self.modules.push(module);
        self.cache.insert(key, function);
        function
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        unsafe { drv::stream::synchronize(self.session.stream()) }.unwrap();
        while let Some(module) = self.modules.pop() {
            unsafe { drv::module::unload(module) }.unwrap();
        }
    }
}

// --- one strided operand ----------------------------------------------------

/// An operand view: its layout over the shared logical shape and the length in
/// elements of the allocation it lives in.
#[derive(Clone)]
struct View {
    layout: Layout,
    span: i64,
}

impl View {
    fn address(&self, flat: i64) -> usize {
        let mut rest = flat;
        let mut address = self.layout.offset();
        for (extent, stride) in self.layout.extents().iter().zip(self.layout.strides()) {
            address += (rest % extent) * stride;
            rest /= extent;
        }
        address as usize
    }
}

fn compact(extents: &[i64]) -> View {
    let layout = Layout::compact(extents).unwrap();
    View {
        span: layout.element_count().unwrap().max(1),
        layout,
    }
}

/// A destination padded along axis 0 (every other element of a twice-as-long buffer)
/// with a leading gap of three elements, so the kernel must skip the holes.
fn padded(extents: &[i64]) -> View {
    let mut strides = Vec::with_capacity(extents.len());
    let mut stride = 2i64;
    for &extent in extents {
        strides.push(stride);
        stride *= extent.max(1);
    }
    let layout = Layout::new(extents, &strides, 3).unwrap();
    let span = layout.max_reachable_offset().unwrap().max(0) + 5;
    View { layout, span }
}

/// The same storage as [`compact`] traversed backwards along every axis.
fn reversed(extents: &[i64]) -> View {
    let base = Layout::compact(extents).unwrap();
    let mut offset = 0;
    let strides: Vec<i64> = base
        .strides()
        .iter()
        .zip(extents)
        .map(|(&stride, &extent)| {
            offset += (extent - 1).max(0) * stride;
            -stride
        })
        .collect();
    View {
        layout: Layout::new(extents, &strides, offset).unwrap(),
        span: base.element_count().unwrap().max(1),
    }
}

/// A view whose storage is laid out with the axes in reverse order (a transpose) and
/// an offset of seven.
fn transposed(extents: &[i64]) -> View {
    let mut strides = vec![0i64; extents.len()];
    let mut stride = 1i64;
    for axis in (0..extents.len()).rev() {
        strides[axis] = stride;
        stride *= extents[axis].max(1);
    }
    let layout = Layout::new(extents, &strides, 7).unwrap();
    View {
        span: layout.max_reachable_offset().unwrap().max(0) + 1,
        layout,
    }
}

/// A view that broadcasts axis `axis` (stride zero), compact elsewhere, offset two.
fn broadcast(extents: &[i64], axis: usize) -> View {
    let mut strides = Vec::with_capacity(extents.len());
    let mut stride = 1i64;
    for (index, &extent) in extents.iter().enumerate() {
        if index == axis {
            strides.push(0);
        } else {
            strides.push(stride);
            stride *= extent.max(1);
        }
    }
    let layout = Layout::new(extents, &strides, 2).unwrap();
    View {
        span: layout.max_reachable_offset().unwrap().max(0) + 1,
        layout,
    }
}

// --- CPU reference ----------------------------------------------------------

#[derive(Clone, Copy)]
enum Value {
    Scalar(f64),
    Mask(bool),
}

impl Value {
    fn scalar(self) -> f64 {
        match self {
            Value::Scalar(value) => value,
            Value::Mask(_) => panic!("mask used as a scalar"),
        }
    }
}

/// The real-dtype reference interpreter of a plan at one element.
fn evaluate(plan: &FusionPlan, inputs: &[f64]) -> Vec<f64> {
    let mut values: Vec<Value> = Vec::with_capacity(plan.instructions.len());
    let read = |values: &[Value], operand: FusionOperand| match operand {
        FusionOperand::Input(index) => Value::Scalar(inputs[index as usize]),
        FusionOperand::Value(index) => values[index as usize],
        FusionOperand::Const(bits) => Value::Scalar(f64::from_bits(bits)),
    };
    for instruction in &plan.instructions {
        let x = |slot: usize| read(&values, instruction.operands[slot]).scalar();
        let value = match instruction.op {
            FusionOp::Add => Value::Scalar(x(0) + x(1)),
            FusionOp::Mul => Value::Scalar(x(0) * x(1)),
            FusionOp::Div => Value::Scalar(x(0) / x(1)),
            FusionOp::Neg => Value::Scalar(-x(0)),
            FusionOp::Abs => Value::Scalar(x(0).abs()),
            FusionOp::Max => Value::Scalar(x(0).max(x(1))),
            FusionOp::Min => Value::Scalar(x(0).min(x(1))),
            FusionOp::Clamp => Value::Scalar(x(0).max(x(1)).min(x(2))),
            FusionOp::Exp => Value::Scalar(x(0).exp()),
            FusionOp::Log => Value::Scalar(x(0).ln()),
            FusionOp::Sin => Value::Scalar(x(0).sin()),
            FusionOp::Cos => Value::Scalar(x(0).cos()),
            FusionOp::Tanh => Value::Scalar(x(0).tanh()),
            FusionOp::Sqrt => Value::Scalar(x(0).sqrt()),
            FusionOp::Rsqrt => Value::Scalar(1.0 / x(0).sqrt()),
            FusionOp::Pow => Value::Scalar(x(0).powf(x(1))),
            FusionOp::Expm1 => Value::Scalar(x(0).exp_m1()),
            FusionOp::Log1p => Value::Scalar(x(0).ln_1p()),
            FusionOp::Lt => Value::Mask(x(0) < x(1)),
            FusionOp::Le => Value::Mask(x(0) <= x(1)),
            FusionOp::Gt => Value::Mask(x(0) > x(1)),
            FusionOp::Ge => Value::Mask(x(0) >= x(1)),
            FusionOp::Eq => Value::Mask(x(0) == x(1)),
            FusionOp::Ne => Value::Mask(x(0) != x(1)),
            FusionOp::Select => match read(&values, instruction.operands[0]) {
                Value::Mask(mask) => Value::Scalar(if mask { x(1) } else { x(2) }),
                Value::Scalar(_) => panic!("select needs a mask"),
            },
            op => panic!("{op:?} has no real reference here"),
        };
        values.push(value);
    }
    plan.outputs
        .iter()
        .map(|&operand| read(&values, operand).scalar())
        .collect()
}

fn instruction(op: FusionOp, operands: &[FusionOperand]) -> FusionInstruction {
    FusionInstruction {
        op,
        operands: operands.to_vec(),
    }
}

/// `out0 = select(a < b, exp(min(a, 1)) * c, sqrt(|b|) + 0.5)`,
/// `out1 = clamp(tanh(a * b + c), -0.75, 0.75)`, `out2 = b` (an input passed through).
/// Inputs are positive and moderate, so every operation is finite.
fn real_plan(dtype: DType) -> FusionPlan {
    use FusionOperand::{Input, Value};
    FusionPlan {
        dtype,
        inputs: 3,
        instructions: vec![
            instruction(FusionOp::Lt, &[Input(0), Input(1)]),
            instruction(FusionOp::Min, &[Input(0), FusionOperand::constant(1.0)]),
            instruction(FusionOp::Exp, &[Value(1)]),
            instruction(FusionOp::Mul, &[Value(2), Input(2)]),
            instruction(FusionOp::Abs, &[Input(1)]),
            instruction(FusionOp::Sqrt, &[Value(4)]),
            instruction(FusionOp::Add, &[Value(5), FusionOperand::constant(0.5)]),
            instruction(FusionOp::Select, &[Value(0), Value(3), Value(6)]),
            instruction(FusionOp::Mul, &[Input(0), Input(1)]),
            instruction(FusionOp::Add, &[Value(8), Input(2)]),
            instruction(FusionOp::Tanh, &[Value(9)]),
            instruction(
                FusionOp::Clamp,
                &[
                    Value(10),
                    FusionOperand::constant(-0.75),
                    FusionOperand::constant(0.75),
                ],
            ),
        ],
        outputs: vec![Value(7), Value(11), Input(1)],
    }
}

fn input_values(count: usize, seed: f64) -> Vec<f64> {
    (0..count)
        .map(|index| 0.125 + ((index as f64 * 0.618_033_988_75 + seed).fract()) * 1.75)
        .collect()
}

// --- launch -----------------------------------------------------------------

trait Element: Copy + PartialEq + std::fmt::Debug {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    const TOLERANCE: f64;
}

impl Element for f32 {
    fn from_f64(value: f64) -> f32 {
        value as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    const TOLERANCE: f64 = 2e-6;
}

impl Element for f64 {
    fn from_f64(value: f64) -> f64 {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
    const TOLERANCE: f64 = 1e-13;
}

/// Launch one prepared strided entry over `outputs`/`inputs` views of the same shape
/// and compare every addressed output element with the CPU reference; every other
/// byte of every output buffer must still hold the sentinel.
fn run_real<T: Element>(
    consumer: &Consumer,
    function: sys::CUfunction,
    emitted: &EmittedFusion,
    plan: &FusionPlan,
    outputs: &[View],
    inputs: &[View],
    seed: f64,
) {
    let session = &consumer.session;
    let size = std::mem::size_of::<T>();
    let input_host: Vec<Vec<T>> = inputs
        .iter()
        .enumerate()
        .map(|(index, view)| {
            input_values(view.span as usize, seed + index as f64 * 0.37)
                .into_iter()
                .map(T::from_f64)
                .collect()
        })
        .collect();
    let input_bufs: Vec<_> = input_host
        .iter()
        .map(|values| upload(session, values))
        .collect();
    let output_bufs: Vec<_> = outputs
        .iter()
        .map(|view| written(session, &vec![SENTINEL; view.span as usize * size]))
        .collect();

    let out_refs: Vec<(LayoutRef<'_>, i64)> = outputs
        .iter()
        .map(|view| (LayoutRef::from(&view.layout), view.span))
        .collect();
    let in_refs: Vec<(LayoutRef<'_>, i64)> = inputs
        .iter()
        .map(|view| (LayoutRef::from(&view.layout), view.span))
        .collect();
    let args = plan_fused_strided(emitted, &out_refs, &in_refs).unwrap();

    // The C ABI: every output pointer, every input pointer, the layout by value, len.
    let mut slots: Vec<Slot> = output_bufs
        .iter()
        .map(Slot::ptr)
        .chain(input_bufs.iter().map(Slot::ptr))
        .collect();
    slots.push(Slot::bytes(args.layout_bytes()));
    slots.push(Slot::i64(args.len()));
    assert_eq!(slots.len(), emitted.parameters().len());
    let before = launches();
    launch(function, &args.launch(), session.stream(), &mut slots);
    assert_eq!(
        launches(),
        before + usize::from(!args.is_empty()),
        "one physical launch, none for an empty shape"
    );

    let results: Vec<Vec<u8>> = output_bufs
        .iter()
        .map(|buf| read_bytes(session, buf))
        .collect();
    let mut touched: Vec<Vec<bool>> = outputs
        .iter()
        .map(|view| vec![false; view.span as usize])
        .collect();
    for flat in 0..args.len() {
        let operands: Vec<f64> = inputs
            .iter()
            .zip(&input_host)
            .map(|(view, host)| host[view.address(flat)].to_f64())
            .collect();
        let expected = evaluate(plan, &operands);
        for (output, view) in outputs.iter().enumerate() {
            let address = view.address(flat);
            touched[output][address] = true;
            let bytes = &results[output][address * size..(address + 1) * size];
            let actual = from_bytes::<T>(bytes)[0].to_f64();
            let want = T::from_f64(expected[output]).to_f64();
            let scale = want.abs().max(1.0);
            assert!(
                (actual - want).abs() <= T::TOLERANCE * scale,
                "output {output} at flat {flat}: {actual} vs {want}"
            );
        }
    }
    for (output, flags) in touched.iter().enumerate() {
        for (address, &was) in flags.iter().enumerate() {
            if !was {
                assert!(
                    results[output][address * size..(address + 1) * size]
                        .iter()
                        .all(|&byte| byte == SENTINEL),
                    "output {output} written outside its layout at element {address}"
                );
            }
        }
    }
}

/// One shape's views: a padded output, a reversed output, a compact output, and a
/// transposed, a broadcast and a reversed input.
fn real_views(extents: &[i64]) -> (Vec<View>, Vec<View>) {
    let rank = extents.len();
    let outputs = vec![padded(extents), reversed(extents), compact(extents)];
    let inputs = vec![
        transposed(extents),
        broadcast(extents, rank.saturating_sub(1).min(1)),
        reversed(extents),
    ];
    (outputs, inputs)
}

fn shape_reuse<T: Element>(dtype: DType) {
    let plan = real_plan(dtype);
    let emitted = emit_fusion_strided(&plan, 3).unwrap();
    let mut consumer = Consumer::new();
    let calls = nvrtc_calls();
    let loads = module_loads();
    // A ragged tail above one block, a single element, a large domain, an empty
    // shape and an odd one: one rank, five shapes, one artifact.
    let shapes: [[i64; 3]; 5] = [[17, 9, 5], [1, 1, 1], [64, 32, 40], [3, 0, 2], [7, 13, 3]];
    for (index, extents) in shapes.iter().enumerate() {
        let function = consumer.prepare(&emitted);
        let (outputs, inputs) = real_views(extents);
        run_real::<T>(
            &consumer,
            function,
            &emitted,
            &plan,
            &outputs,
            &inputs,
            index as f64 * 0.11,
        );
    }
    assert_eq!(
        nvrtc_calls(),
        calls + 1,
        "one NVRTC compile for every shape"
    );
    assert_eq!(module_loads(), loads + 1, "one module load for every shape");
}

#[test]
fn f32_strided_views_reuse_one_artifact_across_shapes() {
    shape_reuse::<f32>(DType::F32);
}

#[test]
fn f64_strided_views_reuse_one_artifact_across_shapes() {
    shape_reuse::<f64>(DType::F64);
}

#[test]
fn every_rank_from_zero_to_four_runs() {
    let mut consumer = Consumer::new();
    let plan = real_plan(DType::F64);
    let shapes: [&[i64]; 5] = [&[], &[300], &[5, 61], &[4, 3, 22], &[2, 3, 5, 7]];
    for extents in shapes {
        let emitted = emit_fusion_strided(&plan, extents.len() as u32).unwrap();
        let function = consumer.prepare(&emitted);
        let (outputs, inputs) = real_views(extents);
        run_real::<f64>(&consumer, function, &emitted, &plan, &outputs, &inputs, 0.3);
    }
}

// --- complex ----------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct C32 {
    re: f32,
    im: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct C64 {
    re: f64,
    im: f64,
}

fn c32_mul(a: C32, b: C32) -> C32 {
    C32 {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

fn c32_div(a: C32, b: C32) -> C32 {
    let denominator = b.re * b.re + b.im * b.im;
    C32 {
        re: (a.re * b.re + a.im * b.im) / denominator,
        im: (a.im * b.re - a.re * b.im) / denominator,
    }
}

fn cmul(a: C64, b: C64) -> C64 {
    C64 {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

fn cdiv(a: C64, b: C64) -> C64 {
    let denominator = b.re * b.re + b.im * b.im;
    C64 {
        re: (a.re * b.re + a.im * b.im) / denominator,
        im: (a.im * b.re - a.re * b.im) / denominator,
    }
}

/// `out0 = conj(a * b) / c`, `out1 = -(a + 2)` over C64 views with a transposed, a
/// broadcast and a reversed input and a padded and a reversed output.
#[test]
fn c64_strided_views_match_the_cpu_reference() {
    use FusionOperand::{Input, Value};
    let plan = FusionPlan {
        dtype: DType::C64,
        inputs: 3,
        instructions: vec![
            instruction(FusionOp::Mul, &[Input(0), Input(1)]),
            instruction(FusionOp::Conj, &[Value(0)]),
            instruction(FusionOp::Div, &[Value(1), Input(2)]),
            instruction(FusionOp::Add, &[Input(0), FusionOperand::constant(2.0)]),
            instruction(FusionOp::Neg, &[Value(3)]),
        ],
        outputs: vec![Value(2), Value(4)],
    };
    let emitted = emit_fusion_strided(&plan, 2).unwrap();
    let mut consumer = Consumer::new();
    let function = consumer.prepare(&emitted);
    let calls = nvrtc_calls();
    for extents in [[19i64, 23], [1, 300], [0, 4]] {
        let outputs = [padded(&extents), reversed(&extents)];
        let inputs = [
            transposed(&extents),
            broadcast(&extents, 0),
            reversed(&extents),
        ];
        let session = &consumer.session;
        let host: Vec<Vec<C64>> = inputs
            .iter()
            .enumerate()
            .map(|(index, view)| {
                let re = input_values(view.span as usize, 0.2 + index as f64);
                let im = input_values(view.span as usize, 0.7 + index as f64);
                re.into_iter()
                    .zip(im)
                    .map(|(re, im)| C64 { re, im: im - 1.0 })
                    .collect()
            })
            .collect();
        let input_bufs: Vec<_> = host.iter().map(|values| upload(session, values)).collect();
        let output_bufs: Vec<_> = outputs
            .iter()
            .map(|view| written(session, &vec![SENTINEL; view.span as usize * 16]))
            .collect();

        let out_refs: Vec<_> = outputs
            .iter()
            .map(|view| (LayoutRef::from(&view.layout), view.span))
            .collect();
        let in_refs: Vec<_> = inputs
            .iter()
            .map(|view| (LayoutRef::from(&view.layout), view.span))
            .collect();
        let args = plan_fused_strided(&emitted, &out_refs, &in_refs).unwrap();
        let mut slots: Vec<Slot> = output_bufs
            .iter()
            .map(Slot::ptr)
            .chain(input_bufs.iter().map(Slot::ptr))
            .collect();
        slots.push(Slot::bytes(args.layout_bytes()));
        slots.push(Slot::i64(args.len()));
        launch(function, &args.launch(), session.stream(), &mut slots);
        let results: Vec<Vec<u8>> = output_bufs
            .iter()
            .map(|buf| read_bytes(session, buf))
            .collect();
        let mut touched = [
            vec![false; outputs[0].span as usize],
            vec![false; outputs[1].span as usize],
        ];
        for flat in 0..args.len() {
            let a = host[0][inputs[0].address(flat)];
            let b = host[1][inputs[1].address(flat)];
            let c = host[2][inputs[2].address(flat)];
            let product = cmul(a, b);
            let expected = [
                cdiv(
                    C64 {
                        re: product.re,
                        im: -product.im,
                    },
                    c,
                ),
                C64 {
                    re: -(a.re + 2.0),
                    im: -a.im,
                },
            ];
            for (output, view) in outputs.iter().enumerate() {
                let address = view.address(flat);
                touched[output][address] = true;
                let actual: C64 = from_bytes(&results[output][address * 16..(address + 1) * 16])[0];
                let want = expected[output];
                let scale = want.re.abs().max(want.im.abs()).max(1.0);
                assert!(
                    (actual.re - want.re).abs() <= 1e-13 * scale
                        && (actual.im - want.im).abs() <= 1e-13 * scale,
                    "output {output} at flat {flat}: {actual:?} vs {want:?}"
                );
            }
        }
        for (output, flags) in touched.iter().enumerate() {
            for (address, &was) in flags.iter().enumerate() {
                if !was {
                    assert!(
                        results[output][address * 16..(address + 1) * 16]
                            .iter()
                            .all(|&byte| byte == SENTINEL),
                        "output {output} written outside its layout at element {address}"
                    );
                }
            }
        }
    }
    assert_eq!(nvrtc_calls(), calls, "no recompilation across shapes");
}

/// The C32 counterpart with fixed literal inputs: `out0 = conj(a * b) / c`,
/// `out1 = -(a + 2)` over a padded and a reversed output and a transposed, a
/// broadcast and a reversed input, all at one fixed shape `[2, 3]`.
#[test]
fn c32_strided_views_match_the_cpu_reference() {
    use FusionOperand::{Input, Value};
    const IN0: [(f32, f32); 13] = [
        (0.5, -1.0),
        (1.25, 0.75),
        (-0.5, 2.0),
        (2.0, -0.25),
        (0.75, 1.5),
        (-1.5, -0.5),
        (0.25, 0.5),
        (1.0, -2.0),
        (-0.75, 1.25),
        (1.5, 0.0),
        (-0.25, -1.75),
        (0.0, 1.0),
        (2.5, 0.5),
    ];
    const IN1: [(f32, f32); 4] = [(0.5, 0.25), (1.0, -0.5), (-0.75, 1.5), (2.0, 1.0)];
    const IN2: [(f32, f32); 6] = [
        (1.0, 0.5),
        (0.5, -1.0),
        (2.0, 2.0),
        (-1.5, 0.25),
        (0.75, 0.75),
        (1.25, -0.5),
    ];

    let plan = FusionPlan {
        dtype: DType::C32,
        inputs: 3,
        instructions: vec![
            instruction(FusionOp::Mul, &[Input(0), Input(1)]),
            instruction(FusionOp::Conj, &[Value(0)]),
            instruction(FusionOp::Div, &[Value(1), Input(2)]),
            instruction(FusionOp::Add, &[Input(0), FusionOperand::constant(2.0)]),
            instruction(FusionOp::Neg, &[Value(3)]),
        ],
        outputs: vec![Value(2), Value(4)],
    };
    let emitted = emit_fusion_strided(&plan, 2).unwrap();
    let mut consumer = Consumer::new();
    let function = consumer.prepare(&emitted);
    let extents = [2i64, 3];
    let outputs = [padded(&extents), reversed(&extents)];
    let inputs = [
        transposed(&extents),
        broadcast(&extents, 1),
        reversed(&extents),
    ];
    assert_eq!(inputs[0].span, IN0.len() as i64);
    assert_eq!(inputs[1].span, IN1.len() as i64);
    assert_eq!(inputs[2].span, IN2.len() as i64);
    let host: Vec<Vec<C32>> = [&IN0[..], &IN1[..], &IN2[..]]
        .into_iter()
        .map(|values| values.iter().map(|&(re, im)| C32 { re, im }).collect())
        .collect();
    let session = &consumer.session;
    let input_bufs: Vec<_> = host.iter().map(|values| upload(session, values)).collect();
    let output_bufs: Vec<_> = outputs
        .iter()
        .map(|view| written(session, &vec![SENTINEL; view.span as usize * 8]))
        .collect();

    let out_refs: Vec<_> = outputs
        .iter()
        .map(|view| (LayoutRef::from(&view.layout), view.span))
        .collect();
    let in_refs: Vec<_> = inputs
        .iter()
        .map(|view| (LayoutRef::from(&view.layout), view.span))
        .collect();
    let args = plan_fused_strided(&emitted, &out_refs, &in_refs).unwrap();
    let mut slots: Vec<Slot> = output_bufs
        .iter()
        .map(Slot::ptr)
        .chain(input_bufs.iter().map(Slot::ptr))
        .collect();
    slots.push(Slot::bytes(args.layout_bytes()));
    slots.push(Slot::i64(args.len()));
    launch(function, &args.launch(), session.stream(), &mut slots);
    let results: Vec<Vec<u8>> = output_bufs
        .iter()
        .map(|buf| read_bytes(session, buf))
        .collect();
    let mut touched = [
        vec![false; outputs[0].span as usize],
        vec![false; outputs[1].span as usize],
    ];
    for flat in 0..args.len() {
        let a = host[0][inputs[0].address(flat)];
        let b = host[1][inputs[1].address(flat)];
        let c = host[2][inputs[2].address(flat)];
        let product = c32_mul(a, b);
        let expected = [
            c32_div(
                C32 {
                    re: product.re,
                    im: -product.im,
                },
                c,
            ),
            C32 {
                re: -(a.re + 2.0),
                im: -a.im,
            },
        ];
        for (output, view) in outputs.iter().enumerate() {
            let address = view.address(flat);
            touched[output][address] = true;
            let actual: C32 = from_bytes(&results[output][address * 8..(address + 1) * 8])[0];
            let want = expected[output];
            let scale = want.re.abs().max(want.im.abs()).max(1.0);
            assert!(
                (actual.re - want.re).abs() <= 1e-5 * scale
                    && (actual.im - want.im).abs() <= 1e-5 * scale,
                "output {output} at flat {flat}: {actual:?} vs {want:?}"
            );
        }
    }
    for (output, flags) in touched.iter().enumerate() {
        for (address, &was) in flags.iter().enumerate() {
            if !was {
                assert!(
                    results[output][address * 8..(address + 1) * 8]
                        .iter()
                        .all(|&byte| byte == SENTINEL),
                    "output {output} written outside its layout at element {address}"
                );
            }
        }
    }
}
