//! Fused element-wise expression emitter.
//!
//! A [`FusionPlan`] is a topologically ordered instruction list over the element-wise
//! operations revision 6 defines. [`emit_fusion`] (identity views) and
//! [`emit_fusion_strided`] (runtime extents, strides and offsets of a classified rank)
//! turn it into a self-contained CUDA C++ kernel (`t4a_fused_elementwise`), its
//! declarations header, an ABI manifest and the canonical artifact key.
//!
//! This module generates *source*; it never compiles, loads or launches anything. The
//! caller compiles the emitted source (NVRTC or NVCC), loads the module in its own
//! context and caches both under [`EmittedFusion::key`]. See
//! `docs/design/slice-fusion-emitter.md` for the contract.
//!
//! Classification: the dtype, the op set, their arity and the output count are
//! compile-time because they shape the emitted code, and so is the layout variant with
//! the rank of a strided entry; the element count, every extent, stride and offset,
//! every buffer address and the launch geometry are runtime and never enter the key.

use crate::{flat_launch, DType, Error, Launch, LayoutRef, FLAT_BLOCK, MAX_RANK};

/// Largest accepted CUDA kernel-parameter block. CUDA 12.0 allows 4 KiB of kernel
/// parameters; the emitted entry passes one pointer per operand plus `len`, so the
/// operand count is bounded by this budget as well as by the instruction count.
pub const MAX_FUSION_PARAMETER_BYTES: usize = 4096;

/// Largest accepted instruction count. A fused region is a handful of element-wise
/// operations; the bound keeps a pathological plan from producing unbounded source.
pub const MAX_FUSION_INSTRUCTIONS: usize = 256;

/// The canonical CUDA ABI header, embedded verbatim into every emitted source so the
/// helper semantics and their notices come from the single canonical definitions
/// rather than a second copy that could drift.
const ABI_HEADER: &str = include_str!("../cuda/include/t4a/abi.cuh");

/// Entry point of every emitted kernel.
pub const FUSION_ENTRY: &str = "t4a_fused_elementwise";

/// One element-wise operation a fused region may contain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionOp {
    Add,
    Mul,
    Div,
    Neg,
    Abs,
    Conj,
    Max,
    Min,
    Clamp,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sqrt,
    Rsqrt,
    Pow,
    Expm1,
    Log1p,
    Erf,
    /// `lhs < rhs`, a mask. Real dtypes only; ordered, so a NaN operand gives false.
    Lt,
    /// `lhs <= rhs`, a mask (ordered).
    Le,
    /// `lhs > rhs`, a mask (ordered).
    Gt,
    /// `lhs >= rhs`, a mask (ordered).
    Ge,
    /// `lhs == rhs`, a mask (ordered: NaN is never equal, `-0 == +0`).
    Eq,
    /// `lhs != rhs`, a mask (unordered: true when either operand is NaN).
    Ne,
    /// `select(mask, on_true, on_false)`: the second operand where the mask holds,
    /// else the third. The first operand must be a mask, the other two scalars.
    Select,
}

impl FusionOp {
    /// Whether this operation produces a mask (a boolean) rather than a scalar of the
    /// plan's dtype. A mask is usable only as the first operand of [`FusionOp::Select`]
    /// and can never be a live-out.
    pub const fn is_compare(self) -> bool {
        matches!(
            self,
            FusionOp::Lt | FusionOp::Le | FusionOp::Gt | FusionOp::Ge | FusionOp::Eq | FusionOp::Ne
        )
    }

    /// Number of operands this operation takes.
    pub const fn arity(self) -> usize {
        match self {
            FusionOp::Clamp | FusionOp::Select => 3,
            FusionOp::Neg
            | FusionOp::Abs
            | FusionOp::Conj
            | FusionOp::Exp
            | FusionOp::Log
            | FusionOp::Sin
            | FusionOp::Cos
            | FusionOp::Tanh
            | FusionOp::Sqrt
            | FusionOp::Rsqrt
            | FusionOp::Expm1
            | FusionOp::Log1p
            | FusionOp::Erf => 1,
            FusionOp::Add
            | FusionOp::Mul
            | FusionOp::Div
            | FusionOp::Max
            | FusionOp::Min
            | FusionOp::Pow
            | FusionOp::Lt
            | FusionOp::Le
            | FusionOp::Gt
            | FusionOp::Ge
            | FusionOp::Eq
            | FusionOp::Ne => 2,
        }
    }

    /// Whether this operation is eligible for `dtype`, matching the pinned baseline's
    /// `classify.rs` matrix: the real dtypes take the full set, the complex dtypes only
    /// the algebraic ones.
    pub const fn accepts(self, dtype: DType) -> bool {
        let real = matches!(dtype, DType::F32 | DType::F64);
        let complex = matches!(dtype, DType::C32 | DType::C64);
        match self {
            FusionOp::Add | FusionOp::Mul | FusionOp::Div | FusionOp::Neg => real || complex,
            // `conj` is meaningful only for complex payloads and `abs` only for the real
            // (and integer) ones; the pinned classifier lists exactly that split.
            FusionOp::Conj => complex,
            FusionOp::Abs
            | FusionOp::Max
            | FusionOp::Min
            | FusionOp::Clamp
            | FusionOp::Exp
            | FusionOp::Log
            | FusionOp::Sin
            | FusionOp::Cos
            | FusionOp::Tanh
            | FusionOp::Sqrt
            | FusionOp::Rsqrt
            | FusionOp::Pow
            | FusionOp::Expm1
            | FusionOp::Log1p
            | FusionOp::Erf
            | FusionOp::Lt
            | FusionOp::Le
            | FusionOp::Gt
            | FusionOp::Ge
            | FusionOp::Eq
            | FusionOp::Ne
            | FusionOp::Select => real,
        }
    }
}

/// Operand of a fused instruction: a region input, an earlier instruction's value or a
/// scalar literal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionOperand {
    Input(u32),
    Value(u32),
    /// A scalar literal, stored as the IEEE-754 bits of an `f64` so the operand stays
    /// `Eq` and `Hash`-able and a NaN payload or signed zero is part of the plan
    /// exactly. Build it with [`FusionOperand::constant`]. For F32 plans the value is
    /// rounded to `f32` (round to nearest) and for complex plans it is the real
    /// number `(value, 0)`.
    Const(u64),
}

impl FusionOperand {
    /// A scalar literal operand.
    pub fn constant(value: f64) -> Self {
        FusionOperand::Const(value.to_bits())
    }
}

/// One instruction of a fused region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionInstruction {
    pub op: FusionOp,
    pub operands: Vec<FusionOperand>,
}

/// A fused element-wise region: one dtype, `inputs` identity-view operands, a
/// topologically ordered instruction list and the live-out values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionPlan {
    pub dtype: DType,
    pub inputs: u32,
    pub instructions: Vec<FusionInstruction>,
    pub outputs: Vec<FusionOperand>,
}

/// What the caller needs to compile, load and launch an emitted kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionManifest {
    pub entry: &'static str,
    pub abi_revision: u32,
    pub dtype: DType,
    pub inputs: u32,
    pub outputs: u32,
    pub block: u32,
    pub index_width: u32,
}

/// How the emitted entry addresses its operands. This is a compile-time
/// classification: it shapes the emitted code and enters the artifact key.
///
/// - [`FusionLayout::Contiguous`]: every operand is a compact buffer of `len`
///   elements, indexed by the flat thread index (the identity-view form).
/// - [`FusionLayout::Strided`]: every operand has its own signed strides and offset
///   over one shared logical shape of `rank` axes (axis 0 fastest, stride zero for a
///   broadcast input). The extents, strides and offsets are **runtime** values, passed
///   by value in one `t4a_fused_layout` argument, so one artifact serves every shape,
///   stride and offset of that rank. Only the rank is classified, as the
///   performance-preservation contract requires for rank specializations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusionLayout {
    Contiguous,
    Strided { rank: u32 },
}

/// The role of one kernel parameter of the emitted entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusionParameterKind {
    /// A device pointer the entry writes (`T*`).
    Output,
    /// A device pointer the entry reads (`const T*`).
    Input,
    /// The by-value `t4a_fused_layout` struct of a strided entry.
    Layout,
    /// The by-value `long long len` element count.
    Length,
}

/// One kernel parameter of the emitted entry, in argument order. `size` and `align`
/// are the bytes the caller places in the launch's parameter buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FusionParameter {
    pub name: String,
    pub kind: FusionParameterKind,
    pub c_type: String,
    pub size: u32,
    pub align: u32,
}

/// Canonical artifact-key material: the ordered, length-prefixed inputs that decide
/// whether two prepared kernels are the same artifact.
///
/// It is deliberately not a digest. It implements [`Eq`] and [`Hash`], so an in-memory
/// cache can key on it directly, and a persistent cache hashes it with whatever digest
/// it already trusts. Nothing can be dropped from the key silently, because the
/// material *is* the list of inputs, in order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArtifactKey {
    material: Vec<u8>,
}

impl ArtifactKey {
    /// Construct a key from canonical length-prefixed material.
    pub(crate) fn from_material(material: Vec<u8>) -> Self {
        ArtifactKey { material }
    }

    /// The key material, for a caller that wants to store or hash it.
    pub fn material(&self) -> &[u8] {
        &self.material
    }
}

/// An emitted kernel: source text, header, ABI manifest and artifact key.
///
/// The parts are read-only together: a caller clones the bundle, not one field, so the
/// key can never describe a different source than the one it hands to its compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedFusion {
    source: String,
    header: String,
    abi_manifest: String,
    manifest: FusionManifest,
    layout: FusionLayout,
    parameters: Vec<FusionParameter>,
    key: ArtifactKey,
}

impl EmittedFusion {
    /// The generated CUDA C++ source: a banner, the canonical ABI header verbatim,
    /// [`EmittedFusion::header`] verbatim, then the entry's definition. It includes
    /// nothing, so it compiles under NVRTC or NVCC without an include path.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The generated declarations: the `t4a_fused_layout` argument struct of a strided
    /// entry (plain C, usable by a host C or C++ caller that packs the argument) and
    /// the entry's prototype (under `__CUDACC__`). It expects the definitions of
    /// `t4a/abi.cuh` before it, and is part of [`EmittedFusion::source`] verbatim.
    pub fn header(&self) -> &str {
        &self.header
    }

    /// The ABI manifest as canonical JSON text: entry, ABI revision, dtype, layout and
    /// rank, operand counts, launch block, index width, includes and every kernel
    /// parameter with its C type, size and alignment.
    pub fn abi_manifest(&self) -> &str {
        &self.abi_manifest
    }

    /// The manifest describing the emitted entry.
    pub fn manifest(&self) -> FusionManifest {
        self.manifest
    }

    /// The layout classification the entry was emitted for.
    pub fn layout(&self) -> FusionLayout {
        self.layout
    }

    /// The entry's kernel parameters, in argument order.
    pub fn parameters(&self) -> &[FusionParameter] {
        &self.parameters
    }

    /// Total bytes of the entry's kernel-parameter block (sizes in argument order,
    /// each aligned; every parameter is 8-byte aligned, so there is no padding).
    pub fn parameter_bytes(&self) -> usize {
        self.parameters.iter().map(|p| p.size as usize).sum()
    }

    /// The canonical artifact key of this source and plan.
    pub fn key(&self) -> &ArtifactKey {
        &self.key
    }
}

/// Plan the launch of an emitted kernel over `len` logical elements.
///
/// The grid follows each runtime length; a prepared artifact reuses its code and
/// bindings, never a stale grid.
pub fn plan_fused(len: i64) -> Result<Launch, Error> {
    flat_launch(len)
}

/// The runtime arguments of one launch of a strided fused entry: the geometry, the
/// element count and the by-value `t4a_fused_layout` image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedStridedLaunch {
    launch: Launch,
    len: i64,
    layout: Vec<u8>,
}

impl FusedStridedLaunch {
    /// The launch geometry (empty when the logical shape has no element).
    pub fn launch(&self) -> Launch {
        self.launch
    }

    /// The `len` argument: the product of the shared extents.
    pub fn len(&self) -> i64 {
        self.len
    }

    /// Whether the logical shape is empty, in which case the caller skips the launch.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The exact bytes of the by-value `layout` argument, in the host's (little-endian)
    /// order: the extents, then for every operand (outputs first, then inputs) its
    /// offset followed by its strides, each a `long long`.
    pub fn layout_bytes(&self) -> &[u8] {
        &self.layout
    }
}

/// Validate the runtime layouts of one launch of a strided entry and pack its
/// arguments. Nothing about the source or the key changes: any shape, stride and
/// offset of the emitted rank reuses the same artifact.
///
/// `outputs` and `inputs` pair each operand's layout with the caller's allocation
/// length in elements. Every layout must have the emitted rank and the same extents;
/// the outputs must not broadcast (no stride-zero axis with extent above one); every
/// layout must stay inside its allocation. Inputs may broadcast and any stride may be
/// negative. Each output must be injective (no two logical elements of that output
/// may alias), and outputs must be pairwise disjoint and disjoint from the inputs.
/// Full output injectivity and disjointness are caller contracts that this planner
/// does not validate.
///
/// # Errors
///
/// [`Error::FusionOperand`] when `emitted` is not a strided entry or the operand counts
/// differ from its manifest, [`Error::RankLength`] for a layout of another rank,
/// [`Error::ShapeMismatch`] for unequal extents, [`Error::BroadcastDestination`],
/// [`Error::OffsetOutOfSpan`], [`Error::NegativeCount`], [`Error::Overflow`] and
/// [`Error::LaunchLimit`] as for the other strided planners.
pub fn plan_fused_strided<'a>(
    emitted: &EmittedFusion,
    outputs: &[(LayoutRef<'a>, i64)],
    inputs: &[(LayoutRef<'a>, i64)],
) -> Result<FusedStridedLaunch, Error> {
    let FusionLayout::Strided { rank } = emitted.layout else {
        return Err(Error::FusionOperand);
    };
    let manifest = emitted.manifest;
    if outputs.len() != manifest.outputs as usize || inputs.len() != manifest.inputs as usize {
        return Err(Error::FusionOperand);
    }
    let extents = outputs[0].0.extents();
    for (layout, _) in outputs.iter().chain(inputs) {
        if layout.rank() != rank {
            return Err(Error::RankLength);
        }
        if layout.extents() != extents {
            return Err(Error::ShapeMismatch);
        }
    }
    // An empty shape writes nothing: short-circuit before any extent product or
    // address arithmetic, which may overflow for a shape such as `[i64::MAX, 2, 0]`.
    // Only a non-empty shape can race through a broadcast output axis.
    let empty = extents.contains(&0);
    if empty {
        for (_, len) in outputs.iter().chain(inputs) {
            if *len < 0 {
                return Err(Error::NegativeCount);
            }
        }
    } else {
        for (layout, _) in outputs {
            if !layout.rejects_broadcast_axis() {
                return Err(Error::BroadcastDestination);
            }
        }
        for (layout, len) in outputs.iter().chain(inputs) {
            layout.check_span(*len, manifest.dtype.size())?;
        }
    }
    let len = if empty {
        0
    } else {
        outputs[0].0.element_count()?
    };
    let launch = flat_launch(len)?;
    let mut layout = Vec::with_capacity(layout_struct_bytes(rank, outputs.len() + inputs.len()));
    for extent in extents {
        layout.extend_from_slice(&extent.to_le_bytes());
    }
    for (operand, _) in outputs.iter().chain(inputs) {
        layout.extend_from_slice(&operand.offset().to_le_bytes());
        for stride in operand.strides() {
            layout.extend_from_slice(&stride.to_le_bytes());
        }
    }
    debug_assert_eq!(
        layout.len(),
        layout_struct_bytes(rank, outputs.len() + inputs.len())
    );
    Ok(FusedStridedLaunch {
        launch,
        len,
        layout,
    })
}

/// Validate `plan` and emit the contiguous (identity-view) entry: source, header, ABI
/// manifest and artifact key.
pub fn emit_fusion(plan: &FusionPlan) -> Result<EmittedFusion, Error> {
    emit(plan, FusionLayout::Contiguous)
}

/// Validate `plan` and emit the strided entry of `rank` axes, whose operand extents,
/// strides and offsets are runtime arguments (see [`FusionLayout::Strided`] and
/// [`plan_fused_strided`]).
///
/// # Errors
///
/// Every rejection of [`emit_fusion`], [`Error::RankOutOfRange`] for a rank above
/// [`MAX_RANK`], and [`Error::FusionTooLarge`] when the by-value layout pushes the
/// parameter block past [`MAX_FUSION_PARAMETER_BYTES`].
pub fn emit_fusion_strided(plan: &FusionPlan, rank: u32) -> Result<EmittedFusion, Error> {
    if rank as usize > MAX_RANK {
        return Err(Error::RankOutOfRange);
    }
    emit(plan, FusionLayout::Strided { rank })
}

/// Bytes of the by-value `t4a_fused_layout` struct: `rank` extents, then per operand
/// one offset and `rank` strides, all `long long` (so no padding).
fn layout_struct_bytes(rank: u32, operands: usize) -> usize {
    8 * (rank as usize + operands * (1 + rank as usize))
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::Bool => "bool",
        DType::C32 => "c32",
        DType::C64 => "c64",
    }
}

fn parameters_of(plan: &FusionPlan, layout: FusionLayout) -> Vec<FusionParameter> {
    let scalar = scalar_name(plan.dtype);
    let mut parameters = Vec::new();
    for output in 0..plan.outputs.len() {
        parameters.push(FusionParameter {
            name: format!("out{output}"),
            kind: FusionParameterKind::Output,
            c_type: format!("{scalar}*"),
            size: 8,
            align: 8,
        });
    }
    for input in 0..plan.inputs {
        parameters.push(FusionParameter {
            name: format!("in{input}"),
            kind: FusionParameterKind::Input,
            c_type: format!("const {scalar}*"),
            size: 8,
            align: 8,
        });
    }
    if let FusionLayout::Strided { rank } = layout {
        let operands = plan.outputs.len() + plan.inputs as usize;
        parameters.push(FusionParameter {
            name: "layout".to_string(),
            kind: FusionParameterKind::Layout,
            c_type: "t4a_fused_layout".to_string(),
            // Bounded by `MAX_RANK` and the parameter budget before it is narrowed.
            size: layout_struct_bytes(rank, operands).min(u32::MAX as usize) as u32,
            align: 8,
        });
    }
    parameters.push(FusionParameter {
        name: "len".to_string(),
        kind: FusionParameterKind::Length,
        c_type: "long long".to_string(),
        size: 8,
        align: 8,
    });
    parameters
}

/// The entry's parameter list as C++ text, shared by the prototype and the definition
/// so the two can never disagree.
fn parameter_list(parameters: &[FusionParameter]) -> String {
    parameters
        .iter()
        .map(|parameter| format!("{} {}", parameter.c_type, parameter.name))
        .collect::<Vec<_>>()
        .join(", ")
}

fn emit_header(plan: &FusionPlan, layout: FusionLayout, parameters: &[FusionParameter]) -> String {
    let mut header = String::new();
    header.push_str(
        "// Generated by t4a-cuda-kernels: declarations of one fused element-wise entry.\n",
    );
    header.push_str(
        "// Expects the definitions of t4a/abi.cuh before it; the emitted source embeds them.\n",
    );
    let layout_text = match layout {
        FusionLayout::Contiguous => "contiguous".to_string(),
        FusionLayout::Strided { rank } => format!("strided rank {rank}"),
    };
    header.push_str(&format!(
        "// dtype {}, {} input(s), {} output(s), layout {layout_text}.\n",
        dtype_name(plan.dtype),
        plan.inputs,
        plan.outputs.len(),
    ));
    header.push_str("#ifndef T4A_FUSED_ELEMENTWISE_H_\n#define T4A_FUSED_ELEMENTWISE_H_\n\n");
    if let FusionLayout::Strided { rank } = layout {
        let operands = plan.outputs.len() + plan.inputs as usize;
        header.push_str(
            "// One operand's runtime addressing: element offset of coordinate zero and one\n\
             // signed element stride per axis (axis 0 fastest; zero broadcasts an input).\n\
             typedef struct {\n  long long offset;\n",
        );
        if rank > 0 {
            header.push_str(&format!("  long long strides[{rank}];\n"));
        }
        header.push_str("} t4a_fused_operand;\n\n");
        header.push_str(
            "// By-value runtime layout of every operand over one shared logical shape:\n\
             // operand[0..outputs) are the outputs, then the inputs, in plan order.\n\
             typedef struct {\n",
        );
        if rank > 0 {
            header.push_str(&format!("  long long extents[{rank}];\n"));
        }
        header.push_str(&format!(
            "  t4a_fused_operand operand[{operands}];\n}} t4a_fused_layout;\n\n"
        ));
        header.push_str(&format!(
            "#if defined(__cplusplus)\n\
             static_assert(sizeof(t4a_fused_operand) == {}, \"t4a_fused_operand size\");\n\
             static_assert(sizeof(t4a_fused_layout) == {}, \"t4a_fused_layout size\");\n\
             static_assert(alignof(t4a_fused_layout) == 8, \"t4a_fused_layout alignment\");\n\
             #endif\n\n",
            8 * (1 + rank as usize),
            layout_struct_bytes(rank, operands),
        ));
    }
    header.push_str(&format!(
        "#if defined(__CUDACC__)\nextern \"C\" __global__ void {FUSION_ENTRY}({});\n#endif\n\n",
        parameter_list(parameters)
    ));
    header.push_str("#endif  // T4A_FUSED_ELEMENTWISE_H_\n");
    header
}

fn emit_abi_manifest(
    plan: &FusionPlan,
    layout: FusionLayout,
    parameters: &[FusionParameter],
) -> String {
    // A contiguous entry has no classified rank: it is flat over `len`.
    let (layout_name, rank) = match layout {
        FusionLayout::Contiguous => ("contiguous", "null".to_string()),
        FusionLayout::Strided { rank } => ("strided", rank.to_string()),
    };
    let mut text = String::new();
    text.push_str("{\n");
    text.push_str("  \"format\": \"t4a-fused-elementwise-manifest/1\",\n");
    text.push_str(&format!("  \"entry\": \"{FUSION_ENTRY}\",\n"));
    text.push_str(&format!("  \"abi_revision\": {},\n", crate::ABI_REVISION));
    text.push_str(&format!("  \"dtype\": \"{}\",\n", dtype_name(plan.dtype)));
    text.push_str(&format!("  \"layout\": \"{layout_name}\",\n"));
    text.push_str(&format!("  \"rank\": {rank},\n"));
    text.push_str(&format!("  \"inputs\": {},\n", plan.inputs));
    text.push_str(&format!("  \"outputs\": {},\n", plan.outputs.len()));
    text.push_str(&format!("  \"block\": {FLAT_BLOCK},\n"));
    text.push_str("  \"index_width\": 64,\n");
    text.push_str("  \"includes\": [],\n");
    text.push_str(&format!(
        "  \"parameter_bytes\": {},\n",
        parameters.iter().map(|p| p.size as usize).sum::<usize>()
    ));
    text.push_str("  \"parameters\": [\n");
    for (position, parameter) in parameters.iter().enumerate() {
        let kind = match parameter.kind {
            FusionParameterKind::Output => "output",
            FusionParameterKind::Input => "input",
            FusionParameterKind::Layout => "layout",
            FusionParameterKind::Length => "length",
        };
        text.push_str(&format!(
            "    {{\"name\": \"{}\", \"kind\": \"{kind}\", \"type\": \"{}\", \"size\": {}, \"align\": {}}}{}\n",
            parameter.name,
            parameter.c_type,
            parameter.size,
            parameter.align,
            if position + 1 == parameters.len() { "" } else { "," },
        ));
    }
    text.push_str("  ]\n}\n");
    text
}

/// The address of operand `operand` at the decoded coordinates `c0..`, as one C++
/// expression over the by-value layout argument.
fn address_text(operand: usize, rank: u32) -> String {
    let mut text = format!("layout.operand[{operand}].offset");
    for axis in 0..rank {
        text.push_str(&format!(
            " + c{axis} * layout.operand[{operand}].strides[{axis}]"
        ));
    }
    text
}

fn emit(plan: &FusionPlan, layout: FusionLayout) -> Result<EmittedFusion, Error> {
    validate(plan, layout)?;

    let dtype = plan.dtype;
    let scalar = scalar_name(dtype);
    let parameters = parameters_of(plan, layout);
    let header = emit_header(plan, layout, &parameters);
    let abi_manifest = emit_abi_manifest(plan, layout, &parameters);

    let mut source = String::with_capacity(ABI_HEADER.len() + header.len() + 256 * 48);
    source.push_str("// Generated by t4a-cuda-kernels: fused element-wise region.\n");
    source.push_str(
        "// The canonical helper definitions follow verbatim from the CUDA ABI header.\n",
    );
    source.push_str(ABI_HEADER);
    source.push('\n');
    source.push_str(&header);
    source.push('\n');
    source.push_str(&format!(
        "extern \"C\" __global__ void {FUSION_ENTRY}({}) {{\n",
        parameter_list(&parameters)
    ));
    source.push_str(
        "  const long long index = \
         static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;\n  \
         if (index >= len) {\n    return;\n  }\n",
    );
    let outputs = plan.outputs.len();
    // Where operand `n` (outputs first, then inputs) is read or written.
    let at = |operand: usize| match layout {
        FusionLayout::Contiguous => "index".to_string(),
        FusionLayout::Strided { .. } => format!("at{operand}"),
    };
    if let FusionLayout::Strided { rank } = layout {
        // Decode the flat logical index, axis 0 fastest; the last axis takes the
        // remaining quotient without a division.
        match rank {
            0 => {}
            1 => source.push_str("  const long long c0 = index;\n"),
            _ => {
                source.push_str("  long long rest = index;\n");
                for axis in 0..rank - 1 {
                    source.push_str(&format!(
                        "  const long long c{axis} = rest % layout.extents[{axis}];\n  \
                         rest /= layout.extents[{axis}];\n"
                    ));
                }
                source.push_str(&format!("  const long long c{} = rest;\n", rank - 1));
            }
        }
        for operand in 0..outputs + plan.inputs as usize {
            source.push_str(&format!(
                "  const long long at{operand} = {};\n",
                address_text(operand, rank)
            ));
        }
    }
    for input in 0..plan.inputs {
        source.push_str(&format!(
            "  const {scalar} v{input} = in{input}[{}];\n",
            at(outputs + input as usize)
        ));
    }
    for (position, instruction) in plan.instructions.iter().enumerate() {
        // A comparison yields a mask, every other instruction a scalar.
        let ty = if instruction.op.is_compare() {
            "bool"
        } else {
            scalar
        };
        source.push_str(&format!(
            "  const {ty} v{} = {};\n",
            plan.inputs as usize + position,
            render(instruction, dtype, plan.inputs),
        ));
    }
    for (output, operand) in plan.outputs.iter().enumerate() {
        source.push_str(&format!(
            "  out{output}[{}] = {};\n",
            at(output),
            operand_text(*operand, plan.inputs, dtype),
        ));
    }
    source.push_str("}\n");

    let manifest = FusionManifest {
        entry: FUSION_ENTRY,
        abi_revision: crate::ABI_REVISION,
        dtype,
        inputs: plan.inputs,
        outputs: plan.outputs.len() as u32,
        block: FLAT_BLOCK,
        index_width: 64,
    };

    let mut material = Vec::new();
    push_field(&mut material, &crate::ABI_REVISION.to_le_bytes());
    push_text(&mut material, FUSION_ENTRY);
    push_field(&mut material, &[dtype.tag() as u8]);
    push_field(&mut material, &plan.inputs.to_le_bytes());
    push_field(&mut material, &(plan.outputs.len() as u32).to_le_bytes());
    // The layout classification: a tag, then the rank of a strided entry.
    match layout {
        FusionLayout::Contiguous => push_field(&mut material, &[0]),
        FusionLayout::Strided { rank } => {
            push_field(&mut material, &[1]);
            push_field(&mut material, &rank.to_le_bytes());
        }
    }
    push_text(&mut material, &source);

    Ok(EmittedFusion {
        source,
        header,
        abi_manifest,
        manifest,
        layout,
        parameters,
        key: ArtifactKey { material },
    })
}

/// Complete the artifact key with the caller's compiler identity.
///
/// Two prepared kernels are the same artifact only when the canonical material, the
/// compiler options, the target (architecture and output kind) and the compiler
/// version all agree.
pub fn artifact_key(
    emitted: &EmittedFusion,
    options: &str,
    target: &str,
    compiler: &str,
) -> ArtifactKey {
    let mut material = emitted.key.material.clone();
    push_text(&mut material, options);
    push_text(&mut material, target);
    push_text(&mut material, compiler);
    ArtifactKey { material }
}

pub(crate) fn push_field(material: &mut Vec<u8>, field: &[u8]) {
    material.extend_from_slice(&(field.len() as u64).to_le_bytes());
    material.extend_from_slice(field);
}

pub(crate) fn push_text(material: &mut Vec<u8>, field: &str) {
    push_field(material, field.as_bytes());
}

fn validate(plan: &FusionPlan, layout: FusionLayout) -> Result<(), Error> {
    if plan.outputs.is_empty() || plan.inputs == 0 {
        return Err(Error::FusionEmpty);
    }
    // The dtype is checked before anything else: a plan with no instructions would
    // otherwise emit `float*` accesses for a one-byte Bool plan.
    if !matches!(
        plan.dtype,
        DType::F32 | DType::F64 | DType::C32 | DType::C64
    ) {
        return Err(Error::FusionEligibility);
    }
    if plan.instructions.len() > MAX_FUSION_INSTRUCTIONS {
        return Err(Error::FusionTooLarge);
    }
    // One pointer per input and per output, plus the element count, plus the
    // by-value layout of a strided entry (`rank` extents and, per operand, an offset
    // and `rank` strides, each eight bytes).
    let operands = (plan.inputs as usize)
        .checked_add(plan.outputs.len())
        .ok_or(Error::FusionTooLarge)?;
    let layout_bytes = match layout {
        FusionLayout::Contiguous => Some(0),
        FusionLayout::Strided { rank } => operands
            .checked_mul(1 + rank as usize)
            .and_then(|words| words.checked_add(rank as usize))
            .and_then(|words| words.checked_mul(8)),
    }
    .ok_or(Error::FusionTooLarge)?;
    let parameters = operands
        .checked_add(1)
        .and_then(|count| count.checked_mul(8))
        .and_then(|bytes| bytes.checked_add(layout_bytes))
        .ok_or(Error::FusionTooLarge)?;
    if parameters > MAX_FUSION_PARAMETER_BYTES {
        return Err(Error::FusionTooLarge);
    }
    // `masks[i]` is whether instruction `i` yields a mask. Masks and scalars are the
    // only two value kinds: a mask feeds only the first operand of `Select`, and every
    // other operand (including both `Select` branches) is a scalar.
    let mut masks: Vec<bool> = Vec::with_capacity(plan.instructions.len());
    for (position, instruction) in plan.instructions.iter().enumerate() {
        if !instruction.op.accepts(plan.dtype) {
            return Err(Error::FusionEligibility);
        }
        if instruction.operands.len() != instruction.op.arity() {
            return Err(Error::FusionArity);
        }
        for (slot, operand) in instruction.operands.iter().enumerate() {
            let is_mask = match *operand {
                FusionOperand::Input(index) if index < plan.inputs => false,
                FusionOperand::Value(index) if (index as usize) < position => masks[index as usize],
                FusionOperand::Const(_) => false,
                _ => return Err(Error::FusionOperand),
            };
            let wants_mask = instruction.op == FusionOp::Select && slot == 0;
            if is_mask != wants_mask {
                return Err(Error::FusionOperand);
            }
        }
        masks.push(instruction.op.is_compare());
    }
    for operand in &plan.outputs {
        match *operand {
            FusionOperand::Input(index) if index < plan.inputs => {}
            // A mask is not a buffer element, so it cannot be a live-out.
            FusionOperand::Value(index) if masks.get(index as usize) == Some(&false) => {}
            FusionOperand::Const(_) => {}
            _ => return Err(Error::FusionOperand),
        }
    }
    Ok(())
}

/// Region values are emitted as `v0..` for the inputs and continue past them for the
/// instructions, so an instruction value's name is its operand index shifted by the
/// input count.
fn operand_text(operand: FusionOperand, inputs: u32, dtype: DType) -> String {
    match operand {
        FusionOperand::Input(index) => format!("v{index}"),
        FusionOperand::Value(index) => format!("v{}", inputs + index),
        FusionOperand::Const(bits) => constant_text(f64::from_bits(bits), dtype),
    }
}

/// A literal spelled by its bit pattern, so every value (NaN payloads, infinities,
/// signed zero, subnormals) reaches the device exactly and no decimal round trip or
/// locale can change it.
fn constant_text(value: f64, dtype: DType) -> String {
    let f32_bits = |value: f64| format!("__int_as_float({:#010x})", (value as f32).to_bits());
    let f64_bits = |value: f64| {
        format!(
            "__longlong_as_double(static_cast<long long>({:#018x}ULL))",
            value.to_bits()
        )
    };
    match dtype {
        DType::F64 => f64_bits(value),
        DType::C32 => format!("t4a_cuda_c32{{{}, 0.0f}}", f32_bits(value)),
        DType::C64 => format!("t4a_cuda_c64{{{}, 0.0}}", f64_bits(value)),
        _ => f32_bits(value),
    }
}

fn scalar_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "float",
        DType::F64 => "double",
        DType::C32 => "t4a_cuda_c32",
        DType::C64 => "t4a_cuda_c64",
        DType::I32 | DType::I64 | DType::Bool => "float",
    }
}

/// One instruction as a C++ expression over the canonical helpers, so a fused chain
/// and the equivalent per-operation launches share one definition of each operation.
fn render(instruction: &FusionInstruction, dtype: DType, inputs: u32) -> String {
    let complex = matches!(dtype, DType::C32 | DType::C64);
    let operand = |position: usize| operand_text(instruction.operands[position], inputs, dtype);
    let lhs = operand(0);
    match instruction.op {
        FusionOp::Add => format!("t4a_cuda_add({lhs}, {})", operand(1)),
        FusionOp::Mul => format!("t4a_cuda_mul({lhs}, {})", operand(1)),
        FusionOp::Div if complex => format!("t4a_cuda_div_complex({lhs}, {})", operand(1)),
        FusionOp::Div => format!("({lhs} / {})", operand(1)),
        FusionOp::Neg => format!("t4a_cuda_neg({lhs})"),
        FusionOp::Abs => format!("t4a_cuda_fabs({lhs})"),
        FusionOp::Conj => format!("t4a_cuda_conj({lhs})"),
        FusionOp::Max => format!("t4a_cuda_max({lhs}, {})", operand(1)),
        FusionOp::Min => format!("t4a_cuda_min({lhs}, {})", operand(1)),
        FusionOp::Clamp => format!("t4a_cuda_clamp({lhs}, {}, {})", operand(1), operand(2)),
        FusionOp::Exp => format!("t4a_cuda_exp({lhs})"),
        FusionOp::Log => format!("t4a_cuda_log({lhs})"),
        FusionOp::Sin => format!("t4a_cuda_sin({lhs})"),
        FusionOp::Cos => format!("t4a_cuda_cos({lhs})"),
        FusionOp::Tanh => format!("t4a_cuda_tanh({lhs})"),
        FusionOp::Sqrt => format!("t4a_cuda_sqrt({lhs})"),
        FusionOp::Rsqrt => format!("t4a_cuda_rsqrt({lhs})"),
        FusionOp::Pow => format!("t4a_cuda_pow({lhs}, {})", operand(1)),
        FusionOp::Expm1 => format!("t4a_cuda_expm1({lhs})"),
        FusionOp::Log1p => format!("t4a_cuda_log1p({lhs})"),
        FusionOp::Erf => format!("t4a_cuda_erf({lhs})"),
        FusionOp::Lt => format!("({lhs} < {})", operand(1)),
        FusionOp::Le => format!("({lhs} <= {})", operand(1)),
        FusionOp::Gt => format!("({lhs} > {})", operand(1)),
        FusionOp::Ge => format!("({lhs} >= {})", operand(1)),
        FusionOp::Eq => format!("({lhs} == {})", operand(1)),
        FusionOp::Ne => format!("({lhs} != {})", operand(1)),
        FusionOp::Select => format!("({lhs} ? {} : {})", operand(1), operand(2)),
    }
}
