//! Compiled-parameter classification and the runtime-value boundary.
//!
//! This module implements the normative parameter taxonomy from
//! `docs/design/cubecl-performance-parity.md` §1 and `docs/abi/c-kernel-abi.md`:
//!
//! - **Compiled parameters** ([`CompiledParameter`]): dtype, rank class, axis map,
//!   algorithm configuration and unrolled small-rank layout policy. These may
//!   specialize compiled code and enter compilation/specialization artifact keys.
//! - **Runtime values** ([`RuntimeParameter`]): sizes (extents, counts, lengths,
//!   window/chunk sizes), strides, offsets (base offsets, starts, padding,
//!   concatenation offsets, diagonal `k`) and ordinary numerical scalars (plus
//!   buffer pointers). These are launch arguments only and never enter emitted
//!   constants or artifact keys.
//!
//! WebGPU/Metal `*_comptime_layout_kernel` baked-layout twins are deliberately
//! excluded from the CUDA ABI: [`SmallRankLayout`] classifies layout transport
//! and rank bounds only, never concrete extents, strides or offsets.

use crate::fusion::{push_field, push_text};
use crate::{
    source, ArtifactKey, BinaryOp, CompareOp, DType, Entry, Error, GatherPlan, LayoutRef,
    NormFlags, RankVariant, ReduceOp, ReduceStrategy, RowSchedule, ScalarSide, ScatterPlan,
    SoftmaxFlags, StridedBinaryOp, StridedOp, TileAxes, TransposeConfig, UnaryOp, ABI_REVISION,
    MAX_RANK,
};

const SPECIALIZATION_KEY_DOMAIN: &str = "t4a_cuda_specialization";
const MODULE_KEY_DOMAIN: &str = "t4a_cuda_module";

/// Parameter class permitted to specialize compiled code and enter an artifact key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompiledParameter {
    /// Element dtype (or `(dst, src)` / `(value, index)` dtype pair).
    DType,
    /// Rank class selecting between the fixed-capacity fast path (`rank <= MAX_RANK`)
    /// and the dynamic-rank general path (`_any`, `rank > MAX_RANK`).
    RankClass,
    /// Operation axis mapping: transpose permutation, broadcast `dims`, gather/scatter
    /// dimension maps, diagonal `(axis_a, axis_b)`, reduction axis, tile axes,
    /// concatenation axis, or static slice steps (distinct from tensor strides).
    AxisMap,
    /// Algorithm/variant configuration: tile/block-rows/padding/vector width
    /// (`TransposeConfig`), index arithmetic width (32-bit vs 64-bit), op/mode/strategy/flag
    /// tags, or fused-expression op graph / arity / output count.
    AlgorithmConfig,
    /// Unrolled small-rank layout policy: fixed-capacity (`MAX_RANK`) by-value POD
    /// layout transport (optionally bound to a validated small rank `<= MAX_RANK`)
    /// versus device-resident dynamic-rank `_any` transport. Carries no concrete
    /// extents, strides or offsets.
    UnrolledSmallRankLayout,
}

impl CompiledParameter {
    /// All five compiled-parameter classes in canonical order.
    pub const ALL: [CompiledParameter; 5] = [
        CompiledParameter::DType,
        CompiledParameter::RankClass,
        CompiledParameter::AxisMap,
        CompiledParameter::AlgorithmConfig,
        CompiledParameter::UnrolledSmallRankLayout,
    ];

    /// Stable machine-readable name of this compiled parameter class.
    pub const fn name(self) -> &'static str {
        match self {
            CompiledParameter::DType => "dtype",
            CompiledParameter::RankClass => "rank_class",
            CompiledParameter::AxisMap => "axis_map",
            CompiledParameter::AlgorithmConfig => "algorithm_config",
            CompiledParameter::UnrolledSmallRankLayout => "unrolled_small_rank_layout",
        }
    }
}

/// Parameter class that must remain a runtime launch argument and must never
/// enter emitted constants or compilation/specialization artifact keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeParameter {
    /// Axis extents, buffer lengths, logical element counts, flattened products,
    /// reduction lengths, row-view extents (`inner`/`axis_len`/`outer`), chunk
    /// counts/lengths, and gather/slice window extents (`slice_sizes`).
    Size,
    /// Signed tensor strides, `batch_stride`, validation sampling stride and
    /// broadcast mask strides.
    Stride,
    /// Base element offsets, `src_offset`, static/dynamic slice starts, padding
    /// amounts (`edge_low`/`edge_high`/`interior`), running concatenation offsets
    /// and diagonal offset `k`.
    Offset,
    /// Ordinary numerical scalar arguments (`alpha`/`beta`, `eps`, validation bounds
    /// `max_exact_integer`/`min`/`max`, scalar operand values) and buffer addresses.
    Scalar,
}

impl RuntimeParameter {
    /// All four runtime-parameter classes in canonical order.
    pub const ALL: [RuntimeParameter; 4] = [
        RuntimeParameter::Size,
        RuntimeParameter::Stride,
        RuntimeParameter::Offset,
        RuntimeParameter::Scalar,
    ];

    /// Stable machine-readable name of this runtime parameter class.
    pub const fn name(self) -> &'static str {
        match self {
            RuntimeParameter::Size => "size",
            RuntimeParameter::Stride => "stride",
            RuntimeParameter::Offset => "offset",
            RuntimeParameter::Scalar => "scalar",
        }
    }
}

/// Which side of the compilation boundary a parameter class belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParameterBoundary {
    /// Compiled specialization parameter; enters the artifact key.
    Compiled(CompiledParameter),
    /// Runtime launch value; excluded from emitted constants and artifact keys.
    Runtime(RuntimeParameter),
}

impl ParameterBoundary {
    /// Whether this parameter class is compiled (rather than runtime).
    pub const fn is_compiled(self) -> bool {
        matches!(self, ParameterBoundary::Compiled(_))
    }

    /// Whether concrete values in this class may enter a compilation/specialization key.
    pub const fn enters_artifact_key(self) -> bool {
        self.is_compiled()
    }
}

/// One row of the canonical compiled-vs-runtime parameter classification table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParameterRecord {
    /// Stable identifier of this parameter class.
    pub name: &'static str,
    /// Compiled vs runtime classification.
    pub boundary: ParameterBoundary,
    /// Whether concrete values of this class enter the artifact key.
    pub enters_artifact_key: bool,
    /// Concrete ABI types/arguments classified under this entry.
    pub abi_examples: &'static str,
    /// Normative native CUDA treatment.
    pub treatment: &'static str,
}

/// Complete compiled-vs-runtime parameter classification table for CUDA ABI revision 18
/// and the fused-expression emitter.
pub const PARAMETER_TABLE: &[ParameterRecord] = &[
    ParameterRecord {
        name: "dtype",
        boundary: ParameterBoundary::Compiled(CompiledParameter::DType),
        enters_artifact_key: true,
        abi_examples: "DType, (dst_dtype, src_dtype), (dtype, index_dtype), FusionPlan::dtype",
        treatment: "Compiled specialization parameter: enters emitted source/templates and artifact key.",
    },
    ParameterRecord {
        name: "rank_class",
        boundary: ParameterBoundary::Compiled(CompiledParameter::RankClass),
        enters_artifact_key: true,
        abi_examples: "RankVariant::Fast (rank <= MAX_RANK) vs RankVariant::General (_any twin)",
        treatment: "Compiled specialization parameter: selects fast vs _any symbol and enters artifact key.",
    },
    ParameterRecord {
        name: "axis_map",
        boundary: ParameterBoundary::Compiled(CompiledParameter::AxisMap),
        enters_artifact_key: true,
        abi_examples: "Permutation, BroadcastDims, Gather/Scatter dimension maps (excluding slice_sizes), DiagonalAxes, ReduceAxis, TileAxes, ConcatAxis, StaticSliceSteps",
        treatment: "Compiled specialization parameter: structural axis mapping enters artifact key; concrete extents, tensor strides and starts stay runtime.",
    },
    ParameterRecord {
        name: "algorithm_config",
        boundary: ParameterBoundary::Compiled(CompiledParameter::AlgorithmConfig),
        enters_artifact_key: true,
        abi_examples: "TransposeConfig, IndexWidth (32/64-bit), ReduceOp/ReduceStrategy, UnaryOp, BinaryOp/ScalarSide, CompareOp, StridedOp, StridedBinaryOp, SoftmaxFlags/NormFlags + RowSchedule, FusionPlan op graph",
        treatment: "Compiled specialization parameter: selects algorithm/template/mode variant and enters artifact key; runtime split chunk counts stay runtime.",
    },
    ParameterRecord {
        name: "unrolled_small_rank_layout",
        boundary: ParameterBoundary::Compiled(CompiledParameter::UnrolledSmallRankLayout),
        enters_artifact_key: true,
        abi_examples: "SmallRankLayout::{None, ByValueFixedCap, UnrolledRank(r <= MAX_RANK), DeviceDynamicRank}",
        treatment: "Compiled specialization parameter: classifies by-value POD / validated small-rank unroll policy vs device _any layout; never bakes concrete extents/strides/offsets (WebGPU/Metal *_comptime_layout_kernel excluded).",
    },
    ParameterRecord {
        name: "size",
        boundary: ParameterBoundary::Runtime(RuntimeParameter::Size),
        enters_artifact_key: false,
        abi_examples: "Layout::extents, len, out_len, in_len, dst_fast_extent, src_fast_extent, batches, rows, cols, inner/axis_len/outer, chunks/chunk_len, row_chunks/chunk_rows, GatherPlan::slice_sizes",
        treatment: "Runtime launch argument only: recomputes Launch geometry/workspace separately; never enters emitted constants or artifact key.",
    },
    ParameterRecord {
        name: "stride",
        boundary: ParameterBoundary::Runtime(RuntimeParameter::Stride),
        enters_artifact_key: false,
        abi_examples: "Layout::strides (including negative and broadcast 0), batch_stride, validate_real_cast stride, CMaskMap::{inner_stride, axis_stride, outer_stride}",
        treatment: "Runtime launch argument only: carried by value in Layout/CLayout or device geometry in _any; never enters artifact key.",
    },
    ParameterRecord {
        name: "offset",
        boundary: ParameterBoundary::Runtime(RuntimeParameter::Offset),
        enters_artifact_key: false,
        abi_examples: "Layout::offset, src_offset, slice starts, dynamic starts, pad edge_low/edge_high/interior, concatenate axis_offset, tril/triu diagonal k",
        treatment: "Runtime launch argument only: carried as scalar/POD or device buffer; never enters artifact key.",
    },
    ParameterRecord {
        name: "scalar",
        boundary: ParameterBoundary::Runtime(RuntimeParameter::Scalar),
        enters_artifact_key: false,
        abi_examples: "CombinedStrided alpha/beta coeffs, Norm eps, validation max_exact_integer/min/max, scalar operand values, device buffer pointers",
        treatment: "Runtime launch argument only: never enters artifact key (distinct from compile-time expression literals in FusionOperand::Const).",
    },
];

/// Per-entry classification record linking an [`Entry`] to its translation unit and
/// applicable compiled-parameter dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryClassification {
    /// Static CUDA kernel entry.
    pub entry: Entry,
    /// Translation unit in [`source::MODULES`] exporting this entry.
    pub module_name: &'static str,
    /// Whether this entry has a dynamic-rank `_any` twin in [`crate::GeneralEntry::ALL`].
    pub has_general_rank_twin: bool,
    /// Whether the fast symbol carries a fixed-capacity by-value `t4a_cuda_layout`
    /// small-rank layout POD (`rank <= MAX_RANK`).
    pub uses_unrolled_small_rank_layout: bool,
    /// Whether the operation carries an axis-mapping attribute.
    pub has_axis_map: bool,
    /// Whether the operation carries an algorithm/variant/mode configuration.
    pub has_algorithm_config: bool,
}

/// Return the classification record for `entry`.
pub fn entry_classification(entry: Entry) -> EntryClassification {
    let module_name = source::module_of(entry)
        .expect("every Entry::ALL variant belongs to a source::Module")
        .name;
    let has_general_rank_twin = entry.general().is_some();
    let uses_unrolled_small_rank_layout =
        has_general_rank_twin || matches!(entry, Entry::TiledUnary | Entry::TiledBinary);
    let has_axis_map = matches!(
        entry,
        Entry::TiledTranspose
            | Entry::BroadcastInDim
            | Entry::ConcatenateCopy
            | Entry::ExtractDiagonal
            | Entry::EmbedDiagonalCopy
            | Entry::Slice
            | Entry::Reduce
            | Entry::ReducePartials
            | Entry::Gather
            | Entry::ScatterAdd
            | Entry::TiledUnary
            | Entry::TiledBinary
    );
    let has_algorithm_config = matches!(
        entry,
        Entry::FillZeroView
            | Entry::MaterializeStrided
            | Entry::ContiguousToView
            | Entry::StridedToStrided
            | Entry::TiledTranspose
            | Entry::Reduce
            | Entry::ReducePartials
            | Entry::Unary
            | Entry::Binary
            | Entry::Compare
            | Entry::CombinedStrided
            | Entry::StridedUnary
            | Entry::StridedBinary
            | Entry::StridedCompare
            | Entry::TiledUnary
            | Entry::TiledBinary
            | Entry::SoftmaxForward
            | Entry::SoftmaxForwardPartials
            | Entry::SoftmaxForwardCombine
            | Entry::SoftmaxVjp
            | Entry::SoftmaxVjpPartials
            | Entry::SoftmaxVjpCombine
            | Entry::NormForward
            | Entry::NormForwardPartials
            | Entry::NormForwardCombine
            | Entry::NormVjpInput
            | Entry::NormVjpInputPartials
            | Entry::NormVjpInputCombine
            | Entry::NormVjpParamsPartials
            | Entry::NormVjpParamsCombine
    );
    EntryClassification {
        entry,
        module_name,
        has_general_rank_twin,
        uses_unrolled_small_rank_layout,
        has_axis_map,
        has_algorithm_config,
    }
}

/// Small-rank layout transport and unrolling policy.
///
/// Classifies how layout metadata is carried and iterated without ever baking
/// concrete extents, strides or offsets into compiled code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmallRankLayout {
    /// Entry takes no per-axis layout descriptor (flat 1D or `[inner, axis_len, outer]` row view).
    None,
    /// By-value fixed-capacity POD (`t4a_cuda_layout`, cap [`MAX_RANK`]) with runtime
    /// rank `<= MAX_RANK` and no device metadata upload.
    ByValueFixedCap,
    /// By-value fixed-capacity POD specialized to one validated small rank (`0..=MAX_RANK`)
    /// for unrolled axis loops; carries the rank only, never concrete extents, strides
    /// or offsets.
    UnrolledRank(u32),
    /// Device-resident pointer-geometry POD (`t4a_cuda_layout_any`) for arbitrary runtime
    /// rank ([`RankVariant::General`]).
    DeviceDynamicRank,
}

impl SmallRankLayout {
    /// Default small-rank layout policy for `entry` under `rank_class`.
    pub fn for_entry(entry: Entry, rank_class: RankVariant) -> SmallRankLayout {
        let info = entry_classification(entry);
        match rank_class {
            RankVariant::Fast => {
                if info.uses_unrolled_small_rank_layout {
                    SmallRankLayout::ByValueFixedCap
                } else {
                    SmallRankLayout::None
                }
            }
            RankVariant::General => SmallRankLayout::DeviceDynamicRank,
        }
    }

    /// Build a validated [`SmallRankLayout::UnrolledRank`] bounded by [`MAX_RANK`].
    ///
    /// # Errors
    ///
    /// [`Error::RankOutOfRange`] when `rank as usize > MAX_RANK`.
    pub fn unrolled(rank: u32) -> Result<SmallRankLayout, Error> {
        if rank as usize > MAX_RANK {
            return Err(Error::RankOutOfRange);
        }
        Ok(SmallRankLayout::UnrolledRank(rank))
    }

    fn encode(&self, material: &mut Vec<u8>) {
        match *self {
            SmallRankLayout::None => push_field(material, &[0]),
            SmallRankLayout::ByValueFixedCap => push_field(material, &[1]),
            SmallRankLayout::UnrolledRank(rank) => {
                let mut bytes = [0u8; 5];
                bytes[0] = 2;
                bytes[1..].copy_from_slice(&rank.to_le_bytes());
                push_field(material, &bytes);
            }
            SmallRankLayout::DeviceDynamicRank => push_field(material, &[3]),
        }
    }
}

/// Index/quotient arithmetic width selected for a compiled variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexWidth {
    /// 32-bit quotient/index arithmetic over a proved signed-32-bit range.
    Bits32,
    /// General 64-bit arithmetic.
    Bits64,
}

impl IndexWidth {
    /// Select narrow (32-bit) vs wide (64-bit) coordinate decoding from a logical
    /// element count, matching `t4a_cuda_decode_fits_narrow` in `cuda/src/movement.cu`.
    pub const fn for_flat_len(len: i64) -> IndexWidth {
        if len >= 0 && len <= i32::MAX as i64 {
            IndexWidth::Bits32
        } else {
            IndexWidth::Bits64
        }
    }

    /// Select narrow (32-bit) vs wide (64-bit) indexing for [`Entry::TiledTranspose`],
    /// matching the exact guard in `t4a_cuda_tiled_transpose` (`cuda/src/movement.cu`).
    pub const fn for_tiled_transpose(
        src_offset: i64,
        batch_stride: i64,
        batches: i64,
        dst_fast_extent: i64,
        src_fast_extent: i64,
    ) -> IndexWidth {
        let max_i32 = i32::MAX as i64;
        if src_offset < 0
            || batch_stride < 0
            || batches <= 0
            || dst_fast_extent <= 0
            || src_fast_extent <= 0
            || src_offset > max_i32
            || batch_stride > max_i32
            || dst_fast_extent > max_i32
            || src_fast_extent > max_i32
        {
            return IndexWidth::Bits64;
        }
        let matrix = dst_fast_extent * src_fast_extent;
        let last_batch = batches - 1;
        match last_batch.checked_mul(batch_stride) {
            Some(batch_span) => match batch_span.checked_add(matrix - 1) {
                Some(last_index) if last_index <= max_i32 => {
                    match src_offset.checked_add(last_index) {
                        Some(last_src) if last_src <= max_i32 => IndexWidth::Bits32,
                        _ => IndexWidth::Bits64,
                    }
                }
                _ => IndexWidth::Bits64,
            },
            None => IndexWidth::Bits64,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            IndexWidth::Bits32 => 32,
            IndexWidth::Bits64 => 64,
        }
    }
}

/// Classified operation axis-mapping attribute.
///
/// Captures structural axis relationships while excluding concrete extents,
/// tensor strides, offsets and slice starts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AxisMap {
    /// Entry carries no axis mapping.
    #[default]
    None,
    /// Output-to-input axis permutation (e.g. transpose / permute).
    Permutation(Vec<u32>),
    /// `broadcast_in_dim` mapping: `dims[src_axis] = dst_axis`.
    BroadcastDims(Vec<u32>),
    /// Reduction axis index.
    ReduceAxis(u32),
    /// Diagonal `(axis_a, axis_b)` pair.
    DiagonalAxes { axis_a: u32, axis_b: u32 },
    /// Tile `(x, y)` axes for [`Entry::TiledUnary`] and [`Entry::TiledBinary`].
    TileAxes(TileAxes),
    /// Gather dimension maps, deliberately excluding runtime `slice_sizes` extents.
    Gather {
        window_dims: Vec<u32>,
        offset_dims: Vec<u32>,
        start_index_map: Vec<u32>,
        index_vector_dim: u32,
    },
    /// Additive-scatter dimension maps.
    Scatter {
        window_dims: Vec<u32>,
        update_window_dims: Vec<u32>,
        scatter_dims: Vec<u32>,
        index_vector_dim: u32,
    },
    /// Static slice-step attributes (each `>= 1`, distinct from tensor strides and starts).
    StaticSliceSteps(Vec<i64>),
    /// Concatenation axis index (excluding runtime running `axis_offset`).
    ConcatAxis(u32),
}

impl AxisMap {
    /// Project only the compiled axis-mapping fields from a [`GatherPlan`],
    /// discarding runtime `slice_sizes` window extents.
    pub fn from_gather_plan(plan: &GatherPlan) -> AxisMap {
        AxisMap::Gather {
            window_dims: plan.window_dims.clone(),
            offset_dims: plan.offset_dims.clone(),
            start_index_map: plan.start_index_map.clone(),
            index_vector_dim: plan.index_vector_dim,
        }
    }

    /// Project the compiled axis-mapping fields from a [`ScatterPlan`].
    pub fn from_scatter_plan(plan: &ScatterPlan) -> AxisMap {
        AxisMap::Scatter {
            window_dims: plan.window_dims.clone(),
            update_window_dims: plan.update_window_dims.clone(),
            scatter_dims: plan.scatter_dims.clone(),
            index_vector_dim: plan.index_vector_dim,
        }
    }

    fn validate(&self, entry: Entry, rank_class: RankVariant) -> Result<(), Error> {
        let fast = rank_class == RankVariant::Fast;
        match self {
            AxisMap::None => Ok(()),
            AxisMap::Permutation(perm) => {
                if fast && perm.len() > MAX_RANK {
                    return Err(Error::RankOutOfRange);
                }
                let mut seen = vec![false; perm.len()];
                for &axis in perm {
                    let index = axis as usize;
                    if index >= perm.len() {
                        return Err(Error::InvalidAxis);
                    }
                    if seen[index] {
                        return Err(Error::DuplicateAxis);
                    }
                    seen[index] = true;
                }
                Ok(())
            }
            AxisMap::BroadcastDims(dims) => {
                if fast && dims.len() > MAX_RANK {
                    return Err(Error::RankOutOfRange);
                }
                require_no_duplicates(dims)
            }
            AxisMap::ReduceAxis(_) | AxisMap::ConcatAxis(_) => Ok(()),
            AxisMap::DiagonalAxes { axis_a, axis_b } => {
                if entry == Entry::ExtractDiagonal && axis_a == axis_b {
                    return Err(Error::DuplicateAxis);
                }
                Ok(())
            }
            AxisMap::TileAxes(axes) => {
                if axes.x == axes.y {
                    return Err(Error::DuplicateAxis);
                }
                Ok(())
            }
            AxisMap::Gather {
                window_dims,
                offset_dims,
                start_index_map,
                ..
            } => {
                if window_dims.len() != offset_dims.len() {
                    return Err(Error::RankLength);
                }
                if fast && (window_dims.len() > MAX_RANK || start_index_map.len() > MAX_RANK) {
                    return Err(Error::RankOutOfRange);
                }
                require_no_duplicates(window_dims)?;
                require_no_duplicates(offset_dims)?;
                require_no_duplicates(start_index_map)
            }
            AxisMap::Scatter {
                window_dims,
                update_window_dims,
                scatter_dims,
                ..
            } => {
                if window_dims.len() != update_window_dims.len() {
                    return Err(Error::RankLength);
                }
                if fast && (window_dims.len() > MAX_RANK || scatter_dims.len() > MAX_RANK) {
                    return Err(Error::RankOutOfRange);
                }
                require_no_duplicates(window_dims)?;
                require_no_duplicates(update_window_dims)?;
                require_no_duplicates(scatter_dims)
            }
            AxisMap::StaticSliceSteps(steps) => {
                if fast && steps.len() > MAX_RANK {
                    return Err(Error::RankOutOfRange);
                }
                if steps.iter().any(|&step| step < 1) {
                    return Err(Error::InvalidStep);
                }
                Ok(())
            }
        }
    }

    fn encode(&self, material: &mut Vec<u8>) {
        match self {
            AxisMap::None => push_field(material, &[0]),
            AxisMap::Permutation(perm) => {
                push_field(material, &[1]);
                push_u32_slice(material, perm);
            }
            AxisMap::BroadcastDims(dims) => {
                push_field(material, &[2]);
                push_u32_slice(material, dims);
            }
            AxisMap::ReduceAxis(axis) => {
                push_field(material, &[3]);
                push_field(material, &axis.to_le_bytes());
            }
            AxisMap::DiagonalAxes { axis_a, axis_b } => {
                push_field(material, &[4]);
                push_field(material, &axis_a.to_le_bytes());
                push_field(material, &axis_b.to_le_bytes());
            }
            AxisMap::TileAxes(axes) => {
                push_field(material, &[5]);
                push_field(material, &axes.x.to_le_bytes());
                push_field(material, &axes.y.to_le_bytes());
            }
            AxisMap::Gather {
                window_dims,
                offset_dims,
                start_index_map,
                index_vector_dim,
            } => {
                push_field(material, &[6]);
                push_u32_slice(material, window_dims);
                push_u32_slice(material, offset_dims);
                push_u32_slice(material, start_index_map);
                push_field(material, &index_vector_dim.to_le_bytes());
            }
            AxisMap::Scatter {
                window_dims,
                update_window_dims,
                scatter_dims,
                index_vector_dim,
            } => {
                push_field(material, &[7]);
                push_u32_slice(material, window_dims);
                push_u32_slice(material, update_window_dims);
                push_u32_slice(material, scatter_dims);
                push_field(material, &index_vector_dim.to_le_bytes());
            }
            AxisMap::StaticSliceSteps(steps) => {
                push_field(material, &[8]);
                let mut bytes = Vec::with_capacity(steps.len() * 8);
                for &step in steps {
                    bytes.extend_from_slice(&step.to_le_bytes());
                }
                push_field(material, &bytes);
            }
            AxisMap::ConcatAxis(axis) => {
                push_field(material, &[9]);
                push_field(material, &axis.to_le_bytes());
            }
        }
    }
}

/// Classified algorithm/variant configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlgorithmConfig {
    /// Default single-algorithm entry with no extra variant selection.
    #[default]
    Default,
    /// [`Entry::TiledTranspose`] tile configuration and index width.
    TiledTranspose {
        config: TransposeConfig,
        index_width: IndexWidth,
    },
    /// Narrow (32-bit quotient) vs wide (64-bit) strided coordinate decoder.
    IndexWidth(IndexWidth),
    /// Reduction operation and strategy (excluding runtime split chunk counts).
    Reduce {
        op: ReduceOp,
        strategy: ReduceStrategy,
    },
    /// Unary operation tag.
    Unary(UnaryOp),
    /// Binary operation tag and scalar-side mode.
    Binary { op: BinaryOp, side: ScalarSide },
    /// Comparison predicate tag.
    Compare(CompareOp),
    /// Combined strided operation tag (`Mul` vs `Axpby`, excluding runtime `alpha`/`beta`).
    CombinedStrided(StridedOp),
    /// Layout-taking strided or tiled binary operation tag.
    StridedBinary(StridedBinaryOp),
    /// Softmax row-family mode flags and schedule (excluding row extents and mask strides).
    Softmax {
        flags: SoftmaxFlags,
        schedule: RowSchedule,
    },
    /// Normalization row-family mode flags and schedule (excluding `eps` and row extents).
    Norm {
        flags: NormFlags,
        schedule: RowSchedule,
    },
}

impl AlgorithmConfig {
    fn validate(
        self,
        entry: Entry,
        dtype: DType,
        secondary_dtype: Option<DType>,
    ) -> Result<(), Error> {
        match self {
            AlgorithmConfig::Default => Ok(()),
            AlgorithmConfig::TiledTranspose { .. } => {
                if entry == Entry::TiledTranspose {
                    Ok(())
                } else {
                    Err(Error::UnsupportedOp)
                }
            }
            AlgorithmConfig::IndexWidth(_) => {
                if matches!(
                    entry,
                    Entry::FillZeroView
                        | Entry::MaterializeStrided
                        | Entry::ContiguousToView
                        | Entry::StridedToStrided
                        | Entry::TiledTranspose
                ) {
                    Ok(())
                } else {
                    Err(Error::UnsupportedOp)
                }
            }
            AlgorithmConfig::Reduce { op, .. } => {
                if !matches!(entry, Entry::Reduce | Entry::ReducePartials) {
                    return Err(Error::UnsupportedOp);
                }
                if !op.supports(dtype) {
                    return Err(Error::UnsupportedDType);
                }
                Ok(())
            }
            AlgorithmConfig::Unary(op) => {
                if !matches!(
                    entry,
                    Entry::Unary | Entry::StridedUnary | Entry::TiledUnary
                ) {
                    return Err(Error::UnsupportedOp);
                }
                let src = secondary_dtype.unwrap_or(dtype);
                if !op.accepts(dtype, src) {
                    return Err(Error::UnsupportedOp);
                }
                Ok(())
            }
            AlgorithmConfig::Binary { op, side } => {
                if entry != Entry::Binary || !op.accepts(dtype, side) {
                    return Err(Error::UnsupportedOp);
                }
                Ok(())
            }
            AlgorithmConfig::Compare(_) => {
                if matches!(entry, Entry::Compare | Entry::StridedCompare) {
                    Ok(())
                } else {
                    Err(Error::UnsupportedOp)
                }
            }
            AlgorithmConfig::CombinedStrided(op) => {
                if entry != Entry::CombinedStrided || !op.accepts(dtype) {
                    return Err(Error::UnsupportedOp);
                }
                Ok(())
            }
            AlgorithmConfig::StridedBinary(op) => {
                if !matches!(entry, Entry::StridedBinary | Entry::TiledBinary) || !op.accepts(dtype)
                {
                    return Err(Error::UnsupportedOp);
                }
                Ok(())
            }
            AlgorithmConfig::Softmax { flags, .. } => {
                if !matches!(
                    entry,
                    Entry::SoftmaxForward
                        | Entry::SoftmaxForwardPartials
                        | Entry::SoftmaxForwardCombine
                        | Entry::SoftmaxVjp
                        | Entry::SoftmaxVjpPartials
                        | Entry::SoftmaxVjpCombine
                ) {
                    return Err(Error::UnsupportedOp);
                }
                if flags.mask_dy && !flags.masked {
                    return Err(Error::UnsupportedOp);
                }
                Ok(())
            }
            AlgorithmConfig::Norm { .. } => {
                if matches!(
                    entry,
                    Entry::NormForward
                        | Entry::NormForwardPartials
                        | Entry::NormForwardCombine
                        | Entry::NormVjpInput
                        | Entry::NormVjpInputPartials
                        | Entry::NormVjpInputCombine
                        | Entry::NormVjpParamsPartials
                        | Entry::NormVjpParamsCombine
                ) {
                    Ok(())
                } else {
                    Err(Error::UnsupportedOp)
                }
            }
        }
    }

    fn encode(self, material: &mut Vec<u8>) {
        match self {
            AlgorithmConfig::Default => push_field(material, &[0]),
            AlgorithmConfig::TiledTranspose {
                config,
                index_width,
            } => {
                push_field(material, &[1]);
                push_field(material, &config.tile().to_le_bytes());
                push_field(material, &config.block_rows().to_le_bytes());
                push_field(material, &config.padding().to_le_bytes());
                push_field(material, &config.vector_width().to_le_bytes());
                push_field(material, &[index_width.tag()]);
            }
            AlgorithmConfig::IndexWidth(width) => {
                push_field(material, &[2, width.tag()]);
            }
            AlgorithmConfig::Reduce { op, strategy } => {
                push_field(material, &[3]);
                push_field(material, &op.tag().to_le_bytes());
                push_field(material, &strategy.tag().to_le_bytes());
            }
            AlgorithmConfig::Unary(op) => {
                push_field(material, &[4]);
                push_field(material, &op.tag().to_le_bytes());
            }
            AlgorithmConfig::Binary { op, side } => {
                push_field(material, &[5]);
                push_field(material, &op.tag().to_le_bytes());
                push_field(material, &side.tag().to_le_bytes());
            }
            AlgorithmConfig::Compare(op) => {
                push_field(material, &[6]);
                push_field(material, &op.tag().to_le_bytes());
            }
            AlgorithmConfig::CombinedStrided(op) => {
                push_field(material, &[7]);
                push_field(material, &op.tag().to_le_bytes());
            }
            AlgorithmConfig::StridedBinary(op) => {
                push_field(material, &[8]);
                push_field(material, &op.tag().to_le_bytes());
            }
            AlgorithmConfig::Softmax { flags, schedule } => {
                push_field(material, &[9]);
                push_field(material, &flags.bits().to_le_bytes());
                push_field(material, &[schedule_tag(schedule)]);
            }
            AlgorithmConfig::Norm { flags, schedule } => {
                push_field(material, &[10]);
                push_field(material, &flags.bits().to_le_bytes());
                push_field(material, &[schedule_tag(schedule)]);
            }
        }
    }
}

/// Declared compiled specialization of a static CUDA kernel entry.
///
/// Contains only the five classified compiled parameter dimensions — dtype,
/// rank class, small-rank layout policy, axis map and algorithm config — and
/// structurally excludes runtime sizes, strides, offsets and scalars.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelSpecialization {
    /// Static kernel entry.
    pub entry: Entry,
    /// Primary element dtype (destination dtype for two-dtype entries).
    pub dtype: DType,
    /// Optional secondary dtype (source dtype for `Convert`/`Unary`, index dtype
    /// for `Gather`/`ScatterAdd`/`DynamicSlice`/`DynamicUpdateSlice`).
    pub secondary_dtype: Option<DType>,
    /// Rank class selecting the fast symbol (`<= MAX_RANK`) vs general `_any` twin.
    pub rank_class: RankVariant,
    /// Small-rank layout transport/unrolling policy.
    pub small_rank_layout: SmallRankLayout,
    /// Structural axis mapping attribute.
    pub axis_map: AxisMap,
    /// Algorithm/variant/mode configuration.
    pub algorithm: AlgorithmConfig,
}

impl KernelSpecialization {
    /// Build a default fast-path specialization for `entry` and `dtype`.
    pub fn new(entry: Entry, dtype: DType) -> KernelSpecialization {
        KernelSpecialization {
            entry,
            dtype,
            secondary_dtype: None,
            rank_class: RankVariant::Fast,
            small_rank_layout: SmallRankLayout::for_entry(entry, RankVariant::Fast),
            axis_map: AxisMap::None,
            algorithm: AlgorithmConfig::Default,
        }
    }

    /// Build a specialization by projecting only the classified rank class and
    /// layout policy from concrete runtime layouts and map lengths.
    ///
    /// Concrete extents, strides and offsets are intentionally discarded: two
    /// invocations with different shapes, strides or offsets in the same rank
    /// class produce identical specializations and therefore identical artifact
    /// keys.
    pub fn from_layouts(
        entry: Entry,
        dtype: DType,
        layouts: &[LayoutRef<'_>],
        map_lengths: &[usize],
    ) -> KernelSpecialization {
        let rank_class = RankVariant::select(layouts, map_lengths);
        KernelSpecialization {
            entry,
            dtype,
            secondary_dtype: None,
            rank_class,
            small_rank_layout: SmallRankLayout::for_entry(entry, rank_class),
            axis_map: AxisMap::None,
            algorithm: AlgorithmConfig::Default,
        }
    }

    /// Build a specialization from a single concrete layout, projecting only its
    /// validated rank into [`SmallRankLayout::UnrolledRank`] (when `rank <= MAX_RANK`)
    /// or [`SmallRankLayout::DeviceDynamicRank`] (when `rank > MAX_RANK`).
    ///
    /// Concrete extents, strides and offsets are discarded.
    pub fn from_unrolled_layout(
        entry: Entry,
        dtype: DType,
        layout: LayoutRef<'_>,
    ) -> KernelSpecialization {
        let rank = layout.rank();
        let rank_class = RankVariant::of(rank as usize);
        let small_rank_layout = match rank_class {
            RankVariant::Fast => SmallRankLayout::UnrolledRank(rank),
            RankVariant::General => SmallRankLayout::DeviceDynamicRank,
        };
        KernelSpecialization {
            entry,
            dtype,
            secondary_dtype: None,
            rank_class,
            small_rank_layout,
            axis_map: AxisMap::None,
            algorithm: AlgorithmConfig::Default,
        }
    }

    /// Set the secondary dtype (e.g. source dtype for `Convert`/`Unary` or index dtype).
    pub fn with_secondary_dtype(mut self, dtype: DType) -> Self {
        self.secondary_dtype = Some(dtype);
        self
    }

    /// Set the rank class and update `small_rank_layout` to the matching default.
    pub fn with_rank_class(mut self, rank_class: RankVariant) -> Self {
        self.rank_class = rank_class;
        self.small_rank_layout = SmallRankLayout::for_entry(self.entry, rank_class);
        self
    }

    /// Set the small-rank layout policy explicitly.
    pub fn with_small_rank_layout(mut self, layout: SmallRankLayout) -> Self {
        self.small_rank_layout = layout;
        self
    }

    /// Set the axis-mapping attribute.
    pub fn with_axis_map(mut self, axis_map: AxisMap) -> Self {
        self.axis_map = axis_map;
        self
    }

    /// Set the algorithm/variant configuration.
    pub fn with_algorithm(mut self, algorithm: AlgorithmConfig) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// The translation unit exporting this entry.
    pub fn module(&self) -> &'static source::Module {
        source::module_of(self.entry).expect("every Entry::ALL variant belongs to a source::Module")
    }

    /// Validate every compiled parameter against the ABI rules.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.entry.supports(self.dtype) {
            return Err(Error::UnsupportedDType);
        }
        if let Some(secondary) = self.secondary_dtype {
            match self.entry {
                Entry::Convert => {
                    if secondary == self.dtype {
                        return Err(Error::ShapeMismatch);
                    }
                }
                Entry::Gather
                | Entry::ScatterAdd
                | Entry::DynamicSlice
                | Entry::DynamicUpdateSlice => {
                    if !matches!(secondary, DType::F32 | DType::F64 | DType::I32 | DType::I64) {
                        return Err(Error::UnsupportedDType);
                    }
                }
                Entry::Unary | Entry::StridedUnary | Entry::TiledUnary => {
                    if !self.entry.supports(secondary) {
                        return Err(Error::UnsupportedDType);
                    }
                }
                _ => return Err(Error::UnsupportedOp),
            }
        }
        let info = entry_classification(self.entry);
        match self.rank_class {
            RankVariant::Fast => {}
            RankVariant::General => {
                if !info.has_general_rank_twin {
                    return Err(Error::UnsupportedOp);
                }
            }
        }
        match self.small_rank_layout {
            SmallRankLayout::None => {
                if self.rank_class != RankVariant::Fast {
                    return Err(Error::UnsupportedOp);
                }
            }
            SmallRankLayout::ByValueFixedCap => {
                if self.rank_class != RankVariant::Fast || !info.uses_unrolled_small_rank_layout {
                    return Err(Error::UnsupportedOp);
                }
            }
            SmallRankLayout::UnrolledRank(rank) => {
                if rank as usize > MAX_RANK {
                    return Err(Error::RankOutOfRange);
                }
                if self.rank_class != RankVariant::Fast || !info.uses_unrolled_small_rank_layout {
                    return Err(Error::UnsupportedOp);
                }
            }
            SmallRankLayout::DeviceDynamicRank => {
                if self.rank_class != RankVariant::General {
                    return Err(Error::UnsupportedOp);
                }
            }
        }
        self.axis_map.validate(self.entry, self.rank_class)?;
        self.algorithm
            .validate(self.entry, self.dtype, self.secondary_dtype)?;
        Ok(())
    }

    /// Resolve the exported CUDA symbol name for this specialization (`Fast` or `_any`).
    pub fn symbol(&self) -> Result<&'static str, Error> {
        self.validate()?;
        match self.rank_class {
            RankVariant::Fast => Ok(self.entry.name()),
            RankVariant::General => self
                .entry
                .general()
                .map(|general| general.name())
                .ok_or(Error::UnsupportedOp),
        }
    }

    /// Canonical specialization key material before compiler identity.
    ///
    /// Includes the ABI revision, module name, composed CUDA source (embedding
    /// `cuda/include/t4a/abi.cuh`), resolved symbol name, and all five classified
    /// compiled parameter dimensions.
    pub fn key_material(&self) -> Result<ArtifactKey, Error> {
        let symbol = self.symbol()?;
        let module = self.module();
        let composed = source::compose(module);

        let mut material = Vec::with_capacity(composed.len() + 256);
        push_text(&mut material, SPECIALIZATION_KEY_DOMAIN);
        push_field(&mut material, &ABI_REVISION.to_le_bytes());
        push_text(&mut material, module.name);
        push_text(&mut material, symbol);
        push_field(&mut material, &[self.dtype.tag() as u8]);
        match self.secondary_dtype {
            Some(sec) => push_field(&mut material, &[1, sec.tag() as u8]),
            None => push_field(&mut material, &[0]),
        }
        push_field(&mut material, &[rank_variant_tag(self.rank_class)]);
        self.small_rank_layout.encode(&mut material);
        self.axis_map.encode(&mut material);
        self.algorithm.encode(&mut material);
        push_text(&mut material, &composed);
        Ok(ArtifactKey::from_material(material))
    }

    /// Complete the compilation/specialization artifact key with the caller's
    /// compiler options, target (architecture and output kind) and compiler version.
    pub fn artifact_key(
        &self,
        options: &str,
        target: &str,
        compiler: &str,
    ) -> Result<ArtifactKey, Error> {
        specialization_artifact_key(self, options, target, compiler)
    }
}

/// Complete the artifact key of a validated [`KernelSpecialization`] with the
/// caller's compiler options, target (architecture and output kind) and compiler
/// identity.
///
/// Mirrors [`crate::artifact_key`] for static/specialized entries: changing any
/// compiled parameter (dtype, rank class, small-rank layout, axis map, algorithm
/// config), the header/module source, ABI revision, options, target or compiler
/// produces a new key; changing runtime shapes, strides, offsets or scalars
/// cannot alter the key.
pub fn specialization_artifact_key(
    spec: &KernelSpecialization,
    options: &str,
    target: &str,
    compiler: &str,
) -> Result<ArtifactKey, Error> {
    let mut material = spec.key_material()?.material().to_vec();
    push_text(&mut material, options);
    push_text(&mut material, target);
    push_text(&mut material, compiler);
    Ok(ArtifactKey::from_material(material))
}

/// Canonical compilation-artifact key of a static translation unit in [`source::MODULES`].
///
/// Keys on the ABI revision, module name, composed source (shared ABI header +
/// translation unit text), compiler options, target and compiler identity.
/// Consumers that compile each `.cu` module once and cache loaded functions per
/// symbol can key the compiled module artifact with this function and key
/// per-specialization bindings with [`specialization_artifact_key`].
pub fn module_artifact_key(
    module: &source::Module,
    options: &str,
    target: &str,
    compiler: &str,
) -> ArtifactKey {
    let composed = source::compose(module);
    let mut material = Vec::with_capacity(composed.len() + 128);
    push_text(&mut material, MODULE_KEY_DOMAIN);
    push_field(&mut material, &ABI_REVISION.to_le_bytes());
    push_text(&mut material, module.name);
    push_text(&mut material, &composed);
    push_text(&mut material, options);
    push_text(&mut material, target);
    push_text(&mut material, compiler);
    ArtifactKey::from_material(material)
}

fn require_no_duplicates(axes: &[u32]) -> Result<(), Error> {
    for (i, &axis) in axes.iter().enumerate() {
        if axes[i + 1..].contains(&axis) {
            return Err(Error::DuplicateAxis);
        }
    }
    Ok(())
}

fn push_u32_slice(material: &mut Vec<u8>, values: &[u32]) {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    push_field(material, &bytes);
}

const fn rank_variant_tag(variant: RankVariant) -> u8 {
    match variant {
        RankVariant::Fast => 0,
        RankVariant::General => 1,
    }
}

const fn schedule_tag(schedule: RowSchedule) -> u8 {
    match schedule {
        RowSchedule::Contiguous => 0,
        RowSchedule::Tiled => 1,
    }
}
