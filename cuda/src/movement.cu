// t4a-cuda-kernels: fill, copy, strided movement and tiled transpose.
//
// Translated from tenferro-rs@14bc1ab933e3c7a9c966e08355670331ab9d993c
// crates/tenferro-gpu/src/kernels/structural.rs: fill_zero_kernel (L27),
// fill_zero_view_kernel (L40), copy_bool_kernel (L63), materialize_strided_kernel
// (L102), tiled_transpose_kernel (L164), contiguous_to_view_kernel (L284),
// strided_to_strided_kernel (L299), broadcast_in_dim_kernel (L327) and
// concatenate_copy_kernel (L570), the last two added in ABI revision 10. Copyright (c) 2026 Hiroshi Shinaoka and
// tenferro-rs contributors; MIT OR Apache-2.0.
//
// The *_comptime_layout_kernel twins at L133/L227 are the WebGPU/Metal-only
// exception and are deliberately not ported.

#include <t4a/abi.cuh>

namespace {

// Narrow form of the generic signed-stride decoder: the quotient walk runs in
// 32-bit unsigned arithmetic while the coordinate*stride products and the
// offset stay 64-bit, which is the baseline's `usize` index with `i64` strides
// (`structural.rs:materialize_strided_kernel`).
//
// Precondition, proved by the facade before the launch: `flat < len` and
// `len <= INT32_MAX`; `len` is the layout's logical count, i.e. the extent
// product, so every extent is at most `len` and every quotient fits 32 bits. The
// address arithmetic is unchanged, so a negative stride or a large offset still
// lands in the same 64-bit element index.
__device__ __forceinline__ long long t4a_cuda_decode_narrow(unsigned int flat, int rank,
                                                           const long long* extents,
                                                           const long long* strides,
                                                           long long offset) {
#pragma unroll
  for (int axis = 0; axis < T4A_CUDA_MAX_RANK; ++axis) {
    if (axis >= rank) {
      break;
    }
    const unsigned int extent = static_cast<unsigned int>(extents[axis]);
    const unsigned int coordinate = flat % extent;
    flat /= extent;
    offset += static_cast<long long>(coordinate) * strides[axis];
  }
  return offset;
}

// Decode `flat` with the narrow quotient walk when the launch proved it fits,
// and with the wide decoder otherwise. The decision is launch-uniform.
__device__ __forceinline__ long long t4a_cuda_decode_indexed(long long flat, bool narrow,
                                                             int rank,
                                                             const long long* extents,
                                                             const long long* strides,
                                                             long long offset) {
  if (narrow) {
    return t4a_cuda_decode_narrow(static_cast<unsigned int>(flat), rank, extents, strides,
                                  offset);
  }
  return t4a_cuda_decode(flat, rank, extents, strides, offset);
}

// Whether the narrow decoder may run. `len` is the layout's logical count, i.e.
// the product of its non-negative extents, so `len <= INT32_MAX` bounds every
// extent as well, and the quotient and coordinate of each axis fit 32 bits before
// anything is cast; strides, offsets and the element addresses stay 64-bit in the
// narrow decoder, so a signed stride or a large offset is unaffected. Testing every
// extent explicitly instead costs 13 % on the per-element materialize case, and it
// cannot differ for a layout whose count is the extent product.
__device__ __forceinline__ bool t4a_cuda_decode_fits_narrow(long long len) {
  return len >= 0 && len <= 0x7fffffffLL;
}

template <typename T>
__device__ __forceinline__ void fill_zero_body(void* out, long long len) {
  long long index;
  if (t4a_cuda_tail_index(&index, len)) {
    static_cast<T*>(out)[index] = t4a_cuda_zero<T>();
  }
}

template <typename T>
__device__ __forceinline__ void fill_zero_view_body(void* out,
                                                    const t4a_cuda_layout& layout,
                                                    long long len, bool narrow) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_indexed(flat, narrow, layout.rank, layout.extents,
                                                    layout.strides, layout.offset);
    static_cast<T*>(out)[index] = t4a_cuda_zero<T>();
  }
}

template <typename T>
__device__ __forceinline__ void copy_exact_body(void* dst, const void* src, long long len) {
  long long index;
  if (t4a_cuda_tail_index(&index, len)) {
    static_cast<T*>(dst)[index] = static_cast<const T*>(src)[index];
  }
}

template <typename T>
__device__ __forceinline__ void materialize_strided_body(void* dst,
                                                         const void* src,
                                                         const t4a_cuda_layout& layout,
                                                         long long len,
                                                         bool narrow) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_indexed(flat, narrow, layout.rank, layout.extents,
                                                    layout.strides, layout.offset);
    static_cast<T*>(dst)[flat] = static_cast<const T*>(src)[index];
  }
}

template <typename T>
__device__ __forceinline__ void contiguous_to_view_body(void* dst,
                                                        const void* src,
                                                        const t4a_cuda_layout& layout,
                                                        long long len,
                                                        bool narrow) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_indexed(flat, narrow, layout.rank, layout.extents,
                                                    layout.strides, layout.offset);
    static_cast<T*>(dst)[index] = static_cast<const T*>(src)[flat];
  }
}

template <typename T>
__device__ __forceinline__ void strided_to_strided_body(void* dst,
                                                        const void* src,
                                                        const t4a_cuda_layout& src_layout,
                                                        const t4a_cuda_layout& dst_layout,
                                                        long long len,
                                                        bool narrow) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    // Both layouts share the source's extents; only the strides and offsets
    // differ.
    const long long src_index =
        t4a_cuda_decode_indexed(flat, narrow, src_layout.rank, src_layout.extents,
                                src_layout.strides, src_layout.offset);
    const long long dst_index =
        t4a_cuda_decode_indexed(flat, narrow, src_layout.rank, src_layout.extents,
                                dst_layout.strides, dst_layout.offset);
    static_cast<T*>(dst)[dst_index] = static_cast<const T*>(src)[src_index];
  }
}

// --- Revision 9 general path ---------------------------------------------------
//
// These bodies take the pointer-geometry layout and walk the operand's own
// runtime rank, so any rank is representable. They keep no per-axis array and no
// masked select, and they do not use the fast path's narrow quotient walk, which
// is an optimisation for the ranks that dominate, not a contract.

template <typename T>
__device__ __forceinline__ void fill_zero_view_body_any(void* out,
                                                        const t4a_cuda_layout_any& layout,
                                                        long long len) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_any(flat, layout.rank, layout.extents,
                                                layout.strides, layout.offset);
    static_cast<T*>(out)[index] = t4a_cuda_zero<T>();
  }
}

template <typename T>
__device__ __forceinline__ void materialize_strided_body_any(void* dst,
                                                             const void* src,
                                                             const t4a_cuda_layout_any& layout,
                                                             long long len) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_any(flat, layout.rank, layout.extents,
                                                layout.strides, layout.offset);
    static_cast<T*>(dst)[flat] = static_cast<const T*>(src)[index];
  }
}

template <typename T>
__device__ __forceinline__ void contiguous_to_view_body_any(
    void* dst, const void* src, const t4a_cuda_layout_any& layout, long long len) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    const long long index = t4a_cuda_decode_any(flat, layout.rank, layout.extents,
                                                layout.strides, layout.offset);
    static_cast<T*>(dst)[index] = static_cast<const T*>(src)[flat];
  }
}

template <typename T>
__device__ __forceinline__ void strided_to_strided_body_any(
    void* dst, const void* src, const t4a_cuda_layout_any& src_layout,
    const t4a_cuda_layout_any& dst_layout, long long len) {
  long long flat;
  if (t4a_cuda_tail_index(&flat, len)) {
    // Both layouts share the source's extents; only the strides and offsets
    // differ.
    const long long src_index = t4a_cuda_decode_any(flat, src_layout.rank, src_layout.extents,
                                                    src_layout.strides, src_layout.offset);
    const long long dst_index = t4a_cuda_decode_any(flat, src_layout.rank, src_layout.extents,
                                                    dst_layout.strides, dst_layout.offset);
    static_cast<T*>(dst)[dst_index] = static_cast<const T*>(src)[src_index];
  }
}

// Shared-memory tiled transpose of a compact row-major (M, N) matrix per batch
// into a compact destination at offset zero: dst[b*S + i + j*M] =
// src[src_offset + b*S + i*N + j], S = M*N. The destination tiles advance
// along x so neighbouring blocks stream the destination. Extents and offsets
// stay runtime scalars. The three hot narrow variants expose constant pitch,
// lane count and row unroll to ptxas.
template <int kTile, int kBlockRows, int kPadding, int kVectorWidth, int kRowUnroll,
          typename Index, typename T>
__device__ __forceinline__ void tiled_transpose_tile(void* dst_ptr,
                                                     const void* src_ptr,
                                                     Index src_offset,
                                                     Index batch_stride,
                                                     Index dst_fast_extent,
                                                     Index src_fast_extent) {
  extern __shared__ unsigned char t4a_cuda_transpose_shared[];
  T* shared = reinterpret_cast<T*>(t4a_cuda_transpose_shared);
  const T* src = static_cast<const T*>(src_ptr);
  T* dst = static_cast<T*>(dst_ptr);

  constexpr int pitch = kTile + kPadding;
  const int unit_x = static_cast<int>(threadIdx.x);
  const int unit_y = static_cast<int>(threadIdx.y);

  const Index tile_dst_fast = static_cast<Index>(blockIdx.x) * kTile;
  const Index tile_src_fast = static_cast<Index>(blockIdx.y) * kTile;
  const Index batch_base = static_cast<Index>(blockIdx.z) * batch_stride;

#pragma unroll kRowUnroll
  for (int row = unit_y; row < kTile; row += kBlockRows) {
    const Index dst_fast = tile_dst_fast + row;
    for (int lane = 0; lane < kVectorWidth; ++lane) {
      const int local_src_fast = unit_x * kVectorWidth + lane;
      const Index src_fast = tile_src_fast + local_src_fast;
      if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {
        const Index src_index =
            src_offset + batch_base + dst_fast * src_fast_extent + src_fast;
        shared[row * pitch + local_src_fast] = src[src_index];
      }
    }
  }

  __syncthreads();

#pragma unroll kRowUnroll
  for (int row = unit_y; row < kTile; row += kBlockRows) {
    const Index src_fast = tile_src_fast + row;
    for (int lane = 0; lane < kVectorWidth; ++lane) {
      const int local_dst_fast = unit_x * kVectorWidth + lane;
      const Index dst_fast = tile_dst_fast + local_dst_fast;
      if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {
        const Index dst_index = batch_base + dst_fast + src_fast * dst_fast_extent;
        dst[dst_index] = shared[local_dst_fast * pitch + row];
      }
    }
  }
}

__device__ __forceinline__ bool tiled_transpose_config_valid(
    const t4a_cuda_transpose_config& config) {
  return (config.tile == 8 || config.tile == 16 || config.tile == 32) &&
         (config.block_rows == 4 || config.block_rows == 8 || config.block_rows == 16) &&
         (config.padding == 0 || config.padding == 1) &&
         (config.vector_width == 1 || config.vector_width == 2 ||
          config.vector_width == 4);
}

__device__ __forceinline__ void tiled_transpose_narrow_generic(
    void* dst_ptr, const void* src_ptr, int dtype, int src_offset, int batch_stride,
    int dst_fast_extent, int src_fast_extent, t4a_cuda_transpose_config config) {
  extern __shared__ unsigned char t4a_cuda_transpose_shared[];
  const int tile = config.tile;
  const int pitch = tile + config.padding;
  const int unit_x = static_cast<int>(threadIdx.x);
  const int unit_y = static_cast<int>(threadIdx.y);
  const int vector_width = config.vector_width;
  const int block_rows = config.block_rows;
  const int tile_dst_fast = static_cast<int>(blockIdx.x) * tile;
  const int tile_src_fast = static_cast<int>(blockIdx.y) * tile;
  const int batch_base = static_cast<int>(blockIdx.z) * batch_stride;

#define T4A_NARROW_BODY(T)                                                             \
  do {                                                                                 \
    T* shared = reinterpret_cast<T*>(t4a_cuda_transpose_shared);                       \
    const T* src = static_cast<const T*>(src_ptr);                                     \
    T* dst = static_cast<T*>(dst_ptr);                                                 \
    for (int row = unit_y; row < tile; row += block_rows) {                            \
      const int dst_fast = tile_dst_fast + row;                                        \
      for (int lane = 0; lane < vector_width; ++lane) {                                \
        const int local_src_fast = unit_x * vector_width + lane;                       \
        const int src_fast = tile_src_fast + local_src_fast;                           \
        if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {                \
          const int src_index =                                                        \
              src_offset + batch_base + dst_fast * src_fast_extent + src_fast;         \
          shared[row * pitch + local_src_fast] = src[src_index];                       \
        }                                                                              \
      }                                                                                \
    }                                                                                  \
    __syncthreads();                                                                   \
    for (int row = unit_y; row < tile; row += block_rows) {                            \
      const int src_fast = tile_src_fast + row;                                        \
      for (int lane = 0; lane < vector_width; ++lane) {                                \
        const int local_dst_fast = unit_x * vector_width + lane;                       \
        const int dst_fast = tile_dst_fast + local_dst_fast;                           \
        if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {                \
          const int dst_index = batch_base + dst_fast + src_fast * dst_fast_extent;    \
          dst[dst_index] = shared[local_dst_fast * pitch + row];                       \
        }                                                                              \
      }                                                                                \
    }                                                                                  \
  } while (0)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_NARROW_BODY)
#undef T4A_NARROW_BODY
}

// Hybrid3 keeps compile-time loop bounds for the three hot configurations.
// All other valid narrow launches share one runtime tile loop per dtype.
__device__ __forceinline__ void tiled_transpose_narrow(
    void* dst, const void* src, int dtype, int src_offset, int batch_stride,
    int dst_fast_extent, int src_fast_extent, t4a_cuda_transpose_config config) {
  if (config.tile == 16 && config.block_rows == 8 && config.padding == 1 &&
      config.vector_width == 1) {
#define T4A_BODY(T)                                                                    \
    tiled_transpose_tile<16, 8, 1, 1, 2, int, T>(                                       \
        dst, src, src_offset, batch_stride, dst_fast_extent, src_fast_extent)
    T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
    return;
  }
  if (config.tile == 32 && config.block_rows == 8 && config.padding == 1 &&
      config.vector_width == 1) {
#define T4A_BODY(T)                                                                    \
    tiled_transpose_tile<32, 8, 1, 1, 4, int, T>(                                       \
        dst, src, src_offset, batch_stride, dst_fast_extent, src_fast_extent)
    T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
    return;
  }
  if (config.tile == 16 && config.block_rows == 8 && config.padding == 1 &&
      config.vector_width == 2) {
#define T4A_BODY(T)                                                                    \
    tiled_transpose_tile<16, 8, 1, 2, 2, int, T>(                                       \
        dst, src, src_offset, batch_stride, dst_fast_extent, src_fast_extent)
    T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
    return;
  }
  tiled_transpose_narrow_generic(dst, src, dtype, src_offset, batch_stride,
                                 dst_fast_extent, src_fast_extent, config);
}

// Wide (64-bit) fallback for a source/destination span above 2^31 elements. It
// keeps the runtime configuration generic so the common narrow launch does not
// pay the wide body's register footprint. `__noinline__` keeps ptxas from
// merging that footprint into the narrow entry.
__device__ __noinline__ void tiled_transpose_wide(void* dst_ptr, const void* src_ptr,
                                                 int dtype, long long src_offset,
                                                 long long batch_stride,
                                                 long long dst_fast_extent,
                                                 long long src_fast_extent,
                                                 t4a_cuda_transpose_config config) {
  extern __shared__ unsigned char t4a_cuda_transpose_shared[];
  const int tile = config.tile;
  const int pitch = tile + config.padding;
  const int unit_x = static_cast<int>(threadIdx.x);
  const int unit_y = static_cast<int>(threadIdx.y);
  const int vector_width = config.vector_width;
  const int block_rows = config.block_rows;
  const long long tile_dst_fast = static_cast<long long>(blockIdx.x) * tile;
  const long long tile_src_fast = static_cast<long long>(blockIdx.y) * tile;
  const long long batch_base = static_cast<long long>(blockIdx.z) * batch_stride;

#define T4A_WIDE_BODY(T)                                                               \
  do {                                                                                 \
    T* shared = reinterpret_cast<T*>(t4a_cuda_transpose_shared);                       \
    const T* src = static_cast<const T*>(src_ptr);                                     \
    T* dst = static_cast<T*>(dst_ptr);                                                 \
    for (int row = unit_y; row < tile; row += block_rows) {                             \
      const long long dst_fast = tile_dst_fast + row;                                  \
      for (int lane = 0; lane < vector_width; ++lane) {                                \
        const int local_src_fast = unit_x * vector_width + lane;                       \
        const long long src_fast = tile_src_fast + local_src_fast;                     \
        if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {                \
          const long long src_index =                                                  \
              src_offset + batch_base + dst_fast * src_fast_extent + src_fast;         \
          shared[row * pitch + local_src_fast] = src[src_index];                       \
        }                                                                              \
      }                                                                                \
    }                                                                                  \
    __syncthreads();                                                                   \
    for (int row = unit_y; row < tile; row += block_rows) {                             \
      const long long src_fast = tile_src_fast + row;                                  \
      for (int lane = 0; lane < vector_width; ++lane) {                                \
        const int local_dst_fast = unit_x * vector_width + lane;                       \
        const long long dst_fast = tile_dst_fast + local_dst_fast;                     \
        if (dst_fast < dst_fast_extent && src_fast < src_fast_extent) {                \
          const long long dst_index = batch_base + dst_fast + src_fast * dst_fast_extent; \
          dst[dst_index] = shared[local_dst_fast * pitch + row];                       \
        }                                                                              \
      }                                                                                \
    }                                                                                  \
  } while (0)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_WIDE_BODY)
#undef T4A_WIDE_BODY
}

// --- Revision 10: broadcast_in_dim and concatenate_copy -------------------------
//
// Both entries are one thread per destination (broadcast) or source
// (concatenate) element over a compact fast operand. Every axis walk is a
// runtime loop (`#pragma unroll 1`) bounded by the operand's own rank, with
// plain runtime subscripts of the by-value parameters (indexed constant-bank
// loads) and no per-axis coordinate array: unrolling over T4A_CUDA_MAX_RANK = 25
// around `t4a_cuda_axis_value` multiplied the unroll to MAX_RANK^2 per dtype
// instantiation (t4a-cuda-kernels#68). The general bodies recompute each
// coordinate on demand from device-resident geometry.

// Rank-mapped broadcast: `dims.values[src_axis]` is the destination axis that
// carries the source axis, and a source extent of one is broadcast.
template <typename T>
__device__ __forceinline__ void broadcast_in_dim_body(void* out_ptr,
                                                      const void* in_ptr,
                                                      const t4a_cuda_layout& out_layout,
                                                      const t4a_cuda_layout& in_layout,
                                                      const t4a_cuda_axis_values& dims,
                                                      long long out_len) {
  long long flat;
  if (!t4a_cuda_tail_index(&flat, out_len)) {
    return;
  }
  long long in_index = in_layout.offset;
  if (dims.rank > 0) {
    long long rest = flat;
#pragma unroll 1
    for (int dst_axis = 0; dst_axis < out_layout.rank; ++dst_axis) {
      const long long extent = out_layout.extents[dst_axis];
      const long long coordinate = rest % extent;
      rest /= extent;
#pragma unroll 1
      for (int src_axis = 0; src_axis < dims.rank; ++src_axis) {
        if (dims.values[src_axis] == dst_axis) {
          if (in_layout.extents[src_axis] != 1) {
            in_index += coordinate * in_layout.strides[src_axis];
          }
          break;
        }
      }
    }
  }
  // The destination is compact (`require_compact` in `plan_broadcast_in_dim`).
  static_cast<T*>(out_ptr)[flat] = static_cast<const T*>(in_ptr)[in_index];
}

template <typename T>
__device__ __forceinline__ void concatenate_copy_body(void* out_ptr,
                                                      const void* in_ptr,
                                                      const t4a_cuda_layout& out_layout,
                                                      const t4a_cuda_layout& in_layout,
                                                      int axis,
                                                      long long axis_offset,
                                                      long long in_len) {
  long long flat;
  if (!t4a_cuda_tail_index(&flat, in_len)) {
    return;
  }
  long long out_index = out_layout.offset;
  long long rest = flat;
#pragma unroll 1
  for (int dst_axis = 0; dst_axis < out_layout.rank; ++dst_axis) {
    const long long extent = in_layout.extents[dst_axis];
    long long coordinate = rest % extent;
    rest /= extent;
    if (dst_axis == axis) {
      coordinate += axis_offset;
    }
    out_index += coordinate * out_layout.strides[dst_axis];
  }
  // The source is compact (`require_compact` in `plan_concatenate_copy`).
  static_cast<T*>(out_ptr)[out_index] = static_cast<const T*>(in_ptr)[flat];
}

// --- Revision 10 general path ---------------------------------------------------

template <typename T>
__device__ __forceinline__ void broadcast_in_dim_body_any(
    void* out_ptr, const void* in_ptr, const t4a_cuda_layout_any& out_layout,
    const t4a_cuda_layout_any& in_layout, const t4a_cuda_axis_values_any& dims,
    long long out_len) {
  long long flat;
  if (!t4a_cuda_tail_index(&flat, out_len)) {
    return;
  }
  long long in_index = in_layout.offset;
  for (int src_axis = 0; src_axis < dims.rank; ++src_axis) {
    const int dst_axis = static_cast<int>(t4a_cuda_axis_value_any(dims.values, src_axis));
    const long long coordinate =
        in_layout.extents[src_axis] == 1
            ? 0
            : t4a_cuda_compact_coordinate_any(flat, out_layout, dst_axis);
    in_index += coordinate * in_layout.strides[src_axis];
  }
  static_cast<T*>(out_ptr)[flat] = static_cast<const T*>(in_ptr)[in_index];
}

template <typename T>
__device__ __forceinline__ void concatenate_copy_body_any(
    void* out_ptr, const void* in_ptr, const t4a_cuda_layout_any& out_layout,
    const t4a_cuda_layout_any& in_layout, int axis, long long axis_offset,
    long long in_len) {
  long long flat;
  if (!t4a_cuda_tail_index(&flat, in_len)) {
    return;
  }
  long long out_index = out_layout.offset;
  for (int dst_axis = 0; dst_axis < out_layout.rank; ++dst_axis) {
    const long long coordinate =
        dst_axis == axis
            ? t4a_cuda_compact_coordinate_any(flat, in_layout, axis) + axis_offset
            : t4a_cuda_compact_coordinate_any(flat, in_layout, dst_axis);
    out_index += coordinate * out_layout.strides[dst_axis];
  }
  static_cast<T*>(out_ptr)[out_index] = static_cast<const T*>(in_ptr)[flat];
}

}  // namespace

extern "C" __global__ void t4a_cuda_fill_zero(void* out, int dtype, long long len) {
#define T4A_BODY(T) fill_zero_body<T>(out, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_fill_zero_view(void* out, int dtype,
                                                   t4a_cuda_layout layout, long long len) {
  const bool narrow = t4a_cuda_decode_fits_narrow(len);
#define T4A_BODY(T) fill_zero_view_body<T>(out, layout, len, narrow)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_copy_exact(void* dst, const void* src, int dtype,
                                               long long len) {
#define T4A_BODY(T) copy_exact_body<T>(dst, src, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_materialize_strided(void* dst, const void* src, int dtype,
                                                        t4a_cuda_layout src_layout,
                                                        long long len) {
  const bool narrow = t4a_cuda_decode_fits_narrow(len);
#define T4A_BODY(T) materialize_strided_body<T>(dst, src, src_layout, len, narrow)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_contiguous_to_view(void* dst, const void* src, int dtype,
                                                       t4a_cuda_layout dst_layout,
                                                       long long len) {
  const bool narrow = t4a_cuda_decode_fits_narrow(len);
#define T4A_BODY(T) contiguous_to_view_body<T>(dst, src, dst_layout, len, narrow)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_strided_to_strided(void* dst, const void* src, int dtype,
                                                       t4a_cuda_layout src_layout,
                                                       t4a_cuda_layout dst_layout,
                                                       long long len) {
  // Both layouts share the source's extents, so the source layout carries the
  // quotient walk's range proof.
  const bool narrow = t4a_cuda_decode_fits_narrow(len);
#define T4A_BODY(T) strided_to_strided_body<T>(dst, src, src_layout, dst_layout, len, narrow)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

// Validate once for both Hybrid3 and the generic wide path. Invalid launches
// exit uniformly before any row loop or shared-memory barrier. Cap the
// register file at the 32-register occupancy point for the largest legal block
// (32x16 = 512 threads): without this cap ptxas spends 40 registers, which costs
// the default 16x8 tile 8-12 % of bandwidth on the A100. The executed narrow
// branch keeps that footprint without spilling; the wide fallback is a separate
// device function.
extern "C" __global__ void __launch_bounds__(512, 4) t4a_cuda_tiled_transpose(
    void* dst, const void* src, int dtype, long long src_offset, long long batch_stride,
    long long dst_fast_extent, long long src_fast_extent, t4a_cuda_transpose_config config) {
  if (!tiled_transpose_config_valid(config)) {
    return;
  }
  // The narrow body declares every one of its `Index` values as a signed 32-bit
  // int, so each argument that is narrowed must itself fit that range, not only
  // the last reachable address: an extent of 2^31 with the other extent one has a
  // last index of 2^31-1 while its own value is out of range, and the casts below
  // would then produce a negative bound and skip every store.
  //
  // All four arguments are non-negative here, so OR-ing them combines their set bits
  // and one comparison bounds the whole set; it also runs before the span products
  // so a hostile argument cannot overflow them. With
  // `batch_stride == dst_fast_extent * src_fast_extent` (the facade proves it),
  // non-negative arguments and the total span below 2^31, every intermediate of
  // `src_offset + batch_base + dst_fast * src_fast_extent + src_fast` and of
  // `batch_base + dst_fast + src_fast * dst_fast_extent` is a partial sum of
  // non-negative terms that the total bounds, so the int arithmetic cannot wrap.
  const long long narrowed = src_offset | batch_stride | dst_fast_extent | src_fast_extent;
  bool narrow = narrowed >= 0 && narrowed <= 0x7fffffffLL;
  if (narrow) {
    // Safe: all four factors are below 2^31, so both products stay below 2^62.
    const long long matrix = dst_fast_extent * src_fast_extent;
    const long long last_batch = static_cast<long long>(gridDim.z) - 1;
    const long long last_index = last_batch * batch_stride + matrix - 1;
    narrow = last_index <= 0x7fffffffLL && src_offset + last_index <= 0x7fffffffLL;
  }
  if (narrow) {
    tiled_transpose_narrow(dst, src, dtype, static_cast<int>(src_offset),
                           static_cast<int>(batch_stride), static_cast<int>(dst_fast_extent),
                           static_cast<int>(src_fast_extent), config);
  } else {
    tiled_transpose_wide(dst, src, dtype, src_offset, batch_stride, dst_fast_extent,
                         src_fast_extent, config);
  }
}

extern "C" __global__ void t4a_cuda_fill_zero_view_any(void* out, int dtype,
                                                       t4a_cuda_layout_any layout,
                                                       long long len) {
#define T4A_BODY(T) fill_zero_view_body_any<T>(out, layout, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_materialize_strided_any(void* dst, const void* src,
                                                            int dtype,
                                                            t4a_cuda_layout_any src_layout,
                                                            long long len) {
#define T4A_BODY(T) materialize_strided_body_any<T>(dst, src, src_layout, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_contiguous_to_view_any(void* dst, const void* src,
                                                           int dtype,
                                                           t4a_cuda_layout_any dst_layout,
                                                           long long len) {
#define T4A_BODY(T) contiguous_to_view_body_any<T>(dst, src, dst_layout, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_strided_to_strided_any(void* dst, const void* src,
                                                           int dtype,
                                                           t4a_cuda_layout_any src_layout,
                                                           t4a_cuda_layout_any dst_layout,
                                                           long long len) {
#define T4A_BODY(T) strided_to_strided_body_any<T>(dst, src, src_layout, dst_layout, len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_broadcast_in_dim(void* out, const void* in, int dtype,
                                                     t4a_cuda_layout out_layout,
                                                     t4a_cuda_layout in_layout,
                                                     t4a_cuda_axis_values dims,
                                                     long long out_len) {
#define T4A_BODY(T) broadcast_in_dim_body<T>(out, in, out_layout, in_layout, dims, out_len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_broadcast_in_dim_any(void* out, const void* in, int dtype,
                                                         t4a_cuda_layout_any out_layout,
                                                         t4a_cuda_layout_any in_layout,
                                                         t4a_cuda_axis_values_any dims,
                                                         long long out_len) {
#define T4A_BODY(T) broadcast_in_dim_body_any<T>(out, in, out_layout, in_layout, dims, out_len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_concatenate_copy(void* out, const void* in, int dtype,
                                                     t4a_cuda_layout out_layout,
                                                     t4a_cuda_layout in_layout, int axis,
                                                     long long axis_offset, long long in_len) {
#define T4A_BODY(T) \
  concatenate_copy_body<T>(out, in, out_layout, in_layout, axis, axis_offset, in_len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_concatenate_copy_any(
    void* out, const void* in, int dtype, t4a_cuda_layout_any out_layout,
    t4a_cuda_layout_any in_layout, int axis, long long axis_offset, long long in_len) {
#define T4A_BODY(T) \
  concatenate_copy_body_any<T>(out, in, out_layout, in_layout, axis, axis_offset, in_len)
  T4A_CUDA_DTYPE_SWITCH(dtype, T4A_BODY)
#undef T4A_BODY
}
