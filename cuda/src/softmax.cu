// t4a-cuda-kernels: softmax row-family entries (softmax, log_softmax,
// masked_softmax, masked_log_softmax) — forward, VJP, and split long-row
// partials/combine passes over `[inner, axis_len, outer]` views.
//
// Specification: tensor4all/tenferro-rs@953f2c5a85e15c469b870645e7d5b5b11d45dbbc
// `docs/design/nn-ops-speed.md` (§1, §3.2).
// Copyright (c) 2026 Hiroshi Shinaoka and tensor4all contributors;
// MIT OR Apache-2.0.

#include <t4a/abi.cuh>

namespace {

constexpr int kSoftmaxWarpWidth = 32;
constexpr int kSoftmaxMaxWarps = 8;

template <typename T>
struct SoftmaxState {
  T m;
  T sum;
};

template <typename T>
__device__ __forceinline__ SoftmaxState<T> softmax_identity() {
  SoftmaxState<T> state = {t4a_cuda_float_limits<T>::neg_inf(), T(0)};
  return state;
}

template <typename T>
__device__ __forceinline__ SoftmaxState<T> softmax_from_value(T x) {
  if (x != x) {
    SoftmaxState<T> state = {x, x};
    return state;
  }
  if (x == t4a_cuda_float_limits<T>::inf()) {
    SoftmaxState<T> state = {x, t4a_cuda_float_limits<T>::nan()};
    return state;
  }
  if (x == t4a_cuda_float_limits<T>::neg_inf()) {
    return softmax_identity<T>();
  }
  SoftmaxState<T> state = {x, T(1)};
  return state;
}

// Associative (up to rounding) Milakov-Gimelshein merge with exact special-value
// propagation: NaN wins, +inf yields (+inf, NaN) matching `+inf - +inf = NaN`,
// and (-inf, 0) is the identity for masked or all--inf slices.
template <typename T>
__device__ __forceinline__ SoftmaxState<T> softmax_combine(SoftmaxState<T> a,
                                                           SoftmaxState<T> b) {
  if (a.m != a.m) {
    SoftmaxState<T> state = {a.m, a.m};
    return state;
  }
  if (b.m != b.m) {
    SoftmaxState<T> state = {b.m, b.m};
    return state;
  }
  const T pos_inf = t4a_cuda_float_limits<T>::inf();
  if (a.m == pos_inf || b.m == pos_inf) {
    SoftmaxState<T> state = {pos_inf, t4a_cuda_float_limits<T>::nan()};
    return state;
  }
  const T neg_inf = t4a_cuda_float_limits<T>::neg_inf();
  if (a.m == neg_inf) {
    return b;
  }
  if (b.m == neg_inf) {
    return a;
  }
  if (a.m >= b.m) {
    SoftmaxState<T> state = {a.m, a.sum + b.sum * t4a_cuda_exp(b.m - a.m)};
    return state;
  }
  SoftmaxState<T> state = {b.m, b.sum + a.sum * t4a_cuda_exp(a.m - b.m)};
  return state;
}

__device__ __forceinline__ long long mask_row_base(const t4a_cuda_mask_map& map,
                                                   long long i,
                                                   long long o) {
  const long long in_off = map.inner_table ? map.inner_table[i] : i * map.inner_stride;
  const long long out_off = map.outer_table ? map.outer_table[o] : o * map.outer_stride;
  return in_off + out_off;
}

template <typename T>
__device__ __forceinline__ T block_reduce_max(T value) {
  __shared__ T warp_vals[kSoftmaxMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kSoftmaxWarpWidth - 1);
  const int warp = static_cast<int>(threadIdx.x) / kSoftmaxWarpWidth;
  const int warps = static_cast<int>(blockDim.x) / kSoftmaxWarpWidth;
  for (int offset = 1; offset < kSoftmaxWarpWidth; offset <<= 1) {
    value = t4a_cuda_nan_max(value, t4a_cuda_shfl_xor(value, offset, 0xFFFFFFFFu));
  }
  if (lane == 0) {
    warp_vals[warp] = value;
  }
  __syncthreads();
  if (warp == 0 && lane < warps) {
    T acc = warp_vals[lane];
    const unsigned int mask = t4a_cuda_plane_mask(warps);
    for (int offset = 1; offset < warps; offset <<= 1) {
      acc = t4a_cuda_nan_max(acc, t4a_cuda_shfl_xor(acc, offset, mask));
    }
    if (lane == 0) {
      warp_vals[0] = acc;
    }
  }
  __syncthreads();
  const T result = warp_vals[0];
  __syncthreads();
  return result;
}

template <typename T>
__device__ __forceinline__ T block_reduce_sum(T value) {
  __shared__ T warp_vals[kSoftmaxMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kSoftmaxWarpWidth - 1);
  const int warp = static_cast<int>(threadIdx.x) / kSoftmaxWarpWidth;
  const int warps = static_cast<int>(blockDim.x) / kSoftmaxWarpWidth;
  for (int offset = 1; offset < kSoftmaxWarpWidth; offset <<= 1) {
    value = t4a_cuda_add<T>(value, t4a_cuda_shfl_xor(value, offset, 0xFFFFFFFFu));
  }
  if (lane == 0) {
    warp_vals[warp] = value;
  }
  __syncthreads();
  if (warp == 0 && lane < warps) {
    T acc = warp_vals[lane];
    const unsigned int mask = t4a_cuda_plane_mask(warps);
    for (int offset = 1; offset < warps; offset <<= 1) {
      acc = t4a_cuda_add<T>(acc, t4a_cuda_shfl_xor(acc, offset, mask));
    }
    if (lane == 0) {
      warp_vals[0] = acc;
    }
  }
  __syncthreads();
  const T result = warp_vals[0];
  __syncthreads();
  return result;
}

template <typename T>
__device__ __forceinline__ SoftmaxState<T> block_reduce_softmax(SoftmaxState<T> state) {
  __shared__ T warp_m[kSoftmaxMaxWarps];
  __shared__ T warp_sum[kSoftmaxMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kSoftmaxWarpWidth - 1);
  const int warp = static_cast<int>(threadIdx.x) / kSoftmaxWarpWidth;
  const int warps = static_cast<int>(blockDim.x) / kSoftmaxWarpWidth;
  for (int offset = 1; offset < kSoftmaxWarpWidth; offset <<= 1) {
    SoftmaxState<T> other = {t4a_cuda_shfl_xor(state.m, offset, 0xFFFFFFFFu),
                             t4a_cuda_shfl_xor(state.sum, offset, 0xFFFFFFFFu)};
    const int peer = lane ^ offset;
    state = lane < peer ? softmax_combine<T>(state, other) : softmax_combine<T>(other, state);
  }
  if (lane == 0) {
    warp_m[warp] = state.m;
    warp_sum[warp] = state.sum;
  }
  __syncthreads();
  if (warp == 0 && lane < warps) {
    SoftmaxState<T> acc = {warp_m[lane], warp_sum[lane]};
    const unsigned int mask = t4a_cuda_plane_mask(warps);
    for (int offset = 1; offset < warps; offset <<= 1) {
      SoftmaxState<T> other = {t4a_cuda_shfl_xor(acc.m, offset, mask),
                               t4a_cuda_shfl_xor(acc.sum, offset, mask)};
      const int peer = lane ^ offset;
      acc = lane < peer ? softmax_combine<T>(acc, other) : softmax_combine<T>(other, acc);
    }
    if (lane == 0) {
      warp_m[0] = acc.m;
      warp_sum[0] = acc.sum;
    }
  }
  __syncthreads();
  const SoftmaxState<T> out = {warp_m[0], warp_sum[0]};
  __syncthreads();
  return out;
}

template <typename T>
__device__ __forceinline__ void softmax_forward_body(void* y_ptr,
                                                     const void* x_ptr,
                                                     const unsigned char* mask,
                                                     int flags,
                                                     const t4a_cuda_mask_map& mask_map,
                                                     long long inner,
                                                     long long axis_len,
                                                     long long outer) {
  if (inner <= 0 || axis_len <= 0 || outer <= 0) {
    return;
  }
  T* y = static_cast<T*>(y_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const bool is_log = (flags & T4A_CUDA_SOFTMAX_LOG) != 0;
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;
  const T neg_inf = t4a_cuda_float_limits<T>::neg_inf();
  const T lowest = -t4a_cuda_float_limits<T>::max_value;
  const T min_pos = t4a_cuda_float_limits<T>::min_positive;

  if (inner == 1) {
    extern __shared__ __align__(16) unsigned char t4a_cuda_softmax_shared[];
    T* shared = reinterpret_cast<T*>(t4a_cuda_softmax_shared);
    const bool use_shared =
        axis_len * static_cast<long long>(sizeof(T)) <= T4A_CUDA_ROW_SHARED_BUDGET;

    for (long long o = blockIdx.x; o < outer; o += gridDim.x) {
      const long long row_base = o * axis_len;
      const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

      if (use_shared) {
        // Short contiguous row: one global read of x (and mask), staged in shared
        // memory, followed by exact R1/R2/E2 passes and one global write of y.
        T local_m = neg_inf;
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
          const T v = keep ? x[row_base + j] : neg_inf;
          shared[j] = v;
          local_m = t4a_cuda_nan_max(local_m, v);
        }
        const T m_clamped = t4a_cuda_nan_max(block_reduce_max<T>(local_m), lowest);

        T local_sum = T(0);
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T s = shared[j] - m_clamped;
          const T e = t4a_cuda_exp(s);
          local_sum = local_sum + e;
          shared[j] = is_log ? s : e;
        }
        const T sum_clamped = t4a_cuda_nan_max(block_reduce_sum<T>(local_sum), min_pos);
        const T log_sum = is_log ? t4a_cuda_log(sum_clamped) : T(0);

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          y[row_base + j] = is_log ? (shared[j] - log_sum) : (shared[j] / sum_clamped);
        }
        __syncthreads();
      } else {
        // Long contiguous row (unsplit): online recurrence in one read, then E2.
        SoftmaxState<T> local = softmax_identity<T>();
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
          const T v = keep ? x[row_base + j] : neg_inf;
          local = softmax_combine<T>(local, softmax_from_value<T>(v));
        }
        const SoftmaxState<T> row_state = block_reduce_softmax<T>(local);
        const T m_clamped = t4a_cuda_nan_max(row_state.m, lowest);
        const T sum_clamped = t4a_cuda_nan_max(row_state.sum, min_pos);
        const T log_sum = is_log ? t4a_cuda_log(sum_clamped) : T(0);

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
          const T v = keep ? x[row_base + j] : neg_inf;
          const T s = v - m_clamped;
          y[row_base + j] = is_log ? (s - log_sum) : (t4a_cuda_exp(s) / sum_clamped);
        }
      }
    }
    return;
  }

  // Tiled schedule (`inner > 1`): threads run along `inner` so every load and
  // store is unit-stride coalesced.
  const long long blocks_i = (inner + blockDim.x - 1) / blockDim.x;
  const long long total_tiles = blocks_i * outer;
  for (long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const long long o = tile / blocks_i;
    const long long bi = tile % blocks_i;
    const long long i = bi * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= inner) {
      continue;
    }
    const long long base = i + inner * axis_len * o;
    const long long m_base = masked ? mask_row_base(mask_map, i, o) : 0;

    SoftmaxState<T> state = softmax_identity<T>();
    for (long long j = 0; j < axis_len; ++j) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      const T v = keep ? x[base + j * inner] : neg_inf;
      state = softmax_combine<T>(state, softmax_from_value<T>(v));
    }
    const T m_clamped = t4a_cuda_nan_max(state.m, lowest);
    const T sum_clamped = t4a_cuda_nan_max(state.sum, min_pos);
    const T log_sum = is_log ? t4a_cuda_log(sum_clamped) : T(0);

    for (long long j = 0; j < axis_len; ++j) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      const T v = keep ? x[base + j * inner] : neg_inf;
      const T s = v - m_clamped;
      y[base + j * inner] = is_log ? (s - log_sum) : (t4a_cuda_exp(s) / sum_clamped);
    }
  }
}

template <typename T>
__device__ __forceinline__ void softmax_forward_partials_body(void* partials_ptr,
                                                              const void* x_ptr,
                                                              const unsigned char* mask,
                                                              int flags,
                                                              const t4a_cuda_mask_map& mask_map,
                                                              long long inner,
                                                              long long axis_len,
                                                              long long outer,
                                                              long long chunks,
                                                              long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* partials = static_cast<T*>(partials_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;
  const T neg_inf = t4a_cuda_float_limits<T>::neg_inf();

  const long long total_tasks = outer * chunks;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

    SoftmaxState<T> local = softmax_identity<T>();
    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      const T v = keep ? x[row_base + j] : neg_inf;
      local = softmax_combine<T>(local, softmax_from_value<T>(v));
    }
    const SoftmaxState<T> chunk_state = block_reduce_softmax<T>(local);
    if (threadIdx.x == 0) {
      partials[task * 2] = chunk_state.m;
      partials[task * 2 + 1] = chunk_state.sum;
    }
  }
}

template <typename T>
__device__ __forceinline__ void softmax_forward_combine_body(void* y_ptr,
                                                             const void* x_ptr,
                                                             const unsigned char* mask,
                                                             const void* partials_ptr,
                                                             int flags,
                                                             const t4a_cuda_mask_map& mask_map,
                                                             long long inner,
                                                             long long axis_len,
                                                             long long outer,
                                                             long long chunks,
                                                             long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* y = static_cast<T*>(y_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* partials = static_cast<const T*>(partials_ptr);
  const bool is_log = (flags & T4A_CUDA_SOFTMAX_LOG) != 0;
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;
  const T neg_inf = t4a_cuda_float_limits<T>::neg_inf();
  const T lowest = -t4a_cuda_float_limits<T>::max_value;
  const T min_pos = t4a_cuda_float_limits<T>::min_positive;

  const long long total_tasks = outer * chunks;
  const long long per_thread = (chunks + blockDim.x - 1) / blockDim.x;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

    // Deterministic ascending combine over chunk partials: every block serving
    // row `o` reduces the same ranges in the same order and gets bit-identical
    // `(m_clamped, sum_clamped)`.
    const long long k_begin = static_cast<long long>(threadIdx.x) * per_thread;
    const long long k_end = k_begin + per_thread < chunks ? k_begin + per_thread : chunks;
    SoftmaxState<T> local = softmax_identity<T>();
    for (long long k = k_begin; k < k_end; ++k) {
      const long long idx = (o * chunks + k) * 2;
      SoftmaxState<T> part = {partials[idx], partials[idx + 1]};
      local = softmax_combine<T>(local, part);
    }
    const SoftmaxState<T> row_state = block_reduce_softmax<T>(local);
    const T m_clamped = t4a_cuda_nan_max(row_state.m, lowest);
    const T sum_clamped = t4a_cuda_nan_max(row_state.sum, min_pos);
    const T log_sum = is_log ? t4a_cuda_log(sum_clamped) : T(0);

    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      const T v = keep ? x[row_base + j] : neg_inf;
      const T s = v - m_clamped;
      y[row_base + j] = is_log ? (s - log_sum) : (t4a_cuda_exp(s) / sum_clamped);
    }
  }
}

template <typename T>
__device__ __forceinline__ void softmax_vjp_body(void* dx_ptr,
                                                 const void* y_ptr,
                                                 const void* dy_ptr,
                                                 const unsigned char* mask,
                                                 int flags,
                                                 const t4a_cuda_mask_map& mask_map,
                                                 long long inner,
                                                 long long axis_len,
                                                 long long outer) {
  if (inner <= 0 || axis_len <= 0 || outer <= 0) {
    return;
  }
  T* dx = static_cast<T*>(dx_ptr);
  const T* y = static_cast<const T*>(y_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const bool is_log = (flags & T4A_CUDA_SOFTMAX_LOG) != 0;
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;
  const bool mask_dy = masked && ((flags & T4A_CUDA_SOFTMAX_MASK_DY) != 0);

  if (inner == 1) {
    extern __shared__ __align__(16) unsigned char t4a_cuda_softmax_vjp_shared[];
    T* shared = reinterpret_cast<T*>(t4a_cuda_softmax_vjp_shared);
    const bool use_shared =
        2 * axis_len * static_cast<long long>(sizeof(T)) <= T4A_CUDA_ROW_SHARED_BUDGET;

    for (long long o = blockIdx.x; o < outer; o += gridDim.x) {
      const long long row_base = o * axis_len;
      const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

      if (use_shared) {
        T* sh_y = shared;
        T* sh_dy = shared + axis_len;
        T local_dot = T(0);
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T yv = y[row_base + j];
          const T dyv = dy[row_base + j];
          sh_y[j] = yv;
          sh_dy[j] = dyv;
          const bool keep = !mask_dy || (mask[m_base + j * mask_map.axis_stride] != 0);
          if (keep) {
            local_dot = local_dot + (is_log ? dyv : (yv * dyv));
          }
        }
        const T dot = block_reduce_sum<T>(local_dot);

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
          if (!keep) {
            dx[row_base + j] = T(0);
          } else {
            const T yv = sh_y[j];
            const T dyv = sh_dy[j];
            dx[row_base + j] = is_log ? (dyv - t4a_cuda_exp(yv) * dot) : (yv * (dyv - dot));
          }
        }
        __syncthreads();
      } else {
        T local_dot = T(0);
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !mask_dy || (mask[m_base + j * mask_map.axis_stride] != 0);
          if (keep) {
            const T dyv = dy[row_base + j];
            local_dot = local_dot + (is_log ? dyv : (y[row_base + j] * dyv));
          }
        }
        const T dot = block_reduce_sum<T>(local_dot);

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
          if (!keep) {
            dx[row_base + j] = T(0);
          } else {
            const T yv = y[row_base + j];
            const T dyv = dy[row_base + j];
            dx[row_base + j] = is_log ? (dyv - t4a_cuda_exp(yv) * dot) : (yv * (dyv - dot));
          }
        }
      }
    }
    return;
  }

  // Tiled schedule (`inner > 1`).
  const long long blocks_i = (inner + blockDim.x - 1) / blockDim.x;
  const long long total_tiles = blocks_i * outer;
  for (long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const long long o = tile / blocks_i;
    const long long bi = tile % blocks_i;
    const long long i = bi * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= inner) {
      continue;
    }
    const long long base = i + inner * axis_len * o;
    const long long m_base = masked ? mask_row_base(mask_map, i, o) : 0;

    T dot = T(0);
    for (long long j = 0; j < axis_len; ++j) {
      const bool keep = !mask_dy || (mask[m_base + j * mask_map.axis_stride] != 0);
      if (keep) {
        const T dyv = dy[base + j * inner];
        dot = dot + (is_log ? dyv : (y[base + j * inner] * dyv));
      }
    }
    for (long long j = 0; j < axis_len; ++j) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      if (!keep) {
        dx[base + j * inner] = T(0);
      } else {
        const T yv = y[base + j * inner];
        const T dyv = dy[base + j * inner];
        dx[base + j * inner] = is_log ? (dyv - t4a_cuda_exp(yv) * dot) : (yv * (dyv - dot));
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void softmax_vjp_partials_body(void* partials_ptr,
                                                          const void* y_ptr,
                                                          const void* dy_ptr,
                                                          const unsigned char* mask,
                                                          int flags,
                                                          const t4a_cuda_mask_map& mask_map,
                                                          long long inner,
                                                          long long axis_len,
                                                          long long outer,
                                                          long long chunks,
                                                          long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* partials = static_cast<T*>(partials_ptr);
  const T* y = static_cast<const T*>(y_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const bool is_log = (flags & T4A_CUDA_SOFTMAX_LOG) != 0;
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;
  const bool mask_dy = masked && ((flags & T4A_CUDA_SOFTMAX_MASK_DY) != 0);

  const long long total_tasks = outer * chunks;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

    T local_dot = T(0);
    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const bool keep = !mask_dy || (mask[m_base + j * mask_map.axis_stride] != 0);
      if (keep) {
        const T dyv = dy[row_base + j];
        local_dot = local_dot + (is_log ? dyv : (y[row_base + j] * dyv));
      }
    }
    const T chunk_dot = block_reduce_sum<T>(local_dot);
    if (threadIdx.x == 0) {
      partials[task] = chunk_dot;
    }
  }
}

template <typename T>
__device__ __forceinline__ void softmax_vjp_combine_body(void* dx_ptr,
                                                         const void* y_ptr,
                                                         const void* dy_ptr,
                                                         const unsigned char* mask,
                                                         const void* partials_ptr,
                                                         int flags,
                                                         const t4a_cuda_mask_map& mask_map,
                                                         long long inner,
                                                         long long axis_len,
                                                         long long outer,
                                                         long long chunks,
                                                         long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* dx = static_cast<T*>(dx_ptr);
  const T* y = static_cast<const T*>(y_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const T* partials = static_cast<const T*>(partials_ptr);
  const bool is_log = (flags & T4A_CUDA_SOFTMAX_LOG) != 0;
  const bool masked = (flags & T4A_CUDA_SOFTMAX_MASKED) != 0;

  const long long total_tasks = outer * chunks;
  const long long per_thread = (chunks + blockDim.x - 1) / blockDim.x;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const long long m_base = masked ? mask_row_base(mask_map, 0, o) : 0;

    const long long k_begin = static_cast<long long>(threadIdx.x) * per_thread;
    const long long k_end = k_begin + per_thread < chunks ? k_begin + per_thread : chunks;
    T local_dot = T(0);
    for (long long k = k_begin; k < k_end; ++k) {
      local_dot = local_dot + partials[o * chunks + k];
    }
    const T dot = block_reduce_sum<T>(local_dot);

    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const bool keep = !masked || (mask[m_base + j * mask_map.axis_stride] != 0);
      if (!keep) {
        dx[row_base + j] = T(0);
      } else {
        const T yv = y[row_base + j];
        const T dyv = dy[row_base + j];
        dx[row_base + j] = is_log ? (dyv - t4a_cuda_exp(yv) * dot) : (yv * (dyv - dot));
      }
    }
  }
}

}  // namespace

extern "C" __global__ void t4a_cuda_softmax_forward(void* y,
                                                    const void* x,
                                                    const unsigned char* mask,
                                                    int dtype,
                                                    int flags,
                                                    t4a_cuda_mask_map mask_map,
                                                    long long inner,
                                                    long long axis_len,
                                                    long long outer) {
#define T4A_BODY(T) \
  softmax_forward_body<T>(y, x, mask, flags, mask_map, inner, axis_len, outer)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_softmax_forward_partials(void* partials,
                                                             const void* x,
                                                             const unsigned char* mask,
                                                             int dtype,
                                                             int flags,
                                                             t4a_cuda_mask_map mask_map,
                                                             long long inner,
                                                             long long axis_len,
                                                             long long outer,
                                                             long long chunks,
                                                             long long chunk_len) {
#define T4A_BODY(T)                                                                    \
  softmax_forward_partials_body<T>(partials, x, mask, flags, mask_map, inner, axis_len, \
                                   outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_softmax_forward_combine(void* y,
                                                            const void* x,
                                                            const unsigned char* mask,
                                                            const void* partials,
                                                            int dtype,
                                                            int flags,
                                                            t4a_cuda_mask_map mask_map,
                                                            long long inner,
                                                            long long axis_len,
                                                            long long outer,
                                                            long long chunks,
                                                            long long chunk_len) {
#define T4A_BODY(T)                                                                        \
  softmax_forward_combine_body<T>(y, x, mask, partials, flags, mask_map, inner, axis_len, \
                                  outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_softmax_vjp(void* dx,
                                                const void* y,
                                                const void* dy,
                                                const unsigned char* mask,
                                                int dtype,
                                                int flags,
                                                t4a_cuda_mask_map mask_map,
                                                long long inner,
                                                long long axis_len,
                                                long long outer) {
#define T4A_BODY(T) \
  softmax_vjp_body<T>(dx, y, dy, mask, flags, mask_map, inner, axis_len, outer)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_softmax_vjp_partials(void* partials,
                                                         const void* y,
                                                         const void* dy,
                                                         const unsigned char* mask,
                                                         int dtype,
                                                         int flags,
                                                         t4a_cuda_mask_map mask_map,
                                                         long long inner,
                                                         long long axis_len,
                                                         long long outer,
                                                         long long chunks,
                                                         long long chunk_len) {
#define T4A_BODY(T)                                                                       \
  softmax_vjp_partials_body<T>(partials, y, dy, mask, flags, mask_map, inner, axis_len,  \
                               outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_softmax_vjp_combine(void* dx,
                                                        const void* y,
                                                        const void* dy,
                                                        const unsigned char* mask,
                                                        const void* partials,
                                                        int dtype,
                                                        int flags,
                                                        t4a_cuda_mask_map mask_map,
                                                        long long inner,
                                                        long long axis_len,
                                                        long long outer,
                                                        long long chunks,
                                                        long long chunk_len) {
#define T4A_BODY(T)                                                                           \
  softmax_vjp_combine_body<T>(dx, y, dy, mask, partials, flags, mask_map, inner, axis_len,   \
                              outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}
