// t4a-cuda-kernels: normalization row-family entries (layer_norm, rms_norm) —
// forward, input VJP, parameter-gradient VJP, and split long-row partials/combine
// passes over `[inner, axis_len, outer]` views.
//
// Specification: tensor4all/tenferro-rs@953f2c5a85e15c469b870645e7d5b5b11d45dbbc
// `docs/design/nn-ops-speed.md` (§1, §3.2).
// Copyright (c) 2026 Hiroshi Shinaoka and tensor4all contributors;
// MIT OR Apache-2.0.

#include <t4a/abi.cuh>

namespace {

constexpr int kNormWarpWidth = 32;
constexpr int kNormMaxWarps = 8;

template <typename T>
struct WelfordState {
  long long count;
  T mean;
  T m2;
};

template <typename T>
__device__ __forceinline__ WelfordState<T> welford_identity() {
  WelfordState<T> state = {0, T(0), T(0)};
  return state;
}

template <typename T>
__device__ __forceinline__ WelfordState<T> welford_push(WelfordState<T> state, T x) {
  const long long n = state.count + 1;
  if (state.count == 0) {
    if (!t4a_cuda_is_finite(x)) {
      WelfordState<T> out = {1, x, t4a_cuda_float_limits<T>::nan()};
      return out;
    }
    WelfordState<T> out = {1, x, T(0)};
    return out;
  }
  if (!t4a_cuda_is_finite(state.mean) || !t4a_cuda_is_finite(x)) {
    WelfordState<T> out = {n, state.mean + x, t4a_cuda_float_limits<T>::nan()};
    return out;
  }
  const T delta = x - state.mean;
  const T mean = state.mean + delta / static_cast<T>(n);
  const T delta2 = x - mean;
  const T m2 = state.m2 + delta * delta2;
  WelfordState<T> out = {n, mean, m2};
  return out;
}

// Chan's parallel merge with exact non-finite propagation: a NaN yields NaN, and
// +/-inf mixed with finite values preserves the signed infinity of `mean` while
// marking `m2 = NaN`, matching the two-pass definition `c[j] = x[j] - mean`.
template <typename T>
__device__ __forceinline__ WelfordState<T> welford_combine(WelfordState<T> a,
                                                           WelfordState<T> b) {
  if (a.count == 0) {
    return b;
  }
  if (b.count == 0) {
    return a;
  }
  const long long n = a.count + b.count;
  if (a.mean != a.mean || b.mean != b.mean) {
    const T nan = t4a_cuda_float_limits<T>::nan();
    WelfordState<T> out = {n, nan, nan};
    return out;
  }
  if (!t4a_cuda_is_finite(a.mean) || !t4a_cuda_is_finite(b.mean)) {
    WelfordState<T> out = {n, a.mean + b.mean, t4a_cuda_float_limits<T>::nan()};
    return out;
  }
  const T delta = b.mean - a.mean;
  const double ratio_b = static_cast<double>(b.count) / static_cast<double>(n);
  const T mean = a.mean + delta * static_cast<T>(ratio_b);
  const double weight = static_cast<double>(a.count) * ratio_b;
  const T m2 = a.m2 + b.m2 + (delta * delta) * static_cast<T>(weight);
  WelfordState<T> out = {n, mean, m2};
  return out;
}

template <typename T>
__device__ __forceinline__ T block_reduce_sum(T value) {
  __shared__ T warp_vals[kNormMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kNormWarpWidth - 1);
  const int warp = static_cast<int>(threadIdx.x) / kNormWarpWidth;
  const int warps = static_cast<int>(blockDim.x) / kNormWarpWidth;
  for (int offset = 1; offset < kNormWarpWidth; offset <<= 1) {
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
__device__ __forceinline__ WelfordState<T> block_reduce_welford(WelfordState<T> state) {
  __shared__ long long warp_count[kNormMaxWarps];
  __shared__ T warp_mean[kNormMaxWarps];
  __shared__ T warp_m2[kNormMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kNormWarpWidth - 1);
  const int warp = static_cast<int>(threadIdx.x) / kNormWarpWidth;
  const int warps = static_cast<int>(blockDim.x) / kNormWarpWidth;
  for (int offset = 1; offset < kNormWarpWidth; offset <<= 1) {
    WelfordState<T> other = {t4a_cuda_shfl_xor(state.count, offset, 0xFFFFFFFFu),
                             t4a_cuda_shfl_xor(state.mean, offset, 0xFFFFFFFFu),
                             t4a_cuda_shfl_xor(state.m2, offset, 0xFFFFFFFFu)};
    const int peer = lane ^ offset;
    state = lane < peer ? welford_combine<T>(state, other) : welford_combine<T>(other, state);
  }
  if (lane == 0) {
    warp_count[warp] = state.count;
    warp_mean[warp] = state.mean;
    warp_m2[warp] = state.m2;
  }
  __syncthreads();
  if (warp == 0 && lane < warps) {
    WelfordState<T> acc = {warp_count[lane], warp_mean[lane], warp_m2[lane]};
    const unsigned int mask = t4a_cuda_plane_mask(warps);
    for (int offset = 1; offset < warps; offset <<= 1) {
      WelfordState<T> other = {t4a_cuda_shfl_xor(acc.count, offset, mask),
                               t4a_cuda_shfl_xor(acc.mean, offset, mask),
                               t4a_cuda_shfl_xor(acc.m2, offset, mask)};
      const int peer = lane ^ offset;
      acc = lane < peer ? welford_combine<T>(acc, other) : welford_combine<T>(other, acc);
    }
    if (lane == 0) {
      warp_count[0] = acc.count;
      warp_mean[0] = acc.mean;
      warp_m2[0] = acc.m2;
    }
  }
  __syncthreads();
  const WelfordState<T> out = {warp_count[0], warp_mean[0], warp_m2[0]};
  __syncthreads();
  return out;
}

template <typename T>
__device__ __forceinline__ T apply_affine(T xhat,
                                          const T* weight,
                                          const T* bias,
                                          bool has_weight,
                                          bool has_bias,
                                          long long j) {
  T val = xhat;
  if (has_weight) {
    val = val * weight[j];
  }
  if (has_bias) {
    val = val + bias[j];
  }
  return val;
}

template <typename T>
__device__ __forceinline__ void norm_forward_body(void* y_ptr,
                                                  void* mean_ptr,
                                                  void* inv_ptr,
                                                  const void* x_ptr,
                                                  const void* weight_ptr,
                                                  const void* bias_ptr,
                                                  int flags,
                                                  double eps_f64,
                                                  long long inner,
                                                  long long axis_len,
                                                  long long outer) {
  if (inner <= 0 || axis_len <= 0 || outer <= 0) {
    return;
  }
  T* y = static_cast<T*>(y_ptr);
  T* mean_out = static_cast<T*>(mean_ptr);
  T* inv_out = static_cast<T*>(inv_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* weight = static_cast<const T*>(weight_ptr);
  const T* bias = static_cast<const T*>(bias_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const bool has_bias = (flags & T4A_CUDA_NORM_HAS_BIAS) != 0;
  const bool emit_stats = (flags & T4A_CUDA_NORM_EMIT_STATS) != 0;
  const T eps = static_cast<T>(eps_f64);
  const T n = static_cast<T>(axis_len);

  if (inner == 1) {
    extern __shared__ __align__(16) unsigned char t4a_cuda_norm_shared[];
    T* shared = reinterpret_cast<T*>(t4a_cuda_norm_shared);
    const bool use_shared =
        axis_len * static_cast<long long>(sizeof(T)) <= T4A_CUDA_ROW_SHARED_BUDGET;

    for (long long o = blockIdx.x; o < outer; o += gridDim.x) {
      const long long row_base = o * axis_len;
      T mean = T(0);
      T inv = T(0);

      if (use_shared) {
        if (center) {
          T local_sum = T(0);
          for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
            const T v = x[row_base + j];
            shared[j] = v;
            local_sum = local_sum + v;
          }
          mean = block_reduce_sum<T>(local_sum) / n;

          T local_sq = T(0);
          for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
            const T c = shared[j] - mean;
            local_sq = local_sq + c * c;
          }
          const T var = block_reduce_sum<T>(local_sq) / n;
          inv = t4a_cuda_rsqrt(var + eps);
        } else {
          T local_sq = T(0);
          for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
            const T v = x[row_base + j];
            shared[j] = v;
            local_sq = local_sq + v * v;
          }
          const T var = block_reduce_sum<T>(local_sq) / n;
          inv = t4a_cuda_rsqrt(var + eps);
        }

        if (emit_stats && threadIdx.x == 0) {
          if (center) {
            mean_out[o] = mean;
          }
          inv_out[o] = inv;
        }
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T c = center ? (shared[j] - mean) : shared[j];
          y[row_base + j] = apply_affine<T>(c * inv, weight, bias, has_weight, has_bias, j);
        }
        __syncthreads();
      } else {
        if (center) {
          WelfordState<T> local = welford_identity<T>();
          for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
            local = welford_push<T>(local, x[row_base + j]);
          }
          const WelfordState<T> row_state = block_reduce_welford<T>(local);
          mean = row_state.mean;
          inv = t4a_cuda_rsqrt(row_state.m2 / n + eps);
        } else {
          T local_sq = T(0);
          for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
            const T v = x[row_base + j];
            local_sq = local_sq + v * v;
          }
          const T var = block_reduce_sum<T>(local_sq) / n;
          inv = t4a_cuda_rsqrt(var + eps);
        }

        if (emit_stats && threadIdx.x == 0) {
          if (center) {
            mean_out[o] = mean;
          }
          inv_out[o] = inv;
        }
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
          y[row_base + j] = apply_affine<T>(c * inv, weight, bias, has_weight, has_bias, j);
        }
      }
    }
    return;
  }

  // Tiled schedule (`inner > 1`): threads run along `inner` for coalesced memory
  // transactions; each thread owns one `(i, o)` row.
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
    const long long row_idx = i + inner * o;
    T mean = T(0);
    T inv = T(0);

    if (center) {
      WelfordState<T> state = welford_identity<T>();
      for (long long j = 0; j < axis_len; ++j) {
        state = welford_push<T>(state, x[base + j * inner]);
      }
      mean = state.mean;
      inv = t4a_cuda_rsqrt(state.m2 / n + eps);
    } else {
      T sum_sq = T(0);
      for (long long j = 0; j < axis_len; ++j) {
        const T v = x[base + j * inner];
        sum_sq = sum_sq + v * v;
      }
      inv = t4a_cuda_rsqrt(sum_sq / n + eps);
    }

    if (emit_stats) {
      if (center) {
        mean_out[row_idx] = mean;
      }
      inv_out[row_idx] = inv;
    }
    for (long long j = 0; j < axis_len; ++j) {
      const T c = center ? (x[base + j * inner] - mean) : x[base + j * inner];
      y[base + j * inner] = apply_affine<T>(c * inv, weight, bias, has_weight, has_bias, j);
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_forward_partials_body(void* partials_ptr,
                                                           const void* x_ptr,
                                                           int flags,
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
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;

  const long long total_tasks = outer * chunks;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;

    if (center) {
      WelfordState<T> local = welford_identity<T>();
      for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
        local = welford_push<T>(local, x[row_base + j]);
      }
      const WelfordState<T> chunk_state = block_reduce_welford<T>(local);
      if (threadIdx.x == 0) {
        partials[task * 2] = chunk_state.mean;
        partials[task * 2 + 1] = chunk_state.m2;
      }
    } else {
      T local_sq = T(0);
      for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
        const T v = x[row_base + j];
        local_sq = local_sq + v * v;
      }
      const T chunk_sq = block_reduce_sum<T>(local_sq);
      if (threadIdx.x == 0) {
        partials[task * 2] = chunk_sq;
        partials[task * 2 + 1] = T(0);
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_forward_combine_body(void* y_ptr,
                                                          void* mean_ptr,
                                                          void* inv_ptr,
                                                          const void* x_ptr,
                                                          const void* weight_ptr,
                                                          const void* bias_ptr,
                                                          const void* partials_ptr,
                                                          int flags,
                                                          double eps_f64,
                                                          long long inner,
                                                          long long axis_len,
                                                          long long outer,
                                                          long long chunks,
                                                          long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* y = static_cast<T*>(y_ptr);
  T* mean_out = static_cast<T*>(mean_ptr);
  T* inv_out = static_cast<T*>(inv_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* weight = static_cast<const T*>(weight_ptr);
  const T* bias = static_cast<const T*>(bias_ptr);
  const T* partials = static_cast<const T*>(partials_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const bool has_bias = (flags & T4A_CUDA_NORM_HAS_BIAS) != 0;
  const bool emit_stats = (flags & T4A_CUDA_NORM_EMIT_STATS) != 0;
  const T eps = static_cast<T>(eps_f64);
  const T n = static_cast<T>(axis_len);

  const long long total_tasks = outer * chunks;
  const long long per_thread = (chunks + blockDim.x - 1) / blockDim.x;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;

    const long long k_begin = static_cast<long long>(threadIdx.x) * per_thread;
    const long long k_end = k_begin + per_thread < chunks ? k_begin + per_thread : chunks;
    T mean = T(0);
    T inv = T(0);

    if (center) {
      WelfordState<T> local = welford_identity<T>();
      for (long long k = k_begin; k < k_end; ++k) {
        const long long c_start = k * chunk_len;
        const long long c_end = c_start + chunk_len < axis_len ? c_start + chunk_len : axis_len;
        const long long idx = (o * chunks + k) * 2;
        WelfordState<T> part = {c_end - c_start, partials[idx], partials[idx + 1]};
        local = welford_combine<T>(local, part);
      }
      const WelfordState<T> row_state = block_reduce_welford<T>(local);
      mean = row_state.mean;
      inv = t4a_cuda_rsqrt(row_state.m2 / n + eps);
    } else {
      T local_sq = T(0);
      for (long long k = k_begin; k < k_end; ++k) {
        local_sq = local_sq + partials[(o * chunks + k) * 2];
      }
      const T total_sq = block_reduce_sum<T>(local_sq);
      inv = t4a_cuda_rsqrt(total_sq / n + eps);
    }

    if (emit_stats && chunk == 0 && threadIdx.x == 0) {
      if (center) {
        mean_out[o] = mean;
      }
      inv_out[o] = inv;
    }
    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
      y[row_base + j] = apply_affine<T>(c * inv, weight, bias, has_weight, has_bias, j);
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_vjp_input_body(void* dx_ptr,
                                                    const void* x_ptr,
                                                    const void* dy_ptr,
                                                    const void* mean_ptr,
                                                    const void* inv_ptr,
                                                    const void* weight_ptr,
                                                    int flags,
                                                    long long inner,
                                                    long long axis_len,
                                                    long long outer) {
  if (inner <= 0 || axis_len <= 0 || outer <= 0) {
    return;
  }
  T* dx = static_cast<T*>(dx_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const T* mean_in = static_cast<const T*>(mean_ptr);
  const T* inv_in = static_cast<const T*>(inv_ptr);
  const T* weight = static_cast<const T*>(weight_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const T n = static_cast<T>(axis_len);

  if (inner == 1) {
    extern __shared__ __align__(16) unsigned char t4a_cuda_norm_vjp_shared[];
    T* shared = reinterpret_cast<T*>(t4a_cuda_norm_vjp_shared);
    const bool use_shared =
        2 * axis_len * static_cast<long long>(sizeof(T)) <= T4A_CUDA_ROW_SHARED_BUDGET;

    for (long long o = blockIdx.x; o < outer; o += gridDim.x) {
      const long long row_base = o * axis_len;
      const T mean = center ? mean_in[o] : T(0);
      const T inv = inv_in[o];

      if (use_shared) {
        T* sh_xhat = shared;
        T* sh_g = shared + axis_len;
        T local_g = T(0);
        T local_gx = T(0);
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
          const T xhat = c * inv;
          const T g = has_weight ? (dy[row_base + j] * weight[j]) : dy[row_base + j];
          sh_xhat[j] = xhat;
          sh_g[j] = g;
          if (center) {
            local_g = local_g + g;
          }
          local_gx = local_gx + g * xhat;
        }
        const T c0 = center ? (block_reduce_sum<T>(local_g) / n) : T(0);
        const T c1 = block_reduce_sum<T>(local_gx) / n;

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T term = center ? (sh_g[j] - c0 - sh_xhat[j] * c1) : (sh_g[j] - sh_xhat[j] * c1);
          dx[row_base + j] = inv * term;
        }
        __syncthreads();
      } else {
        T local_g = T(0);
        T local_gx = T(0);
        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
          const T xhat = c * inv;
          const T g = has_weight ? (dy[row_base + j] * weight[j]) : dy[row_base + j];
          if (center) {
            local_g = local_g + g;
          }
          local_gx = local_gx + g * xhat;
        }
        const T c0 = center ? (block_reduce_sum<T>(local_g) / n) : T(0);
        const T c1 = block_reduce_sum<T>(local_gx) / n;

        for (long long j = threadIdx.x; j < axis_len; j += blockDim.x) {
          const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
          const T xhat = c * inv;
          const T g = has_weight ? (dy[row_base + j] * weight[j]) : dy[row_base + j];
          const T term = center ? (g - c0 - xhat * c1) : (g - xhat * c1);
          dx[row_base + j] = inv * term;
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
    const long long row_idx = i + inner * o;
    const T mean = center ? mean_in[row_idx] : T(0);
    const T inv = inv_in[row_idx];

    T sum_g = T(0);
    T sum_gx = T(0);
    for (long long j = 0; j < axis_len; ++j) {
      const T c = center ? (x[base + j * inner] - mean) : x[base + j * inner];
      const T xhat = c * inv;
      const T g = has_weight ? (dy[base + j * inner] * weight[j]) : dy[base + j * inner];
      if (center) {
        sum_g = sum_g + g;
      }
      sum_gx = sum_gx + g * xhat;
    }
    const T c0 = center ? (sum_g / n) : T(0);
    const T c1 = sum_gx / n;

    for (long long j = 0; j < axis_len; ++j) {
      const T c = center ? (x[base + j * inner] - mean) : x[base + j * inner];
      const T xhat = c * inv;
      const T g = has_weight ? (dy[base + j * inner] * weight[j]) : dy[base + j * inner];
      const T term = center ? (g - c0 - xhat * c1) : (g - xhat * c1);
      dx[base + j * inner] = inv * term;
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_vjp_input_partials_body(void* partials_ptr,
                                                             const void* x_ptr,
                                                             const void* dy_ptr,
                                                             const void* mean_ptr,
                                                             const void* inv_ptr,
                                                             const void* weight_ptr,
                                                             int flags,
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
  const T* dy = static_cast<const T*>(dy_ptr);
  const T* mean_in = static_cast<const T*>(mean_ptr);
  const T* inv_in = static_cast<const T*>(inv_ptr);
  const T* weight = static_cast<const T*>(weight_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;

  const long long total_tasks = outer * chunks;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const T mean = center ? mean_in[o] : T(0);
    const T inv = inv_in[o];

    T local_g = T(0);
    T local_gx = T(0);
    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
      const T xhat = c * inv;
      const T g = has_weight ? (dy[row_base + j] * weight[j]) : dy[row_base + j];
      if (center) {
        local_g = local_g + g;
      }
      local_gx = local_gx + g * xhat;
    }
    const T chunk_g = center ? block_reduce_sum<T>(local_g) : T(0);
    const T chunk_gx = block_reduce_sum<T>(local_gx);
    if (threadIdx.x == 0) {
      partials[task * 2] = chunk_g;
      partials[task * 2 + 1] = chunk_gx;
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_vjp_input_combine_body(void* dx_ptr,
                                                            const void* x_ptr,
                                                            const void* dy_ptr,
                                                            const void* mean_ptr,
                                                            const void* inv_ptr,
                                                            const void* weight_ptr,
                                                            const void* partials_ptr,
                                                            int flags,
                                                            long long inner,
                                                            long long axis_len,
                                                            long long outer,
                                                            long long chunks,
                                                            long long chunk_len) {
  if (inner != 1 || axis_len <= 0 || outer <= 0 || chunks <= 0 || chunk_len <= 0) {
    return;
  }
  T* dx = static_cast<T*>(dx_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const T* mean_in = static_cast<const T*>(mean_ptr);
  const T* inv_in = static_cast<const T*>(inv_ptr);
  const T* weight = static_cast<const T*>(weight_ptr);
  const T* partials = static_cast<const T*>(partials_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const T n = static_cast<T>(axis_len);

  const long long total_tasks = outer * chunks;
  const long long per_thread = (chunks + blockDim.x - 1) / blockDim.x;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long o = task / chunks;
    const long long chunk = task % chunks;
    const long long start = chunk * chunk_len;
    const long long end = start + chunk_len < axis_len ? start + chunk_len : axis_len;
    const long long row_base = o * axis_len;
    const T mean = center ? mean_in[o] : T(0);
    const T inv = inv_in[o];

    const long long k_begin = static_cast<long long>(threadIdx.x) * per_thread;
    const long long k_end = k_begin + per_thread < chunks ? k_begin + per_thread : chunks;
    T local_g = T(0);
    T local_gx = T(0);
    for (long long k = k_begin; k < k_end; ++k) {
      const long long idx = (o * chunks + k) * 2;
      if (center) {
        local_g = local_g + partials[idx];
      }
      local_gx = local_gx + partials[idx + 1];
    }
    const T c0 = center ? (block_reduce_sum<T>(local_g) / n) : T(0);
    const T c1 = block_reduce_sum<T>(local_gx) / n;

    for (long long j = start + threadIdx.x; j < end; j += blockDim.x) {
      const T c = center ? (x[row_base + j] - mean) : x[row_base + j];
      const T xhat = c * inv;
      const T g = has_weight ? (dy[row_base + j] * weight[j]) : dy[row_base + j];
      const T term = center ? (g - c0 - xhat * c1) : (g - xhat * c1);
      dx[row_base + j] = inv * term;
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_vjp_params_partials_body(void* partials_dw_ptr,
                                                              void* partials_db_ptr,
                                                              const void* x_ptr,
                                                              const void* dy_ptr,
                                                              const void* mean_ptr,
                                                              const void* inv_ptr,
                                                              int flags,
                                                              long long inner,
                                                              long long axis_len,
                                                              long long outer,
                                                              long long row_chunks,
                                                              long long chunk_rows) {
  if (inner <= 0 || axis_len <= 0 || outer <= 0 || row_chunks <= 0 || chunk_rows <= 0) {
    return;
  }
  T* partials_dw = static_cast<T*>(partials_dw_ptr);
  T* partials_db = static_cast<T*>(partials_db_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  const T* dy = static_cast<const T*>(dy_ptr);
  const T* mean_in = static_cast<const T*>(mean_ptr);
  const T* inv_in = static_cast<const T*>(inv_ptr);
  const bool center = (flags & T4A_CUDA_NORM_CENTER) != 0;
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const bool has_bias = (flags & T4A_CUDA_NORM_HAS_BIAS) != 0;

  if (inner == 1) {
    // Contiguous schedule: `j` is the unit-stride axis, so threads walk `j`
    // coalesced and each thread sums its fixed chunk of `outer` rows in order.
    const long long blocks_j = (axis_len + blockDim.x - 1) / blockDim.x;
    const long long total_tasks = blocks_j * row_chunks;
    for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
      const long long chunk = task / blocks_j;
      const long long bj = task % blocks_j;
      const long long j = bj * static_cast<long long>(blockDim.x) + threadIdx.x;
      if (j >= axis_len) {
        continue;
      }
      const long long r_start = chunk * chunk_rows;
      const long long r_end = r_start + chunk_rows < outer ? r_start + chunk_rows : outer;
      T acc_dw = T(0);
      T acc_db = T(0);
      for (long long o = r_start; o < r_end; ++o) {
        const long long elem = j + axis_len * o;
        const T dyv = dy[elem];
        if (has_weight) {
          const T c = center ? (x[elem] - mean_in[o]) : x[elem];
          const T xhat = c * inv_in[o];
          acc_dw = acc_dw + dyv * xhat;
        }
        if (has_bias) {
          acc_db = acc_db + dyv;
        }
      }
      const long long out_idx = chunk * axis_len + j;
      if (has_weight) {
        partials_dw[out_idx] = acc_dw;
      }
      if (has_bias) {
        partials_db[out_idx] = acc_db;
      }
    }
    return;
  }

  // Tiled schedule (`inner > 1`): one block per `(chunk, j)` with threads
  // reading consecutive `(i, o)` rows coalesced along `i`, then reducing.
  const long long rows = inner * outer;
  const long long total_tasks = axis_len * row_chunks;
  for (long long task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const long long chunk = task / axis_len;
    const long long j = task % axis_len;
    const long long r_start = chunk * chunk_rows;
    const long long r_end = r_start + chunk_rows < rows ? r_start + chunk_rows : rows;
    T local_dw = T(0);
    T local_db = T(0);
    for (long long r = r_start + threadIdx.x; r < r_end; r += blockDim.x) {
      const long long i = r % inner;
      const long long o = r / inner;
      const long long elem = i + inner * (j + axis_len * o);
      const T dyv = dy[elem];
      if (has_weight) {
        const T c = center ? (x[elem] - mean_in[r]) : x[elem];
        const T xhat = c * inv_in[r];
        local_dw = local_dw + dyv * xhat;
      }
      if (has_bias) {
        local_db = local_db + dyv;
      }
    }
    const T sum_dw = has_weight ? block_reduce_sum<T>(local_dw) : T(0);
    const T sum_db = has_bias ? block_reduce_sum<T>(local_db) : T(0);
    if (threadIdx.x == 0) {
      const long long out_idx = chunk * axis_len + j;
      if (has_weight) {
        partials_dw[out_idx] = sum_dw;
      }
      if (has_bias) {
        partials_db[out_idx] = sum_db;
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void norm_vjp_params_combine_body(void* dweight_ptr,
                                                             void* dbias_ptr,
                                                             const void* partials_dw_ptr,
                                                             const void* partials_db_ptr,
                                                             int flags,
                                                             long long axis_len,
                                                             long long row_chunks) {
  if (axis_len <= 0 || row_chunks <= 0) {
    return;
  }
  const long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= axis_len) {
    return;
  }
  T* dweight = static_cast<T*>(dweight_ptr);
  T* dbias = static_cast<T*>(dbias_ptr);
  const T* partials_dw = static_cast<const T*>(partials_dw_ptr);
  const T* partials_db = static_cast<const T*>(partials_db_ptr);
  const bool has_weight = (flags & T4A_CUDA_NORM_HAS_WEIGHT) != 0;
  const bool has_bias = (flags & T4A_CUDA_NORM_HAS_BIAS) != 0;

  T acc_dw = T(0);
  T acc_db = T(0);
  for (long long chunk = 0; chunk < row_chunks; ++chunk) {
    const long long idx = chunk * axis_len + j;
    if (has_weight) {
      acc_dw = acc_dw + partials_dw[idx];
    }
    if (has_bias) {
      acc_db = acc_db + partials_db[idx];
    }
  }
  if (has_weight) {
    dweight[j] = acc_dw;
  }
  if (has_bias) {
    dbias[j] = acc_db;
  }
}

}  // namespace

extern "C" __global__ void t4a_cuda_norm_forward(void* y,
                                                 void* mean_out,
                                                 void* inv_out,
                                                 const void* x,
                                                 const void* weight,
                                                 const void* bias,
                                                 int dtype,
                                                 int flags,
                                                 double eps,
                                                 long long inner,
                                                 long long axis_len,
                                                 long long outer) {
#define T4A_BODY(T)                                                                         \
  norm_forward_body<T>(y, mean_out, inv_out, x, weight, bias, flags, eps, inner, axis_len, \
                       outer)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_forward_partials(void* partials,
                                                          const void* x,
                                                          int dtype,
                                                          int flags,
                                                          long long inner,
                                                          long long axis_len,
                                                          long long outer,
                                                          long long chunks,
                                                          long long chunk_len) {
#define T4A_BODY(T)                                                                            \
  norm_forward_partials_body<T>(partials, x, flags, inner, axis_len, outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_forward_combine(void* y,
                                                         void* mean_out,
                                                         void* inv_out,
                                                         const void* x,
                                                         const void* weight,
                                                         const void* bias,
                                                         const void* partials,
                                                         int dtype,
                                                         int flags,
                                                         double eps,
                                                         long long inner,
                                                         long long axis_len,
                                                         long long outer,
                                                         long long chunks,
                                                         long long chunk_len) {
#define T4A_BODY(T)                                                                             \
  norm_forward_combine_body<T>(y, mean_out, inv_out, x, weight, bias, partials, flags, eps,     \
                               inner, axis_len, outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_vjp_input(void* dx,
                                                   const void* x,
                                                   const void* dy,
                                                   const void* mean,
                                                   const void* inv,
                                                   const void* weight,
                                                   int dtype,
                                                   int flags,
                                                   long long inner,
                                                   long long axis_len,
                                                   long long outer) {
#define T4A_BODY(T) \
  norm_vjp_input_body<T>(dx, x, dy, mean, inv, weight, flags, inner, axis_len, outer)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_vjp_input_partials(void* partials,
                                                            const void* x,
                                                            const void* dy,
                                                            const void* mean,
                                                            const void* inv,
                                                            const void* weight,
                                                            int dtype,
                                                            int flags,
                                                            long long inner,
                                                            long long axis_len,
                                                            long long outer,
                                                            long long chunks,
                                                            long long chunk_len) {
#define T4A_BODY(T)                                                                         \
  norm_vjp_input_partials_body<T>(partials, x, dy, mean, inv, weight, flags, inner,         \
                                  axis_len, outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_vjp_input_combine(void* dx,
                                                           const void* x,
                                                           const void* dy,
                                                           const void* mean,
                                                           const void* inv,
                                                           const void* weight,
                                                           const void* partials,
                                                           int dtype,
                                                           int flags,
                                                           long long inner,
                                                           long long axis_len,
                                                           long long outer,
                                                           long long chunks,
                                                           long long chunk_len) {
#define T4A_BODY(T)                                                                           \
  norm_vjp_input_combine_body<T>(dx, x, dy, mean, inv, weight, partials, flags, inner,        \
                                 axis_len, outer, chunks, chunk_len)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_vjp_params_partials(void* partials_dw,
                                                             void* partials_db,
                                                             const void* x,
                                                             const void* dy,
                                                             const void* mean,
                                                             const void* inv,
                                                             int dtype,
                                                             int flags,
                                                             long long inner,
                                                             long long axis_len,
                                                             long long outer,
                                                             long long row_chunks,
                                                             long long chunk_rows) {
#define T4A_BODY(T)                                                                           \
  norm_vjp_params_partials_body<T>(partials_dw, partials_db, x, dy, mean, inv, flags, inner,  \
                                   axis_len, outer, row_chunks, chunk_rows)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}

extern "C" __global__ void t4a_cuda_norm_vjp_params_combine(void* dweight,
                                                            void* dbias,
                                                            const void* partials_dw,
                                                            const void* partials_db,
                                                            int dtype,
                                                            int flags,
                                                            long long axis_len,
                                                            long long row_chunks) {
#define T4A_BODY(T)                                                                        \
  norm_vjp_params_combine_body<T>(dweight, dbias, partials_dw, partials_db, flags,         \
                                  axis_len, row_chunks)
  T4A_CUDA_FLOAT_DTYPE_SWITCH(dtype, T4A_BODY);
#undef T4A_BODY
}
