// Test instantiations of the t4a/cbrng.cuh templates, as a consumer (the
// tenferro-gpu kernels of step 4) would write them: one `extern "C"` entry per
// (algorithm, operation, dtype). Not a shipped module; it lives under tests/ so
// the "every cuda/src file is a module" check does not see it. Compiled with
// `--fmad=false`.
#include <t4a/cbrng.cuh>

using namespace t4a_cbrng;

// Test transform for `pair_draws`: returns the first unit of the pair for an
// even scalar and the second for an odd one, i.e. exactly the reference's
// `uniform_complex` re/im, so the draw shape can be checked without Box-Muller.
struct PairUnits {
  template <class T>
  __device__ __forceinline__ static T apply(T a, T b, int odd) {
    return odd ? b : a;
  }
};

#define CBRNG_ENTRIES(NAME, ALG)                                              \
  /* The published block function on a full counter, one block per thread. */ \
  extern "C" __global__ void cbrng_raw_##NAME(                                \
      const u32* counters, const u32* keys, u32* out, u64 n) {                \
    for (u64 i = thread_rank(); i < n; i += thread_count()) {                 \
      Key k;                                                                  \
      k.w0 = keys[2 * i];                                                     \
      k.w1 = keys[2 * i + 1];                                                 \
      u32 w[ALG::WORDS_PER_BLOCK];                                            \
      raw_block_from_words<ALG>(counters + (u64)ALG::WORDS_PER_BLOCK * i, k,  \
                                w);                                           \
      for (int j = 0; j < ALG::WORDS_PER_BLOCK; ++j)                          \
        out[(u64)ALG::WORDS_PER_BLOCK * i + j] = w[j];                        \
    }                                                                         \
  }                                                                           \
  /* The block of the sample stream at counters first .. first + n - 1. */    \
  extern "C" __global__ void cbrng_block_##NAME(const u32* key, u64 first,    \
                                                u64 n, u32* out) {            \
    const Key k = load_key(key, 1);                                           \
    for (u64 i = thread_rank(); i < n; i += thread_count()) {                 \
      u32 w[ALG::WORDS_PER_BLOCK];                                            \
      ALG::block(k, first + i, w);                                            \
      for (int j = 0; j < ALG::WORDS_PER_BLOCK; ++j)                          \
        out[(u64)ALG::WORDS_PER_BLOCK * i + j] = w[j];                        \
    }                                                                         \
  }                                                                           \
  extern "C" __global__ void cbrng_split_##NAME(                              \
      const u32* key, long long key_word_stride, u64 n, u32* out,             \
      long long key_stride, long long word_stride) {                          \
    rng_split<ALG>(key, key_word_stride, n, out, key_stride, word_stride);    \
  }                                                                           \
  extern "C" __global__ void cbrng_fold_in_##NAME(                            \
      const u32* key, long long key_word_stride, const u32* data, u32* out) { \
    rng_fold_in<ALG>(key, key_word_stride, data, out);                        \
  }                                                                           \
  extern "C" __global__ void cbrng_bits_##NAME(                               \
      const u32* key, long long key_word_stride, u64 first, u64 n,            \
      u32* out) {                                                             \
    rng_bits<ALG>(key, key_word_stride, first, n, out);                       \
  }                                                                           \
  extern "C" __global__ void cbrng_uniform_f32_##NAME(                        \
      const u32* key, long long key_word_stride, u64 first, u64 n,            \
      float* out) {                                                           \
    rng_uniform<ALG, float>(key, key_word_stride, first, n, out);             \
  }                                                                           \
  extern "C" __global__ void cbrng_uniform_f64_##NAME(                        \
      const u32* key, long long key_word_stride, u64 first, u64 n,            \
      double* out) {                                                          \
    rng_uniform<ALG, double>(key, key_word_stride, first, n, out);            \
  }                                                                           \
  extern "C" __global__ void cbrng_integer_i32_##NAME(                        \
      const u32* key, long long key_word_stride, const int* lo,               \
      const int* hi, u64 first, u64 n, int* out) {                            \
    rng_integer<ALG, int>(key, key_word_stride, lo, hi, first, n, out);       \
  }                                                                           \
  extern "C" __global__ void cbrng_integer_i64_##NAME(                        \
      const u32* key, long long key_word_stride, const long long* lo,         \
      const long long* hi, u64 first, u64 n, long long* out) {                \
    rng_integer<ALG, long long>(key, key_word_stride, lo, hi, first, n,       \
                                out);                                         \
  }                                                                           \
  extern "C" __global__ void cbrng_pair_f32_##NAME(                           \
      const u32* key, long long key_word_stride, u64 first, u64 n,            \
      float* out) {                                                           \
    pair_draws<ALG, float, PairUnits>(key, key_word_stride, first, n, out);   \
  }                                                                           \
  extern "C" __global__ void cbrng_pair_f64_##NAME(                           \
      const u32* key, long long key_word_stride, u64 first, u64 n,            \
      double* out) {                                                          \
    pair_draws<ALG, double, PairUnits>(key, key_word_stride, first, n, out);  \
  }

// Raw block with the counter given as words (4 for Philox, 2 for Threefry).
template <class R>
__device__ __forceinline__ void raw_block_from_words(const u32* c, Key k,
                                                     u32 (&out)[R::WORDS_PER_BLOCK]);
template <>
__device__ __forceinline__ void raw_block_from_words<Philox4x32_10>(
    const u32* c, Key k, u32 (&out)[4]) {
  Philox4x32_10::raw_block(c[0], c[1], c[2], c[3], k, out);
}
template <>
__device__ __forceinline__ void raw_block_from_words<Threefry2x32_20>(
    const u32* c, Key k, u32 (&out)[2]) {
  Threefry2x32_20::raw_block(c[0], c[1], k, out);
}

CBRNG_ENTRIES(philox, Philox4x32_10)
CBRNG_ENTRIES(threefry, Threefry2x32_20)
