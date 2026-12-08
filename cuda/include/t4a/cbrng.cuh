// t4a-cuda-kernels: counter-based random number block functions and the
// operation templates built on them (tenferro-rs#2714, design
// tensor4all-meta docs/design/random.md, plan step 2).
//
// Written from the definitions of Philox4x32-10 and Threefry2x32-20 in Salmon,
// Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2, 3" (SC'11),
// and as a device mirror of the scalar Rust reference crate `cbrng` in
// tenferro-rs (crates/cbrng/src/{philox,threefry,sample}.rs, validated against
// it bit for bit by tests/gpu_cbrng.rs). Where the two ever disagree the Rust
// reference is right. New file, MIT OR Apache-2.0.
//
// A sample is a pure function of (algorithm, key, element index). Nothing in
// this header reads threadIdx, blockIdx or a block size to decide *what* is
// written: a thread's rank only decides *which* element indices it visits, so
// the result is the same for every block size, grid shape, device and
// toolkit. A kernel that is right only at one block size has not implemented
// this header.
//
// Compile with `--fmad=false` (NVRTC: `--fmad=false`). The transforms here
// are exact (a bit fill and one subtraction of 1.0, a 64-bit multiply-high),
// so contraction cannot change them, but the step-4 transforms that plug into
// `pair_draws` (Box-Muller) must not be contracted and share the module's
// options.
//
// Like abi.cuh, this header includes nothing: the same text must compile
// under NVCC and NVRTC, where standard headers are not guaranteed.

#ifndef T4A_CBRNG_CUH_
#define T4A_CBRNG_CUH_

#if !defined(__cplusplus)
#error "t4a/cbrng.cuh requires C++"
#endif

// Bit-identical random numbers need IEEE arithmetic (the step-4 transforms
// in particular). Fast math would change them.
//
// The guard trusts `__USE_FAST_MATH__` and reads its VALUE, not its presence.
// nvcc defines it (as 1) only under --use_fast_math. NVRTC defines it always:
// 1 under --use_fast_math and 0 without, so `#if defined(__USE_FAST_MATH__)`
// misfires on every NVRTC compile (t4a-cuda-kernels#49, #53). `+ 0` keeps the
// test well-formed if a toolchain defines the macro with an empty value.
#if defined(__USE_FAST_MATH__) && (__USE_FAST_MATH__ + 0)
#error "t4a/cbrng.cuh: bit-identical random numbers need IEEE arithmetic; do not compile with fast math"
#endif

#define T4A_CBRNG_REVISION 2

namespace t4a_cbrng {

typedef unsigned int u32;
typedef unsigned long long u64;

static_assert(sizeof(u32) == 4, "u32 must be 32 bits");
static_assert(sizeof(u64) == 8, "u64 must be 64 bits");

// A key is two u32 words, stored by tenferro as an I32[2] tensor and read as
// bit patterns. `seed` is [seed >> 32, seed & 0xFFFFFFFF] for every algorithm
// and needs no device function: it is a bit split done once on the host.
struct Key {
  u32 w0;
  u32 w1;
};

// The two words of one key are `word_stride` u32 words apart: 1 for an I32[2]
// tensor, n for key j of a column-major I32[n, 2] tensor (pass `out + j`).
// A negative stride is accepted as written (the second word is key[word_stride]).
__device__ __forceinline__ Key load_key(const u32* key,
                                        long long word_stride) {
  Key k;
  k.w0 = key[0];
  k.w1 = key[word_stride];
  return k;
}

// ---------------------------------------------------------------------------
// Block functions. Every algorithm provides, as static device functions:
//   WORDS_PER_BLOCK                  u32 words per block
//   raw_block(counter words, key)    the published block function, full counter
//   block(key, counter, out)         the 64-bit block counter of the sample
//                                    stream, placed in the counter words as the
//                                    reference crate does
//   split_key(key, index)            key `index` of a split
//   fold_in_key(key, data)           the key folded with a 32-bit value
// ---------------------------------------------------------------------------

// Philox4x32-10. Counter [c & 0xFFFFFFFF, c >> 32, 0, 0] (low word first).
// split sets counter word 3 to 1 and fold_in sets it to 2, so a derived key
// never comes from a block that also produces samples.
struct Philox4x32_10 {
  static constexpr int WORDS_PER_BLOCK = 4;

  __device__ __forceinline__ static void raw_block(u32 c0, u32 c1, u32 c2,
                                                   u32 c3, Key key,
                                                   u32 (&out)[4]) {
    const u32 M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const u32 W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    u32 k0 = key.w0, k1 = key.w1;
#pragma unroll
    for (int round = 0; round < 10; ++round) {
      if (round > 0) {
        k0 += W0;
        k1 += W1;
      }
      const u32 lo0 = M0 * c0, hi0 = __umulhi(M0, c0);
      const u32 lo1 = M1 * c2, hi1 = __umulhi(M1, c2);
      const u32 n0 = hi1 ^ c1 ^ k0;
      const u32 n2 = hi0 ^ c3 ^ k1;
      c0 = n0;
      c1 = lo1;
      c2 = n2;
      c3 = lo0;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
  }

  __device__ __forceinline__ static void block(Key key, u64 counter,
                                               u32 (&out)[4]) {
    raw_block((u32)counter, (u32)(counter >> 32), 0u, 0u, key, out);
  }

  __device__ __forceinline__ static Key split_key(Key key, u64 index) {
    u32 w[4];
    raw_block((u32)index, (u32)(index >> 32), 0u, 1u, key, w);
    Key k;
    k.w0 = w[0];
    k.w1 = w[1];
    return k;
  }

  __device__ __forceinline__ static Key fold_in_key(Key key, u32 data) {
    u32 w[4];
    raw_block(data, 0u, 0u, 2u, key, w);
    Key k;
    k.w0 = w[0];
    k.w1 = w[1];
    return k;
  }
};

// Threefry2x32-20. Counter [c >> 32, c & 0xFFFFFFFF] (high word first, as
// JAX). split key i is the block at counter i and fold_in with `data` is the
// block at counter `data`, so key derivation shares the counter space of the
// samples, as in JAX.
struct Threefry2x32_20 {
  static constexpr int WORDS_PER_BLOCK = 2;

  __device__ __forceinline__ static u32 rotl(u32 x, int r) {
    return (x << r) | (x >> (32 - r));
  }

  // Four rounds with rotation amounts r0..r3, then the key injection.
  __device__ __forceinline__ static void four_rounds(u32& x0, u32& x1, int r0,
                                                     int r1, int r2, int r3,
                                                     u32 inject0, u32 inject1) {
    x0 += x1; x1 = rotl(x1, r0); x1 ^= x0;
    x0 += x1; x1 = rotl(x1, r1); x1 ^= x0;
    x0 += x1; x1 = rotl(x1, r2); x1 ^= x0;
    x0 += x1; x1 = rotl(x1, r3); x1 ^= x0;
    x0 += inject0;
    x1 += inject1;
  }

  __device__ __forceinline__ static void raw_block(u32 c0, u32 c1, Key key,
                                                   u32 (&out)[2]) {
    // Rotation amounts, rounds r % 8: 13 15 26 6 | 17 29 16 24. The key
    // schedule's third word uses the Skein parity constant.
    const u32 ks0 = key.w0, ks1 = key.w1, ks2 = 0x1BD11BDAu ^ key.w0 ^ key.w1;
    u32 x0 = c0 + ks0;
    u32 x1 = c1 + ks1;
    four_rounds(x0, x1, 13, 15, 26, 6, ks1, ks2 + 1u);
    four_rounds(x0, x1, 17, 29, 16, 24, ks2, ks0 + 2u);
    four_rounds(x0, x1, 13, 15, 26, 6, ks0, ks1 + 3u);
    four_rounds(x0, x1, 17, 29, 16, 24, ks1, ks2 + 4u);
    four_rounds(x0, x1, 13, 15, 26, 6, ks2, ks0 + 5u);
    out[0] = x0;
    out[1] = x1;
  }

  __device__ __forceinline__ static void block(Key key, u64 counter,
                                               u32 (&out)[2]) {
    raw_block((u32)(counter >> 32), (u32)counter, key, out);
  }

  __device__ __forceinline__ static Key split_key(Key key, u64 index) {
    u32 w[2];
    raw_block((u32)(index >> 32), (u32)index, key, w);
    Key k;
    k.w0 = w[0];
    k.w1 = w[1];
    return k;
  }

  __device__ __forceinline__ static Key fold_in_key(Key key, u32 data) {
    u32 w[2];
    raw_block(0u, data, key, w);
    Key k;
    k.w0 = w[0];
    k.w1 = w[1];
    return k;
  }
};

// ---------------------------------------------------------------------------
// Launch-independent indexing.
//
// `thread_rank` / `thread_count` linearize the whole launch (any grid and block
// shape, up to three dimensions each) into one 64-bit index. A template walks
// its output with a grid-stride loop `for (i = rank; i < n; i += count)`, so
// the grid may be smaller or larger than the output; no result depends on it.
// ---------------------------------------------------------------------------

__device__ __forceinline__ u64 thread_rank() {
  const u64 block_id =
      ((u64)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const u64 block_size = (u64)blockDim.x * blockDim.y * blockDim.z;
  const u64 local =
      ((u64)threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  return block_id * block_size + local;
}

__device__ __forceinline__ u64 thread_count() {
  return (u64)gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y *
         blockDim.z;
}

// ---------------------------------------------------------------------------
// The word stream. The stream of a key is the concatenation of its blocks at
// counters 0, 1, 2, ... (`fill_words` in the reference). `load_words<R, N>`
// reads the N words that start at stream position `first_word`, which may
// start in the middle of a block and may span blocks (a 4-word draw on
// Threefry spans two). The counter wraps modulo 2^64 like the reference.
// ---------------------------------------------------------------------------

template <class R, int N>
__device__ __forceinline__ void load_words(Key key, u64 first_word,
                                           u32 (&out)[N]) {
  constexpr int B = R::WORDS_PER_BLOCK;
  constexpr int MAX_BLOCKS = (B - 1 + N - 1) / B + 1;
  const u64 counter0 = first_word / B;
  const int offset = (int)(first_word % B);
  u32 buffer[MAX_BLOCKS * B];
#pragma unroll
  for (int b = 0; b < MAX_BLOCKS; ++b) {
    u32 words[B];
#pragma unroll
    for (int j = 0; j < B; ++j) words[j] = 0u;
    if (b * B < offset + N) R::block(key, counter0 + (u64)b, words);
#pragma unroll
    for (int j = 0; j < B; ++j) buffer[b * B + j] = words[j];
  }
  // Select by comparison, not by indexing: `offset` is a run-time value and a
  // dynamic index would put `buffer` in local memory.
#pragma unroll
  for (int k = 0; k < N; ++k) {
    u32 value = 0u;
#pragma unroll
    for (int j = 0; j < MAX_BLOCKS * B; ++j) {
      if (offset + k == j) value = buffer[j];
    }
    out[k] = value;
  }
}

// ---------------------------------------------------------------------------
// Bits to sample (exact transforms only). W is the number of u32 words a
// float of the type consumes: 1 for float, 2 for double.
// ---------------------------------------------------------------------------

template <class T>
struct Real;

template <>
struct Real<float> {
  static constexpr int WORDS = 1;
  // 23 random mantissa bits on [1, 2), minus 1: exact, in [0, 1).
  __device__ __forceinline__ static float unit(const u32* w) {
    return __uint_as_float(0x3F800000u | (w[0] >> 9)) - 1.0f;
  }
};

template <>
struct Real<double> {
  static constexpr int WORDS = 2;
  // The word pair is high word first; 52 random mantissa bits on [1, 2).
  __device__ __forceinline__ static double unit(const u32* w) {
    const u64 pair = ((u64)w[0] << 32) | (u64)w[1];
    return __longlong_as_double(
               (long long)(0x3FF0000000000000ull | (pair >> 12))) -
           1.0;
  }
};

template <class T>
struct Integer;

template <>
struct Integer<int> {
  // Lemire's multiply without rejection: lo + floor(x * (hi - lo) / 2^64).
  // `hi <= lo` is an empty range and gives `lo`.
  __device__ __forceinline__ static int offset(int lo, int hi, u64 x) {
    if (hi <= lo) return lo;
    const u64 range = (u64)((long long)hi - (long long)lo);
    const u64 off = __umul64hi(x, range);
    return (int)((long long)lo + (long long)off);
  }
};

template <>
struct Integer<long long> {
  __device__ __forceinline__ static long long offset(long long lo,
                                                      long long hi, u64 x) {
    if (hi <= lo) return lo;
    const u64 range = (u64)hi - (u64)lo;  // wraps, exact modulo 2^64
    const u64 off = __umul64hi(x, range);
    return (long long)((u64)lo + off);
  }
};

// ---------------------------------------------------------------------------
// Operation templates: one per primitive of the design (section 4.5), plus
// `bits` (the raw word every transform is built from).
//
// Conventions shared by all of them:
//   * `key` is a device pointer to the first word of one key, whose second
//     word is at `key[key_word_stride]` (an I32[2] tensor has stride 1; key j
//     of a column-major I32[n, 2] tensor is `base + j` with stride n). It is
//     read, never written. One key per launch; batched keys are out of scope.
//   * `first` is the logical (column-major) index of `out[0]`, and `n` the
//     number of scalar elements to write. A tensor larger than one launch is
//     filled in several launches with consecutive `first`; the concatenation
//     equals one launch. `out` is contiguous in logical order: strided output
//     is a layout concern of the step-4 kernels, not of the generator.
//   * A complex tensor is its interleaved scalar buffer (re, im, re, im, ...):
//     complex element i is scalars 2i and 2i+1, so the uniform and pair
//     templates fill complex outputs with `n = 2 * elements`, `first = 2 *
//     first_element`.
//   * Any grid and block shape (up to 3-D each) may be used; see
//     `thread_rank`.
// ---------------------------------------------------------------------------

// Raw bits: element i is word i of the stream.
template <class R>
__device__ __forceinline__ void rng_bits(const u32* key,
                                         long long key_word_stride, u64 first,
                                         u64 n, u32* out) {
  const Key k = load_key(key, key_word_stride);
  for (u64 i = thread_rank(); i < n; i += thread_count()) {
    u32 w[1];
    load_words<R, 1>(k, (first + i), w);
    out[i] = w[0];
  }
}

// Uniform on [0, 1): scalar element e uses words W*e .. W*e + W - 1.
template <class R, class T>
__device__ __forceinline__ void rng_uniform(const u32* key,
                                            long long key_word_stride,
                                            u64 first, u64 n, T* out) {
  constexpr int W = Real<T>::WORDS;
  const Key k = load_key(key, key_word_stride);
  for (u64 i = thread_rank(); i < n; i += thread_count()) {
    u32 w[W];
    load_words<R, W>(k, (first + i) * (u64)W, w);
    out[i] = Real<T>::unit(w);
  }
}

// Integers: element e uses words 2e and 2e + 1 (high word first), then the
// range map. `lo` and `hi` are device scalars (the primitive's inputs).
template <class R, class T>
__device__ __forceinline__ void rng_integer(const u32* key,
                                            long long key_word_stride,
                                            const T* lo, const T* hi,
                                            u64 first, u64 n, T* out) {
  const Key k = load_key(key, key_word_stride);
  const T lo_v = *lo, hi_v = *hi;
  for (u64 i = thread_rank(); i < n; i += thread_count()) {
    u32 w[2];
    load_words<R, 2>(k, (first + i) * 2ull, w);
    const u64 x = ((u64)w[0] << 32) | (u64)w[1];
    out[i] = Integer<T>::offset(lo_v, hi_v, x);
  }
}

// Pair draws, the shape of normal samples: a draw d is the 2W words
// 2W*d .. 2W*d + 2W - 1, read as two units (a, b) of the type. Scalar element
// e uses draw e / 2 and is the first of the pair when e is even and the second
// when odd. `F::apply(a, b, odd)` is the transform and is step 4's business
// (Box-Muller with the reference crate's own `log` and `sincospi`); this
// template only fixes which words a scalar reads. For complex normal, element
// i is scalars 2i and 2i + 1, i.e. draw i, so the same template serves it
// with `n = 2 * elements`.
template <class R, class T, class F>
__device__ __forceinline__ void pair_draws(const u32* key,
                                           long long key_word_stride,
                                           u64 first, u64 n, T* out) {
  constexpr int W = Real<T>::WORDS;
  const Key k = load_key(key, key_word_stride);
  for (u64 i = thread_rank(); i < n; i += thread_count()) {
    const u64 e = first + i;
    u32 w[2 * W];
    load_words<R, 2 * W>(k, (e / 2) * (u64)(2 * W), w);
    const T a = Real<T>::unit(w);
    const T b = Real<T>::unit(w + W);
    out[i] = F::apply(a, b, (int)(e & 1ull));
  }
}

// RngSplit: n keys. Key j is written at out[j * key_stride + c * word_stride]
// for words c = 0, 1: (2, 1) gives n consecutive pairs, (1, n) gives the
// column-major I32[n, 2] tensor.
template <class R>
__device__ __forceinline__ void rng_split(const u32* key,
                                          long long key_word_stride, u64 n,
                                          u32* out, long long key_stride,
                                          long long word_stride) {
  const Key k = load_key(key, key_word_stride);
  for (u64 j = thread_rank(); j < n; j += thread_count()) {
    const Key d = R::split_key(k, j);
    out[(long long)j * key_stride] = d.w0;
    out[(long long)j * key_stride + word_stride] = d.w1;
  }
}

// RngFoldIn: one derived key from the key and one 32-bit value. A scalar
// operation: the work is one block function, so one thread does it (any
// launch shape gives the same result; extra threads do nothing).
template <class R>
__device__ __forceinline__ void rng_fold_in(const u32* key,
                                            long long key_word_stride,
                                            const u32* data, u32* out) {
  if (thread_rank() == 0) {
    const Key d = R::fold_in_key(load_key(key, key_word_stride), *data);
    out[0] = d.w0;
    out[1] = d.w1;
  }
}

}  // namespace t4a_cbrng

#endif  // T4A_CBRNG_CUH_
