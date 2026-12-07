// Measurement-only harness: the catalogue's elementwise.cu compiled with hipcc for gfx1150.
// Checks t4a_cuda_tiled_{unary,binary} bit-for-bit against t4a_cuda_strided_{unary,binary}
// and times strided vs tiled vs flat on transposed views.
#include "hipshim.h"
#include ELEMENTWISE_CU

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                   \
  do {                                                                             \
    hipError_t e_ = (x);                                                           \
    if (e_ != hipSuccess) {                                                        \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
      exit(1);                                                                     \
    }                                                                              \
  } while (0)

static size_t dsize(int dt) {
  switch (dt) {
    case T4A_CUDA_F32: return 4;
    case T4A_CUDA_F64: return 8;
    case T4A_CUDA_I32: return 4;
    case T4A_CUDA_I64: return 8;
    case T4A_CUDA_C32: return 8;
    case T4A_CUDA_C64: return 16;
  }
  return 0;
}
static int comps(int dt) { return (dt == T4A_CUDA_C32 || dt == T4A_CUDA_C64) ? 2 : 1; }
static bool is_float(int dt) { return dt != T4A_CUDA_I32 && dt != T4A_CUDA_I64; }
static const char* dname(int dt) {
  const char* n[] = {"f32", "f64", "i32", "i64", "c32", "c64", "bool"};
  return n[dt];
}

static t4a_cuda_layout make_layout(std::vector<long long> ext, std::vector<long long> str, long long off) {
  t4a_cuda_layout l;
  memset(&l, 0, sizeof(l));
  l.rank = (int)ext.size();
  l.offset = off;
  for (size_t i = 0; i < ext.size(); ++i) {
    l.extents[i] = ext[i];
    l.strides[i] = str[i];
  }
  return l;
}
static t4a_cuda_layout compact(std::vector<long long> ext) {
  std::vector<long long> s(ext.size());
  long long st = 1;
  for (size_t i = 0; i < ext.size(); ++i) { s[i] = st; st *= ext[i]; }
  return make_layout(ext, s, 0);
}
// A view whose axis `perm[k]` of the backing compact buffer carries logical axis k.
// backing extents: ext permuted. Optional reverse on axis `rev` and an offset pad.
static t4a_cuda_layout permuted(std::vector<long long> ext, std::vector<int> perm, long long pad,
                                int rev, long long* span) {
  size_t r = ext.size();
  std::vector<long long> bext(r), bstr(r);
  for (size_t k = 0; k < r; ++k) bext[perm[k]] = ext[k];
  long long st = 1;
  for (size_t i = 0; i < r; ++i) { bstr[i] = st; st *= bext[i]; }
  std::vector<long long> s(r);
  for (size_t k = 0; k < r; ++k) s[k] = bstr[perm[k]];
  long long off = pad;
  if (rev >= 0) { off += (ext[rev] - 1) * s[rev]; s[rev] = -s[rev]; }
  *span = st + pad;
  return make_layout(ext, s, off);
}
static long long numel(const t4a_cuda_layout& l) {
  long long n = 1;
  for (int i = 0; i < l.rank; ++i) n *= l.extents[i];
  return n;
}
static void choose_axes(const t4a_cuda_layout& out, std::vector<t4a_cuda_layout> ops, int* ax, int* ay) {
  // destination's unit-stride axis, then the unit-stride axis of the first staged operand
  *ax = 0;
  for (int a = 0; a < out.rank; ++a) if (llabs(out.strides[a]) == 1 && out.extents[a] > 1) { *ax = a; break; }
  *ay = -1;
  for (auto& l : ops) {
    long long s = l.strides[*ax];
    if (s < -1 || s > 1) {
      for (int a = 0; a < l.rank; ++a)
        if (a != *ax && llabs(l.strides[a]) == 1 && l.extents[a] > 1) { *ay = a; break; }
      if (*ay >= 0) break;
    }
  }
  if (*ay < 0) *ay = (*ax == 0) ? 1 : 0;
}
static int staged_count(std::vector<t4a_cuda_layout> ops, int ax) {
  int n = 0;
  for (auto& l : ops) { long long s = l.strides[ax]; if (s < -1 || s > 1) ++n; }
  return n;
}
static unsigned tiled_grid(const t4a_cuda_layout& out, int ax, int ay) {
  long long n = numel(out);
  long long ex = out.extents[ax], ey = out.extents[ay];
  long long tiles = ((ex + 31) / 32) * ((ey + 31) / 32) * (n / (ex * ey));
  return (unsigned)std::min<long long>(tiles, 0x7fffffffLL);
}

static void fill_random(std::vector<unsigned char>& host, int dt, std::mt19937_64& rng, bool positive) {
  size_t n = host.size() / dsize(dt);
  std::uniform_real_distribution<double> u(positive ? 0.05 : -3.0, 3.0);
  std::uniform_int_distribution<long long> ui(-1000, 1000);
  for (size_t i = 0; i < n; ++i) {
    switch (dt) {
      case T4A_CUDA_F32: ((float*)host.data())[i] = (float)u(rng); break;
      case T4A_CUDA_F64: ((double*)host.data())[i] = u(rng); break;
      case T4A_CUDA_I32: { long long v = ui(rng); if (!positive || v != 0) {} ((int*)host.data())[i] = (int)(v == 0 ? 7 : v); break; }
      case T4A_CUDA_I64: { long long v = ui(rng); ((long long*)host.data())[i] = v == 0 ? 7 : v; break; }
      case T4A_CUDA_C32: ((float*)host.data())[2 * i] = (float)u(rng); ((float*)host.data())[2 * i + 1] = (float)u(rng); break;
      case T4A_CUDA_C64: ((double*)host.data())[2 * i] = u(rng); ((double*)host.data())[2 * i + 1] = u(rng); break;
    }
  }
  // sprinkle special values into float buffers
  if (is_float(dt) && n > 16) {
    for (int k = 0; k < 8; ++k) {
      size_t i = rng() % n;
      double specials[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1e-310, 1e308, -1e-30};
      double v = specials[k];
      if (dt == T4A_CUDA_F32) ((float*)host.data())[i] = (float)v;
      if (dt == T4A_CUDA_F64) ((double*)host.data())[i] = v;
      if (dt == T4A_CUDA_C32) ((float*)host.data())[2 * i + (k & 1)] = (float)v;
      if (dt == T4A_CUDA_C64) ((double*)host.data())[2 * i + (k & 1)] = v;
    }
  }
}

// Compare two output buffers element by element; NaN components compare equal to NaN.
static long long compare(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b, int dt) {
  long long bad = 0;
  size_t cs = dsize(dt) / comps(dt);
  size_t nc = a.size() / cs;
  for (size_t i = 0; i < nc; ++i) {
    if (memcmp(&a[i * cs], &b[i * cs], cs) == 0) continue;
    if (is_float(dt)) {
      bool na, nb;
      if (cs == 4) { float x, y; memcpy(&x, &a[i * cs], 4); memcpy(&y, &b[i * cs], 4); na = std::isnan(x); nb = std::isnan(y); }
      else { double x, y; memcpy(&x, &a[i * cs], 8); memcpy(&y, &b[i * cs], 8); na = std::isnan(x); nb = std::isnan(y); }
      if (na && nb) continue;
    }
    ++bad;
  }
  return bad;
}

struct Case {
  std::string name;
  std::vector<long long> ext;
  std::vector<int> perm_a;  // permutation of operand a
  long long pad_a;
  int rev_a;
  int kind_b;  // 0 compact, 1 same permutation as a, 2 broadcast along axis 0 (stride 0), 3 other permutation
  std::vector<int> perm_b;
  bool out_padded;  // destination with an offset (still compact strides)
};

static bool unary_accepts(int op, int dst, int src) {
  bool real = src == T4A_CUDA_F32 || src == T4A_CUDA_F64;
  bool integer = src == T4A_CUDA_I32 || src == T4A_CUDA_I64;
  bool complex = src == T4A_CUDA_C32 || src == T4A_CUDA_C64;
  if (dst != src) return complex && op == T4A_CUDA_UNARY_ABS && dsize(dst) * 2 == dsize(src);
  if (real) return op <= T4A_CUDA_UNARY_SIGN;
  if (integer) return op == T4A_CUDA_UNARY_NEG || op == T4A_CUDA_UNARY_ABS || op == T4A_CUDA_UNARY_SIGN;
  if (complex) return op != T4A_CUDA_UNARY_ABS && op != T4A_CUDA_UNARY_ERF;
  return false;
}
static bool binary_accepts(int op, int dt) {
  bool real = dt == T4A_CUDA_F32 || dt == T4A_CUDA_F64;
  bool integer = dt == T4A_CUDA_I32 || dt == T4A_CUDA_I64;
  bool complex = dt == T4A_CUDA_C32 || dt == T4A_CUDA_C64;
  switch (op) {
    case 0: case 1: case 2: return true;
    case 3: return real || complex;
    case 4: case 5: return real || integer;
    case 6: case 7: return real;
    default: return integer;
  }
}

static int run_correctness() {
  std::mt19937_64 rng(2973);
  std::vector<Case> cases = {
      {"t2d_1024", {1024, 1024}, {1, 0}, 0, -1, 1, {}, false},
      {"t2d_odd_37x53_pad", {37, 53}, {1, 0}, 5, -1, 0, {}, true},
      {"t2d_odd_rev", {65, 33}, {1, 0}, 3, 1, 2, {}, false},
      {"t2d_rev_fast", {70, 41}, {1, 0}, 0, 0, 3, {1, 0}, false},
      {"p3d_210", {19, 23, 29}, {2, 1, 0}, 2, -1, 1, {}, false},
      {"p3d_102_batch", {33, 34, 5}, {1, 0, 2}, 0, -1, 3, {0, 2, 1}, true},
      {"p4d", {7, 40, 3, 36}, {3, 0, 2, 1}, 1, 2, 0, {}, false},
      {"tall_2x3000", {2, 3000}, {1, 0}, 0, -1, 1, {}, false},
      {"wide_3000x3", {3000, 3}, {1, 0}, 0, -1, 0, {}, false},
  };
  int dts[] = {T4A_CUDA_F32, T4A_CUDA_F64, T4A_CUDA_I32, T4A_CUDA_I64, T4A_CUDA_C32, T4A_CUDA_C64};
  long long checked = 0, failures = 0;
  unsigned int* err;
  CHECK(hipMalloc(&err, 8));
  for (auto& c : cases) {
    long long span_a, span_b;
    t4a_cuda_layout la = permuted(c.ext, c.perm_a, c.pad_a, c.rev_a, &span_a);
    t4a_cuda_layout lb;
    if (c.kind_b == 0) { lb = compact(c.ext); span_b = numel(lb); }
    else if (c.kind_b == 1) { lb = la; span_b = span_a; }
    else if (c.kind_b == 2) { lb = compact(c.ext); lb.strides[0] = 0; long long s = 1; for (int i = 1; i < lb.rank; ++i) { lb.strides[i] = s; s *= c.ext[i]; } span_b = s; }
    else { lb = permuted(c.ext, c.perm_b, 0, -1, &span_b); }
    t4a_cuda_layout lo = compact(c.ext);
    long long out_pad = c.out_padded ? 11 : 0;
    lo.offset = out_pad;
    long long n = numel(lo);
    long long out_span = n + out_pad;
    for (int dt : dts) {
      for (int dst_dt : {dt, dt == T4A_CUDA_C32 ? T4A_CUDA_F32 : dt == T4A_CUDA_C64 ? T4A_CUDA_F64 : -1}) {
        if (dst_dt < 0) continue;
        std::vector<unsigned char> ha(span_a * dsize(dt)), hb(span_b * dsize(dt));
        fill_random(ha, dt, rng, false);
        fill_random(hb, dt, rng, true);
        void *da, *db, *o1, *o2;
        CHECK(hipMalloc(&da, ha.size()));
        CHECK(hipMalloc(&db, hb.size()));
        size_t obytes = out_span * std::max(dsize(dst_dt), dsize(dt));
        CHECK(hipMalloc(&o1, obytes));
        CHECK(hipMalloc(&o2, obytes));
        CHECK(hipMemcpy(da, ha.data(), ha.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(db, hb.data(), hb.size(), hipMemcpyHostToDevice));
        // unary
        for (int op = 0; op <= 13; ++op) {
          if (!unary_accepts(op, dst_dt, dt)) continue;
          CHECK(hipMemset(o1, 0xA5, obytes));
          CHECK(hipMemset(o2, 0xA5, obytes));
          unsigned flat_grid = (unsigned)((n + 255) / 256);
          hipLaunchKernelGGL(t4a_cuda_strided_unary, dim3(flat_grid), dim3(256), 0, 0, o1, da, lo, la, dst_dt, dt, op, n);
          int ax, ay;
          choose_axes(lo, {la}, &ax, &ay);
          size_t shm = staged_count({la}, ax) * 32 * 33 * dsize(dt);
          hipLaunchKernelGGL(t4a_cuda_tiled_unary, dim3(tiled_grid(lo, ax, ay)), dim3(32, 8), shm, 0, o2, da, lo, la, dst_dt, dt, op, ax, ay);
          CHECK(hipDeviceSynchronize());
          std::vector<unsigned char> r1(out_span * dsize(dst_dt)), r2(r1.size());
          CHECK(hipMemcpy(r1.data(), o1, r1.size(), hipMemcpyDeviceToHost));
          CHECK(hipMemcpy(r2.data(), o2, r2.size(), hipMemcpyDeviceToHost));
          long long bad = compare(r1, r2, dst_dt);
          ++checked;
          if (bad) { ++failures; printf("FAIL unary %s op %d %s->%s: %lld\n", c.name.c_str(), op, dname(dt), dname(dst_dt), bad); }
        }
        if (dst_dt == dt) {
          for (int op = 0; op <= 10; ++op) {
            if (!binary_accepts(op, dt)) continue;
            for (int swap = 0; swap < 2; ++swap) {
              const t4a_cuda_layout& L = swap ? lb : la;
              const t4a_cuda_layout& R = swap ? la : lb;
              void* pl = swap ? db : da;
              void* pr = swap ? da : db;
              CHECK(hipMemset(o1, 0xA5, obytes));
              CHECK(hipMemset(o2, 0xA5, obytes));
              CHECK(hipMemset(err, 0, 8));
              unsigned flat_grid = (unsigned)((n + 255) / 256);
              hipLaunchKernelGGL(t4a_cuda_strided_binary, dim3(flat_grid), dim3(256), 0, 0, o1, pl, pr, lo, L, R, dt, op, n, err);
              unsigned int e1 = 0, e2 = 0;
              CHECK(hipMemcpy(&e1, err, 4, hipMemcpyDeviceToHost));
              CHECK(hipMemset(err, 0, 8));
              int ax, ay;
              choose_axes(lo, {L, R}, &ax, &ay);
              size_t shm = staged_count({L, R}, ax) * 32 * 33 * dsize(dt);
              hipLaunchKernelGGL(t4a_cuda_tiled_binary, dim3(tiled_grid(lo, ax, ay)), dim3(32, 8), shm, 0, o2, pl, pr, lo, L, R, dt, op, ax, ay, err);
              CHECK(hipDeviceSynchronize());
              CHECK(hipMemcpy(&e2, err, 4, hipMemcpyDeviceToHost));
              std::vector<unsigned char> r1(out_span * dsize(dt)), r2(r1.size());
              CHECK(hipMemcpy(r1.data(), o1, r1.size(), hipMemcpyDeviceToHost));
              CHECK(hipMemcpy(r2.data(), o2, r2.size(), hipMemcpyDeviceToHost));
              long long bad = compare(r1, r2, dt);
              ++checked;
              if (bad || e1 != e2) { ++failures; printf("FAIL binary %s op %d %s swap %d: %lld (err %u vs %u)\n", c.name.c_str(), op, dname(dt), swap, bad, e1, e2); }
            }
          }
        }
        CHECK(hipFree(da)); CHECK(hipFree(db)); CHECK(hipFree(o1)); CHECK(hipFree(o2));
      }
    }
    printf("case %s done (checked %lld, failures %lld)\n", c.name.c_str(), checked, failures);
    fflush(stdout);
  }
  printf("CORRECTNESS: %lld launches compared, %lld mismatching\n", checked, failures);
  return failures ? 1 : 0;
}

template <typename Launch>
static double time_us(Launch launch, int inner = 50, int reps = 21) {
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a));
  CHECK(hipEventCreate(&b));
  for (int i = 0; i < 20; ++i) launch();
  CHECK(hipDeviceSynchronize());
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    CHECK(hipEventRecord(a));
    for (int i = 0; i < inner; ++i) launch();
    CHECK(hipEventRecord(b));
    CHECK(hipEventSynchronize(b));
    float ms;
    CHECK(hipEventElapsedTime(&ms, a, b));
    t.push_back(ms * 1000.0 / inner);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

static bool g_quick = false;
static void run_bench(const char* csv) {
  FILE* f = fopen(csv, "w");
  fprintf(f, "shape,dtype,family,op,flat_us,strided_us,tiled_us,strided_over_tiled,tiled_over_flat\n");
  struct B { const char* name; std::vector<long long> ext; std::vector<int> perm; };
  std::vector<B> shapes = {{"1024x1024_T", {1024, 1024}, {1, 0}},
                           {"2048x2048_T", {2048, 2048}, {1, 0}},
                           {"64x128x128_p210", {64, 128, 128}, {2, 1, 0}}};
  for (auto& s : shapes) {
    for (int dt : {T4A_CUDA_F64, T4A_CUDA_F32}) {
      if (g_quick && dt != (getenv("QUICK_F32") ? T4A_CUDA_F32 : T4A_CUDA_F64)) continue;
      long long span;
      t4a_cuda_layout la = permuted(s.ext, s.perm, 0, -1, &span);
      t4a_cuda_layout lo = compact(s.ext);
      long long n = numel(lo);
      void *da, *db, *dout;
      CHECK(hipMalloc(&da, n * dsize(dt)));
      CHECK(hipMalloc(&db, n * dsize(dt)));
      CHECK(hipMalloc(&dout, n * dsize(dt)));
      std::mt19937_64 rng(1);
      std::vector<unsigned char> h(n * dsize(dt));
      fill_random(h, dt, rng, true);
      CHECK(hipMemcpy(da, h.data(), h.size(), hipMemcpyHostToDevice));
      CHECK(hipMemcpy(db, h.data(), h.size(), hipMemcpyHostToDevice));
      int ax, ay;
      choose_axes(lo, {la}, &ax, &ay);
      unsigned tg = tiled_grid(lo, ax, ay);
      unsigned fg = (unsigned)((n + 255) / 256);
      struct U { const char* name; int op; };
      for (U u : {U{"neg", T4A_CUDA_UNARY_NEG}, U{"exp", T4A_CUDA_UNARY_EXP}, U{"log", T4A_CUDA_UNARY_LOG}, U{"sin", T4A_CUDA_UNARY_SIN}, U{"sqrt", T4A_CUDA_UNARY_SQRT}}) {
        if (g_quick && u.op != T4A_CUDA_UNARY_NEG) continue;
        size_t shm = 1 * 32 * 33 * dsize(dt);
        double flat = time_us([&] { hipLaunchKernelGGL(t4a_cuda_unary, dim3(fg), dim3(256), 0, 0, dout, da, dt, dt, u.op, n); });
        double str = time_us([&] { hipLaunchKernelGGL(t4a_cuda_strided_unary, dim3(fg), dim3(256), 0, 0, dout, da, lo, la, dt, dt, u.op, n); });
        double til = time_us([&] { hipLaunchKernelGGL(t4a_cuda_tiled_unary, dim3(tg), dim3(32, 8), shm, 0, dout, da, lo, la, dt, dt, u.op, ax, ay); });
        fprintf(f, "%s,%s,unary,%s,%.3f,%.3f,%.3f,%.2f,%.2f\n", s.name, dname(dt), u.name, flat, str, til, str / til, til / flat);
        printf("%s %s unary %s: flat %.2f us, strided %.2f us, tiled %.2f us (strided/tiled %.2fx)\n", s.name, dname(dt), u.name, flat, str, til, str / til);
        fflush(stdout); fflush(f);
      }
      struct Bo { const char* name; int op; int flat_binop; };
      for (Bo bo : {Bo{"add", 0, -1}, Bo{"mul", 2, -1}, Bo{"div", 3, -1}, Bo{"max", 4, 0}, Bo{"rem", 7, 0}}) {
        if (g_quick && bo.op != 0) continue;
        size_t shm = 2 * 32 * 33 * dsize(dt);
        double flat = time_us([&] { hipLaunchKernelGGL(t4a_cuda_strided_binary, dim3(fg), dim3(256), 0, 0, dout, da, db, lo, lo, lo, dt, bo.op, n, (unsigned*)nullptr); });
        double str = time_us([&] { hipLaunchKernelGGL(t4a_cuda_strided_binary, dim3(fg), dim3(256), 0, 0, dout, da, db, lo, la, la, dt, bo.op, n, (unsigned*)nullptr); });
        double til = time_us([&] { hipLaunchKernelGGL(t4a_cuda_tiled_binary, dim3(tg), dim3(32, 8), shm, 0, dout, da, db, lo, la, la, dt, bo.op, ax, ay, (unsigned*)nullptr); });
        fprintf(f, "%s,%s,binary,%s,%.3f,%.3f,%.3f,%.2f,%.2f\n", s.name, dname(dt), bo.name, flat, str, til, str / til, til / flat);
        printf("%s %s binary %s: compact-strided %.2f us, strided %.2f us, tiled %.2f us (strided/tiled %.2fx)\n", s.name, dname(dt), bo.name, flat, str, til, str / til);
        fflush(stdout); fflush(f);
      }
      CHECK(hipFree(da)); CHECK(hipFree(db)); CHECK(hipFree(dout));
    }
  }
  fclose(f);
}

int main(int argc, char** argv) {
  hipDeviceProp_t p;
  CHECK(hipGetDeviceProperties(&p, 0));
  printf("device: %s (%s), warpSize %d\n", p.name, p.gcnArchName, p.warpSize);
  std::string mode = argc > 1 ? argv[1] : "all";
  int rc = 0;
  if (mode == "all" || mode == "check") rc = run_correctness();
  if (mode == "quick") { g_quick = true; run_bench(argc > 2 ? argv[2] : "quick.csv"); }
  if (mode == "all" || mode == "bench") run_bench(argc > 2 ? argv[2] : "bench.csv");
  return rc;
}
