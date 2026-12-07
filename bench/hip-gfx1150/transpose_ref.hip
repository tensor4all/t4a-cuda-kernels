// Reference: the catalogue's t4a_cuda_tiled_transpose (copy) on gfx1150.
#include "hipshim.h"
#include MOVEMENT_CU
#include <algorithm>
#include <cstdio>
#include <vector>
template <typename L> static double time_us(L launch) {
  hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
  for (int i = 0; i < 20; ++i) launch();
  hipDeviceSynchronize();
  std::vector<double> t;
  for (int r = 0; r < 21; ++r) { hipEventRecord(a); for (int i = 0; i < 50; ++i) launch(); hipEventRecord(b); hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms, a, b); t.push_back(ms * 1000.0 / 50); }
  std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
int main() {
  for (long long n : {1024LL, 2048LL}) {
    for (int dt : {T4A_CUDA_F64, T4A_CUDA_F32}) {
      size_t es = dt == T4A_CUDA_F64 ? 8 : 4;
      void *s, *d; hipMalloc(&s, n * n * es); hipMalloc(&d, n * n * es); hipMemset(s, 0, n * n * es);
      int cfgs[][4] = {{16, 8, 1, 1}, {32, 8, 1, 1}, {32, 8, 1, 2}};
      for (auto& c : cfgs) {
        t4a_cuda_transpose_config cfg{c[0], c[1], c[2], c[3]};
        unsigned g = (unsigned)((n + c[0] - 1) / c[0]);
        size_t shm = c[0] * (c[0] + c[2]) * es;
        double us = time_us([&] { hipLaunchKernelGGL(t4a_cuda_tiled_transpose, dim3(g, g, 1), dim3(c[0] / c[3], c[1]), shm, 0, d, s, dt, 0LL, n * n, n, n, cfg); });
        printf("%lldx%lld,%s,tiled_transpose_%dx%d_pad%d_w%d,%.3f\n", n, n, dt == T4A_CUDA_F64 ? "f64" : "f32", c[0], c[1], c[2], c[3], us);
        fflush(stdout);
      }
      hipFree(s); hipFree(d);
    }
  }
}
