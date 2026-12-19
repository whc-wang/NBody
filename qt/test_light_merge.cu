// 轻粒子合并开关: 真实星云式旋转盘 (带切向速度) 的长期行为 + 代价
#include "sim.h"
#include <cstdio>
#include <cmath>
#include <vector>

static unsigned rng = 777u;
static float urand() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (float)(rng & 0xFFFFFF) / 16777216.f; }

int main() {
  sim::init(1 << 21);
  const int N = 6000;
  const float G = 0.01f, MTOT = 280.f;

  // 与 main.cpp 星云预设一致: 半径 0.25~0.9, 质量 ∝ 1/N, 圆轨道速度
  std::vector<float> x(N), y(N), vx(N), vy(N), m(N);
  {
    std::vector<float> rr(N), mm(N);
    float raw = 0;
    for (int i = 0; i < N; i++) {
      rr[i] = 0.25f + 0.65f * powf(urand(), 0.9f);
      mm[i] = 0.4f + 1.6f * powf(urand(), 2.f);
      raw += mm[i];
    }
    float kk = MTOT / raw;
    for (int i = 0; i < N; i++) {
      float a = urand() * 6.283185f;
      float Menc = MTOT * std::min(1.f, rr[i] / 0.9f) * 0.9f;
      float v = sqrtf(G * Menc / rr[i]);
      x[i] = rr[i] * cosf(a); y[i] = rr[i] * sinf(a);
      vx[i] = -sinf(a) * v;   vy[i] = cosf(a) * v;
      m[i] = mm[i] * kk;
    }
  }
  double m0 = 0; for (int i = 0; i < N; i++) m0 += m[i];

  bool allOk = true;
  for (int light = 0; light <= 1; light++) {
    sim::clear();
    sim::set_light_merge(light == 1);
    sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), N);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    int steps = 600;                       // 约 2.5 秒 @240Hz
    for (int s = 0; s < steps; s++) sim::step(1.f / 240.f, G, 0.06f);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    int n = sim::count();
    std::vector<float> gx(n), gy(n), gvx(n), gvy(n), gm(n);
    int gn = sim::fetch_all(gx.data(), gy.data(), gvx.data(), gvy.data(), gm.data(), n);
    double sum = 0; float mx = 0;
    for (int i = 0; i < gn; i++) { sum += gm[i]; mx = std::max(mx, gm[i]); }
    printf("开关%s: %d 步后 天体 %d (原 %d)  总质量 %.1f→%.1f  最大单体 %.1f  物理 %.1f ms (%.2f ms/步)\n",
           light ? " 开" : " 关", steps, n, N, m0, sum, mx, ms, ms / steps);
    if (std::fabs(sum - m0) > m0 * 1e-3) { printf("  !! 质量不守恒 (FAIL)\n"); allOk = false; }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }
  sim::shutdown();
  return allOk ? 0 : 1;
}
