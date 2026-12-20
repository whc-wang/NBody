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
  int cnt[2] = {0, 0};
  float maxM[2] = {0.f, 0.f};
  for (int light = 0; light <= 1; light++) {
    sim::clear();
    sim::set_light_merge(light == 1);
    sim::set_rho(1.0f);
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
    cnt[light] = n; maxM[light] = mx;
    printf("开关%s: %d 步后 天体 %d (原 %d)  总质量 %.1f→%.1f  最大单体 %.1f  物理 %.1f ms (%.2f ms/步)\n",
           light ? " 开" : " 关", steps, n, N, m0, sum, mx, ms, ms / steps);
    if (gn != n || std::fabs(sum - m0) > m0 * 1e-3) { printf("  !! 质量不守恒 (FAIL)\n"); allOk = false; }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }
  // 区分力断言: 只查质量守恒在开关两种路径都天然通过，必须验证开关确实改变合并结果
  if (!(cnt[0] == N && cnt[1] > 0 && cnt[1] < cnt[0] * 8 / 10)) {
    printf("  !! 轻合并开关未显著减少天体数 off=%d on=%d (FAIL)\n", cnt[0], cnt[1]); allOk = false;
  }
  if (!(maxM[1] > maxM[0] * 5.0f)) {
    printf("  !! 轻合并开关未产生更大单体 offMax=%.3f onMax=%.3f (FAIL)\n", maxM[0], maxM[1]); allOk = false;
  }
  // 网格容量变化回归 (ρ 小→大: rmax 变小 → cell 变大? 不, cell∝rmax 变小 → cells 骤增;
  // 触发 d_head 扩容; 再切回小 cells 复用不释放; 全程不得 CUDA 越界/质量异常)
  {
    sim::clear();
    sim::set_light_merge(true);
    auto checkMass = [&](const char* tag) -> bool {
      int n = sim::count();
      std::vector<float> gx(n), gy(n), gvx(n), gvy(n), gm(n);
      int gn = sim::fetch_all(gx.data(), gy.data(), gvx.data(), gvy.data(), gm.data(), n);
      double sum = 0;
      for (int i = 0; i < gn; i++) sum += gm[i];
      bool ok = (gn == n) && std::fabs(sum - m0) < m0 * 1e-3;
      if (!ok) printf("  !! 网格容量切换 %s 失败 n=%d mass %.2f→%.2f (FAIL)\n", tag, n, m0, sum);
      return ok;
    };
    sim::set_rho(0.05f);
    sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), N);
    sim::step(1.f / 240.f, G, 0.06f);
    if (!checkMass("rho=0.05 init")) allOk = false;
    sim::set_rho(100.0f);                 // 半径缩小 -> cell 缩小 -> cells 跨数量级增长 -> 重新分配 d_head
    sim::step(1.f / 240.f, G, 0.06f);
    if (!checkMass("rho=100 grow")) allOk = false;
    sim::set_rho(0.05f);                  // 回到小网格 (复用已扩容缓冲)
    sim::step(1.f / 240.f, G, 0.06f);
    if (!checkMass("rho=0.05 reuse")) allOk = false;
    sim::set_rho(100.0f);                 // 再次同样大小 (capHead==cells 不重分配)
    sim::step(1.f / 240.f, G, 0.06f);
    if (!checkMass("rho=100 reuse")) allOk = false;
  }
  sim::shutdown();
  return allOk ? 0 : 1;
}
