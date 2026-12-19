// 长时演化基准 (main 引擎): 复刻 Qt 版每帧物理流程, 不含渲染/上传
// 用法: nbody_bench N frames [mode] [lightMerge]
//   mode: nebula(默认, 旋转气体盘总质量 280) | disk(零初速随机盘 m=0.4~2.0, 同 --bench) | heavy(重天体盘 m=5~25)
#include "sim.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

static uint64_t g_rng = 88172645463325252ull;
static double urand() {
  g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
  return (double)(g_rng >> 11) / 9007199254740992.0;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s N frames [nebula|disk|heavy] [lightMerge]\n", argv[0]); return 1; }
  int N = atoi(argv[1]);
  int frames = atoi(argv[2]);
  const char* mode = argc > 3 ? argv[3] : "nebula";
  int light = argc > 4 ? atoi(argv[4]) : 0;
  sim::init(N);
  sim::clear();
  sim::set_light_merge(light != 0);
  sim::set_rho(1.0f);

  std::vector<float> x(N), y(N), vx(N), vy(N), m(N);
  // 与 Qt 对齐: nebula 模式对应预设 3 (eps=0.06, bound=50);
  // disk 对应 --bench 默认 (Params.eps=0.03, bound=30); heavy 也用默认 eps=0.03。
  const float G = 0.01f;
  const float eps = (strcmp(mode, "nebula") == 0) ? 0.06f : 0.03f;
  const float bound = (strcmp(mode, "nebula") == 0) ? 50.f : 30.f;
  if (!strcmp(mode, "nebula")) {
    const float MTOT = 280.f;
    struct P3 { float r, a, m; };
    std::vector<P3> it(N);
    float raw = 0;
    for (auto& e : it) {
      e.a = (float)(urand() * 6.2831853);
      e.r = 0.25f + 0.65f * powf((float)urand(), 0.9f);
      e.m = 0.4f + 1.6f * powf((float)urand(), 2.f);
      raw += e.m;
    }
    float kk = MTOT / raw;
    std::vector<P3> sorted(it);
    std::sort(sorted.begin(), sorted.end(), [](const P3& a, const P3& b) { return a.r < b.r; });
    std::vector<float> stair(N);
    float cum = 0;
    for (int i = 0; i < N; i++) { stair[i] = cum + sorted[i].m * 0.5f; cum += sorted[i].m; }
    std::vector<float> mencOf(N);
    {
      std::vector<std::pair<const P3*, float>> pos(N);
      for (int i = 0; i < N; i++) pos[i] = {&it[i], 0.f};
      std::sort(pos.begin(), pos.end(), [](auto& a, auto& b) { return a.first->r < b.first->r; });
      const int SW = 5;
      for (int i = 0; i < N; i++) {
        float s = 0; int c = 0;
        for (int k = std::max(0, i - SW); k <= std::min(N - 1, i + SW); k++) { s += stair[k]; c++; }
        pos[i].second = s / c;
      }
      for (int i = 0; i < N; i++) mencOf[(size_t)(pos[i].first - it.data())] = pos[i].second;
    }
    for (int i = 0; i < N; i++) {
      const P3& e = it[i];
      float v = sqrtf(G * mencOf[i] * kk / e.r);
      float jit = 1.f + ((float)urand() - 0.5f) * 0.08f;
      float X = e.r * cosf(e.a), Y = e.r * sinf(e.a);
      x[i] = X; y[i] = Y;
      vx[i] = -Y / e.r * v * jit; vy[i] = X / e.r * v * jit;
      m[i] = e.m * kk;
    }
  } else if (!strcmp(mode, "disk")) {
    for (int i = 0; i < N; i++) {
      double a = urand() * 6.283185, rr = 0.25 + 0.65 * sqrt(urand());
      x[i] = (float)(rr * cos(a)); y[i] = (float)(rr * sin(a));
      vx[i] = 0; vy[i] = 0; m[i] = 0.4f + 1.6f * (float)urand();
    }
  } else {  // heavy
    for (int i = 0; i < N; i++) {
      double a = urand() * 6.283185, rr = 0.3 * sqrt(urand());
      x[i] = (float)(rr * cos(a)); y[i] = (float)(rr * sin(a));
      vx[i] = 0; vy[i] = 0; m[i] = 5.f + 20.f * (float)urand();
    }
  }
  sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), N);
  sim::zero_momentum();

  std::vector<float> fms;
  fms.reserve(frames);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  double simT = 0;
  auto wall0 = std::chrono::steady_clock::now();
  for (int f = 0; f < frames; f++) {
    cudaEventRecord(e0);
    float total = (1.0f / 60.f) * 1.0f;  // timeScale = 1
    int n0 = sim::count();
    if (getenv("NBDBG") && f < 8) fprintf(stderr, "frame %d start n=%d\n", f, n0);
    if (n0 > 0) {
      float disp = sim::speed_percentile(0.75f) * total;
      if (disp > 0.02f) total *= 0.02f / disp;
    }
    int rate = n0 > 1500 ? 120 : 240;
    int sub = std::min(n0 > 1500 ? 4 : 32, std::max(1, (int)lroundf(total * rate)));
    float d = total / sub;
    for (int s = 0; s < sub; s++) sim::step(d, G, eps);
    int nb = sim::count();
    sim::remove_outside(bound);
    if (getenv("NBDBG") && f < 8) fprintf(stderr, "frame %d after steps n=%d after remove n=%d sub=%d d=%.6f\n", f, nb, sim::count(), sub, d);
    simT += total;
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    fms.push_back(ms);
  }
  auto wall1 = std::chrono::steady_clock::now();
  double wallS = std::chrono::duration<double>(wall1 - wall0).count();
  std::vector<float> sorted(fms);
  std::sort(sorted.begin(), sorted.end());
  double sum = 0; for (float v : fms) sum += v;
  int late0 = (int)(fms.size() * 0.8);
  double late = 0; for (int i = late0; i < (int)fms.size(); i++) late += fms[i];
  late /= std::max(1, (int)fms.size() - late0);
  double p50 = sorted[sorted.size() / 2];
  double p95 = sorted[(int)(sorted.size() * 0.95)];
  int nend = sim::count();
  printf("BENCH N=%d mode=%s light=%d frames=%d simT=%.2fs wall=%.1fs n_end=%d | avg=%.2fms p50=%.2f p95=%.2f late20%%=%.2f ms/frame | eq_fps=%.1f\n",
         N, mode, light, frames, simT, wallS, nend, sum / frames, p50, p95, late, frames * 1000.0 / (sum));
  fprintf(stderr, "stages: per-frame avg %.2f ms\n", sum / frames);
  sim::shutdown();
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  return 0;
}
