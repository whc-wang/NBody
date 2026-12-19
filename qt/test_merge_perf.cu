// 合并内核性能: 不同 N 下 merge_once 的耗时 (含 claim/resolve/gather 三趟)
#include "sim.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

static unsigned rng = 12345u;
static int g_fail = 0;
static float urand() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (float)(rng & 0xFFFFFF) / 16777216.f; }

int main(int argc, char** argv) {
  sim::init(1 << 21);
  // 场景对应真实预设的重天体规模: 双星2 / 八字3 / 星团120 / 星云0 (全轻粒子)
  // 另加合成的大规模重天体场景, 用来看 O(N²) 的实际上界
  struct Scen { const char* name; int n; float mlo, mhi; float rad; bool light; };
  std::vector<Scen> scens = {
    {"星团 (120 重)",        120,   2.f,  20.f, 0.9f, false},
    {"星云 6k 轻(开关关)",   6000,  0.3f, 1.2f, 0.9f, false},
    {"星云 6k 轻(开关开)",   6000,  0.3f, 1.2f, 0.9f, true},
    {"星云 50k 轻(开关开)", 50000, 0.3f, 1.2f, 0.9f, true},
    {"星云 200k 轻(开关开)",200000,0.3f, 1.2f, 0.9f, true},
    {"撒团 2k 轻(开关开)",   2000,  0.3f, 1.2f, 0.4f, true},
    {"合成 1k 重",          1000,   5.f,  25.f, 0.3f, false},
    {"合成 20k 重 (最坏)",  20000,  5.f,  25.f, 0.3f, false},
  };
  if (argc > 1) {   // 覆盖: 只跑指定的 N
    int n = atoi(argv[1]);
    scens = {{"自定义 N", n, 5.f, 25.f, 0.3f}};
  }

  printf("%-22s %-8s %-12s %s\n", "场景", "重天体", "merge(ms)", "说明");
  for (auto& s : scens) {
    sim::clear();
    sim::set_light_merge(s.light);
    std::vector<float> x(s.n), y(s.n), vx(s.n), vy(s.n), m(s.n);
    for (int i = 0; i < s.n; i++) {
      float a = urand() * 6.283185f, r = s.rad * sqrtf(urand());
      x[i] = r * cosf(a); y[i] = r * sinf(a);
      vx[i] = 0; vy[i] = 0;
      m[i] = s.mlo + (s.mhi - s.mlo) * urand();
    }
    sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), s.n);
    int heavy = 0; for (int i = 0; i < s.n; i++) if (m[i] >= 2.0f) heavy++;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int REP = 20;
    float tot = 0;
    int after = s.n;
    for (int r = 0; r < REP; r++) {
      sim::clear();
      sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), s.n);
      cudaEventRecord(e0);
      sim::merge_once();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
      tot += ms;
      if (r == REP - 1) after = sim::count();
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    printf("%-22s %-8d %-12.4f %d → %d\n", s.name, heavy, tot / REP, s.n, after);
    // 正确性断言: 合并后数量在 (0,n] 且总质量守恒; 失败返回非零
    int cnt = sim::count();
    double min0 = 0, min1 = 0;
    for (int i = 0; i < s.n; i++) min0 += m[i];
    if (cnt <= 0 || cnt > s.n) { fprintf(stderr, "PERF FAIL: count %d after %d for %s\n", cnt, s.n, s.name); g_fail++; continue; }
    std::vector<float> fx(cnt), fy(cnt), fvx(cnt), fvy(cnt), fm(cnt);
    int got = sim::fetch_all(fx.data(), fy.data(), fvx.data(), fvy.data(), fm.data(), cnt);
    for (int i = 0; i < got; i++) min1 += fm[i];
    if (got != cnt || fabs(min1 - min0) > 1e-3 * std::max(1.0, min0)) {
      fprintf(stderr, "PERF FAIL: mass %.6f -> %.6f for %s\n", min0, min1, s.name); g_fail++;
    }
  }
  sim::shutdown();
  return g_fail ? 1 : 0;
}