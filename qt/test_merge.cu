// 碰撞合并数值核对: GPU 实现 vs CPU 双精度参考解
// 独立编译: nvcc -O2 -arch=sm_86 test_merge.cu sim.cu -o test_merge
#include "sim.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

static const float R0 = 0.0032f, RMIN = 1e-6f, LIGHT = 2.0f;   // RMIN 与 sim.cu BODY_RMIN 保持一致
static float radius(float m, float rho = 1.f) { return fmaxf(R0 * cbrtf(m / rho), RMIN); }

// CPU 参考: 两趟方案 (claim 建链 → resolve 压平 → 按根聚合)
struct B { double x, y, vx, vy, m; };

static std::vector<B> cpu_merge(std::vector<B> b, bool lightMerge, float rho = 1.f) {
  int n = (int)b.size();
  std::vector<int> owner(n, -1);
  std::vector<char> alive(n, 1);
  for (int i = 0; i < n; i++) {
    if (!lightMerge && b[i].m < LIGHT) continue;
    float ri = radius((float)b[i].m, rho);
    for (int j = i + 1; j < n; j++) {
      if (!lightMerge && b[j].m < LIGHT) continue;
      double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y;
      double rr = (double)ri + radius((float)b[j].m, rho);
      if (dx * dx + dy * dy >= rr * rr) continue;
      if (!alive[j]) continue;
      alive[j] = 0; owner[j] = i;
    }
  }
  auto root = [&](int i) { int r = i; while (owner[r] >= 0) r = owner[r]; return r; };
  std::vector<B> out;
  for (int i = 0; i < n; i++) {
    if (root(i) != i) continue;
    B a = b[i];
    for (int j = 0; j < n; j++) {
      if (j == i || root(j) != i) continue;
      double mm = a.m + b[j].m;
      a.x = (a.x * a.m + b[j].x * b[j].m) / mm;
      a.y = (a.y * a.m + b[j].y * b[j].m) / mm;
      a.vx = (a.vx * a.m + b[j].vx * b[j].m) / mm;
      a.vy = (a.vy * a.m + b[j].vy * b[j].m) / mm;
      a.m = (float)mm;
    }
    out.push_back(a);
  }
  return out;
}

struct Case { const char* name; std::vector<B> bodies; bool lightMerge = false; float rho = 1.f; };

int main() {
  sim::init(1 << 20);
  int fails = 0;

  std::vector<Case> cases = {
    {"两体接触(应合并)", {{0,0,0,1,150},{0.02,0,0,-1,150}}},
    {"两体分离(不合并)", {{0,0,0,1,150},{0.05,0,0,-1,150}}},
    {"轻粒子(默认不合并)", {{0,0,0,0,1.0},{0.001,0,0,0,1.0}}, false},
    {"轻粒子(开关开→合并)", {{0,0,0,0,1.0},{0.001,0,0,0,1.0}}, true},
    {"轻粒子(开关开但分离)", {{0,0,0,0,1.0},{0.05,0,0,0,1.0}}, true},
    {"动量守恒",         {{0,0,1,0,100},{0.01,0,-1,0,300}}},
    {"三体质量守恒",     {{0,0,0,0,100},{0.01,0,0,0,250},{0.02,0,0,0,75}}},
    {"链式合并",         {{0,0,0,0,100},{0.02,0,0,0,100},{0.04,0,0,0,100}}},
    // 半径下限本身: 需极小质量 (m≲3e-14) 才触发 1e-6 下限, 且需打开轻粒子开关
    {"下限触发(合并)",   {{0,0,0,0,1e-14f},{1.5e-6f,0,0,0,1e-14f}}, true},
    {"下限触发(不合并)", {{0,0,0,0,1e-14f},{3e-6f,0,0,0,1e-14f}}, true},
    // 小质量近距 (自然半径 0.00254 远大于下限, 应合并)
    {"小质量近距(合并)", {{0,0,0,0,0.5},{0.005,0,0,0,0.5}}},
    {"二维斜向接触",     {{0,0,0.5,-0.3,200},{0.02,0.01,-0.2,0.4,80}}},
    {"开关开: 链式轻粒子", {{0,0,0,0,1.0},{0.011,0,0,0,1.0},{0.022,0,0,0,1.0}}, true},
    // 密度: ρ=1 必须与原版一致; 距离取在 ρ=1 与 ρ=8 的阈值之间, 才能区分
    {"密度ρ=1(=原版,合并)", {{0,0,0,0,1000},{0.05,0,0,0,1000}}, true, 1.f},
    {"密度ρ=8(密实→分离)",  {{0,0,0,0,1000},{0.05,0,0,0,1000}}, true, 8.f},
    {"密度ρ=0.1(蓬松→合并)", {{0,0,0,0,1000},{0.05,0,0,0,1000}}, true, 0.1f},
    // 重×轻耦合: 原版 claim 不分轻重, 轻粒子可被重天体吞并 (质量上界内)
    {"重吞轻(开关开)",       {{0,0,0,0,150},{0.02,0,0,0,1.0}}, true},
    {"重吞轻(开关开,分离)",  {{0,0,0,0,150},{0.5,0,0,0,1.0}}, true},
    {"重吞轻(开关关→不吞)",  {{0,0,0,0,150},{0.02,0,0,0,1.0}}, false},
    // 链式轻重混合: 重 A 吞轻 B, 轻 B 又(按原下标序)被轻 C 吞 → 全归 A
    {"重轻链式(开关开)",     {{0,0,0,0,150},{0.02,0,0,0,1.0},{0.03,0,0,0,1.0}}, true},
  };

  for (auto& c : cases) {
    std::vector<float> x(c.bodies.size()), y(c.bodies.size()),
                       vx(c.bodies.size()), vy(c.bodies.size()), m(c.bodies.size());
    for (size_t i = 0; i < c.bodies.size(); i++) {
      x[i] = c.bodies[i].x; y[i] = c.bodies[i].y;
      vx[i] = c.bodies[i].vx; vy[i] = c.bodies[i].vy; m[i] = c.bodies[i].m;
    }
    sim::clear();
    sim::set_light_merge(c.lightMerge);
    sim::set_rho(c.rho);
    sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), (int)x.size());
    int n0 = sim::count();
    sim::merge_once();
    int n1 = sim::count();

    std::vector<float> gx(n1), gy(n1), gvx(n1), gvy(n1), gm(n1);
    int gn = sim::fetch_all(gx.data(), gy.data(), gvx.data(), gvy.data(), gm.data(), n1);
    if (gn != n1) { printf("fetch_all 数量不符: %d != %d\n", gn, n1); fails++; continue; }

    auto ref = cpu_merge(c.bodies, c.lightMerge, c.rho);
    double mt_in = 0, mt_out = 0;
    for (auto& b : c.bodies) mt_in += b.m;
    for (auto& b : ref) mt_out += b.m;
    double mg = 0; for (int i = 0; i < gn; i++) mg += gm[i];

    bool ok_n = (n1 == (int)ref.size());
    bool ok_m = std::fabs(mg - mt_in) < 1e-3;          // 总质量守恒
    bool ok_ref = (std::fabs(mg - mt_out) < 1e-3);     // 与参考解一致
    // 动量守恒 (合并动量按质量加权, 总动量应保持)
    double pi_x = 0, pi_y = 0, pf_x = 0, pf_y = 0;
    for (auto& b : c.bodies) { pi_x += (double)b.m * b.vx; pi_y += (double)b.m * b.vy; }
    for (int i = 0; i < gn; i++) { pf_x += (double)gm[i] * gvx[i]; pf_y += (double)gm[i] * gvy[i]; }
    double pmom = std::max(1.0, std::hypot(pi_x, pi_y));
    bool ok_mom = std::hypot(pf_x - pi_x, pf_y - pi_y) <= 1e-3 * pmom;
    // 逐体对照 (排序后比较 质量/位置/速度 全部字段, 不只是质量)
    struct Rec { float x, y, vx, vy, m; };
    std::vector<Rec> ga(gn), rb(ref.size());
    for (int i = 0; i < gn; i++) ga[i] = {gx[i], gy[i], gvx[i], gvy[i], gm[i]};
    for (size_t i = 0; i < ref.size(); i++)
      rb[i] = {(float)ref[i].x, (float)ref[i].y, (float)ref[i].vx, (float)ref[i].vy, (float)ref[i].m};
    auto cmpRec = [](const Rec& a, const Rec& b) {
      if (a.m != b.m) return a.m < b.m;
      if (a.x != b.x) return a.x < b.x;
      if (a.y != b.y) return a.y < b.y;
      if (a.vx != b.vx) return a.vx < b.vx;
      return a.vy < b.vy;
    };
    std::sort(ga.begin(), ga.end(), cmpRec);
    std::sort(rb.begin(), rb.end(), cmpRec);
    bool ok_sort = ga.size() == rb.size();
    auto close = [](float u, float v) { return std::fabs(u - v) <= 1e-2f * std::max(1.f, std::fmax(std::fabs(u), std::fabs(v))); };
    for (size_t i = 0; ok_sort && i < ga.size(); i++)
      if (!close(ga[i].m, rb[i].m) || !close(ga[i].x, rb[i].x) || !close(ga[i].y, rb[i].y) ||
          !close(ga[i].vx, rb[i].vx) || !close(ga[i].vy, rb[i].vy)) ok_sort = false;

    bool pass = ok_n && ok_m && ok_ref && ok_sort && ok_mom;
    if (!pass) fails++;
    std::string why;
    if (!ok_n) why += " [数量]";
    if (!ok_m) why += " [守恒]";
    if (!ok_ref) why += " [参考]";
    if (!ok_sort) why += " [逐体]";
    if (!ok_mom) why += " [动量]";
    printf("%-22s %s  n:%d→%d (参考 %zu)  质量 %.3f→%.3f (参考 %.3f)%s\n",
           c.name, pass ? "PASS" : "FAIL", n0, n1, ref.size(), mt_in, mg, mt_out,
           why.c_str());
    if (!pass) {
      for (int i = 0; i < gn; i++)
        printf("    GPU: m=%.3f pos=(%.4f,%.4f) v=(%.3f,%.3f)\n", gm[i], gx[i], gy[i], gvx[i], gvy[i]);
      for (auto& b : ref)
        printf("    REF: m=%.3f pos=(%.4f,%.4f)\n", b.m, b.x, b.y);
    }
  }

  printf("\n%s (%d 失败)\n", fails ? "有失败用例" : "全部通过", fails);
  sim::shutdown();
  return fails ? 1 : 0;
}