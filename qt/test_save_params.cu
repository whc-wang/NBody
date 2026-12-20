// 存档物理参数元数据回归 (NBSV v4): 写入/读档恢复/旧 v1 兼容/损坏拒绝
#include "sim.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static int fail(const char* what) { fprintf(stderr, "FAIL: %s\n", what); return 1; }

struct RawHeader {
  char magic[4];
  int ver, days, stride, metaSize;
};

static std::vector<unsigned char> readAll(FILE* fp) {
  fseek(fp, 0, SEEK_END);
  long n = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  std::vector<unsigned char> b((size_t)n);
  if (n > 0 && fread(b.data(), 1, (size_t)n, fp) != (size_t)n) b.clear();
  return b;
}
static FILE* memFile(const std::vector<unsigned char>& b) {
  FILE* fp = tmpfile();
  if (!fp) return nullptr;
  if (!b.empty()) fwrite(b.data(), 1, b.size(), fp);
  rewind(fp);
  return fp;
}

int main() {
  const int N = 3;
  sim::init(64);
  sim::clear();
  sim::set_light_merge(false);
  sim::set_rho(1.0f);
  float x[N] = {0.1f, -0.2f, 0.3f};
  float y[N] = {0.4f, 0.5f, -0.6f};
  float vx[N] = {0.01f, 0.02f, -0.03f};
  float vy[N] = {-0.04f, 0.05f, 0.06f};
  float m[N] = {0.7f, 2.5f, 1.1f};
  if (sim::add_bodies(x, y, vx, vy, m, N) != N) return fail("add_bodies");

  sim::PhysicsParams p = sim::default_physics_params();
  p.gravity = 0.123f;
  p.softening = 0.045f;
  p.timeScale = 1.7f;
  p.bound = 789.0f;
  p.rho = 2.5f;
  p.cloudMass = 3.25f;
  p.cloudDensity = 4.5f;
  p.pkE = 0.11f; p.pkB = 0.012f; p.pAlphaS = 0.22f; p.pSigma = 0.66f;
  p.pkW = 0.0007f; p.prConf = 0.18f; p.prWeak = 0.07f; p.latticeBeta = 3.1f;
  p.massSlider = 33;
  p.preset = 3;
  p.flags = sim::PHYS_FLAG_AUTOSPEED | sim::PHYS_FLAG_LIGHTMERGE |
            sim::PHYS_FLAG_CLOUDMULTI | sim::PHYS_FLAG_FIRECLUSTER;
  p.cloudCount = 77;
  p.nebulaN = 12345;
  p.universeN = 6789;
  p.particleN = 512;
  p.fireSpecies = 2;
  p.fireCount = 88;
  p.fireRU = 41; p.fireRD = 32; p.fireRE = 27;
  p.nucZ = 26; p.nucN = 30; p.nucQ = 3;
  p.latticeSweeps = 5;
  p.daysFrac = 0;
  sim::set_save_params(p);
  sim::sim_set_days(7);

  FILE* fp = tmpfile();
  if (!fp) return fail("tmpfile save");
  if (sim::save_state(fp) != 7) return fail("save_state ret");
  long long savedBytes = sim::last_save_bytes();
  auto bytes = readAll(fp);
  fclose(fp);
  RawHeader h;
  if ((int)bytes.size() < (int)sizeof(h)) return fail("short file v4");
  memcpy(&h, bytes.data(), sizeof(h));
  if (memcmp(h.magic, "NBSV", 4) != 0 || h.ver != 4 || h.days != 7 ||
      (h.stride != 20 && h.stride != 32) ||
      h.metaSize != (int)sizeof(sim::PhysicsParams)) return fail("header v4");
  const long long expectSz = 148 + (long long)N * h.stride;
  if (savedBytes != expectSz || (long long)bytes.size() != expectSz)
    return fail("last_save_bytes/file size v4");
  sim::PhysicsParams got;
  memcpy(&got, bytes.data() + 20, sizeof(got));
  if (memcmp(&got, &p, sizeof(p)) != 0) return fail("saved metadata mismatch");

  // 修改运行态，再读档验证参数恢复
  sim::set_rho(0.25f);
  sim::set_light_merge(false);
  sim::set_save_params(sim::default_physics_params());
  sim::clear();
  FILE* ld = memFile(bytes);
  if (!ld) return fail("tmpfile load");
  if (sim::load_state(ld) != 7) return fail("load_state v4 ret");
  fclose(ld);
  if (sim::count() != N || !sim::last_load_had_params()) return fail("load v4 flags");
  if (memcmp(&sim::loaded_params(), &p, sizeof(p)) != 0) return fail("loaded params mismatch");
  if (fabsf(sim::rho() - p.rho) > 1e-6f || !sim::light_merge()) return fail("sim rho/lightmerge restore");
  {
    float fx[N], fy[N], fvx[N], fvy[N], fm[N];
    if (sim::fetch_all(fx, fy, fvx, fvy, fm, N) != N) return fail("fetch after load");
    for (int i = 0; i < N; i++) {
      if (fx[i] != x[i] || fy[i] != y[i] || fvx[i] != vx[i] || fvy[i] != vy[i] || fm[i] != m[i])
        return fail("body restore");
    }
  }

  // 旧 v1 存档: 可读且不覆盖当前参数
  std::vector<unsigned char> v1;
  auto put = [&](const void* ptr, size_t nb) {
    const unsigned char* c = (const unsigned char*)ptr;
    v1.insert(v1.end(), c, c + nb);
  };
  put("NBSV", 4);
  int ver1 = 1, days1 = 9;
  put(&ver1, 4); put(&days1, 4);
  for (int i = 0; i < N; i++) { put(&x[i], 4); put(&y[i], 4); put(&vx[i], 4); put(&vy[i], 4); put(&m[i], 4); }
  sim::set_rho(0.75f);
  sim::set_light_merge(true);
  FILE* f1 = memFile(v1);
  if (!f1) return fail("tmpfile v1");
  if (sim::load_state(f1) != 9) return fail("load v1 ret");
  fclose(f1);
  if (sim::count() != N || sim::last_load_had_params()) return fail("v1 flags");
  if (fabsf(sim::rho() - 0.75f) > 1e-6f || !sim::light_merge()) return fail("v1 must keep current params");
  {
    float fx[N], fy[N], fvx[N], fvy[N], fm[N];
    sim::fetch_all(fx, fy, fvx, fvy, fm, N);
    for (int i = 0; i < N; i++)
      if (fx[i] != x[i] || fy[i] != y[i] || fm[i] != m[i]) return fail("v1 body restore");
  }

  // 损坏: 未知版本 / 元数据非法 / stride 不匹配 / 天体截断
  auto badCase = [&](std::vector<unsigned char> b, const char* msg) -> int {
    sim::PhysicsParams z = sim::default_physics_params();
    sim::set_save_params(z);
    FILE* f = memFile(b);
    if (!f) return fail("tmpfile bad");
    int r = sim::load_state(f);
    fclose(f);
    if (r >= 0) return fail(msg);
    return 0;
  };
  {
    auto b = bytes; int v5 = 5; memcpy(b.data() + 4, &v5, 4);
    if (badCase(b, "unknown version accepted")) return 1;
  }
  {
    auto b = bytes; int st = 24; memcpy(b.data() + 12, &st, 4);
    if (badCase(b, "wrong stride accepted")) return 1;
  }
  {
    auto b = bytes;
    sim::PhysicsParams q; memcpy(&q, b.data() + 20, sizeof(q));
    q.gravity = -1.f; memcpy(b.data() + 20, &q, sizeof(q));
    if (badCase(b, "invalid gravity accepted")) return 1;
  }
  {
    auto b = bytes; b.pop_back();
    if (badCase(b, "truncated bodies accepted")) return 1;
  }
  {
    auto b = bytes;
    sim::PhysicsParams q; memcpy(&q, b.data() + 20, sizeof(q));
    q.daysFrac = 999999; memcpy(b.data() + 20, &q, sizeof(q));
    if (badCase(b, "invalid daysFrac accepted")) return 1;
  }
  // 天体记录数值校验: 零/负/NaN 质量与 Inf/NaN 坐标必须拒绝 (防 NaN 注入与稀疏零洞)
  {
    const size_t body0 = 20 + sizeof(sim::PhysicsParams);
    const size_t massOff = (h.stride == 32) ? 24 : 16;
    auto mutateBody = [&](size_t off, float val, const char* msg) -> int {
      auto b = bytes;
      memcpy(b.data() + body0 + off, &val, 4);
      return badCase(b, msg);
    };
    if (mutateBody(massOff, 0.f, "zero mass accepted")) return 1;
    if (mutateBody(massOff, -1.f, "negative mass accepted")) return 1;
    if (mutateBody(massOff, std::nanf(""), "NaN mass accepted")) return 1;
    if (mutateBody(massOff, INFINITY, "Inf mass accepted")) return 1;
    if (mutateBody(0, INFINITY, "Inf x accepted")) return 1;
    if (mutateBody(8, std::nanf(""), "NaN vx accepted")) return 1;
  }

  // 小数天数往返: 旧版截断为整数天永久丢失小数; 现用 daysFrac 微天无损恢复
  {
    sim::clear();
    sim::set_save_params(p);
    sim::sim_set_days(2.375);
    FILE* ff = tmpfile();
    if (!ff) return fail("tmpfile frac days");
    if (sim::save_state(ff) != 2) return fail("frac save ret");
    auto fb = readAll(ff); fclose(ff);
    int hdrDays = 0; memcpy(&hdrDays, fb.data() + 8, 4);
    sim::PhysicsParams q; memcpy(&q, fb.data() + 20, sizeof(q));
    if (hdrDays != 2 || q.daysFrac != 375000) return fail("frac storage");
    FILE* fl = memFile(fb);
    if (!fl) return fail("tmpfile frac load");
    if (sim::load_state(fl) < 0) return fail("frac load failed");
    fclose(fl);
    if (std::fabs(sim::loaded_days() - 2.375) > 2e-6) return fail("frac days restore");
    // 负数舍入 (2.375 -> 2; 1.8 -> 2 + frac -200000) 也须精确
    sim::sim_set_days(1.8);
    FILE* f2 = tmpfile(); if (!f2) return fail("tmpfile frac2");
    if (sim::save_state(f2) != 2) return fail("frac2 save ret");
    auto fb2 = readAll(f2); fclose(f2);
    memcpy(&hdrDays, fb2.data() + 8, 4); memcpy(&q, fb2.data() + 20, sizeof(q));
    if (hdrDays != 2 || q.daysFrac != -200000) return fail("frac2 storage");
    FILE* f2l = memFile(fb2); if (!f2l) return fail("tmpfile frac2 load");
    if (sim::load_state(f2l) < 0) return fail("frac2 load failed");
    fclose(f2l);
    if (std::fabs(sim::loaded_days() - 1.8) > 2e-6) return fail("frac2 days restore");
  }

  // 空状态存档仍带参数块
  sim::clear();
  sim::set_save_params(p);
  sim::sim_set_days(7);
  FILE* fe = tmpfile();
  if (!fe) return fail("tmpfile empty");
  if (sim::save_state(fe) != 7 || sim::last_save_bytes() != 148) return fail("empty save v4");
  auto eb = readAll(fe); fclose(fe);
  if ((int)eb.size() != 148) return fail("empty file size v4");

  sim::shutdown();
  printf("test_save_params: ALL PASS (v4 148B header/meta + 20B/body; v1 compatible; corrupt rejected)\n");
  return 0;
}
