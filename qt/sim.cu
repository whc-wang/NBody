// CUDA N 体物理内核 (Qt 版): 直和 (N 小) / Barnes-Hut (N 大) + 渲染缓冲填充
#include "sim.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <utility>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cub/cub.cuh>

#define CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while (0)

namespace {

constexpr int DIRECT_LIMIT = 6000;   // 交叉点实测 ~6-7k
constexpr int SBLK = 256;
struct DBox { float xmin, ymin, ext, rootHalf; };

int g_maxN = 0;
int g_n = 0;

float *dPX, *dPY, *dPZ, *dVX, *dVY, *dVZ, *dMS;
float *dAX = nullptr, *dAY = nullptr, *dAZ = nullptr;   // test 粒子模式 3D 加速度
float2 *dA = nullptr;      // 引力模式交错加速度 (8B/体)
float *dPX2, *dPY2, *dVX2, *dVY2, *dMS2;  // remove_outside 双缓冲: 原地紧凑会覆盖尚未读取的槽位 → 坐标跳变
int   *dSP = nullptr;              // 粒子种类 (粒子物理模式用; 引力模式恒 0)
int   *dColor = nullptr;           // 夸克色荷 0/1/2 (R/G/B); 非夸克 -1
int   *dClaim = nullptr;           // 湮灭配对占用标记 (每步清零)
float *d_flux = nullptr; int* d_fluxCnt = nullptr;   // 色流管线段缓冲
float *dPB = nullptr;              // 预览轨迹
int   g_pnc = 0;
float *hPB = nullptr;
cudaEvent_t evA, evB;
float g_step_ms = 0;
bool g_ev_timed = false;   // evB 至少记录过一次才能取耗时
bool g_treeValid = false;
bool g_prevExact = false;  // 上一步是否留下可用的 BH 树 (预览复用)
bool g_lightMerge = false; // 轻粒子 (m < LIGHT_MASS) 是否参与碰撞合并
float g_rho = 1.0f;        // 粒子密度: 碰撞半径 r = 0.0032·∛(m/ρ), ρ=1 为原版
int g_mode = 0;
int g_heavyCount = 0;      // 当前重天体 (m >= LIGHT_MASS) 数; 用于跳过无意义 merge 流水

// ---------------- 粒子物理模式 (test 分支, 小规模直和, 仅验证可行性) ----------------
// 种类 id: 0=上夸克u 1=下夸克d 2=电子e- 3=正电子e+ 4=光子γ 5=胶子g 6=中微子ν
// 用内联函数给出电荷/色荷 (避免 __constant__ 静态初始化在某些驱动下不生效)
__device__ __forceinline__ float spQ(int s) {
  switch (s) {
    case 0: return 2.f / 3.f;   // u
    case 1: return -1.f / 3.f;  // d
    case 2: return -1.f;        // e-
    case 3: return 1.f;         // e+
    case 7: return 1.f;         // 质子 p
    case 8: return 0.f;         // 中子 n
    case 9: return -1.f;        // 反质子
    case 10: return 0.f;        // 反中子
    case 11: return -2.f / 3.f; // 反上夸克 ū
    case 12: return 1.f / 3.f;  // 反下夸克 d̄
    default: return 0.f;        // γ/g/ν 中性
  }
}
__device__ __forceinline__ float spCol(int s) {   // 带色荷: u/d/ū/d̄ + 胶子
  return (s == 0 || s == 1 || s == 11 || s == 12 || s == 5) ? 1.f : 0.f;
}
// 色单态判定: 返回 true = 可组成色单态 (吸引)。色码 0/1/2=R/G/B, 3/4/5=反R/G/B
__device__ __forceinline__ bool colorAttract(int ci, int cj) {
  bool qi = (ci >= 0 && ci <= 2), qj = (cj >= 0 && cj <= 2);
  bool ai = (ci >= 3 && ci <= 5), aj = (cj >= 3 && cj <= 5);
  if (qi && qj) return ci != cj;          // 重子 (RGB 异色)
  if (ai && aj) return ci != cj;          // 反重子
  if (qi && aj) return (cj - 3) == ci;    // 介子 q q̄ (同色)
  if (ai && qj) return (ci - 3) == cj;    // 介子 q̄ q
  return false;
}
bool  g_particleMode = false;
float g_pkE = 1.0f;        // 库仑耦合 (电磁精细结构常数对应项)
float g_pkB = 0.15f;       // 磁场 (洛伦兹) 耦合
float g_pAlphaS = 1.0f;    // 强相互作用: Cornell 势库仑项系数 (≈4αs/3)
float g_pSigma = 2.0f;     // 强相互作用: 弦张力 σ (线性禁闭项)
float g_pkW = 0.02f;       // 弱相互作用 (超短程 Yukawa) 耦合
float g_prConf = 0.35f;    // 强作用截断半径 (超出视为色单态/无束缚)
float g_prWeak = 0.02f;    // 弱作用作用程 (有质量 W/Z 媒介 → 极短)

// ---------------- BH 树 ----------------
struct BHTree {
  int capN = 0, maxDepth = 8, maxNodes = 0;
  float rootHalf = 1.f;
  uint32_t *keys = nullptr, *keysS = nullptr;
  float4* aos = nullptr;
  unsigned* bb = nullptr; DBox* box = nullptr;
  int *order = nullptr, *orderS = nullptr;
  float4* sb = nullptr;
  uint32_t *keysA[2] = {nullptr, nullptr};
  int *parA[2] = {nullptr, nullptr};
  int *idx = nullptr, *idx2 = nullptr, *lastIdx = nullptr;
  int *starts = nullptr;
  int *btot = nullptr, *bAlive = nullptr, *boffA = nullptr, *boffC = nullptr;
  int *d_nNodes = nullptr, *d_mActive = nullptr, *h_mActive = nullptr;
  float4* nF = nullptr; int2* nC = nullptr;
  int2* levInfo = nullptr;
  static const int LEV_CAP = 24;      // 层信息槽位数 (需 ≥ maxDepth+2)
  int2 hostLevBase[LEV_CAP];
  int2* h_lev = nullptr;   // levInfo 的主机影子 (每层同步时顺带取回)
  int hostNodes = 0, lastLevel = 0;

  void alloc(int N) {
    if (N <= capN) return;
    freeAll();
    capN = N;
    maxNodes = 4 * N + 64;
    auto M = [](auto** p, size_t bytes) { CK(cudaMalloc((void**)p, bytes)); };
    M(&keys, N * 4); M(&keysS, N * 4); M(&order, N * 4); M(&orderS, N * 4);
    M(&aos, (size_t)N * 16);
    M(&bb, 16); M(&box, sizeof(DBox));
    M(&sb, (size_t)N * 16);
    M(&keysA[0], N * 4); M(&keysA[1], N * 4);
    M(&parA[0], N * 4); M(&parA[1], N * 4);
    M(&idx, N * 4); M(&idx2, N * 4);
    // starts 需容纳 d_nNodes 个组的边界 + 哨兵: 深层 (大 N 自适应树深) 节点数可超 N
    M(&starts, (size_t)(maxNodes + 8) * 4);
    int nb = (N + SBLK - 1) / SBLK + 1;
    M(&btot, nb * 4); M(&bAlive, nb * 4); M(&boffA, nb * 4); M(&boffC, nb * 4);
    M(&d_nNodes, 4); M(&d_mActive, 4);
    CK(cudaMallocHost(&h_mActive, 4));
    CK(cudaMallocHost(&h_lev, sizeof(int2) * BHTree::LEV_CAP));
    M(&nF, (size_t)maxNodes * 16); M(&nC, (size_t)maxNodes * 8);
    M(&levInfo, sizeof(int2) * BHTree::LEV_CAP);
    CK(cudaMemset(starts, 0, (size_t)(maxNodes + 8) * 4));   // 哨兵: 未写区域读 0 不越界
  }
  // 节点数组扩容 (仅在深度自适应/异常聚类可能超出 maxNodes 时调用; 重建会重跑 gather_init)
  bool growNodes(int need) {
    if (need <= maxNodes) return true;
    float4* nf = nullptr; int2* nc = nullptr; int* st = nullptr;
    if (cudaMalloc(&nf, (size_t)need * 16) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMalloc(&nc, (size_t)need * 8) != cudaSuccess) { cudaFree(nf); cudaGetLastError(); return false; }
    if (cudaMalloc(&st, (size_t)(need + 8) * 4) != cudaSuccess) { cudaFree(nf); cudaFree(nc); cudaGetLastError(); return false; }
    if (nF) cudaFree(nF);
    if (nC) cudaFree(nC);
    if (starts) cudaFree(starts);
    nF = nf; nC = nc; starts = st;
    maxNodes = need;
    return true;
  }
  void freeAll() {
    for (void** p : {(void**)&keys, (void**)&keysS, (void**)&order, (void**)&orderS,
                     (void**)&aos, (void**)&bb, (void**)&box,
                     (void**)&sb, (void**)&keysA[0], (void**)&keysA[1], (void**)&parA[0],
                     (void**)&parA[1], (void**)&idx, (void**)&idx2, (void**)&starts,
                     (void**)&btot, (void**)&bAlive, (void**)&boffA, (void**)&boffC,
                     (void**)&d_nNodes, (void**)&d_mActive,
                     (void**)&nF, (void**)&nC, (void**)&levInfo})
      if (*p) { cudaFree(*p); *p = nullptr; }
    if (h_mActive) { cudaFreeHost(h_mActive); h_mActive = nullptr; }
    if (h_lev) { cudaFreeHost(h_lev); h_lev = nullptr; }
    capN = 0;
  }
};
BHTree T;

void* g_scratch = nullptr; size_t g_scratch_sz = 0;
void* scratch(size_t need) {
  if (need > g_scratch_sz) {
    if (g_scratch) CK(cudaFree(g_scratch));
    CK(cudaMalloc(&g_scratch, need));
    g_scratch_sz = need;
  }
  return g_scratch;
}

__device__ __forceinline__ float inv_sqrt3(float d2) {
  float r = rsqrtf(d2);
  return r * r * r;
}

__device__ __forceinline__ uint32_t part1by1(uint32_t v) {
  v &= 0xFFFFu;
  v = (v | (v << 8)) & 0x00FF00FFu;
  v = (v | (v << 4)) & 0x0F0F0F0Fu;
  v = (v | (v << 2)) & 0x33333333u;
  v = (v | (v << 1)) & 0x55555555u;
  return v;
}

// ---------------- 直和 ----------------
constexpr int TBLK = 256;
__global__ void k_direct(const float* __restrict__ x, const float* __restrict__ y,
                         const float* __restrict__ m, float2* a,
                         int n, float g, float eps2) {
  __shared__ float sx[TBLK], sy[TBLK], sm[TBLK];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // 关键: 不能提前 return。末块部分线程退出后, __syncthreads 计数与共享 tile 未填槽位
  // (sx/sy/sm[threadIdx.x]) 会变成残留垃圾/NaN; 必须全体线程参与 barrier 并填满 tile,
  // 仅用 active 决定是否写回。
  const bool active = (i < n);
  const float xi = active ? x[i] : 0.f;
  const float yi = active ? y[i] : 0.f;
  float accx = 0.f, accy = 0.f;
  for (int t0 = 0; t0 < n; t0 += TBLK) {
    int j = t0 + threadIdx.x;
    if (j < n) { sx[threadIdx.x] = x[j]; sy[threadIdx.x] = y[j]; sm[threadIdx.x] = m[j]; }
    else       { sx[threadIdx.x] = 0.f; sy[threadIdx.x] = 0.f; sm[threadIdx.x] = 0.f; }
    __syncthreads();
    int cnt = min(TBLK, n - t0);
    for (int k = 0; k < cnt; k++) {
      float dx = sx[k] - xi, dy = sy[k] - yi;
      float d2 = dx * dx + dy * dy + eps2;
      float w = g * sm[k] * inv_sqrt3(d2);
      accx += dx * w; accy += dy * w;
    }
    __syncthreads();
  }
  if (active) a[i] = make_float2(accx, accy);
}

// ---------------- 粒子物理直和 (3D: 库仑 + 洛伦兹 + 强 + 弱) ----------------
// 小规模 O(N²) 直和, 不用任何近似。加速度 = 合力 / 质量。
__global__ void k_particle(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                           const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vz,
                           const float* __restrict__ m, const int* __restrict__ sp,
                           const int* __restrict__ col,
                           float* ax, float* ay, float* az, int n, float eps2,
                           float kE, float kB, float alphaS, float sigma, float kW,
                           float rConf, float rWeak) {
  __shared__ float sx[TBLK], sy[TBLK], sz[TBLK], svx[TBLK], svy[TBLK], svz[TBLK], sq[TBLK], scol[TBLK];
  __shared__ int scolr[TBLK];   // 色荷 (R/G/B) 索引
  __shared__ int ssp[TBLK];     // 种类 (判核子)
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // 关键: 不能 `if (i>=n) return;` —— 最后一个 block 的部分线程退出后,
  // 其余线程的 __syncthreads() 失效、共享 tile 中这些槽位未初始化 (garbage→NaN)。
  // 改为全部线程存活参与 barrier, 仅用 active 决定是否写回。
  const bool active = (i < n);
  float xi = 0.f, yi = 0.f, zi = 0.f, vxi = 0.f, vyi = 0.f, vzi = 0.f, mi = 1.f;
  int si = 0, ci = -1; float qi = 0.f, coli = 0.f;
  if (active) {
    xi = x[i]; yi = y[i]; zi = z[i]; vxi = vx[i]; vyi = vy[i]; vzi = vz[i]; mi = m[i]; si = sp[i];
    qi = spQ(si); coli = spCol(si); ci = col[i];
  }
  float fx = 0.f, fy = 0.f, fz = 0.f;   // 累计力
  for (int t0 = 0; t0 < n; t0 += TBLK) {
    int j = t0 + threadIdx.x;
    if (j < n) {
      sx[threadIdx.x] = x[j]; sy[threadIdx.x] = y[j]; sz[threadIdx.x] = z[j];
      svx[threadIdx.x] = vx[j]; svy[threadIdx.x] = vy[j]; svz[threadIdx.x] = vz[j];
      sq[threadIdx.x] = spQ(sp[j]); scol[threadIdx.x] = spCol(sp[j]); scolr[threadIdx.x] = col[j];
      ssp[threadIdx.x] = sp[j];
    } else {
      sx[threadIdx.x] = 0.f; sy[threadIdx.x] = 0.f; sz[threadIdx.x] = 0.f;
      svx[threadIdx.x] = 0.f; svy[threadIdx.x] = 0.f; svz[threadIdx.x] = 0.f;
      sq[threadIdx.x] = 0.f; scol[threadIdx.x] = 0.f; scolr[threadIdx.x] = -1; ssp[threadIdx.x] = -1;
    }
    __syncthreads();
    int cnt = min(TBLK, n - t0);
    for (int k = 0; k < cnt; k++) {
      float dx = sx[k] - xi, dy = sy[k] - yi, dz = sz[k] - zi;
      float d2 = dx * dx + dy * dy + dz * dz + eps2;
      float invr = rsqrtf(d2);
      float invr3 = invr * invr * invr;
      float r = d2 * invr;   // sqrt(d2)
      float qj = sq[k];
      // 库仑 (3D)
      float qiqj = qi * qj;
      if (qiqj != 0.f) { float w = -kE * qiqj * invr3; fx += dx * w; fy += dy * w; fz += dz * w; }
      // 洛伦兹 (3D): B = -kB·qj·(vj×d)/r³ ; F = qi·(vi×B)
      if (qj != 0.f) {
        float cx = svy[k] * dz - svz[k] * dy;
        float cy = svz[k] * dx - svx[k] * dz;
        float cz = svx[k] * dy - svy[k] * dx;
        float Bx = -kB * qj * cx * invr3, By = -kB * qj * cy * invr3, Bz = -kB * qj * cz * invr3;
        fx += qi * (vyi * Bz - vzi * By);
        fy += qi * (vzi * Bx - vxi * Bz);
        fz += qi * (vxi * By - vyi * Bx);
      }
      // 强相互作用 (色单态唯象): 异色夸克吸引; 同色排斥 → 最多 3 异色夸克成团 (重子)
      if (coli != 0.f && scol[k] != 0.f) {
        if (r < rConf) {
          float fmag;
          bool attract = colorAttract(ci, scolr[k]);   // 介子/重子/反重子可成单态才吸引
          if (!attract)       fmag = -50.f;                          // 不能成单态 → 排斥
          else if (r > 0.07f) fmag = alphaS * invr * invr + sigma;   // 吸引 (Cornell)
          else                fmag = -30.f * (0.07f - r) / 0.07f;    // 排斥核
          fx += fmag * dx / r; fy += fmag * dy / r; fz += fmag * dz / r;
        }
      }
      // 弱相互作用: 超短程 Yukawa
      if (kW != 0.f) {
        if (r < rWeak) { float f = kW * expf(-r / rWeak) * invr3; fx += dx * f; fy += dy * f; fz += dz * f; }
      }
      // 核力 (核子之间, 剩余强相互作用唯象): 短程吸引 + 排斥核
      {
        int sj = ssp[k];
        bool ni = (si >= 7 && si <= 10), nj = (sj >= 7 && sj <= 10);
        if (ni && nj && r < 0.12f) {
          float fmag;
          if (r < 0.04f) fmag = -200.f * (0.04f - r) / 0.04f;   // 排斥核 (防止塌缩)
          else           fmag = 40.f * (0.12f - r) / 0.08f;      // 短程吸引
          fx += fmag * dx / r; fy += fmag * dy / r; fz += fmag * dz / r;
        }
      }
    }
    __syncthreads();
  }
  float invm = (mi > 1e-9f) ? 1.f / mi : 0.f;
  if (active) { ax[i] = fx * invm; ay[i] = fy * invm; az[i] = fz * invm; }
}

// 正负电子对湮灭: e+ + e- → 2γ。就地转成光子 (sp=4), 动量守恒: 质心速度 ± 背向发射。
// 本内核无 __syncthreads, 可安全提前 return。每个无序对由较低下标 i 处理, claim 原子占用防重复。
__global__ void k_annihilate(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                             float* vx, float* vy, float* vz, int* sp, int* claim,
                             int n, float rAnn2, float cph) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int si = sp[i];
  if (si != 2 && si != 3) return;                 // 只处理 e- (2) / e+ (3)
  for (int j = i + 1; j < n; j++) {
    int sj = sp[j];
    if (!((si == 2 && sj == 3) || (si == 3 && sj == 2))) continue;
    float dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > rAnn2) continue;
    if (atomicCAS(&claim[i], 0, 1) != 0) return;               // i 已被占用
    if (atomicCAS(&claim[j], 0, 1) != 0) { claim[i] = 0; return; }  // j 被占, 回滚
    float r = sqrtf(d2) + 1e-6f;
    float nx = dx / r, ny = dy / r, nz = dz / r;
    float vcx = 0.5f * (vx[i] + vx[j]), vcy = 0.5f * (vy[i] + vy[j]), vcz = 0.5f * (vz[i] + vz[j]);
    sp[i] = 4; sp[j] = 4;                                       // → 光子 γ
    vx[i] = vcx + cph * nx; vy[i] = vcy + cph * ny; vz[i] = vcz + cph * nz;
    vx[j] = vcx - cph * nx; vy[j] = vcy - cph * ny; vz[j] = vcz - cph * nz;
    return;
  }
}

// 色流管: 把能成色单态且被禁闭 (r<rConf) 的夸克对连线 (3D 线段), 输出端点
__global__ void k_flux(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                       const int* __restrict__ sp, const int* __restrict__ col,
                       int n, float rConf2, float* out, int* cnt, int cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (spCol(sp[i]) == 0.f) return;
  int ci = col[i];
  for (int j = i + 1; j < n; j++) {
    if (spCol(sp[j]) == 0.f) continue;
    float dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > rConf2) continue;
    if (!colorAttract(ci, col[j])) continue;
    int k = atomicAdd(cnt, 1);
    if (k >= cap) return;
    float* o = out + 6 * k;
    o[0] = x[i]; o[1] = y[i]; o[2] = z[i];
    o[3] = x[j]; o[4] = y[j]; o[5] = z[j];
  }
}

// ---------------- BH 内核 ----------------
__global__ void k_block_off(int* boff, int* d_total, const int* btot, int nb) {
  typedef cub::BlockScan<int, 1024> BS;
  __shared__ typename BS::TempStorage tmp;
  const int IT = 8;
  const int CHUNK = 1024 * IT;
  int carry = 0;   // 跨块累计前缀 (BlockScan 的 agg 块内一致, carry 亦一致)
  for (int base = 0; base < nb; base += CHUNK) {
    int v[IT];
    #pragma unroll
    for (int k = 0; k < IT; k++) { int idx = base + threadIdx.x * IT + k; v[k] = (idx < nb) ? btot[idx] : 0; }
    int agg = 0;
    BS(tmp).ExclusiveSum(v, v, agg);
    #pragma unroll
    for (int k = 0; k < IT; k++) { int idx = base + threadIdx.x * IT + k; if (idx < nb) boff[idx] = v[k] + carry; }
    carry += agg;
    __syncthreads();   // 复用 TempStorage 前同步
  }
  if (threadIdx.x == 0 && d_total) *d_total = carry;
}
// warp ballot + popc 求块内两个 1-bit 标志的前缀/块聚合 (SBLK=256=8 个 warp)。
// 取代 CUB BlockScan: 只需 1 次 syncthreads, 无通用 shared 扫描开销。
constexpr int NWARP = SBLK / 32;
__device__ __forceinline__ void block_excl_bits(int head, int alive, int& exclH, int& exclA) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  unsigned mh = __ballot_sync(0xFFFFFFFFu, head);
  unsigned ma = __ballot_sync(0xFFFFFFFFu, alive);
  unsigned lower = (1u << lane) - 1u;
  int lh = __popc(mh & lower), la = __popc(ma & lower);
  __shared__ int sh[NWARP], sa[NWARP];
  if (lane == 0) { sh[wid] = __popc(mh); sa[wid] = __popc(ma); }
  __syncthreads();
  int wh = 0, wa = 0;
  #pragma unroll
  for (int w = 0; w < NWARP; w++) {
    if (w < wid) { wh += sh[w]; wa += sa[w]; }
  }
  exclH = wh + lh; exclA = wa + la;
}
// 计数每个 block 的组头数 (bHead) 与活跃元素数 (bAlive): 不写元素数组, 供两次 block_off 全局扫描。
__global__ void k_count_groups(const uint32_t* keysA, int shift, int m,
                               int* bHead, int* bAlive, int doCompact) {
  int i = blockIdx.x * SBLK + threadIdx.x;
  int head = 0, alive = 0;
  if (i < m) {
    int cur = (int)(keysA[i] >> shift);
    int prev = (i == 0) ? -1 : (int)(keysA[i - 1] >> shift);
    int next = (i + 1 < m) ? (int)(keysA[i + 1] >> shift) : -1;
    head = (i == 0 || cur != prev) ? 1 : 0;
    if (doCompact) alive = ((i > 0 && cur == prev) || (i + 1 < m && cur == next)) ? 1 : 0;
  }
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  unsigned mh = __ballot_sync(0xFFFFFFFFu, head);
  unsigned ma = __ballot_sync(0xFFFFFFFFu, alive);
  __shared__ int sh[NWARP], sa[NWARP];
  if (lane == 0) { sh[wid] = __popc(mh); sa[wid] = __popc(ma); }
  __syncthreads();
  if (threadIdx.x == 0) {
    int th = 0, ta = 0;
    #pragma unroll
    for (int w = 0; w < NWARP; w++) { th += sh[w]; ta += sa[w]; }
    bHead[blockIdx.x] = th;
    if (doCompact) bAlive[blockIdx.x] = ta;
  }
}
// 单趟构建一层: 写组起点 starts[g], 并把本层多体组元素压缩散射到下一层缓冲 (keys/idx/par)。
// 读 keys(+neighbors)/idx/par 各一次; 取代旧的 flags_head + starts + flags_compact + scatter 四趟。
__global__ void k_build_level(const uint32_t* keysA, const int* idxA,
                              int shift, int m, int baseL,
                              const int* boffA, const int* boffC, const int* d_nNodes,
                              int* starts, uint32_t* keysOut, int* idxOut, int* parOut,
                              int doCompact) {
  int i = blockIdx.x * SBLK + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) starts[*d_nNodes] = m;
  int cur = 0, prev = -1, next = -1, head = 0, alive = 0;
  uint32_t key = 0; int iv = 0;
  if (i < m) {
    key = keysA[i];
    cur = (int)(key >> shift);
    prev = (i == 0) ? -1 : (int)(keysA[i - 1] >> shift);
    next = (i + 1 < m) ? (int)(keysA[i + 1] >> shift) : -1;
    head = (i == 0 || cur != prev) ? 1 : 0;
    if (doCompact) {
      alive = ((i > 0 && cur == prev) || (i + 1 < m && cur == next)) ? 1 : 0;
      iv = idxA[i];
    }
  }
  int exclH, exclA;
  block_excl_bits(head, alive, exclH, exclA);
  if (i < m) {
    // exclH = 本块内 i 之前的组头数; 非组头元素比所属组号大 1 → head-1 修正
    int g = exclH + boffA[blockIdx.x] + head - 1;
    if (head) starts[g] = i;
    if (doCompact && alive) {
      int q = exclA + boffC[blockIdx.x];
      keysOut[q] = key; idxOut[q] = iv; parOut[q] = baseL + g;
    }
  }
}
// 组节点与父节点链接: 所有组均为有效节点 (活跃元素保证父节点为内部节点), 节点号=baseL+g 顺序分配。
__global__ void k_make_link(const int* starts, const int* d_nNodes, const int* idxA,
                            const int* parA, int baseL, int L, const DBox* box, int isLast,
                            const float4* sb, float4* nF, int2* nC, int2* levInfo,
                            int maxNodes, int* d_overflow) {
  float hw = box->rootHalf * exp2f(-(float)L);
  int nNodes = *d_nNodes;
  // 容量检查必须在任何 nF/nC 写入之前: 超限则整层放弃并置溢出标志, 由 host 扩容重建
  if (baseL + nNodes > maxNodes - 8) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_overflow = 1;
    return;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) levInfo[L] = make_int2(baseL, nNodes);
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < nNodes; g += blockDim.x * gridDim.x) {
    int s = starts[g], e = starts[g + 1], cnt = e - s;
    int id = baseL + g;
    if (cnt == 1) {
      int b = idxA[s];
      float4 bb = sb[b];
      nF[id] = make_float4(bb.z, bb.x, bb.y, hw);
      nC[id] = make_int2(b, -1);
    } else if (isLast) {
      float mt = 0.f, mx = 0.f, my = 0.f;
      for (int k = s; k < e; k++) {
        float4 bb = sb[idxA[k]]; mt += bb.z; mx += bb.z * bb.x; my += bb.z * bb.y;
      }
      if (mt <= 0.f) mt = 1e-30f;
      nF[id] = make_float4(mt, mx / mt, my / mt, hw);
      nC[id] = make_int2(s, -(cnt + 1));
    } else {
      nF[id] = make_float4(0.f, 0.f, 0.f, hw);
      nC[id] = make_int2(0, 0);
    }
    int par = (L == 1) ? 0 : parA[s];
    bool first = true;
    if (g > 0) { int pp = (L == 1) ? 0 : parA[starts[g - 1]]; if (pp == par) first = false; }
    if (first) {
      int cc = 1;
      for (int k = g + 1; k < nNodes && cc < 4; k++) {
        int pk = (L == 1) ? 0 : parA[starts[k]];
        if (pk != par) break;
        cc++;
      }
      nC[par] = make_int2(id, cc);
    }
  }
}
__global__ void k_aggregate(const int2* levInfo, int L, float4* nF, const int2* nC) {
  int2 li = levInfo[L];
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < li.y; k += blockDim.x * gridDim.x) {
    int id = li.x + k;
    int2 c = nC[id];
    if (c.y <= 0) continue;
    float mt = 0.f, mx = 0.f, my = 0.f;
    for (int j = c.x; j < c.x + c.y; j++) {
      float4 f = nF[j];
      mt += f.x; mx += f.x * f.y; my += f.x * f.z;
    }
    if (mt <= 0.f) mt = 1e-30f;
    nF[id] = make_float4(mt, mx / mt, my / mt, nF[id].w);
  }
}
// 遍历直接按 orderS 写回原序 float2 加速度: 交错 8B 随机写只需 1 个 32B sector,
// 且省掉原先独立的 k_unscatter 一整个内核与中间 dAXs/dAYs 读写。
__global__ void k_bh_accel(const float4* __restrict__ nF, const int2* __restrict__ nC,
                           const int* __restrict__ lastIdx, const float4* __restrict__ sb,
                           const int* __restrict__ orderS, float2* __restrict__ a,
                           int n, float g, float eps2, float theta2) {
  // 共享内存栈: 每线程最多存 32 项 (实测 D11 max 17, D16 晚态 max 28), 布局 [sp][tid] 无 bank 冲突;
  // 极少数 >32 层退化用 ov[64] 本地溢出 (总深度上限 ≤ 3*16=48)。
  // 原 st[64] 每线程 256B local stack 在 3M 下每步产生 ~1GB 本地栈访存, 是遍历主要瓶颈。
  __shared__ int sst[32][SBLK];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float4 bi = sb[i];
    const float xi = bi.x, yi = bi.y;
    float accx = 0.f, accy = 0.f;
    int ov[64];
    int sp = 0;
    int id = 0;
    while (true) {
      float4 F = __ldg(&nF[id]);
      int2 C = __ldg(&nC[id]);
      float dx = F.y - xi, dy = F.z - yi;
      float d2 = dx * dx + dy * dy + eps2;
      bool descend = false;
      if (C.y >= 0) {
        float s = 2.0f * F.w;
        if (s * s < theta2 * d2) {
          float w = g * F.x * inv_sqrt3(d2);
          accx += dx * w; accy += dy * w;
        } else {
          int c1 = C.x + C.y;
          // 保持与旧版栈弹出相同的访问顺序 (最高子节点优先), 少 push/pop 一次
          for (int c = C.x; c < c1 - 1; c++) {
            if (sp < 32) sst[sp][threadIdx.x] = c; else ov[sp - 32] = c;
            sp++;
          }
          id = c1 - 1;
          descend = true;
        }
      } else if (C.y == -1) {
        if (C.x != i) {
          float w = g * F.x * inv_sqrt3(d2);
          accx += dx * w; accy += dy * w;
        }
      } else {
        int cnt = -C.y - 1;
        const int* pp = lastIdx + C.x;
        for (int k = 0; k < cnt; k++) {
          int j = pp[k];
          if (j == i) continue;
          float4 bj = sb[j];
          float ddx = bj.x - xi, ddy = bj.y - yi;
          float dd2 = ddx * ddx + ddy * ddy + eps2;
          float w = g * bj.z * inv_sqrt3(dd2);
          accx += ddx * w; accy += ddy * w;
        }
      }
      if (descend) continue;
      if (sp == 0) break;
      --sp;
      id = (sp < 32) ? sst[sp][threadIdx.x] : ov[sp - 32];
    }
    a[orderS[i]] = make_float2(accx, accy);
  }
}

// ---------------- 其它 ----------------
__global__ void k_integrate(float* x, float* y, float* vx, float* vy,
                            const float2* a, int n, float dt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float2 ai = a[i];
  vx[i] += ai.x * dt;
  vy[i] += ai.y * dt;
  x[i] += vx[i] * dt;
  y[i] += vy[i] * dt;
}
__global__ void k_integrate3(float* x, float* y, float* z, float* vx, float* vy, float* vz,
                             const float* ax, const float* ay, const float* az, int n, float dt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  vx[i] += ax[i] * dt;
  vy[i] += ay[i] * dt;
  vz[i] += az[i] * dt;
  x[i] += vx[i] * dt;
  y[i] += vy[i] * dt;
  z[i] += vz[i] * dt;
}

__global__ void k_fill_render(float* dst, const float* x, const float* y, const float* z,
                              const float* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float* d = dst + 4 * i;   // (x, y, z, m) 16 字节/体
  d[0] = x[i]; d[1] = y[i]; d[2] = z[i]; d[3] = m[i];
}

// 只读源、只写目标缓冲 (不可原地紧凑: 线程执行顺序不定, 写前部槽位会覆盖别的线程还没读到的天体)
// 输出位置: 块内 BlockScan 前缀 + 每块一次 atomicAdd; 避免每体一次全局原子造成的串行化。
__global__ void k_remove_outside(const float* x, const float* y, const float* vx, const float* vy, const float* m,
                                 float* ox, float* oy, float* ovx, float* ovy, float* om,
                                 int n, int* counter, float bound, int cap) {
  typedef cub::BlockScan<int, SBLK> BS;
  __shared__ typename BS::TempStorage tmp;
  __shared__ int sbase;
  int i = blockIdx.x * SBLK + threadIdx.x;
  int keep = (i < n && fabsf(x[i]) <= bound && fabsf(y[i]) <= bound) ? 1 : 0;
  int excl = 0, agg = 0;
  BS(tmp).ExclusiveSum(keep, excl, agg);
  if (threadIdx.x == 0) sbase = atomicAdd(counter, agg);
  __syncthreads();
  if (keep) {
    int k = sbase + excl;
    if (k < cap) { ox[k] = x[i]; oy[k] = y[i]; ovx[k] = vx[i]; ovy[k] = vy[i]; om[k] = m[i]; }
  }
}

// ---------------- 碰撞合并 ----------------
// 判据: dist < r_A + r_B (半径带最小值下限); 合并后质量 mA+mB, 位置与速度按动量守恒合成。
//
// 分趟流水:
//   1) compact 压缩出参与配对的天体子集 (轻粒子开关关时 = 重天体; 开时 = 全体),
//      同时得到轻天体半径上界 rmax。
//   2) 配对 (claim): 轻合并关时只对重天体 O(N_H²) 全配对 (通常重天体很少);
//      轻合并开时全部天体用 GPU 均匀网格 (cell ≥ 2·rmax, 每体只查自身+8 邻格),
//      网格超尺寸时回退 O(N²); 认领关系: owner[j]=i 表示 j 被 i 吞并。
//   3) resolve 链指针压平到根 (链严格递减必终止), scatter 不再逐链走。
//   4) scatter 按根聚合 (双精度累加器) → writeback 映射回原下标紧凑写出。
// 之所以 claim/scatter 不能合成一趟: 链式场景 (A 吞 B、B 又吞 C) 里, B 被 A 吞并后
// 就不再是扫描主体, 它认领的 C 若在同一趟里已被吸收, 就会随 B 一起消失, 总质量不守恒
// (实测 300 → 200)。分趟后 C 的归属由 owner 链决定, 与扫描顺序无关。
//
// 轻合并网格的正确性: 接触要求 dist < r_A+r_B ≤ 2·rmax; 桶边长 CELL ≥ 2·rmax 时,
// 接触两体的桶坐标差 ≤ 1 → 必在同桶或 8 邻桶内 (用原子 head/next 链表建桶, 不用 CUB 排序)。
// 网格桶数超上限时回退朴素 O(N²), 结果语义不变只是慢。
constexpr float BODY_R0 = 0.0032f;     // 与 Web 版 radius_of 一致
constexpr float BODY_RMIN = 1e-6f;     // 半径下限: 只对极小质量生效 (m ≲ 3e-14·ρ); 渲染侧另有 1px 屏幕下限, 碰撞只用物理值
constexpr float LIGHT_MASS = 2.0f;     // 轻粒子不参与合并 (气体行为)

// 碰撞体积: r = ∛(m / (k·ρ)), 取 k=1 使 ρ=1 时等于原版 0.0032·∛m。
// ρ 越大 → 同质量半径越小 → 碰撞更"稀疏"(需要更近才接触)。
__device__ __forceinline__ float body_radius(float m, float rho) {
  return fmaxf(BODY_R0 * cbrtf(m / rho), BODY_RMIN);
}

// cudaMemset 按字节填充, 对 int 数组会得到 0x01010101 而非 1 —— atomicCAS 的值比较会失效
__global__ void k_fill_int(int* p, int v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

// 统计重天体数 (m >= LIGHT_MASS): 块内归约 + 每块一次原子加
// n 从设备侧读 (writeback 的存活计数), 省一次 D2H 往返。
__global__ void k_count_heavy(const float* __restrict__ m, const int* __restrict__ nptr, int* out) {
  __shared__ int sm[SBLK];
  int n = *nptr;
  int i = blockIdx.x * SBLK + threadIdx.x;
  sm[threadIdx.x] = (i < n && m[i] >= LIGHT_MASS) ? 1 : 0;
  __syncthreads();
  for (int off = SBLK / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) sm[threadIdx.x] += sm[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0 && sm[0]) atomicAdd(out, sm[0]);
}

// 合并流水分段计时 (DBG_PROF=1): 全局静态, 避免 lambda 模板在 cicc 上的问题
static double g_merge_t[8];
static const char* g_merge_tn[8] = {"count","compact","heavy","light","resolve","scatter","writeback","tail"};
static int g_merge_np = 0;
static bool g_merge_prof = false;
static std::chrono::steady_clock::time_point g_merge_prev;
#define MERGE_LAP(name) do { \
  if (!g_merge_prof) break; \
  auto _now = std::chrono::steady_clock::now(); \
  if (g_merge_np == 0) g_merge_prev = _now; \
  double _ms = std::chrono::duration<double, std::milli>(_now - g_merge_prev).count(); \
  if (g_merge_np < 8) { g_merge_t[g_merge_np] += _ms; g_merge_tn[g_merge_np] = name; g_merge_np++; } \
  g_merge_prev = _now; \
} while(0)

// ---------------- 配对子集压缩 (claim 前置) ----------------
// claim 只在"参与配对"的天体间进行: 开关关 → 只有重天体 (m ≥ LIGHT_MASS);
// 开关开 → 全体。压缩后 claim/scatter 的规模从 N 降到 nP (参与配对数),
// 星云场景 (绝大多数是轻粒子、开关常关) 收益最大。
// 布局 (两阶段, 避免竞态): map[0..nH) = 重天体, map[nH..nH+nL) = 轻天体;
// k_merge_count 只数数, k_merge_compact 按已定稿的 nH 偏移写 map。
// 计数/压缩: 参与配对 = 重天体 (恒) + 轻天体 (仅开关开)。
// 开关关时轻天体不进 map (不参与合并), 但 writeback 阶段要原样保留 —— 
// 由 k_merge_writeback 的"保留段"处理 (见下)。
__global__ void k_merge_count(const float* __restrict__ m, int n, int lightMerge, int* cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool heavy = m[i] >= LIGHT_MASS;
  if (!lightMerge && !heavy) return;
  atomicAdd(cnt + (heavy ? 0 : 1), 1);
}
__global__ void k_merge_compact(const float* __restrict__ m, int n, int lightMerge,
                                int* cnt, int* map) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool heavy = m[i] >= LIGHT_MASS;
  if (!lightMerge && !heavy) return;
  // 段内序号: cnt[2]/cnt[3] 是 compact 阶段的写游标 (host 已清零)
  int k = atomicAdd(heavy ? cnt + 2 : cnt + 3, 1);
  map[heavy ? k : (cnt[0] + k)] = i;
}
// 保留段: 开关关时的轻天体 (不配对但保留)。map2[0..nKeep) = 原下标。
__global__ void k_merge_keep(const float* __restrict__ m, int n, int* map2, int* cntKeep) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (m[i] >= LIGHT_MASS) return;             // 重天体走配对路径
  int k = atomicAdd(cntKeep, 1);
  map2[k] = i;
}

// ---- 轻合并均匀网格 (GPU) ----
__device__ __forceinline__ unsigned f2o(float f) {
  unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__global__ void k_grid_init(unsigned* st) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    st[0] = 0xffffffffu; st[1] = 0; st[2] = 0xffffffffu; st[3] = 0; st[4] = 0;
  }
}
__global__ void k_merge_grid_stats(const float* x, const float* y, const float* m,
                                   int n, float rho, unsigned* st) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned ox = f2o(x[i]), oy = f2o(y[i]), orr = f2o(body_radius(m[i], rho));
  atomicMin(st + 0, ox); atomicMax(st + 1, ox);
  atomicMin(st + 2, oy); atomicMax(st + 3, oy);
  atomicMax(st + 4, orr);
}
__global__ void k_grid_link(const float* x, const float* y, int n,
                            float xmin, float ymin, float invCell, int nx, int ny,
                            int* head, int* next) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int cx = (int)((x[i] - xmin) * invCell);
  int cy = (int)((y[i] - ymin) * invCell);
  cx = max(0, min(nx - 1, cx)); cy = max(0, min(ny - 1, cy));
  int c = cy * nx + cx;
  next[i] = atomicExch(head + c, i);
}
__global__ void k_merge_claim_grid(const float* x, const float* y, const float* m,
                                   int n, float rho, float xmin, float ymin, float invCell,
                                   int nx, int ny, const int* head, const int* next,
                                   int* owner, int* alive) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int cx = (int)((x[i] - xmin) * invCell);
  int cy = (int)((y[i] - ymin) * invCell);
  cx = max(0, min(nx - 1, cx)); cy = max(0, min(ny - 1, cy));
  float xi = x[i], yi = y[i], ri = body_radius(m[i], rho);
  for (int oy = -1; oy <= 1; oy++) {
    int yy = cy + oy;
    if (yy < 0 || yy >= ny) continue;
    for (int ox = -1; ox <= 1; ox++) {
      int xx = cx + ox;
      if (xx < 0 || xx >= nx) continue;
      int c = yy * nx + xx;
      for (int j = head[c]; j != -1; j = next[j]) {
        if (j <= i) continue;
        float dx = x[j] - xi, dy = y[j] - yi;
        float rr = ri + body_radius(m[j], rho);
        if (dx * dx + dy * dy >= rr * rr) continue;
        if (!atomicCAS(alive + j, 1, 0)) continue;
        owner[j] = i;
      }
    }
  }
}

// claim (快速路径): 原版语义, 直接下标 (无 compact/map 间接)。
// 小 n 时分段路径的固定开销 (count/compact/keep/多段 claim) 占比大, 走这条单 kernel 路径。
__global__ void k_merge_claim_fast(const float* __restrict__ x, const float* __restrict__ y,
                                   const float* __restrict__ m, int n, int lightMerge,
                                   int* owner, int* alive, float rho) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!lightMerge && m[i] < LIGHT_MASS) return;
  float ri = body_radius(m[i], rho);
  float xi = x[i], yi = y[i];
  for (int j = i + 1; j < n; j++) {
    if (!lightMerge && m[j] < LIGHT_MASS) continue;
    float dx = x[j] - xi, dy = y[j] - yi;
    float rr = ri + body_radius(m[j], rho);
    if (dx * dx + dy * dy >= rr * rr) continue;
    if (!atomicCAS(alive + j, 1, 0)) continue;
    owner[j] = i;
  }
}

// claim (重段): 原版 O(N²) 语义, 在压缩子集 [0..nH) 上进行。
__global__ void k_merge_claim_pair(const float* __restrict__ x, const float* __restrict__ y,
                                   const float* __restrict__ m, int base,
                                   const int* __restrict__ cnt,
                                   const int* __restrict__ map,
                                   int* owner, int* alive, float rho) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int n = cnt[0];   // 重段长度 (压缩下标 0..n-1)
  if (t >= n) return;
  int oi = map[base + t];                       // 原下标 (仅用于读 x/y/m)
  float xi = x[oi], yi = y[oi], ri = body_radius(m[oi], rho);
  // 认领方向: 压缩下标小者 (t) 认领大者 (j2) → owner[j2] = t (j2 的根是 t)。
  // alive/owner 全程压缩下标; 链严格递减 (j2 > t) 必终止。
  for (int j2 = t + 1; j2 < n; j2++) {
    int oj = map[base + j2];
    float dx = x[oj] - xi, dy = y[oj] - yi;
    float rr = ri + body_radius(m[oj], rho);
    if (dx * dx + dy * dy >= rr * rr) continue;
    if (!atomicCAS(alive + j2, 1, 0)) continue;  // 被认领者 j2 的 alive (压缩下标)
    owner[j2] = t;                               // j2 的根 = t (压缩下标)
  }
}

// owner 链压平: 认领只发生在下标大者认领小者, 链严格递减必终止; 压平后 scatter O(1) 找根
__global__ void k_merge_resolve(int* owner, int n, const int* __restrict__ cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lim = cnt ? cnt[0] + cnt[1] : n;
  if (i >= lim || i >= n) return;
  int p = owner[i];
  if (p < 0) return;
  int gp = owner[p];
  while (gp >= 0) { owner[i] = gp; p = gp; gp = owner[p]; }
  owner[i] = p;
}

// scatter: 每个天体归到压平后的根, atomicAdd 累加 (质量, 质量×位置, 质量×速度)。
// 相比"每个根全量扫描"的 O(N²) 在大规模下是数量级的差别 (20k 体: 7.3ms → <1ms)。
// 位置与速度用"质量和归一化"形式累加, 等价于逐次动量守恒合并。
__global__ void k_merge_scatter(const float* __restrict__ x, const float* __restrict__ y,
                                const float* __restrict__ vx, const float* __restrict__ vy,
                                const float* __restrict__ m, int n,
                                const int* __restrict__ cnt,
                                const int* __restrict__ map,
                                const int* __restrict__ owner,
                                double* acc) {              // 每根 5 个 double: [m, m*x, m*y, m*vx, m*vy]
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int lim = cnt ? cnt[0] + cnt[1] : n;
  if (i >= lim || i >= n) return;
  int r = owner[i];
  if (r < 0) r = i;
  // 分段路径: i/r 是压缩下标, 读 x/y/m 用 map 还原; 快速路径 (cnt=null) i 即原下标
  int oi = cnt ? map[i] : i;
  double mi = (double)m[oi];
  double* a = acc + 5 * (size_t)r;
  atomicAdd(a + 0, mi);
  atomicAdd(a + 1, mi * x[oi]);
  atomicAdd(a + 2, mi * y[oi]);
  atomicAdd(a + 3, mi * vx[oi]);
  atomicAdd(a + 4, mi * vy[oi]);
}

// writeback: 累加器结果写回紧凑缓冲。只有质量 > 0 的根才是存活者。
// 保留段 (开关关时的轻天体): 从 keepMap 原样拷贝, 不经过累加器。
__global__ void k_merge_writeback(const double* __restrict__ acc, int n,
                                  const int* __restrict__ cnt,
                                  const float* __restrict__ x, const float* __restrict__ y,
                                  const float* __restrict__ vx, const float* __restrict__ vy,
                                  const float* __restrict__ m,
                                  const int* __restrict__ keepMap,
                                  float* ox, float* oy, float* ovx, float* ovy, float* om,
                                  int* counter, int cap) {
  typedef cub::BlockScan<int, SBLK> BS;
  __shared__ typename BS::TempStorage tmp;
  __shared__ int sbase;
  int i = blockIdx.x * SBLK + threadIdx.x;
  int nP = cnt ? cnt[0] + cnt[1] : n;
  int nKeep = cnt ? cnt[5] : 0;
  int emit = 0;
  float fm = 0.f, fx = 0.f, fy = 0.f, fvx = 0.f, fvy = 0.f;
  if (i < nP) {
    // 参与合并的段: 只有质量 > 0 的根才是存活者
    const double* a = acc + 5 * (size_t)i;
    double mt = a[0];
    if (mt > 0.0) {
      emit = 1;
      fm = (float)mt;
      fx = (float)(a[1] / mt); fy = (float)(a[2] / mt);
      fvx = (float)(a[3] / mt); fvy = (float)(a[4] / mt);
    }
  } else if (i < nP + nKeep) {
    // 保留段: 开关关时的轻天体, 原样保留
    int o = keepMap[i - nP];
    emit = 1;
    fm = m[o]; fx = x[o]; fy = y[o]; fvx = vx[o]; fvy = vy[o];
  }
  int excl = 0, agg = 0;
  BS(tmp).ExclusiveSum(emit, excl, agg);
  if (threadIdx.x == 0) sbase = atomicAdd(counter, agg);
  __syncthreads();
  if (emit) {
    int k = sbase + excl;
    if (k < cap) { om[k] = fm; ox[k] = fx; oy[k] = fy; ovx[k] = fvx; ovy[k] = fvy; }
  }
}




// 最大速度平方 + 位置 AABB 一次归约。AABB 用于给"局域流速网格"定域, 避免用 bound
// (可能远大于实际云团) 导致网格过粗、局域平均退化成全局平均。
// 排序编码: float 位模式按 IEEE 顺序比较 (负数取反, 正数翻符号位)。
__host__ __device__ inline unsigned fenc(float f) {
#ifdef __CUDA_ARCH__
  unsigned u = __float_as_uint(f);
#else
  unsigned u;
  memcpy(&u, &f, 4);
#endif
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__host__ __device__ inline float fdec(unsigned u) {
  u = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float f;
  memcpy(&f, &u, 4);
  return f;
#endif
}
// out: [0]=v²max, [1]=xmin, [2]=xmax, [3]=ymin, [4]=ymax (后四者编码为有序 unsigned)
__global__ void k_frame_stats(const float* __restrict__ x, const float* __restrict__ y,
                              const float* __restrict__ vx, const float* __restrict__ vy,
                              int n, unsigned* out) {
  __shared__ unsigned sv[256], sx0[256], sx1[256], sy0[256], sy1[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned v2 = 0, x0 = 0xFFFFFFFFu, x1 = 0u, y0 = 0xFFFFFFFFu, y1 = 0u;
  if (i < n) {
    float a = vx[i], b = vy[i];
    v2 = __float_as_uint(a * a + b * b);
    x0 = x1 = fenc(x[i]);
    y0 = y1 = fenc(y[i]);
  }
  int t = threadIdx.x;
  sv[t] = v2; sx0[t] = x0; sx1[t] = x1; sy0[t] = y0; sy1[t] = y1;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (t < off) {
      int j = t + off;
      sv[t] = max(sv[t], sv[j]);
      sx0[t] = min(sx0[t], sx0[j]); sx1[t] = max(sx1[t], sx1[j]);
      sy0[t] = min(sy0[t], sy0[j]); sy1[t] = max(sy1[t], sy1[j]);
    }
    __syncthreads();
  }
  if (t == 0) {
    atomicMax(out + 0, sv[0]);
    atomicMin(out + 1, sx0[0]); atomicMax(out + 2, sx1[0]);
    atomicMin(out + 3, sy0[0]); atomicMax(out + 4, sy1[0]);
  }
}

// 局域平均流速: 每个网格单元累加 (Σvx, Σvy, 计数), 供相对速率扣除共同流动。
// 流动是光滑场, 大 N 时按 stride 抽样估计即可 (采样均值是格内均值的无偏估计),
// 避免百万体每帧 300 万次原子加。
__global__ void k_grid_flow(const float* __restrict__ x, const float* __restrict__ y,
                            const float* __restrict__ vx, const float* __restrict__ vy,
                            int ns, int stride, float4* cells, int gd,
                            float xmin, float ymin, float invCell) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= ns) return;
  int i = j * stride;
  int cx = (int)((x[i] - xmin) * invCell);
  int cy = (int)((y[i] - ymin) * invCell);
  cx = cx < 0 ? 0 : (cx >= gd ? gd - 1 : cx);
  cy = cy < 0 ? 0 : (cy >= gd ? gd - 1 : cy);
  float4* c = cells + cy * gd + cx;
  atomicAdd(&c->x, vx[i]);
  atomicAdd(&c->y, vy[i]);
  atomicAdd(&c->z, 1.f);
}

// 相对速率直方图: v_rel = |v - v_cell|
__global__ void k_hist_speed_rel(const float* __restrict__ x, const float* __restrict__ y,
                                 const float* __restrict__ vx, const float* __restrict__ vy,
                                 int n, const float4* __restrict__ cells, int gd,
                                 float xmin, float ymin, float invCell,
                                 unsigned* bins, float inv, int nb) {
  __shared__ unsigned sm[256];
  for (int i = threadIdx.x; i < nb; i += blockDim.x) sm[i] = 0;
  __syncthreads();
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    int cx = (int)((x[idx] - xmin) * invCell);
    int cy = (int)((y[idx] - ymin) * invCell);
    cx = cx < 0 ? 0 : (cx >= gd ? gd - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= gd ? gd - 1 : cy);
    float4 c = cells[cy * gd + cx];
    float invc = c.z > 0.f ? 1.f / c.z : 0.f;
    float a = vx[idx] - c.x * invc, b = vy[idx] - c.y * invc;
    int bin = (int)(sqrtf(a * a + b * b) * inv);
    if (bin >= nb) bin = nb - 1;
    if (bin < 0) bin = 0;
    atomicAdd(&sm[bin], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nb; i += blockDim.x)
    if (sm[i]) atomicAdd(&bins[i], sm[i]);
}

// 最大速度平方归约 (v²>=0, 用位模式的 unsigned atomicMax, 避免 float atomicMax 限制)
__global__ void k_max_speed2(const float* vx, const float* vy, int n, unsigned* out) {
  __shared__ unsigned sm[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned v2 = 0;
  if (i < n) {
    float a = vx[i], b = vy[i];
    v2 = __float_as_uint(a * a + b * b);
  }
  sm[threadIdx.x] = v2;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) sm[threadIdx.x] = max(sm[threadIdx.x], sm[threadIdx.x + off]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(out, sm[0]);
}

__global__ void k_mom_sum(const float* vx, const float* vy, const float* m, int n,
                          double* sx, double* sy, double* sm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(sx, (double)vx[i] * m[i]);
  atomicAdd(sy, (double)vy[i] * m[i]);
  atomicAdd(sm, (double)m[i]);
}
__global__ void k_mom_sub(float* vx, float* vy, double px, double py, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  vx[i] -= (float)px; vy[i] -= (float)py;
}

__global__ void k_preview(float* pb, int* pnc, const float* x, const float* y, const float* m,
                          int n, float x0, float y0, float vx0, float vy0, float dt,
                          int steps, float g, float eps2, int maxpts) {
  if (blockIdx.x || threadIdx.x) return;
  int cnt = 0;
  float px = x0, py = y0, vx = vx0, vy = vy0;
  if (n <= 0) { *pnc = 0; return; }
  pb[0] = px; pb[1] = py; cnt = 1;
  for (int s = 0; s < steps && cnt < maxpts; s++) {
    float ax = 0.f, ay = 0.f;
    for (int j = 0; j < n; j++) {
      float dx = x[j] - px, dy = y[j] - py;
      float d2 = dx * dx + dy * dy + eps2;
      float w = g * m[j] * inv_sqrt3(d2);
      ax += dx * w; ay += dy * w;
    }
    vx += ax * dt; vy += ay * dt;
    px += vx * dt; py += vy * dt;
    pb[2 * cnt] = px; pb[2 * cnt + 1] = py;
    cnt++;
  }
  *pnc = cnt;
}


// 大 N 的轨迹预览复用已建好的四叉树: 每步只访问几十个节点, 与 N 无关。
// (直接两两求对的单线程版本是 O(N·480), 40 万天时一次鼠标拖动会卡 ~200 ms)
__global__ void k_preview_bh(float* pb, int* pnc, const float4* __restrict__ nF,
                             const int2* __restrict__ nC, const int* __restrict__ lastIdx,
                             const float4* __restrict__ sb,
                             float x0, float y0, float vx0, float vy0, float dt,
                             int steps, float g, float eps2, float theta2, int maxpts) {
  if (blockIdx.x || threadIdx.x) return;
  int cnt = 0;
  float px = x0, py = y0, vx = vx0, vy = vy0;
  pb[0] = px; pb[1] = py; cnt = 1;
  int st[64];
  for (int s = 0; s < steps && cnt < maxpts; s++) {
    float ax = 0.f, ay = 0.f;
    int sp = 0;
    st[sp++] = 0;
    while (sp > 0) {
      int id = st[--sp];
      float4 F = __ldg(&nF[id]);
      int2 C = __ldg(&nC[id]);
      float dx = F.y - px, dy = F.z - py;
      float d2 = dx * dx + dy * dy + eps2;
      if (C.y >= 0) {                       // 内部节点
        float side = 2.0f * F.w;
        if (side * side < theta2 * d2) {
          float w = g * F.x * inv_sqrt3(d2);
          ax += dx * w; ay += dy * w;
        } else {
          int c1 = C.x + C.y;
          for (int c = C.x; c < c1; c++) st[sp++] = c;
        }
      } else if (C.y == -1) {               // 单体叶
        float w = g * F.x * inv_sqrt3(d2);
        ax += dx * w; ay += dy * w;
      } else {                              // 最深一层多体叶: 逐体精确
        int c1 = C.x + C.y;
        for (int c = C.x; c < c1; c++) {
          int j = lastIdx[c];
          float4 bj = __ldg(&sb[j]);
          float ddx = bj.x - px, ddy = bj.y - py;
          float dd2 = ddx * ddx + ddy * ddy + eps2;
          float w = g * bj.z * inv_sqrt3(dd2);
          ax += ddx * w; ay += ddy * w;
        }
      }
    }
    vx += ax * dt; vy += ay * dt;
    px += vx * dt; py += vy * dt;
    pb[2 * cnt] = px; pb[2 * cnt + 1] = py;
    cnt++;
  }
  *pnc = cnt;
}

// ---------------- 包围盒 (设备端, 避免每步回读主机) ----------------
__global__ void k_bbox_reset(unsigned* bb) {
  bb[0] = 0xFFFFFFFFu; bb[1] = 0; bb[2] = 0xFFFFFFFFu; bb[3] = 0;
}
__device__ __forceinline__ unsigned fkey(float f) {
  unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);   // 单调映射
}
__global__ void k_bbox(const float* x, const float* y, int n, unsigned* bb) {
  __shared__ unsigned sm[4][32];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned kx0 = 0xFFFFFFFFu, kx1 = 0, ky0 = 0xFFFFFFFFu, ky1 = 0;
  if (i < n) { kx0 = kx1 = fkey(x[i]); ky0 = ky1 = fkey(y[i]); }
  for (int off = 16; off > 0; off >>= 1) {
    kx0 = min(kx0, __shfl_down_sync(0xFFFFFFFFu, kx0, off));
    kx1 = max(kx1, __shfl_down_sync(0xFFFFFFFFu, kx1, off));
    ky0 = min(ky0, __shfl_down_sync(0xFFFFFFFFu, ky0, off));
    ky1 = max(ky1, __shfl_down_sync(0xFFFFFFFFu, ky1, off));
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { sm[0][warp] = kx0; sm[1][warp] = kx1; sm[2][warp] = ky0; sm[3][warp] = ky1; }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned a0 = 0xFFFFFFFFu, a1 = 0, b0 = 0xFFFFFFFFu, b1 = 0;
    int nw = (blockDim.x + 31) >> 5;
    for (int w = 0; w < nw; w++) {
      a0 = min(a0, sm[0][w]); a1 = max(a1, sm[1][w]);
      b0 = min(b0, sm[2][w]); b1 = max(b1, sm[3][w]);
    }
    atomicMin(bb + 0, a0); atomicMax(bb + 1, a1);
    atomicMin(bb + 2, b0); atomicMax(bb + 3, b1);
  }
}
__device__ __forceinline__ float funkey(unsigned k) {
  return (k & 0x80000000u) ? __uint_as_float(k & 0x7FFFFFFFu) : __uint_as_float(~k);
}
__global__ void k_bbox_final(const unsigned* bb, DBox* box) {
  if (threadIdx.x || blockIdx.x) return;
  float xmin = funkey(bb[0]), xmax = funkey(bb[1]);
  float ymin = funkey(bb[2]), ymax = funkey(bb[3]);
  float ext = fmaxf(xmax - xmin, ymax - ymin);
  if (!(ext > 0.f)) ext = 1.f;
  box->xmin = xmin; box->ymin = ymin; box->ext = ext;
  box->rootHalf = 0.55f * ext + 0.01f;
}

// 融合: pack_aos + morton key + iota order (原 3 个 kernel → 1, 少 2 次 launch/读)
__global__ void k_pack_morton(float4* aos, uint32_t* keys, int* order,
                              const float* __restrict__ x, const float* __restrict__ y,
                              const float* __restrict__ m, int n, const DBox* box) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float xi = x[i], yi = y[i], mi = m[i];
  aos[i] = make_float4(xi, yi, mi, 0.f);
  float inv = 65535.0f / box->ext;
  uint32_t u = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (xi - box->xmin) * inv));
  uint32_t v = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (yi - box->ymin) * inv));
  keys[i] = part1by1(u) | (part1by1(v) << 1);
  order[i] = i;
}
// 融合: gather4 + init0 + root + levInfo[0] (原 3 kernel + 每次 H2D 拷贝 → 1 kernel)
__global__ void k_gather_init(float4* sb, const float4* aos, const int* orderS, int* idxA, int n,
                              const DBox* box, float4* nF, int2* nC, int2* levInfo) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    sb[i] = __ldg(&aos[orderS[i]]);
    idxA[i] = i;
  }
  if (i == 0) {
    float rh = box->rootHalf;
    if (n == 1) { float4 b = sb[0]; nF[0] = make_float4(b.z, b.x, b.y, rh); nC[0] = make_int2(0, -1); }
    else        { nF[0] = make_float4(0.f, 0.f, 0.f, rh);       nC[0] = make_int2(0, 0); }
    levInfo[0] = make_int2(0, 1);
  }
}
// 统计最深 multi-leaf 的最大粒子数: 用于长时演化自适应加深树
// (离群体撑大 AABB + 引力坍缩使固定树的深层叶子膨胀 → 逐体精确两两求和 O(Σk²) 爆炸)
__global__ void k_leaf_max(const int2* __restrict__ nC, int nNodes, int* out) {
  __shared__ int sm[NWARP];
  int v = 0;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nNodes; j += blockDim.x * gridDim.x) {
    int c = nC[j].y;
    if (c <= -2) { int k = -c - 1; if (k > v) v = k; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    int o = __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (o > v) v = o;
  }
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    int m = 0;
    #pragma unroll
    for (int w = 0; w < NWARP; w++) if (sm[w] > m) m = sm[w];
    if (m > 0) atomicMax(out, m);
  }
}
// 长时演化自适应树深: 最深 multi-leaf 超过此规模后用一步前的统计加深树深
// (每层 2bit/轴 → 致密区叶子粒子数约 /4; 一步延迟对分钟级演化无影响)
static bool g_adaptDepth = true;
static int* g_leafMaxDev = nullptr;
static int* g_leafMaxHost = nullptr;
constexpr int ADAPT_LEAF_MAX = 2048;

void bh_accel(int n, float g, float eps2) {
  int D = T.maxDepth;
  int G = (n + 255) / 256;
  if (g_adaptDepth && !g_leafMaxDev) {
    CK(cudaMalloc(&g_leafMaxDev, 4));
    CK(cudaMallocHost(&g_leafMaxHost, 4));
    *g_leafMaxHost = 0;
  }
  // 溢出标志 (pinned 主机影子, 用于本层同步后检查)
  static int* d_ov = nullptr;
  static int* h_ov = nullptr;
  if (!d_ov) { CK(cudaMalloc(&d_ov, 4)); CK(cudaMallocHost(&h_ov, 4)); *h_ov = 0; }
  k_bbox_reset<<<1, 1>>>(T.bb);
  k_bbox<<<G, 256>>>(dPX, dPY, n, T.bb);
  k_bbox_final<<<1, 1>>>(T.bb, T.box);
  k_pack_morton<<<G, 256>>>(T.aos, T.keys, T.order, dPX, dPY, dMS, n, T.box);
  size_t tmp = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, tmp, T.keys, T.keysS, T.order, T.orderS, n);
  cub::DeviceRadixSort::SortPairs(scratch(tmp), tmp, T.keys, T.keysS, T.order, T.orderS, n);

  int lastLevel = 0;
  bool overflow = false;
  for (int attempt = 0; attempt < 20; attempt++) {
    overflow = false;
    *h_ov = 0;
    CK(cudaMemsetAsync(d_ov, 0, 4));
    // 每次尝试都从排序结果重建: gather_init 重置根节点与 idx=iota (失败层不写节点)
    k_gather_init<<<G, 256>>>(T.sb, T.aos, T.orderS, T.idx, n, T.box, T.nF, T.nC, T.levInfo);
    T.lastIdx = T.idx;
    lastLevel = 0;
    if (n > 1) {
      int m = n, cur = -1, baseL = 1;
      for (int L = 1; L <= D; L++) {
        int shift = 32 - 2 * L;
        int nb = (m + SBLK - 1) / SBLK;
        int isLast = (L == D) ? 1 : 0;
        const uint32_t* kin = (cur < 0) ? T.keysS : T.keysA[cur];
        uint32_t* kout = T.keysA[(cur < 0) ? 0 : (cur ^ 1)];
        int* pout = T.parA[(cur < 0) ? 0 : (cur ^ 1)];
        const int* pin = (cur < 0) ? nullptr : T.parA[cur];
        k_count_groups<<<nb, SBLK>>>(kin, shift, m, T.btot, T.bAlive, isLast ? 0 : 1);
        k_block_off<<<1, 1024>>>(T.boffA, T.d_nNodes, T.btot, nb);
        if (!isLast) k_block_off<<<1, 1024>>>(T.boffC, T.d_mActive, T.bAlive, nb);
        k_build_level<<<nb, SBLK>>>(kin, T.idx, shift, m, baseL,
                                    T.boffA, T.boffC, T.d_nNodes, T.starts,
                                    kout, T.idx2, pout, isLast ? 0 : 1);
        int nlinkBlocks = std::min(nb, 512);
        if (nlinkBlocks < 1) nlinkBlocks = 1;
        k_make_link<<<nlinkBlocks, SBLK>>>(T.starts, T.d_nNodes, T.idx, pin, baseL, L, T.box,
                                           isLast, T.sb, T.nF, T.nC, T.levInfo,
                                           T.maxNodes, d_ov);
        CK(cudaMemcpyAsync(h_ov, d_ov, 4, cudaMemcpyDeviceToHost));
        lastLevel = L;
        if (isLast) break;
        CK(cudaMemcpyAsync(T.h_mActive, T.d_mActive, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpyAsync(T.h_lev, T.levInfo, sizeof(int2) * (D + 2), cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(0));
        if (*h_ov) { overflow = true; break; }
        if (g_adaptDepth && g_leafMaxHost) {
          // 上一步末尾入队的 leaf-max D2H 已被本次 level-1 同步等到
          int lm = *g_leafMaxHost;
          *g_leafMaxHost = 0;
          if (lm > ADAPT_LEAF_MAX && T.hostNodes < T.maxNodes / 2) {
            int need = 0;
            float ratio = (float)lm / (float)ADAPT_LEAF_MAX;
            while (ratio > 1.f && need < 8) { ratio *= 0.25f; need++; }
            int nd = std::min(16, D + need);
            if (nd > D) { D = nd; if (D > T.maxDepth) T.maxDepth = D; }
          }
        }
        int mNext = *T.h_mActive;
        int nodesNext = T.h_lev[L].x + T.h_lev[L].y;
        if (mNext == 0) break;
        if (nodesNext > T.maxNodes - 8) { overflow = true; break; }   // 下一层容量不足: 扩容重建, 不留半成品内部节点
        std::swap(T.idx, T.idx2);
        cur = (cur < 0) ? 0 : (cur ^ 1);
        m = mNext;
        baseL = nodesNext;
      }
    }
    if (!overflow) {
      // last 层的溢出拷贝在本流中先于 hostLevBase 入队, 同步拷贝会等它完成
      T.lastIdx = T.idx;
      T.lastLevel = lastLevel;
      CK(cudaMemcpy(T.hostLevBase, T.levInfo, sizeof(int2) * (D + 2), cudaMemcpyDeviceToHost));
      if (*h_ov) overflow = true;
      else {
        T.hostNodes = (n <= 1) ? 1 : (T.hostLevBase[lastLevel].x + T.hostLevBase[lastLevel].y);
        break;
      }
    }
    // 容量不足: 先扩容并重建整棵树 (不保留半成品); 上限 9N+64 (D<=16 的理论充分上界)
    long long N = n;
    long long cap6 = 6 * N + 64, cap9 = 9 * N + 64;
    long long want = (T.maxNodes < cap6) ? cap6 : cap9;
    int oldMax = T.maxNodes;
    if (want > cap9) want = cap9;
    if (!T.growNodes((int)std::min<long long>(want, 2000000000LL))) {
      // 显存不足: 降低树深重试, 防止 OOB 写
      if (D > 4) { D--; if (T.maxDepth > D) T.maxDepth = D; continue; }
      fprintf(stderr, "bh_accel: node capacity overflow (n=%d max=%d), aborting tree build\n", n, oldMax);
      return;
    }
  }
  if (overflow) {
    fprintf(stderr, "bh_accel: node capacity overflow persisted (n=%d max=%d)\n", n, T.maxNodes);
    return;
  }
  for (int L = lastLevel - 1; L >= 0; L--) {
    int nn = T.hostLevBase[L].y;
    if (nn <= 0) continue;
    int ag = (nn + 255) / 256;
    if (ag < 1) ag = 1;
    if (ag > 256) ag = 256;
    k_aggregate<<<ag, 256>>>(T.levInfo, L, T.nF, T.nC);
  }
  int travGrid = (n + 255) / 256;
  if (travGrid > 65535) travGrid = 65535;
  k_bh_accel<<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb, T.orderS, dA, n, g, eps2, 1.0f);
  if (g_adaptDepth && g_leafMaxDev && T.hostNodes > 1) {
    CK(cudaMemsetAsync(g_leafMaxDev, 0, 4));
    int Gs = (T.hostNodes + 255) / 256;
    k_leaf_max<<<Gs, 256>>>(T.nC, T.hostNodes, g_leafMaxDev);
    CK(cudaMemcpyAsync(g_leafMaxHost, g_leafMaxDev, 4, cudaMemcpyDeviceToHost));
  }
}

}  // namespace

namespace sim {

// 读 /proc/meminfo 的 MemAvailable (字节); 失败返回 0
static long long host_mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.compare(0, 14, "MemAvailable:") == 0) {
      long long kb = atoll(line.c_str() + 14);
      return kb * 1024;
    }
  }
  return 0;
}

long long engine_max_bodies() {
  cudaFree(0);   // 确保上下文建立, cudaMemGetInfo 才有效
  size_t freeB = 0, totalB = 0;
  if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return 2LL * 1024 * 1024;   // 回退旧默认
  // GPU 侧每体占用 (字节): 状态+双缓冲+加速度 48 + BH 树 ~200 + merge 累加器 48 + CUB 排序临时 ~20 ≈ 316, 取 350 留余量
  const long long PER_BODY_GPU = 350;
  long long capGpu = (long long)((double)freeB * 0.85) / PER_BODY_GPU;
  // 主机侧每体占用 (字节): hostStage (cap*12, 仅 staging 回退路径) + 初始化时
  // add_bodies 的 5 个 vector 瞬时峰值 (cap*20) + Qt/GL 杂项 ≈ 取 64 留余量。
  // 关键: 多进程并发时各自按"当时可用内存"估算会同时超配 → OOM。
  // 这里只约束单进程, 并发协调交给使用方 (见 README: 不要同时开多个大 N 实例)。
  const long long PER_BODY_HOST = 64;
  long long capHost = 64LL * 1024 * 1024;   // 读不到 meminfo 时不设限
  long long avail = host_mem_available();
  if (avail > 0) capHost = (long long)((double)avail * 0.6) / PER_BODY_HOST;
  long long cap = capGpu < capHost ? capGpu : capHost;
  if (cap < 65536) cap = 65536;
  if (cap > 64LL * 1024 * 1024) cap = 64LL * 1024 * 1024;   // 整数安全上限
  return cap;
}

void init(int maxN) {
  g_maxN = maxN;
  // 自适应树深: 天体越多, 结构形成后局部密度越高, 浅树最深层 multi-leaf 的逐体精确
  // 两两求和会按叶子内粒子数线性膨胀 → 长时演化后期性能悬崖。
  // 实测 (RTX 3050, 星云旋转盘长时演化):
  //   50k: depth=8 后期 14.4ms → depth=9 6.1ms → depth=10 1.95ms
  //   100k: depth=9 后期 4.5ms → depth=10 2.9ms
  //   1M: depth=9 约 10s 演化时超过 120s 卡死 → depth=10/11 稳定
  // 规则: 10 层起步 (≤1M), 每 4 倍粒子数再加深一层 (≤4M→11, ≤16M→12, 上限 16)。
  // 环境变量 NBHDEPTH 仍可覆盖 (稠密核对时按需调深)。
  int depth = 10;
  while (depth < 16 && g_maxN > (1048576LL << (2 * (depth - 10)))) depth++;
  T.maxDepth = depth;
  g_adaptDepth = true;
  if (const char* ad = getenv("NBHADAPT")) { if (atoi(ad) == 0) g_adaptDepth = false; }
  if (const char* d = getenv("NBHDEPTH")) {
    int v = atoi(d);
    if (v >= 4 && v <= 16) { T.maxDepth = v; g_adaptDepth = false; }
  }
  if (g_leafMaxHost) *g_leafMaxHost = 0;
  CK(cudaMalloc(&dPX, (size_t)maxN * 4)); CK(cudaMalloc(&dPY, (size_t)maxN * 4));
  CK(cudaMalloc(&dPZ, (size_t)maxN * 4));
  CK(cudaMalloc(&dVX, (size_t)maxN * 4)); CK(cudaMalloc(&dVY, (size_t)maxN * 4));
  CK(cudaMalloc(&dVZ, (size_t)maxN * 4));
  CK(cudaMalloc(&dMS, (size_t)maxN * 4));
  CK(cudaMalloc(&dPX2, (size_t)maxN * 4)); CK(cudaMalloc(&dPY2, (size_t)maxN * 4));
  CK(cudaMalloc(&dVX2, (size_t)maxN * 4)); CK(cudaMalloc(&dVY2, (size_t)maxN * 4));
  CK(cudaMalloc(&dMS2, (size_t)maxN * 4));
  CK(cudaMalloc(&dA, (size_t)maxN * 8));
  CK(cudaMalloc(&dAX, (size_t)maxN * 4)); CK(cudaMalloc(&dAY, (size_t)maxN * 4));
  CK(cudaMalloc(&dAZ, (size_t)maxN * 4));
  CK(cudaMalloc(&dSP, (size_t)maxN * 4));   // 粒子种类
  CK(cudaMalloc(&dColor, (size_t)maxN * 4)); // 夸克色荷
  CK(cudaMalloc(&dClaim, (size_t)maxN * 4)); // 湮灭配对占用标记
  CK(cudaMalloc(&dPB, 480 * 2 * 4));
  CK(cudaMallocHost(&hPB, 480 * 2 * 4));
  CK(cudaEventCreate(&evA)); CK(cudaEventCreate(&evB));
}

void shutdown() {
  T.freeAll();
  for (float* p : {dPX2, dPY2, dVX2, dVY2, dMS2}) if (p) cudaFree(p);
  if (dSP) { cudaFree(dSP); dSP = nullptr; }
  if (dColor) { cudaFree(dColor); dColor = nullptr; }
  if (dClaim) { cudaFree(dClaim); dClaim = nullptr; }
  if (d_flux) { cudaFree(d_flux); d_flux = nullptr; }
  if (d_fluxCnt) { cudaFree(d_fluxCnt); d_fluxCnt = nullptr; }
  for (float* p : {dPZ, dVZ, dAZ}) if (p) cudaFree(p);
  if (g_scratch) { cudaFree(g_scratch); g_scratch = nullptr; }
  if (g_leafMaxDev) { cudaFree(g_leafMaxDev); g_leafMaxDev = nullptr; }
  if (g_leafMaxHost) { cudaFreeHost(g_leafMaxHost); g_leafMaxHost = nullptr; }
}

void clear() { g_n = 0; g_heavyCount = 0; g_treeValid = false; }

int add_bodies(const float* x, const float* y, const float* vx, const float* vy,
               const float* m, int count) {
  int room = std::min(count, g_maxN - g_n);
  if (room <= 0) return 0;
  CK(cudaMemcpy(dPX + g_n, x, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPY + g_n, y, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVX + g_n, vx, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVY + g_n, vy, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dMS + g_n, m, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dPZ + g_n, 0, (size_t)room * 4));   // z=0 (2D 引力模式)
  CK(cudaMemset(dVZ + g_n, 0, (size_t)room * 4));
  CK(cudaMemset(dSP + g_n, 0, (size_t)room * 4));   // 默认种类 0 (引力模式不用种类)
  CK(cudaMemset(dColor + g_n, 0xFF, (size_t)room * 4));   // 默认色荷 -1 (非夸克)
  for (int i = 0; i < room; i++) if (m[i] >= LIGHT_MASS) g_heavyCount++;
  g_n += room;
  g_treeValid = false;   // 天体/质量变化后旧 BH 树不可再用于预览
  return room;
}

// 带粒子种类 + 色荷的批量追加 (粒子物理模式)
int add_bodies_full(const float* x, const float* y, const float* vx, const float* vy,
                    const float* m, const int* species, const int* color, int count) {
  int room = add_bodies(x, y, vx, vy, m, count);
  if (room > 0) {
    if (species) CK(cudaMemcpy(dSP + (g_n - room), species, (size_t)room * 4, cudaMemcpyHostToDevice));
    if (color)   CK(cudaMemcpy(dColor + (g_n - room), color, (size_t)room * 4, cudaMemcpyHostToDevice));
  }
  return room;
}

// 3D 版: 带 z/vz 的批量追加 (粒子物理模式)
int add_bodies_full3(const float* x, const float* y, const float* z,
                     const float* vx, const float* vy, const float* vz,
                     const float* m, const int* species, const int* color, int count) {
  int room = add_bodies(x, y, vx, vy, m, count);
  if (room > 0) {
    int base = g_n - room;
    if (z)  CK(cudaMemcpy(dPZ + base, z, (size_t)room * 4, cudaMemcpyHostToDevice));
    if (vz) CK(cudaMemcpy(dVZ + base, vz, (size_t)room * 4, cudaMemcpyHostToDevice));
    if (species) CK(cudaMemcpy(dSP + base, species, (size_t)room * 4, cudaMemcpyHostToDevice));
    if (color)   CK(cudaMemcpy(dColor + base, color, (size_t)room * 4, cudaMemcpyHostToDevice));
  }
  return room;
}

// 带粒子种类的批量追加 (粒子物理模式; 色荷默认 -1)
int add_bodies_kind(const float* x, const float* y, const float* vx, const float* vy,
                    const float* m, const int* species, int count) {
  return add_bodies_full(x, y, vx, vy, m, species, nullptr, count);
}

int add_body(float x, float y, float vx, float vy, float m) {
  return add_bodies(&x, &y, &vx, &vy, &m, 1);
}

int max_bodies() { return g_maxN; }

void remove_outside(float bound) {
  if (g_n == 0) return;
  static int* d_cnt = nullptr;
  if (!d_cnt) { CK(cudaMalloc(&d_cnt, 8)); }
  CK(cudaMemset(d_cnt, 0, 8));   // [1] = 新计数
  int G = (g_n + 255) / 256;
  k_remove_outside<<<G, 256>>>(dPX, dPY, dVX, dVY, dMS, dPX2, dPY2, dVX2, dVY2, dMS2,
                              g_n, d_cnt + 1, bound, g_maxN);
  int nh = 0;
  CK(cudaMemcpy(&nh, d_cnt + 1, 4, cudaMemcpyDeviceToHost));  // 同步: kernel 完成后才交换
  g_n = nh;
  std::swap(dPX, dPX2); std::swap(dPY, dPY2);
  std::swap(dVX, dVX2); std::swap(dVY, dVY2); std::swap(dMS, dMS2);
  g_treeValid = false;   // 移除了越界天体, 旧树索引/质量已失效
}

// 碰撞合并 host 侧流水:
//   轻合并开: 均匀网格 claim (大 N) / 朴素 claim (极小 N) → resolve → scatter → writeback
//   轻合并关: 分段 compact 重天体 → claim 重天体全配对 → writeback, 轻天体原样保留
// 与 remove_outside 同样用双缓冲写回 —— 原地紧凑会覆盖别的线程尚未读取的槽位。
static inline float o2f_st(unsigned o) {
  unsigned u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  float f; memcpy(&f, &u, 4); return f;
}
void merge() {
  if (g_n < 2) return;
  // 轻合并关时, 重天体 < 2 则不存在任何可合并对 (轻天体不参与, 单重天体也无对手):
  // 星云/宇宙等全轻粒子场景直接跳过整条 7~10 kernel + D2H 同步流水。
  if (!g_lightMerge && g_heavyCount < 2) return;
  g_treeValid = false;   // merge 可能改变位置/质量
  static bool s_profInit = false;
  if (!s_profInit) { g_merge_prof = getenv("DBG_PROF") != nullptr; s_profInit = true; }
  g_merge_np = 0;
  static int* d_owner = nullptr;
  static int* d_alive = nullptr;
  static double* d_acc = nullptr;
  static int* d_cnt = nullptr;      // [0]=nH [1]=nL [2..3]=compact 写游标 [4]=存活计数
  static int* d_map = nullptr;      // 压缩下标 → 原下标 (重段在前, 轻段在后)
  static int cap = 0;
  if (cap < g_maxN) {
    if (d_owner) { cudaFree(d_owner); cudaFree(d_alive); cudaFree(d_acc); cudaFree(d_map); }
    CK(cudaMalloc(&d_owner, (size_t)g_maxN * 4));
    CK(cudaMalloc(&d_alive, (size_t)g_maxN * 4));
    CK(cudaMalloc(&d_acc, (size_t)g_maxN * 5 * sizeof(double)));
    CK(cudaMalloc(&d_map, (size_t)g_maxN * 4));
    cap = g_maxN;
  }
  static int* d_keep = nullptr;   // 保留段映射 (开关关时的轻天体)
  if (!d_cnt) { CK(cudaMalloc(&d_cnt, 8 * 4)); CK(cudaMalloc(&d_keep, (size_t)g_maxN * 4)); }
  int G = (g_n + 255) / 256;
  int lm = g_lightMerge ? 1 : 0;

  // ---- 快速路径: 轻合并开 (大 N 用均匀网格, 小 N 朴素 O(N²)); 或极小 N 无分段开销 ----
  // 开关关时分段路径保留: compact 把 claim 规模从 N 降到重天体数 nH。
  constexpr int FAST_N = 8192;
  if (lm == 1 || g_n < FAST_N) {
    k_fill_int<<<G, 256>>>(d_alive, 1, g_n);
    k_fill_int<<<G, 256>>>(d_owner, -1, g_n);
    CK(cudaMemset(d_acc, 0, (size_t)g_n * 5 * sizeof(double)));
    CK(cudaMemset(d_cnt + 4, 0, 12));   // [4]=存活计数 [5]=保留计数(未用) [6]=重天体计数
    bool gridUsed = false;
    if (lm == 1 && g_n >= 1024) {
      static int* d_head = nullptr;
      static int capHead = 0;
      static unsigned* d_st = nullptr;
      if (!d_st) CK(cudaMalloc(&d_st, 20));
      k_grid_init<<<1, 1>>>(d_st);
      k_merge_grid_stats<<<G, 256>>>(dPX, dPY, dMS, g_n, g_rho, d_st);
      unsigned hs[5];
      CK(cudaMemcpy(hs, d_st, 20, cudaMemcpyDeviceToHost));
      float xmin = o2f_st(hs[0]), xmax = o2f_st(hs[1]);
      float ymin = o2f_st(hs[2]), ymax = o2f_st(hs[3]);
      float rmax = o2f_st(hs[4]);
      if (rmax > 0.f && std::isfinite(rmax) && std::isfinite(xmin) && std::isfinite(xmax) &&
          std::isfinite(ymin) && std::isfinite(ymax)) {
        // cell > 2*rmax 留 2.5% 余量, 接触对必落在同格或 8 邻格
        float invCell = 1.f / (2.05f * rmax);
        long long nx = (long long)floor((double)(xmax - xmin) * invCell) + 1;
        long long ny = (long long)floor((double)(ymax - ymin) * invCell) + 1;
        if (nx < 1) nx = 1; if (ny < 1) ny = 1;
        const long long MAX_CELLS = 1LL << 24;   // 64MB 上限; 超限回退 O(N²)
        if (nx <= (1 << 20) && ny <= (1 << 20) && nx * ny <= MAX_CELLS) {
          int cells = (int)(nx * ny);
          if (capHead < cells) {
            if (d_head) cudaFree(d_head);
            CK(cudaMalloc(&d_head, (size_t)cells * 4));
            capHead = cells;
          }
          CK(cudaMemsetAsync(d_head, 0xFF, (size_t)cells * 4));
          k_grid_link<<<G, 256>>>(dPX, dPY, g_n, xmin, ymin, invCell, (int)nx, (int)ny, d_head, d_map);
          k_merge_claim_grid<<<G, 256>>>(dPX, dPY, dMS, g_n, g_rho, xmin, ymin, invCell,
                                         (int)nx, (int)ny, d_head, d_map, d_owner, d_alive);
          gridUsed = true;
        }
      }
    }
    if (!gridUsed) k_merge_claim_fast<<<G, 256>>>(dPX, dPY, dMS, g_n, lm, d_owner, d_alive, g_rho);
    k_merge_resolve<<<G, 256>>>(d_owner, g_n, nullptr);
    k_merge_scatter<<<G, 256>>>(dPX, dPY, dVX, dVY, dMS, g_n, nullptr, nullptr, d_owner, d_acc);
    k_merge_writeback<<<G, 256>>>(d_acc, g_n, nullptr, dPX, dPY, dVX, dVY, dMS,
                                  nullptr, dPX2, dPY2, dVX2, dVY2, dMS2,
                                  d_cnt + 4, g_maxN);
    k_count_heavy<<<G, 256>>>(dMS2, d_cnt + 4, d_cnt + 6);
    int out[3] = {0, 0, 0};
    CK(cudaMemcpy(out, d_cnt + 4, 12, cudaMemcpyDeviceToHost));
    std::swap(dPX, dPX2); std::swap(dPY, dPY2);
    std::swap(dVX, dVX2); std::swap(dVY, dVY2); std::swap(dMS, dMS2);
    g_n = out[0];
    g_heavyCount = out[2];
    return;
  }

  // ---- 1) 计数 + 压缩 (全程 GPU, host 不同步 —— kernel 规模用 g_n 上界,
  //         实际工作数由 kernel 从 d_cnt 读; 避免 D2H 同步打断流水线) ----
  CK(cudaMemset(d_cnt, 0, 6 * 4));
  k_merge_count<<<G, 256>>>(dMS, g_n, lm, d_cnt);
  CK(cudaMemset(d_cnt + 2, 0, 8));        // compact 写游标
  k_merge_compact<<<G, 256>>>(dMS, g_n, lm, d_cnt, d_map);
  // 保留段: 开关关时的轻天体 (不配对但保留); 开关开时 nKeep=0
  if (!lm) {
    CK(cudaMemset(d_cnt + 5, 0, 4));      // d_cnt[5] = 保留计数
    k_merge_keep<<<G, 256>>>(dMS, g_n, d_keep, d_cnt + 5);
  }
  MERGE_LAP("compact");
  CK(cudaMemset(d_cnt + 4, 0, 4));        // 存活计数 (writeback 用)
  // alive 必须用内核写: cudaMemset 按字节填充, 对 int 得到 0x01010101, 会让 atomicCAS 比较失效
  k_fill_int<<<G, 256>>>(d_alive, 1, g_n);
  k_fill_int<<<G, 256>>>(d_owner, -1, g_n);
  CK(cudaMemset(d_acc, 0, (size_t)g_n * 5 * sizeof(double)));

  // ---- 2) 重天体全配对 (语义与原版一致; kernel 内 n=cnt[0], 空转线程直接退出) ----
  k_merge_claim_pair<<<G, 256>>>(dPX, dPY, dMS, 0, d_cnt, d_map,
                                 d_owner, d_alive, g_rho);
  MERGE_LAP("heavy");
  if (g_merge_prof) { cudaDeviceSynchronize(); }   // 分段同步: 暴露各 kernel 真实耗时

  // ---- 3) resolve → scatter → writeback (规模 g_n 上界, kernel 内按 cnt 截断) ----
  k_merge_resolve<<<G, 256>>>(d_owner, g_n, d_cnt);
  MERGE_LAP("resolve");
  k_merge_scatter<<<G, 256>>>(dPX, dPY, dVX, dVY, dMS, g_n, d_cnt, d_map, d_owner, d_acc);
  MERGE_LAP("scatter");
  CK(cudaMemset(d_cnt + 6, 0, 4));   // d_cnt[6] = 重天体计数
  k_merge_writeback<<<G, 256>>>(d_acc, g_n, d_cnt, dPX, dPY, dVX, dVY, dMS,
                                d_keep, dPX2, dPY2, dVX2, dVY2, dMS2,
                                d_cnt + 4, g_maxN);
  MERGE_LAP("writeback");
  k_count_heavy<<<G, 256>>>(dMS2, d_cnt + 4, d_cnt + 6);
  int out[3] = {0, 0, 0};
  CK(cudaMemcpy(out, d_cnt + 4, 12, cudaMemcpyDeviceToHost));
  MERGE_LAP("tail");
  std::swap(dPX, dPX2); std::swap(dPY, dPY2);
  std::swap(dVX, dVX2); std::swap(dVY, dVY2); std::swap(dMS, dMS2);
  g_n = out[0];
  g_heavyCount = out[2];
  if (g_merge_prof) {
    static int c = 0;
    if (++c % 20 == 1) {
      fprintf(stderr, "PROF:");
      for (int i = 0; i < g_merge_np; i++) fprintf(stderr, " %s=%.2f", g_merge_tn[i], g_merge_t[i] / 20);
      fprintf(stderr, "\n");
      for (int i = 0; i < 8; i++) g_merge_t[i] = 0;
    }
  }
}

void merge_once() { merge(); }

// ---------------- 二进制存档 ----------------
// 布局 (小端):
//   v1/v2/v3: "NBSV" | int32 版本(1/2/3) | int32 天数 | n×stride(20/24/32) 旧 test 存档
//   v4: "NBSV" | int32 版本=4 | int32 天数 | int32 bodyStride | int32 metaSize
//       | PhysicsParams(128B) | n×bodyStride
//   test bodyStride=32: (x,y,z,vx,vy,vz,m float32 + species int32); 另可读 main v4 stride=20
// 天数由主机侧维护, 经 sim_set_days(double) 传入; 整数天写头部 days,
// 小数部分写 PhysicsParams.daysFrac (微天, 兼容旧 v4 reserved 槽位)，读档无损恢复。
static double g_daysValue = 0.0;
static double g_loadedDays = 0.0;
static long long g_lastSaveBytes = 0;
static PhysicsParams g_saveParams{};
static bool g_saveParamsSet = false;
static PhysicsParams g_loadedParams{};
static bool g_loadHadParams = false;

void sim_set_days(double d) { g_daysValue = (std::isfinite(d) && d >= 0.0) ? d : 0.0; }
double loaded_days() { return g_loadedDays; }
long long last_save_bytes() { return g_lastSaveBytes; }

PhysicsParams default_physics_params() {
  PhysicsParams p{};
  p.gravity = 0.01f; p.softening = 0.03f; p.timeScale = 1.f; p.bound = 200.f;
  p.rho = 1.f; p.cloudMass = 1.f; p.cloudDensity = 1.f;
  p.pkE = 0.05f; p.pkB = 0.005f; p.pAlphaS = 0.05f; p.pSigma = 0.5f;
  p.pkW = 0.0002f; p.prConf = 0.16f; p.prWeak = 0.05f; p.latticeBeta = 2.3f;
  p.massSlider = 59; p.preset = 0; p.flags = PHYS_FLAG_AUTOSPEED;
  p.cloudCount = 200; p.nebulaN = 6000; p.universeN = 20000;
  p.particleN = 400; p.fireSpecies = 0; p.fireCount = 60;
  p.fireRU = 45; p.fireRD = 30; p.fireRE = 25;
  p.nucZ = 6; p.nucN = 6; p.nucQ = 0; p.latticeSweeps = 2; p.daysFrac = 0;
  return p;
}
void set_save_params(const PhysicsParams& p) { g_saveParams = p; g_saveParamsSet = true; }
PhysicsParams get_save_params() { return g_saveParamsSet ? g_saveParams : default_physics_params(); }
const PhysicsParams& loaded_params() { return g_loadedParams; }
bool last_load_had_params() { return g_loadHadParams; }

static bool valid_physics_params(const PhysicsParams& p) {
  auto pos = [](float v) { return std::isfinite(v) && v > 0.f; };
  auto nonneg = [](float v) { return std::isfinite(v) && v >= 0.f; };
  if (!pos(p.gravity) || !pos(p.softening) || !pos(p.timeScale) || !pos(p.bound) ||
      !pos(p.rho) || !pos(p.cloudMass) || !pos(p.cloudDensity)) return false;
  if (!nonneg(p.pkE) || !nonneg(p.pkB) || !nonneg(p.pAlphaS) || !nonneg(p.pSigma) ||
      !nonneg(p.pkW) || !pos(p.prConf) || !pos(p.prWeak) || !pos(p.latticeBeta)) return false;
  if (p.massSlider < 0 || p.massSlider > 100) return false;
  if (p.preset < -1 || p.preset > 15) return false;
  if (p.cloudCount < 1 || p.cloudCount > 1000000) return false;
  if (p.nebulaN < 0 || p.universeN < 0 || p.nebulaN > 100000000 || p.universeN > 100000000) return false;
  if (p.particleN < 1 || p.particleN > 100000000) return false;
  if (p.fireSpecies < 0 || p.fireSpecies > 64) return false;
  if (p.fireCount < 0 || p.fireCount > 100000) return false;
  if (p.fireRU < 0 || p.fireRU > 100 || p.fireRD < 0 || p.fireRD > 100 ||
      p.fireRE < 0 || p.fireRE > 100) return false;
  if (p.nucZ < 1 || p.nucZ > 118 || p.nucN < 0 || p.nucN > 300 ||
      p.nucQ < -10 || p.nucQ > 118) return false;
  if (p.latticeSweeps < 1 || p.latticeSweeps > 1000) return false;
  if (p.daysFrac < -500000 || p.daysFrac > 500000) return false;
  return true;
}

int save_state(FILE* fp) {
  g_lastSaveBytes = 0;
  PhysicsParams pp = g_saveParamsSet ? g_saveParams : default_physics_params();
  if (!g_saveParamsSet) {
    pp.rho = g_rho;
    if (g_lightMerge) pp.flags |= PHYS_FLAG_LIGHTMERGE;
    else pp.flags &= ~PHYS_FLAG_LIGHTMERGE;
  }
  if (g_particleMode) pp.flags |= PHYS_FLAG_PARTICLEMODE;
  else pp.flags &= ~PHYS_FLAG_PARTICLEMODE;
  // 把精确天数拆成 整数天(头) + 微天小数(参数块兼容槽位)
  int days = (int)floor(g_daysValue + 0.5);
  pp.daysFrac = (int)lround((g_daysValue - (double)days) * 1e6);
  if (pp.daysFrac < -500000) pp.daysFrac = -500000;
  if (pp.daysFrac > 500000) pp.daysFrac = 500000;
  if (!valid_physics_params(pp)) return -1;
  char magic[4] = {'N', 'B', 'S', 'V'};
  int ver = 4, stride = 32, metaBytes = (int)sizeof(PhysicsParams);
  if (fwrite(magic, 1, 4, fp) != 4) return -1;
  if (fwrite(&ver, 4, 1, fp) != 1) return -1;
  if (fwrite(&days, 4, 1, fp) != 1) return -1;
  if (fwrite(&stride, 4, 1, fp) != 1) return -1;
  if (fwrite(&metaBytes, 4, 1, fp) != 1) return -1;
  if (fwrite(&pp, sizeof(pp), 1, fp) != 1) return -1;
  const long long header = 20 + (long long)sizeof(pp);
  if (g_n == 0) { g_lastSaveBytes = header; return days; }
  // 逐数组取回再交织, 避免设备端拼装
  std::vector<float> xs(g_n), ys(g_n), zs(g_n), vxs(g_n), vys(g_n), vzs(g_n), ms(g_n);
  std::vector<int> sps(g_n);
  CK(cudaMemcpy(xs.data(), dPX, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ys.data(), dPY, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(zs.data(), dPZ, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vxs.data(), dVX, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vys.data(), dVY, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vzs.data(), dVZ, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ms.data(), dMS, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(sps.data(), dSP, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  std::vector<char> rec((size_t)g_n * 32);
  for (int i = 0; i < g_n; i++) {
    char* p = rec.data() + (size_t)32 * i;
    float* f = reinterpret_cast<float*>(p);
    f[0] = xs[i]; f[1] = ys[i]; f[2] = zs[i];
    f[3] = vxs[i]; f[4] = vys[i]; f[5] = vzs[i]; f[6] = ms[i];
    *reinterpret_cast<int*>(p + 28) = sps[i];
  }
  if (fwrite(rec.data(), 1, (size_t)g_n * 32, fp) != (size_t)g_n * 32) return -1;
  g_lastSaveBytes = header + (long long)g_n * 32;
  return days;
}

int load_state(FILE* fp) {
  char magic[4];
  if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "NBSV", 4) != 0) return -1;
  int ver = 0, days = 0;
  if (fread(&ver, 4, 1, fp) != 1) return -1;
  if (fread(&days, 4, 1, fp) != 1) return -1;
  int stride = 32;
  int bodyKind = 3;   // 1: 2D 20B, 2: 2D24(sp), 3: 3D32(sp)
  PhysicsParams pp{};
  bool hadParams = false;
  double exactDays = (double)days;
  if (ver == 1) { stride = 20; bodyKind = 1; }
  else if (ver == 2) { stride = 24; bodyKind = 2; }
  else if (ver == 3) { stride = 32; bodyKind = 3; }
  else if (ver == 4) {
    int st = 0, mb = 0;
    if (fread(&st, 4, 1, fp) != 1 || fread(&mb, 4, 1, fp) != 1) return -1;
    if ((st != 32 && st != 20) || mb < (int)sizeof(PhysicsParams)) return -1;
    if (fread(&pp, sizeof(pp), 1, fp) != 1) return -1;
    if (mb > (int)sizeof(pp) && fseek(fp, mb - (int)sizeof(pp), SEEK_CUR) != 0) return -1;
    if (!valid_physics_params(pp)) return -1;
    stride = st;
    bodyKind = (st == 32) ? 3 : 1;
    exactDays = (double)days + (double)pp.daysFrac * 1e-6;
    hadParams = true;
  } else return -1;
  long cur = ftell(fp);
  fseek(fp, 0, SEEK_END);
  long end = ftell(fp);
  fseek(fp, cur, SEEK_SET);
  long nbytes = end - cur;
  if (nbytes < 0 || nbytes % stride != 0) return -1;
  int n = (int)(nbytes / stride);
  auto applyParams = [&]() {
    if (hadParams) {
      g_loadedParams = pp; g_loadHadParams = true;
      g_saveParams = pp; g_saveParamsSet = true;
      set_rho(pp.rho);
      set_light_merge((pp.flags & PHYS_FLAG_LIGHTMERGE) != 0);
      set_particle_mode((pp.flags & PHYS_FLAG_PARTICLEMODE) != 0);
      set_particle_params(pp.pkE, pp.pkB, pp.pAlphaS, pp.pSigma, pp.pkW, pp.prConf, pp.prWeak);
    } else {
      g_loadHadParams = false;
    }
  };
  if (n == 0) { g_n = 0; g_heavyCount = 0; g_daysValue = exactDays; g_loadedDays = exactDays; g_treeValid = false; applyParams(); return days; }
  if (n > g_maxN) return -1;
  // 流式两趟读取 (支持旧 v1/v2/v3 与 v4 stride20/32): 主机内存固定 CHUNK 级, 先全量
  // 数值校验再写 GPU; 恶意稀疏文件/NaN/Inf/负质量在首块即拒绝且不覆盖当前状态。
  long bodyPos = ftell(fp);
  if (bodyPos < 0) return -1;
  constexpr int CHUNK = 16384;
  auto parseRec = [&](const char* p, float& ox, float& oy, float& oz,
                      float& ovx, float& ovy, float& ovz, float& om, int& osp) -> bool {
    const float* f = reinterpret_cast<const float*>(p);
    oz = 0.f; ovz = 0.f; osp = 0;
    if (bodyKind == 3) {
      ox = f[0]; oy = f[1]; oz = f[2];
      ovx = f[3]; ovy = f[4]; ovz = f[5]; om = f[6];
      osp = *reinterpret_cast<const int*>(p + 28);
    } else if (bodyKind == 2) {
      ox = f[0]; oy = f[1]; ovx = f[2]; ovy = f[3]; om = f[4];
      osp = *reinterpret_cast<const int*>(p + 20);
    } else {  // v1 / main v4 stride20
      ox = f[0]; oy = f[1]; ovx = f[2]; ovy = f[3]; om = f[4];
    }
    const float LIM = 1e12f, MMAX = 1e18f;
    if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
        !std::isfinite(ovx) || !std::isfinite(ovy) || !std::isfinite(ovz) ||
        !std::isfinite(om)) return false;
    if (std::fabs(ox) > LIM || std::fabs(oy) > LIM || std::fabs(oz) > LIM ||
        std::fabs(ovx) > LIM || std::fabs(ovy) > LIM || std::fabs(ovz) > LIM ||
        om <= 0.f || om > MMAX) return false;
    return true;
  };
  std::vector<char> rec((size_t)CHUNK * stride);
  for (int base = 0; base < n; base += CHUNK) {
    int cnt = std::min(CHUNK, n - base);
    size_t need = (size_t)cnt * stride;
    if (fread(rec.data(), 1, need, fp) != need) return -1;
    for (int k = 0; k < cnt; k++) {
      float x0, y0, z0, vx0, vy0, vz0, m0; int sp0;
      if (!parseRec(rec.data() + (size_t)k * stride, x0, y0, z0, vx0, vy0, vz0, m0, sp0)) return -1;
    }
  }
  if (fseek(fp, bodyPos, SEEK_SET) != 0) return -1;
  std::vector<float> xs(CHUNK), ys(CHUNK), zs(CHUNK), vxs(CHUNK), vys(CHUNK), vzs(CHUNK), ms(CHUNK);
  std::vector<int> sps(CHUNK), cols(CHUNK);
  int heavy = 0, qcol = 0;
  for (int base = 0; base < n; base += CHUNK) {
    int cnt = std::min(CHUNK, n - base);
    size_t need = (size_t)cnt * stride;
    if (fread(rec.data(), 1, need, fp) != need) return -1;
    for (int k = 0; k < cnt; k++) {
      if (!parseRec(rec.data() + (size_t)k * stride, xs[k], ys[k], zs[k],
                    vxs[k], vys[k], vzs[k], ms[k], sps[k])) return -1;
      if (ms[k] >= LIGHT_MASS) heavy++;
      // 色荷不存盘: 按夸克出现顺序循环赋 0/1/2 (合法的色单态着色), 非夸克 -1
      if (sps[k] == 0 || sps[k] == 1) cols[k] = (qcol++) % 3;
      else cols[k] = -1;
    }
    size_t off = (size_t)base;
    CK(cudaMemcpy(dPX + off, xs.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPY + off, ys.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPZ + off, zs.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dVX + off, vxs.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dVY + off, vys.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dVZ + off, vzs.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dMS + off, ms.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSP + off, sps.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dColor + off, cols.data(), (size_t)cnt * 4, cudaMemcpyHostToDevice));
  }
  g_n = 0;
  g_heavyCount = heavy;
  g_n = n;
  g_daysValue = exactDays; g_loadedDays = exactDays;
  g_treeValid = false;   // 读档替换了全部状态
  applyParams();
  return days;
}

int fetch_all(float* x, float* y, float* vx, float* vy, float* m, int cap) {
  int k = std::min(g_n, cap);
  if (k <= 0) return 0;
  CK(cudaMemcpy(x, dPX, k * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y, dPY, k * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vx, dVX, k * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vy, dVY, k * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(m, dMS, k * 4, cudaMemcpyDeviceToHost));
  return k;
}

int fetch_species(int* sp, int cap) {
  int k = std::min(g_n, cap);
  if (k <= 0) return 0;
  CK(cudaMemcpy(sp, dSP, k * 4, cudaMemcpyDeviceToHost));
  return k;
}

// 生成色流管线段 (端点 x0,y0,z0,x1,y1,z1), 返回到 hostOut 的线段数
int build_flux(float* hostOut, int capSeg) {
  constexpr int FLUX_CAP = 65536;
  if (!d_flux) { CK(cudaMalloc(&d_flux, (size_t)FLUX_CAP * 6 * 4)); CK(cudaMalloc(&d_fluxCnt, 4)); }
  if (g_n == 0) return 0;
  int cap = std::min(capSeg, FLUX_CAP);
  CK(cudaMemset(d_fluxCnt, 0, 4));
  int G = (g_n + 255) / 256;
  k_flux<<<G, 256>>>(dPX, dPY, dPZ, dSP, dColor, g_n, g_prConf * g_prConf, d_flux, d_fluxCnt, cap);
  int cnt = 0;
  CK(cudaMemcpy(&cnt, d_fluxCnt, 4, cudaMemcpyDeviceToHost));
  cnt = std::min(cnt, cap);
  if (cnt > 0) CK(cudaMemcpy(hostOut, d_flux, (size_t)cnt * 6 * 4, cudaMemcpyDeviceToHost));
  return cnt;
}

// ---------------- 粒子物理模式开关/参数 ----------------
void set_particle_mode(bool on) { g_particleMode = on; }
bool particle_mode() { return g_particleMode; }
void set_particle_params(float kE, float kB, float alphaS, float sigma, float kW,
                         float rConf, float rWeak) {
  g_pkE = kE; g_pkB = kB; g_pAlphaS = alphaS; g_pSigma = sigma; g_pkW = kW;
  g_prConf = rConf; g_prWeak = rWeak;
}

void zero_momentum() {
  if (g_n == 0) return;
  static double* d_mom = nullptr;
  if (!d_mom) CK(cudaMalloc(&d_mom, 24));
  CK(cudaMemset(d_mom, 0, 24));
  int G = (g_n + 255) / 256;
  // 质量也在 GPU 上归约: 原来为求总质量把整个 m[] 拷回主机 (百万体 4MB, 千万体 40MB)
  k_mom_sum<<<G, 256>>>(dVX, dVY, dMS, g_n, d_mom, d_mom + 1, d_mom + 2);
  double mom[3];
  CK(cudaMemcpy(mom, d_mom, 24, cudaMemcpyDeviceToHost));
  double mt = mom[2];
  if (mt <= 0) return;
  k_mom_sub<<<G, 256>>>(dVX, dVY, mom[0] / mt, mom[1] / mt, g_n);
}

void step(float dt, float g, float eps) {
  if (g_n == 0) return;
  CK(cudaEventRecord(evA));
  if (!g_particleMode) merge();
  float e2 = eps * eps;
  int G = (g_n + 255) / 256;
  if (g_particleMode) {
    // 粒子物理模式 (3D): 直和四种力; 不做合并/建树 (小规模)
    g_mode = 2;
    g_treeValid = false;
    k_particle<<<G, 256>>>(dPX, dPY, dPZ, dVX, dVY, dVZ, dMS, dSP, dColor, dAX, dAY, dAZ, g_n, e2,
                           g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, g_prConf, g_prWeak);
  } else if (g_n <= DIRECT_LIMIT) {
    g_mode = 0;
    g_treeValid = false;
    int G = (g_n + 255) / 256;
    k_direct<<<G, 256>>>(dPX, dPY, dMS, dA, g_n, g, e2);
  } else {
    g_mode = 1;
    T.alloc(g_n);
    bh_accel(g_n, g, e2);
    g_treeValid = true;
  }
  if (g_particleMode) {
    k_integrate3<<<G, 256>>>(dPX, dPY, dPZ, dVX, dVY, dVZ, dAX, dAY, dAZ, g_n, dt);
    // 正负电子湮灭: e+ + e- (r<0.05) → 2γ
    CK(cudaMemset(dClaim, 0, (size_t)g_n * 4));
    k_annihilate<<<G, 256>>>(dPX, dPY, dPZ, dVX, dVY, dVZ, dSP, dClaim, g_n, 0.0025f, 1.2f);
  } else {
    k_integrate<<<G, 256>>>(dPX, dPY, dVX, dVY, dA, g_n, dt);
    merge();
  }
  CK(cudaEventRecord(evB));
  g_ev_timed = true;
}

int count() { return g_n; }

Stats stats() {
  Stats s;
  s.n = g_n;
  s.mode = g_mode;
  s.nodes = (g_mode == 1) ? T.hostNodes : 0;
  s.lastLevel = T.lastLevel;
  // 非阻塞取耗时: 事件已完成才更新, 否则沿用上一帧数值。
  // 原来的 cudaEventSynchronize 每帧都把主机卡到 merge 跑完, 白白丢掉一帧的 CPU/GPU 重叠。
  if (g_ev_timed) {
    cudaError_t e = cudaEventQuery(evB);
    if (e == cudaSuccess) CK(cudaEventElapsedTime(&g_step_ms, evA, evB));
    else if (e == cudaErrorNotReady) cudaGetLastError();   // 清掉 NotReady, 避免粘滞错误
    else CK(e);
  }
  s.step_ms = g_step_ms;
  return s;
}

// 当前最大速率 (世界单位/秒), 供主机侧做"下一步位移"自适应限速
float max_speed() {
  if (g_n == 0) return 0.f;
  static unsigned* d_max = nullptr;
  if (!d_max) CK(cudaMalloc(&d_max, 4));
  CK(cudaMemset(d_max, 0, 4));
  int G = (g_n + 255) / 256;
  k_max_speed2<<<G, 256>>>(dVX, dVY, g_n, d_max);
  unsigned u = 0;
  CK(cudaMemcpy(&u, d_max, 4, cudaMemcpyDeviceToHost));
  unsigned bits = u;
  float v2;
  memcpy(&v2, &bits, 4);
  return sqrtf(v2);
}

// 相对速率 q 分位数。绝对速率会把"整个云团共同在动"也算进去 (整体漂移、旋转盘、
// 哈勃膨胀流), 限速器于是随尺度/预设漂移、把整体演化拖慢。这里先按网格估出局域
// 平均流速, 再统计 |v - v_local| 的分位数, 只对粒子相对邻近流体的运动限速。
// 网格覆盖粒子实际 AABB (与 bound 无关), 每格平均约 16 个粒子。
float speed_percentile(float q) {
  if (g_n == 0 || q <= 0.f) return 0.f;
  const int NB = 256;
  static unsigned* d_fs = nullptr;     // [0]=v²max, [1..4]=AABB 有序编码
  static float4* d_cells = nullptr;
  static unsigned* d_bins = nullptr;
  static int cellsCap = 0;
  if (!d_fs) CK(cudaMalloc(&d_fs, 5 * 4));
  if (!d_bins) CK(cudaMalloc(&d_bins, NB * 4));

  // ① 一次归约取回 vmax + AABB (唯一需要同步的 20 字节)
  // 初始化用异步 memset: cudaMemcpy(H2D) 是阻塞调用, 会先等前面排队的物理 kernel 跑完,
  // 等于在帧首多插一次全流水线排空。
  CK(cudaMemsetAsync(d_fs, 0, 20));
  CK(cudaMemsetAsync(d_fs + 1, 0xFF, 4));
  CK(cudaMemsetAsync(d_fs + 3, 0xFF, 4));
  int G = (g_n + 255) / 256;
  k_frame_stats<<<G, 256>>>(dPX, dPY, dVX, dVY, g_n, d_fs);
  unsigned h[5];
  CK(cudaMemcpy(h, d_fs, sizeof(h), cudaMemcpyDeviceToHost));
  float v2;
  memcpy(&v2, &h[0], 4);
  float vmax = sqrtf(v2);
  if (vmax <= 0.f) return 0.f;

  // ② 网格域: 粒子实际范围外扩 2%, 退化时按 1 处理
  float xmin = fdec(h[1]), xmax = fdec(h[2]), ymin = fdec(h[3]), ymax = fdec(h[4]);
  float half = 0.5f * fmaxf(xmax - xmin, ymax - ymin);
  if (!(half > 0.f)) half = 1.f;
  half *= 1.02f;
  float cx0 = 0.5f * (xmin + xmax) - half, cy0 = 0.5f * (ymin + ymax) - half;
  int gd = (int)lroundf(sqrtf((float)g_n / 16.f));
  gd = gd < 8 ? 8 : (gd > 96 ? 96 : gd);
  float invCell = (float)gd / (2.f * half);
  int NC = gd * gd;
  if (cellsCap < NC) {
    if (d_cells) CK(cudaFree(d_cells));
    CK(cudaMalloc(&d_cells, (size_t)NC * sizeof(float4)));
    cellsCap = NC;
  }
  CK(cudaMemset(d_cells, 0, (size_t)NC * sizeof(float4)));
  int stride = g_n > 131072 ? (g_n + 131071) / 131072 : 1;   // 最多采样 ~131k 个粒子
  int ns = (g_n + stride - 1) / stride;
  k_grid_flow<<<(ns + 255) / 256, 256>>>(dPX, dPY, dVX, dVY, ns, stride, d_cells, gd,
                                         cx0, cy0, invCell);

  // ③ 相对速率直方图。量程 2·vmax (|v - v_local| ≤ |v| + |v_local| ≤ 2·vmax)
  CK(cudaMemset(d_bins, 0, NB * 4));
  float range = 2.f * vmax;
  k_hist_speed_rel<<<G, 256>>>(dPX, dPY, dVX, dVY, g_n, d_cells, gd, cx0, cy0, invCell,
                               d_bins, (float)NB / range, NB);
  unsigned hb[NB];
  CK(cudaMemcpy(hb, d_bins, NB * 4, cudaMemcpyDeviceToHost));
  double target = (double)g_n * q;
  double cum = 0;
  for (int b = 0; b < NB; b++) {
    if (cum + (double)hb[b] >= target) {
      double frac = hb[b] > 0 ? (target - cum) / hb[b] : 0;
      return (float)(((b + frac) / NB) * range);
    }
    cum += hb[b];
  }
  return range;
}

void set_preview_exact(bool on) { g_prevExact = on; }
void set_light_merge(bool on) { g_lightMerge = on; }
bool light_merge() { return g_lightMerge; }
void set_rho(float r) { g_rho = (r > 1e-3f) ? r : 1e-3f; }
float rho() { return g_rho; }

int preview(float x0, float y0, float vx0, float vy0, float dt, int steps, float g, float eps) {
  static int* d_pnc = nullptr;
  if (!d_pnc) CK(cudaMalloc(&d_pnc, 4));
  CK(cudaMemsetAsync(d_pnc, 0, 4));
  float e2 = eps * eps;
  if (g_treeValid && !g_prevExact)
    k_preview_bh<<<1, 1>>>(dPB, d_pnc, T.nF, T.nC, T.lastIdx, T.sb, x0, y0, vx0, vy0, dt,
                           steps, g, e2, 1.0f, 480);
  else
    k_preview<<<1, 1>>>(dPB, d_pnc, dPX, dPY, dMS, g_n, x0, y0, vx0, vy0, dt, steps, g,
                        e2, 480);
  CK(cudaMemcpy(&g_pnc, d_pnc, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hPB, dPB, (size_t)g_pnc * 8, cudaMemcpyDeviceToHost));
  return g_pnc;
}

const float* preview_pts() { return hPB; }

void fill_render_buffer(float* mapped, int cap) {
  int n = std::min(g_n, cap);
  if (n <= 0) return;
  int G = (n + 255) / 256;
  k_fill_render<<<G, 256>>>(mapped, dPX, dPY, dPZ, dMS, n);
}

int fetch_render_buffer(float* host, int cap) {
  int n = std::min(g_n, cap);
  if (n <= 0) return 0;
  // staging 回退: 不能把主机指针传给写设备内存的 kernel, 这里显式 D2H 再交织
  std::vector<float> xs(n), ys(n), zs(n), ms(n);
  CK(cudaMemcpy(xs.data(), dPX, (size_t)n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ys.data(), dPY, (size_t)n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(zs.data(), dPZ, (size_t)n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ms.data(), dMS, (size_t)n * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    host[4 * i + 0] = xs[i];
    host[4 * i + 1] = ys[i];
    host[4 * i + 2] = zs[i];
    host[4 * i + 3] = ms[i];
  }
  return n;
}

// ---------------- CUDA-GL 互操作 ----------------
int gl_register(unsigned vbo, void** res) {
  CK(cudaFree(0));               // 确保 CUDA 上下文已建立
  cudaGraphicsResource_t r = nullptr;
  cudaError_t e = cudaGraphicsGLRegisterBuffer(&r, (GLuint)vbo, cudaGraphicsMapFlagsWriteDiscard);
  if (e != cudaSuccess) { fprintf(stderr, "interop register failed: %s (fallback staging)\n", cudaGetErrorString(e)); cudaGetLastError(); return -1; }
  *res = (void*)r;
  return 0;
}
void gl_unregister(void* res) {
  if (res) cudaGraphicsUnregisterResource((cudaGraphicsResource_t)res);
}
int gl_map(void* res, void** ptr, size_t* size) {
  cudaGraphicsResource_t r = (cudaGraphicsResource_t)res;
  if (cudaGraphicsMapResources(1, &r, 0) != cudaSuccess) return -1;
  return cudaGraphicsResourceGetMappedPointer(ptr, size, r) == cudaSuccess ? 0 : -1;
}
int gl_unmap(void* res) {
  cudaGraphicsResource_t r = (cudaGraphicsResource_t)res;
  return cudaGraphicsUnmapResources(1, &r, 0) == cudaSuccess ? 0 : -1;
}

}  // namespace sim
