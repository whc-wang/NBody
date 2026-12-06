// CUDA N 体物理内核 (Qt 版): 直和 (N 小) / Barnes-Hut (N 大) + 渲染缓冲填充
#include "sim.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cstring>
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

float *dPX, *dPY, *dVX, *dVY, *dMS, *dAX, *dAY;
float *dPX2, *dPY2, *dVX2, *dVY2, *dMS2;  // remove_outside 双缓冲: 原地紧凑会覆盖尚未读取的槽位 → 坐标跳变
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

// ---------------- BH 树 ----------------
struct BHTree {
  int capN = 0, maxDepth = 8, maxNodes = 0;
  float rootHalf = 1.f;
  uint32_t *keys = nullptr, *keysS = nullptr;
  float4* aos = nullptr; float *dAXs = nullptr, *dAYs = nullptr;
  unsigned* bb = nullptr; DBox* box = nullptr;
  int *order = nullptr, *orderS = nullptr;
  float4* sb = nullptr;
  uint32_t *keysA[2] = {nullptr, nullptr};
  int *parA[2] = {nullptr, nullptr};
  int *idx = nullptr, *idx2 = nullptr, *lastIdx = nullptr;
  int *rank = nullptr, *rankL = nullptr, *rankL2 = nullptr, *starts = nullptr;
  int *gAlive = nullptr, *gRank = nullptr;
  int *btot = nullptr, *boffA = nullptr, *boffB = nullptr, *boffC = nullptr;
  int *d_nNodes = nullptr, *d_nAlive = nullptr, *d_mActive = nullptr, *h_mActive = nullptr;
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
    M(&aos, (size_t)N * 16); M(&dAXs, N * 4); M(&dAYs, N * 4);
    M(&bb, 16); M(&box, sizeof(DBox));
    M(&sb, (size_t)N * 16);
    M(&keysA[0], N * 4); M(&keysA[1], N * 4);
    M(&parA[0], N * 4); M(&parA[1], N * 4);
    M(&idx, N * 4); M(&idx2, N * 4);
    M(&rank, N * 4); M(&rankL, N * 4); M(&rankL2, N * 4);
    // starts 需容纳 d_nNodes 个组的边界 + 哨兵: 深层 (大 N 自适应树深) 节点数可超 N,
    // 且 k_flags_compact 读 starts[g+1] (g=m-1)、k_make_link 读 starts[g-4..g] 都可能越界
    M(&starts, (size_t)(maxNodes + 8) * 4);
    M(&gAlive, N * 4); M(&gRank, N * 4);
    int nb = (N + SBLK - 1) / SBLK + 1;
    M(&btot, nb * 4); M(&boffA, nb * 4); M(&boffB, nb * 4); M(&boffC, nb * 4);
    M(&d_nNodes, 4); M(&d_nAlive, 4); M(&d_mActive, 4);
    CK(cudaMallocHost(&h_mActive, 4));
    CK(cudaMallocHost(&h_lev, sizeof(int2) * BHTree::LEV_CAP));
    M(&nF, (size_t)maxNodes * 16); M(&nC, (size_t)maxNodes * 8);
    M(&levInfo, sizeof(int2) * BHTree::LEV_CAP);
    CK(cudaMemset(starts, 0, (size_t)(maxNodes + 8) * 4));   // 哨兵: 未写区域读 0 不越界
  }
  void freeAll() {
    for (void** p : {(void**)&keys, (void**)&keysS, (void**)&order, (void**)&orderS,
                     (void**)&aos, (void**)&dAXs, (void**)&dAYs, (void**)&bb, (void**)&box,
                     (void**)&sb, (void**)&keysA[0], (void**)&keysA[1], (void**)&parA[0],
                     (void**)&parA[1], (void**)&idx, (void**)&idx2, (void**)&rank,
                     (void**)&rankL, (void**)&rankL2, (void**)&starts, (void**)&gAlive,
                     (void**)&gRank, (void**)&btot, (void**)&boffA, (void**)&boffB,
                     (void**)&boffC, (void**)&d_nNodes, (void**)&d_nAlive, (void**)&d_mActive,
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
                         const float* __restrict__ m, float* ax, float* ay,
                         int n, float g, float eps2) {
  __shared__ float sx[TBLK], sy[TBLK], sm[TBLK];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = x[i], yi = y[i];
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
  ax[i] = accx; ay[i] = accy;
}

// ---------------- BH 内核 ----------------
__global__ void k_morton(uint32_t* keys, const float4* body, int n, const DBox* box) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 b = body[i];
  float inv = 65535.0f / box->ext;
  uint32_t u = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (b.x - box->xmin) * inv));
  uint32_t v = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (b.y - box->ymin) * inv));
  keys[i] = part1by1(u) | (part1by1(v) << 1);
}
__global__ void k_iota(int* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = i;
}
__global__ void k_gather4(float4* sb, const float4* body, const int* order, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sb[i] = body[order[i]];
}
__global__ void k_root(const float4* sb, int n, const DBox* box, float4* nF, int2* nC) {
  if (threadIdx.x || blockIdx.x) return;
  float rh = box->rootHalf;
  if (n == 1) { float4 b = sb[0]; nF[0] = make_float4(b.z, b.x, b.y, rh); nC[0] = make_int2(0, -1); }
  else        { nF[0] = make_float4(0.f, 0.f, 0.f, rh);     nC[0] = make_int2(0, 0); }
}
__global__ void k_init0(const uint32_t* keysS, uint32_t* keysA, int* idxA, int* parA, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  keysA[i] = keysS[i]; idxA[i] = i; parA[i] = 0;
}
__global__ void k_flags_head(int* rankL, int* btot, const uint32_t* keysA, int shift, int m) {
  typedef cub::BlockScan<int, SBLK> BS;
  __shared__ typename BS::TempStorage tmp;
  int i = blockIdx.x * SBLK + threadIdx.x;
  int head = 0;
  if (i < m) {
    uint32_t cur = keysA[i] >> shift;
    uint32_t prev = (i == 0) ? 0xFFFFFFFFu : (keysA[i - 1] >> shift);
    head = (i == 0 || cur != prev) ? 1 : 0;
  }
  int excl = 0, agg = 0;
  BS(tmp).ExclusiveSum(head, excl, agg);
  if (i < m) rankL[i] = excl;
  if (threadIdx.x == 0) btot[blockIdx.x] = agg;
}
// cub BlockScan 的 items 按 blocked 顺序: 用 threadIdx*IT + k 取数
// 对 btot[0..nb) 做全局 exclusive scan → boff, 并求总和 → d_total。
// 原版单 block 1024 线程 × IT=8 只覆盖 8192 个元素; nb 更大时 (粒子数 > 2^21) 必须分块
// 串行累加 carry, 否则 boff 高段与总和错误 → 下游 rank/starts 全乱 (大粒子数崩溃根因)。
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
__global__ void k_starts(const int* rankL, const int* boff, const uint32_t* keysA, int shift,
                         int* rank, int* starts, int m, int* d_nNodes) {
  if (blockIdx.x == 0 && threadIdx.x == 0) starts[*d_nNodes] = m;
  int i = blockIdx.x * SBLK + threadIdx.x;
  if (i >= m) return;
  uint32_t cur = keysA[i] >> shift;
  uint32_t prev = (i == 0) ? 0xFFFFFFFFu : (keysA[i - 1] >> shift);
  int head = (i == 0 || cur != prev) ? 1 : 0;
  int g = rankL[i] + boff[blockIdx.x];
  rank[i] = g;
  if (head) starts[g] = i;
}
__global__ void k_flags_alive(int* gAlive, int* rankL, int* btot, const int* starts,
                              const int* d_nNodes, const int* parA, const int2* nC, int m) {
  typedef cub::BlockScan<int, SBLK> BS;
  __shared__ typename BS::TempStorage tmp;
  int g = blockIdx.x * SBLK + threadIdx.x;
  int nNodes = *d_nNodes;
  int alive = 0;
  if (g < m) {
    alive = (g < nNodes && nC[parA[starts[g]]].y >= 0) ? 1 : 0;
    gAlive[g] = alive;
  }
  int excl = 0, agg = 0;
  BS(tmp).ExclusiveSum(alive, excl, agg);
  if (g < m) rankL[g] = excl;
  if (threadIdx.x == 0) btot[blockIdx.x] = agg;
}
__global__ void k_make_link(const int* starts, const int* d_nNodes, const int* idxA,
                            const int* gRankL, const int* boff, const int* d_nAlive,
                            const int* gAlive, const int* parA, int2* levInfo, int L,
                            const DBox* box, int isLast, const float4* sb, float4* nF, int2* nC) {
  float hw = box->rootHalf * exp2f(-(float)L);
  int nNodes = *d_nNodes;
  int2 pl = levInfo[L - 1];
  int base = pl.x + pl.y;
  if (blockIdx.x == 0 && threadIdx.x == 0) levInfo[L] = make_int2(base, *d_nAlive);
  for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < nNodes; g += blockDim.x * gridDim.x) {
    if (!gAlive[g]) continue;
    int s = starts[g], e = starts[g + 1], cnt = e - s;
    int id = base + gRankL[g] + boff[g >> 8];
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
    int par = parA[s];
    bool first = true;
    for (int k = g - 1; k >= 0 && k > g - 5; k--) {
      if (!gAlive[k]) continue;
      if (parA[starts[k]] == par) first = false;
      break;
    }
    if (first) {
      int cc = 1;
      for (int k = g + 1; k < nNodes && cc < 4; k++) {
        if (!gAlive[k]) continue;
        if (parA[starts[k]] != par) break;
        cc++;
      }
      nC[par] = make_int2(id, cc);
    }
  }
}
__global__ void k_flags_compact(int* rankL, int* btot, const uint32_t* keysIn, const int* rank,
                                const int* starts, int shift, int m) {
  typedef cub::BlockScan<int, SBLK> BS;
  __shared__ typename BS::TempStorage tmp;
  int i = blockIdx.x * SBLK + threadIdx.x;
  int alive = 0;
  if (i < m) {
    uint32_t cur = keysIn[i] >> shift;
    uint32_t prev = (i == 0) ? 0xFFFFFFFFu : (keysIn[i - 1] >> shift);
    int head = (i == 0 || cur != prev) ? 1 : 0;
    int g = rank[i] + head - 1;
    if (g < 0) {   // DBG: 捕获 g=-1 现场
      printf("DBG compact: i=%d m=%d shift=%d rank[i]=%d head=%d g=%d cur_key=%08x prev_key=%08x\n",
             i, m, shift, rank[i], head, g, cur, prev);
    }
    if (g >= 0)
      alive = (starts[g + 1] - starts[g] > 1) ? 1 : 0;
  }
  int excl = 0, agg = 0;
  BS(tmp).ExclusiveSum(alive, excl, agg);
  if (i < m) rankL[i] = excl;
  if (threadIdx.x == 0) btot[blockIdx.x] = agg;
}
__global__ void k_scatter(const uint32_t* keysIn, const int* idxIn, const int* rankL,
                          const int* boff, const int* rank, const int* starts,
                          const int* gRankL, const int* boffB, const int2* levInfo, int L,
                          int shift, uint32_t* keysOut, int* idxOut, int* parOut, int m) {
  int i = blockIdx.x * SBLK + threadIdx.x;
  if (i >= m) return;
  uint32_t cur = keysIn[i] >> shift;
  uint32_t prev = (i == 0) ? 0xFFFFFFFFu : (keysIn[i - 1] >> shift);
  int head = (i == 0 || cur != prev) ? 1 : 0;
  int g = rank[i] + head - 1;
  if (starts[g + 1] - starts[g] <= 1) return;
  int q = rankL[i] + boff[blockIdx.x];
  keysOut[q] = keysIn[i];
  idxOut[q] = idxIn[i];
  parOut[q] = levInfo[L].x + gRankL[g] + boffB[g >> 8];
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
__global__ void k_bh_accel(const float4* __restrict__ nF, const int2* __restrict__ nC,
                           const int* __restrict__ lastIdx, const float4* __restrict__ sb,
                           float* ax, float* ay, int n, float g, float eps2, float theta2) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float4 bi = sb[i];
    const float xi = bi.x, yi = bi.y;
    float accx = 0.f, accy = 0.f;
    int st[64];
    int sp = 0;
    st[sp++] = 0;
    while (sp) {
      int id = st[--sp];
      float4 F = __ldg(&nF[id]);
      int2 C = __ldg(&nC[id]);
      float dx = F.y - xi, dy = F.z - yi;
      float d2 = dx * dx + dy * dy + eps2;
      if (C.y >= 0) {
        float s = 2.0f * F.w;
        if (s * s < theta2 * d2) {
          float w = g * F.x * inv_sqrt3(d2);
          accx += dx * w; accy += dy * w;
        } else {
          int c1 = C.x + C.y;
          for (int c = C.x; c < c1; c++) st[sp++] = c;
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
    }
    ax[i] = accx; ay[i] = accy;
  }
}

// ---------------- 其它 ----------------
__global__ void k_integrate(float* x, float* y, float* vx, float* vy,
                            const float* ax, const float* ay, int n, float dt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  vx[i] += ax[i] * dt;
  vy[i] += ay[i] * dt;
  x[i] += vx[i] * dt;
  y[i] += vy[i] * dt;
}

__global__ void k_fill_render(float* dst, const float* x, const float* y, const float* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float* d = dst + 3 * i;
  d[0] = x[i]; d[1] = y[i]; d[2] = m[i];
}

// 只读源、只写目标缓冲 (不可原地紧凑: 线程执行顺序不定, 写前部槽位会覆盖别的线程还没读到的天体)
__global__ void k_remove_outside(const float* x, const float* y, const float* vx, const float* vy, const float* m,
                                 float* ox, float* oy, float* ovx, float* ovy, float* om,
                                 int n, int* counter, float bound, int cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (fabsf(x[i]) <= bound && fabsf(y[i]) <= bound) {
    int k = atomicAdd(counter, 1);
    if (k < cap) { ox[k] = x[i]; oy[k] = y[i]; ovx[k] = vx[i]; ovy[k] = vy[i]; om[k] = m[i]; }
  }
}

// ---------------- 碰撞合并 ----------------
// 判据: dist < r_A + r_B (半径带最小值下限); 合并后质量 mA+mB, 位置与速度按动量守恒合成。
//
// 分两趟。第一趟只建立认领关系 (owner[j]=i, 表示 j 被 i 吞并), 不做任何质量累加;
// 第二趟让每个存活者累加归到它名下的所有天体。
// 之所以不能合成一趟: 链式场景 (A 吞 B、B 又吞 C) 里, B 被 A 吞并后就不再是扫描主体,
// 它认领的 C 若在同一趟里已被吸收, 就会随 B 一起消失, 总质量不守恒 (实测 300 → 200)。
// 分两趟后 C 的归属由 owner 链决定, 与扫描顺序无关。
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

// owner[i] = 认领者索引 (-1 = 无人认领); alive[i] = 1 表示 i 未被认领
__global__ void k_merge_claim(const float* __restrict__ x, const float* __restrict__ y,
                              const float* __restrict__ m, int n, int* owner, int* alive,
                              int lightMerge, float rho) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!lightMerge && m[i] < LIGHT_MASS) return;   // 默认: 轻天体不参与配对 (气体行为)
  float ri = body_radius(m[i], rho);
  float xi = x[i], yi = y[i];
  for (int j = i + 1; j < n; j++) {
    if (!lightMerge && m[j] < LIGHT_MASS) continue;
    float dx = x[j] - xi, dy = y[j] - yi;
    float rr = ri + body_radius(m[j], rho);
    if (dx * dx + dy * dy >= rr * rr) continue;
    if (!atomicCAS(alive + j, 1, 0)) continue;    // 已被别人认领
    owner[j] = i;
  }
}

// 沿 owner 链求最终存活者。链上索引严格递减 (认领只发生在 j>i), 故必然终止。
__device__ __forceinline__ int merge_root(int i, const int* __restrict__ owner) {
  int r = i;
  while (owner[r] >= 0) r = owner[r];
  return r;
}

// 第二趟: 每个天体沿 owner 链归到最终存活者, 用 atomicAdd 把 (质量, 质量×位置, 质量×速度)
// 累加到根节点的累加器上。总代价 O(N × 链长), 链长在实际场景里很短; 相比"每个根全量扫描"
// 的 O(N²) 在大规模下是数量级的差别 (20k 体: 7.3ms → <1ms)。
// 位置与速度用"质量和归一化"形式累加, 等价于逐次动量守恒合并。
__global__ void k_merge_scatter(const float* __restrict__ x, const float* __restrict__ y,
                                const float* __restrict__ vx, const float* __restrict__ vy,
                                const float* __restrict__ m, int n,
                                const int* __restrict__ owner,
                                double* acc) {              // 每根 5 个 double: [m, m*x, m*y, m*vx, m*vy]
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int r = merge_root(i, owner);
  double mi = (double)m[i];
  double* a = acc + 5 * (size_t)r;
  atomicAdd(a + 0, mi);
  atomicAdd(a + 1, mi * x[i]);
  atomicAdd(a + 2, mi * y[i]);
  atomicAdd(a + 3, mi * vx[i]);
  atomicAdd(a + 4, mi * vy[i]);
}

// 把累加器结果写回紧凑缓冲 (只有质量 > 0 的根才是存活者)
__global__ void k_merge_writeback(const double* __restrict__ acc, int n,
                                  float* ox, float* oy, float* ovx, float* ovy, float* om,
                                  int* counter, int cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double* a = acc + 5 * (size_t)i;
  double mt = a[0];
  if (mt <= 0) return;                      // 无质量 = 非根 (或被清过), 跳过
  int k = atomicAdd(counter, 1);
  if (k >= cap) return;
  om[k] = (float)mt;
  ox[k] = (float)(a[1] / mt);
  oy[k] = (float)(a[2] / mt);
  ovx[k] = (float)(a[3] / mt);
  ovy[k] = (float)(a[4] / mt);
}



// 速率直方图 (分位数的第一步): 每块先在共享内存聚合再 atomicAdd 到全局, 降低争用
__global__ void k_hist_speed(const float* __restrict__ vx, const float* __restrict__ vy,
                             int n, unsigned* bins, float inv, int nb) {
  __shared__ unsigned sm[256];
  for (int i = threadIdx.x; i < nb; i += blockDim.x) sm[i] = 0;
  __syncthreads();
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float a = vx[idx], b = vy[idx];
    float v = sqrtf(a * a + b * b);
    int bin = (int)(v * inv);
    if (bin >= nb) bin = nb - 1;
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
                          double* sx, double* sy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(sx, (double)vx[i] * m[i]);
  atomicAdd(sy, (double)vy[i] * m[i]);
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

__global__ void k_pack_aos(float4* aos, const float* x, const float* y, const float* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  aos[i] = make_float4(x[i], y[i], m[i], 0.f);
}
__global__ void k_unscatter(float* ax, float* ay, const float* axS, const float* ayS,
                            const int* order, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int b = order[i];
  ax[b] = axS[i]; ay[b] = ayS[i];
}

void bh_accel(int n, float g, float eps2) {
  const int D = T.maxDepth;
  int G = (n + 255) / 256;
  k_bbox_reset<<<1, 1>>>(T.bb);
  k_bbox<<<G, 256>>>(dPX, dPY, n, T.bb);
  k_bbox_final<<<1, 1>>>(T.bb, T.box);
  k_pack_aos<<<G, 256>>>(T.aos, dPX, dPY, dMS, n);
  k_morton<<<G, 256>>>(T.keys, T.aos, n, T.box);
  k_iota<<<G, 256>>>(T.order, n);
  size_t tmp = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, tmp, T.keys, T.keysS, T.order, T.orderS, n);
  cub::DeviceRadixSort::SortPairs(scratch(tmp), tmp, T.keys, T.keysS, T.order, T.orderS, n);
  k_gather4<<<G, 256>>>(T.sb, T.aos, T.orderS, n);
  k_root<<<1, 1>>>(T.sb, n, T.box, T.nF, T.nC);
  int2 lev0 = make_int2(0, 1);
  CK(cudaMemcpy(T.levInfo, &lev0, 8, cudaMemcpyHostToDevice));

  int lastLevel = 0;
  T.lastIdx = T.idx;
  if (n > 1) {
    k_init0<<<G, 256>>>(T.keysS, T.keysA[0], T.idx, T.parA[0], n);
    int m = n, cur = 0;
    for (int L = 1; L <= D; L++) {
      int shift = 32 - 2 * L;
      int nb = (m + SBLK - 1) / SBLK;
      k_flags_head<<<nb, SBLK>>>(T.rankL, T.btot, T.keysA[cur], shift, m);
      k_block_off<<<1, 1024>>>(T.boffA, T.d_nNodes, T.btot, nb);
      k_starts<<<nb, SBLK>>>(T.rankL, T.boffA, T.keysA[cur], shift, T.rank, T.starts, m, T.d_nNodes);
      k_flags_alive<<<nb, SBLK>>>(T.gAlive, T.rankL2, T.btot, T.starts, T.d_nNodes,
                                  T.parA[cur], T.nC, m);
      k_block_off<<<1, 1024>>>(T.boffB, T.d_nAlive, T.btot, nb);
      int isLast = (L == D) ? 1 : 0;
      k_make_link<<<nb, SBLK>>>(T.starts, T.d_nNodes, T.idx, T.rankL2, T.boffB, T.d_nAlive,
                                T.gAlive, T.parA[cur], T.levInfo, L, T.box, isLast,
                                T.sb, T.nF, T.nC);
      lastLevel = L;
      if (isLast) break;
      k_flags_compact<<<nb, SBLK>>>(T.rankL, T.btot, T.keysA[cur], T.rank, T.starts, shift, m);
      k_block_off<<<1, 1024>>>(T.boffC, T.d_mActive, T.btot, nb);
      k_scatter<<<nb, SBLK>>>(T.keysA[cur], T.idx, T.rankL, T.boffC, T.rank, T.starts,
                              T.rankL2, T.boffB, T.levInfo, L, shift,
                              T.keysA[cur ^ 1], T.idx2, T.parA[cur ^ 1], m);
      CK(cudaMemcpyAsync(T.h_mActive, T.d_mActive, 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpyAsync(T.h_lev, T.levInfo, sizeof(int2) * (D + 2), cudaMemcpyDeviceToHost));
      CK(cudaStreamSynchronize(0));
      int mNext = *T.h_mActive;
      int nodesNext = T.h_lev[L].x + T.h_lev[L].y;
      if (mNext == 0 || nodesNext > T.maxNodes - 8) break;
      std::swap(T.idx, T.idx2);
      cur ^= 1;
      m = mNext;
    }
  }
  T.lastIdx = T.idx;
  T.lastLevel = lastLevel;
  CK(cudaMemcpy(T.hostLevBase, T.levInfo, sizeof(int2) * (D + 2), cudaMemcpyDeviceToHost));
  T.hostNodes = (n <= 1) ? 1 : (T.hostLevBase[lastLevel].x + T.hostLevBase[lastLevel].y);
  for (int L = lastLevel - 1; L >= 0; L--) {
    if (T.hostLevBase[L].y <= 0) continue;
    k_aggregate<<<256, 256>>>(T.levInfo, L, T.nF, T.nC);
  }
  int travGrid = std::min((n + 255) / 256, 160);
  k_bh_accel<<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb, T.dAXs, T.dAYs, n, g, eps2, 1.0f);
  k_unscatter<<<G, 256>>>(dAX, dAY, T.dAXs, T.dAYs, T.orderS, n);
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
  // 自适应树深: 天体越多, 结构形成后局部密度越高, 浅树的最深层叶子会爆炸
  // (百万体星云实测: depth=8 后期单步 14ms→384ms 持续恶化; depth=12 平稳 17ms)。
  // 每 16 倍粒子数加深一层; 环境变量 NBHDEPTH 仍可覆盖 (稠密核对时按需调深)。
  int depth = 8;
  while (depth < 16 && g_maxN > (65536 << (depth - 8))) depth++;
  T.maxDepth = depth;
  if (const char* d = getenv("NBHDEPTH")) {
    int v = atoi(d);
    if (v >= 4 && v <= 16) T.maxDepth = v;
  }
  CK(cudaMalloc(&dPX, (size_t)maxN * 4)); CK(cudaMalloc(&dPY, (size_t)maxN * 4));
  CK(cudaMalloc(&dVX, (size_t)maxN * 4)); CK(cudaMalloc(&dVY, (size_t)maxN * 4));
  CK(cudaMalloc(&dMS, (size_t)maxN * 4));
  CK(cudaMalloc(&dPX2, (size_t)maxN * 4)); CK(cudaMalloc(&dPY2, (size_t)maxN * 4));
  CK(cudaMalloc(&dVX2, (size_t)maxN * 4)); CK(cudaMalloc(&dVY2, (size_t)maxN * 4));
  CK(cudaMalloc(&dMS2, (size_t)maxN * 4));
  CK(cudaMalloc(&dAX, (size_t)maxN * 4)); CK(cudaMalloc(&dAY, (size_t)maxN * 4));
  CK(cudaMalloc(&dPB, 480 * 2 * 4));
  CK(cudaMallocHost(&hPB, 480 * 2 * 4));
  CK(cudaEventCreate(&evA)); CK(cudaEventCreate(&evB));
}

void shutdown() {
  T.freeAll();
  for (float* p : {dPX2, dPY2, dVX2, dVY2, dMS2}) if (p) cudaFree(p);
  if (g_scratch) { cudaFree(g_scratch); g_scratch = nullptr; }
}

void clear() { g_n = 0; }

int add_bodies(const float* x, const float* y, const float* vx, const float* vy,
               const float* m, int count) {
  int room = std::min(count, g_maxN - g_n);
  if (room <= 0) return 0;
  CK(cudaMemcpy(dPX + g_n, x, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPY + g_n, y, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVX + g_n, vx, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVY + g_n, vy, room * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dMS + g_n, m, room * 4, cudaMemcpyHostToDevice));
  g_n += room;
  return room;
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
}

// 碰撞合并: 距离 < r_A+r_B 的天体对按动量守恒合并, 质量相加。
// 两趟: claim 建 owner 链 → scatter 按根聚合 (双精度累加器) → writeback 紧凑写出。
// 与 remove_outside 同样用双缓冲写回 —— 原地紧凑会覆盖别的线程尚未读取的槽位。
void merge() {
  if (g_n < 2) return;
  static int* d_owner = nullptr;
  static int* d_alive = nullptr;
  static double* d_acc = nullptr;
  static int* d_cnt = nullptr;
  static int cap = 0;
  if (cap < g_maxN) {
    if (d_owner) { cudaFree(d_owner); cudaFree(d_alive); cudaFree(d_acc); }
    CK(cudaMalloc(&d_owner, (size_t)g_maxN * 4));
    CK(cudaMalloc(&d_alive, (size_t)g_maxN * 4));
    CK(cudaMalloc(&d_acc, (size_t)g_maxN * 5 * sizeof(double)));
    cap = g_maxN;
  }
  if (!d_cnt) CK(cudaMalloc(&d_cnt, 8));
  int G = (g_n + 255) / 256;
  // alive 必须用内核写: cudaMemset 按字节填充, 对 int 得到 0x01010101, 会让 atomicCAS 比较失效
  k_fill_int<<<G, 256>>>(d_alive, 1, g_n);
  k_fill_int<<<G, 256>>>(d_owner, -1, g_n);
  CK(cudaMemset(d_acc, 0, (size_t)g_n * 5 * sizeof(double)));
  CK(cudaMemset(d_cnt + 1, 0, 4));
  k_merge_claim<<<G, 256>>>(dPX, dPY, dMS, g_n, d_owner, d_alive, g_lightMerge ? 1 : 0, g_rho);
  k_merge_scatter<<<G, 256>>>(dPX, dPY, dVX, dVY, dMS, g_n, d_owner, d_acc);
  k_merge_writeback<<<G, 256>>>(d_acc, g_n, dPX2, dPY2, dVX2, dVY2, dMS2,
                                d_cnt + 1, g_maxN);
  int nh = 0;
  CK(cudaMemcpy(&nh, d_cnt + 1, 4, cudaMemcpyDeviceToHost));
  std::swap(dPX, dPX2); std::swap(dPY, dPY2);
  std::swap(dVX, dVX2); std::swap(dVY, dVY2); std::swap(dMS, dMS2);
  g_n = nh;
}

void merge_once() { merge(); }

// ---------------- 二进制存档 ----------------
// 布局 (小端): "NBSV" | int32 版本=1 | int32 天数 | n × 5 × float32 (x,y,vx,vy,m)
// 天数由主机侧维护, 经 days_hint 传入以便存档记录
static int g_days_hint = 0;
void sim_set_days(int d) { g_days_hint = d; }

int save_state(FILE* fp) {
  char magic[4] = {'N', 'B', 'S', 'V'};
  int ver = 1, days = g_days_hint;
  if (fwrite(magic, 1, 4, fp) != 4) return -1;
  if (fwrite(&ver, 4, 1, fp) != 1) return -1;
  if (fwrite(&days, 4, 1, fp) != 1) return -1;
  if (g_n == 0) return 0;
  std::vector<float> buf((size_t)g_n * 5);
  // 逐数组取回再交织, 避免设备端拼装
  std::vector<float> xs(g_n), ys(g_n), vxs(g_n), vys(g_n), ms(g_n);
  CK(cudaMemcpy(xs.data(), dPX, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ys.data(), dPY, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vxs.data(), dVX, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vys.data(), dVY, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ms.data(), dMS, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < g_n; i++) {
    buf[5 * i + 0] = xs[i]; buf[5 * i + 1] = ys[i];
    buf[5 * i + 2] = vxs[i]; buf[5 * i + 3] = vys[i];
    buf[5 * i + 4] = ms[i];
  }
  if (fwrite(buf.data(), 4, (size_t)g_n * 5, fp) != (size_t)g_n * 5) return -1;
  return days;
}

int load_state(FILE* fp) {
  char magic[4];
  if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "NBSV", 4) != 0) return -1;
  int ver = 0, days = 0;
  if (fread(&ver, 4, 1, fp) != 1 || ver != 1) return -1;
  if (fread(&days, 4, 1, fp) != 1) return -1;
  // 探长度: cur 已在 12 字节头之后, end-cur 即 body 字节数
  long cur = ftell(fp);
  fseek(fp, 0, SEEK_END);
  long end = ftell(fp);
  fseek(fp, cur, SEEK_SET);
  long nbytes = end - cur;
  if (nbytes < 0 || nbytes % 20 != 0) return -1;
  int n = (int)(nbytes / 20);
  if (n == 0) { g_n = 0; g_days_hint = days; return days; }
  if (n > g_maxN) return -1;
  std::vector<float> buf((size_t)n * 5);
  size_t got = fread(buf.data(), 4, (size_t)n * 5, fp);
  if (got != (size_t)n * 5) return -1;
  std::vector<float> xs(n), ys(n), vxs(n), vys(n), ms(n);
  for (int i = 0; i < n; i++) {
    xs[i] = buf[5 * i + 0]; ys[i] = buf[5 * i + 1];
    vxs[i] = buf[5 * i + 2]; vys[i] = buf[5 * i + 3];
    ms[i] = buf[5 * i + 4];
  }
  g_n = 0;   // 直接覆盖, 不复用 add_bodies 的追加语义
  CK(cudaMemcpy(dPX, xs.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPY, ys.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVX, vxs.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dVY, vys.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dMS, ms.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  g_n = n;
  g_days_hint = days;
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

void zero_momentum() {
  if (g_n == 0) return;
  static double* d_mom = nullptr;
  if (!d_mom) CK(cudaMalloc(&d_mom, 16));
  CK(cudaMemset(d_mom, 0, 16));
  int G = (g_n + 255) / 256;
  k_mom_sum<<<G, 256>>>(dVX, dVY, dMS, g_n, d_mom, d_mom + 1);
  double mom[4];
  CK(cudaMemcpy(mom, d_mom, 16, cudaMemcpyDeviceToHost));
  double mt = 0;
  {   // 总质量
    std::vector<float> mh(g_n);
    CK(cudaMemcpy(mh.data(), dMS, (size_t)g_n * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < g_n; i++) mt += mh[i];
  }
  if (mt <= 0) return;
  k_mom_sub<<<G, 256>>>(dVX, dVY, mom[0] / mt, mom[1] / mt, g_n);
}

void step(float dt, float g, float eps) {
  if (g_n == 0) return;
  CK(cudaEventRecord(evA));
  merge();
  float e2 = eps * eps;
  if (g_n <= DIRECT_LIMIT) {
    g_mode = 0;
    g_treeValid = false;
    int G = (g_n + 255) / 256;
    k_direct<<<G, 256>>>(dPX, dPY, dMS, dAX, dAY, g_n, g, e2);
  } else {
    g_mode = 1;
    T.alloc(g_n);
    bh_accel(g_n, g, e2);
    g_treeValid = true;
  }
  int G = (g_n + 255) / 256;
  k_integrate<<<G, 256>>>(dPX, dPY, dVX, dVY, dAX, dAY, g_n, dt);
  merge();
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
  static bool have = false;
  if (!have && g_ev_timed) {
    CK(cudaEventSynchronize(evB));
    CK(cudaEventElapsedTime(&g_step_ms, evA, evB));
    have = true;
  }
  s.step_ms = g_step_ms;
  have = false;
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

// 速率 q 分位数: 先归约 max 定 bin 范围, 再 256-bin 直方图, 主机侧 bin 内线性插值。
// 误差上界 = bin 宽 = vmax/256, 对限速判据足够。
float speed_percentile(float q) {
  if (g_n == 0 || q <= 0.f) return 0.f;
  if (q >= 1.f) return max_speed();
  static unsigned* d_max = nullptr;
  if (!d_max) CK(cudaMalloc(&d_max, 4));
  CK(cudaMemset(d_max, 0, 4));
  int G = (g_n + 255) / 256;
  k_max_speed2<<<G, 256>>>(dVX, dVY, g_n, d_max);
  unsigned u = 0;
  CK(cudaMemcpy(&u, d_max, 4, cudaMemcpyDeviceToHost));
  float v2;
  memcpy(&v2, &u, 4);
  float vmax = sqrtf(v2);
  if (vmax <= 0.f) return 0.f;

  static unsigned* d_bins = nullptr;
  const int NB = 256;
  if (!d_bins) CK(cudaMalloc(&d_bins, NB * 4));
  CK(cudaMemset(d_bins, 0, NB * 4));
  k_hist_speed<<<G, 256>>>(dVX, dVY, g_n, d_bins, (float)NB / vmax, NB);
  unsigned hb[NB];
  CK(cudaMemcpy(hb, d_bins, NB * 4, cudaMemcpyDeviceToHost));
  double target = (double)g_n * q;
  double cum = 0;
  for (int b = 0; b < NB; b++) {
    if (cum + (double)hb[b] >= target) {
      double frac = hb[b] > 0 ? (target - cum) / hb[b] : 0;
      return (float)(((b + frac) / NB) * vmax);
    }
    cum += hb[b];
  }
  return vmax;
}

void set_preview_exact(bool on) { g_prevExact = on; }
void set_light_merge(bool on) { g_lightMerge = on; }
bool light_merge() { return g_lightMerge; }
void set_rho(float r) { g_rho = (r > 1e-3f) ? r : 1e-3f; }
float rho() { return g_rho; }

int preview(float x0, float y0, float vx0, float vy0, float dt, int steps, float g) {
  static int* d_pnc = nullptr;
  if (!d_pnc) CK(cudaMalloc(&d_pnc, 4));
  CK(cudaMemsetAsync(d_pnc, 0, 4));
  if (g_treeValid && !g_prevExact)
    k_preview_bh<<<1, 1>>>(dPB, d_pnc, T.nF, T.nC, T.lastIdx, T.sb, x0, y0, vx0, vy0, dt,
                           steps, g, 0.03f * 0.03f, 1.0f, 480);
  else
    k_preview<<<1, 1>>>(dPB, d_pnc, dPX, dPY, dMS, g_n, x0, y0, vx0, vy0, dt, steps, g,
                        0.03f * 0.03f, 480);
  CK(cudaMemcpy(&g_pnc, d_pnc, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hPB, dPB, (size_t)g_pnc * 8, cudaMemcpyDeviceToHost));
  return g_pnc;
}

const float* preview_pts() { return hPB; }

void fill_render_buffer(float* mapped, int cap) {
  int n = std::min(g_n, cap);
  if (n <= 0) return;
  int G = (n + 255) / 256;
  k_fill_render<<<G, 256>>>(mapped, dPX, dPY, dMS, n);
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
