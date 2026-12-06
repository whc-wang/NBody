// N-body FP32 CUDA 基准：直和(多种内存布局/精度) vs Barnes-Hut(GPU 建树+遍历)
// 构建: ./build.sh
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <functional>
#include <type_traits>
#include <utility>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while(0)
#define LASTCK() CK(cudaGetLastError())

// ---------------- 精度变体 ----------------
enum Prec { P_SQRT=0, P_RSQRT=1, P_FAST1=2, P_FAST0=3, P_RN=4 };
static const char* prec_name(int p) {
  static const char* N[] = {"sqrt_div","rsqrtf","bits1newton","bits0newton","frsqrt_rn"};
  return N[p];
}

template<int P> __device__ __forceinline__ float invsqrt(float x) {
  if (P == P_SQRT) return 1.0f / sqrtf(x);
  if (P == P_RSQRT) return rsqrtf(x);
  if (P == P_RN)    return __frsqrt_rn(x);
  float xh = 0.5f * x;
  int i = __float_as_int(x);
  i = 0x5f3759df - (i >> 1);
  float y = __int_as_float(i);
  if (P == P_FAST0) return y;
  return y * (1.5f - xh * y * y);
}
template<int P> __device__ __forceinline__ float weight3(float d2, float gm) {
  float inv = invsqrt<P>(d2);
  return gm * inv * inv * inv;
}

// ---------------- 直和 ----------------
// 朴素: 全局内存逐对读取 (SoA)
template<int P>
__global__ void k_direct_naive(const float* __restrict__ x, const float* __restrict__ y,
                               const float* __restrict__ m, float* ax, float* ay,
                               int n, float g, float eps2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float xi = x[i], yi = y[i], sx = 0.f, sy = 0.f;
  for (int j = 0; j < n; j++) {
    float dx = __ldg(&x[j]) - xi, dy = __ldg(&y[j]) - yi;
    float d2 = dx * dx + dy * dy + eps2;
    float w = weight3<P>(d2, g * __ldg(&m[j]));
    sx += dx * w; sy += dy * w;
  }
  ax[i] = sx; ay[i] = sy;
}

// 分块: shared 内存 SoA, tile 天体数 = BLK
template<int P, int BLK>
__global__ void k_direct_tile(const float* __restrict__ x, const float* __restrict__ y,
                              const float* __restrict__ m, float* ax, float* ay,
                              int n, float g, float eps2) {
  __shared__ float sx_[BLK], sy_[BLK], sm_[BLK];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = x[i], yi = y[i];
  float axx = 0.f, ayy = 0.f;
  for (int t0 = 0; t0 < n; t0 += BLK) {
    int j = t0 + threadIdx.x;
    if (j < n) { sx_[threadIdx.x] = x[j]; sy_[threadIdx.x] = y[j]; sm_[threadIdx.x] = m[j]; }
    else       { sx_[threadIdx.x] = 0.f; sy_[threadIdx.x] = 0.f; sm_[threadIdx.x] = 0.f; }
    __syncthreads();
    int cnt = min(BLK, n - t0);
    for (int k = 0; k < cnt; k++) {
      float dx = sx_[k] - xi, dy = sy_[k] - yi;
      float d2 = dx * dx + dy * dy + eps2;
      float w = weight3<P>(d2, g * sm_[k]);
      axx += dx * w; ayy += dy * w;
    }
    __syncthreads();
  }
  ax[i] = axx; ay[i] = ayy;
}

// 分块 AoS: 每天体 float4(x,y,m,0) —— 单条 16B 合并读, 省两路地址
template<int P, int BLK>
__global__ void k_direct_tile_aos(const float4* __restrict__ p, float* ax, float* ay,
                                  int n, float g, float eps2) {
  __shared__ float4 sp[BLK];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 pi = p[i];
  float axx = 0.f, ayy = 0.f;
  for (int t0 = 0; t0 < n; t0 += BLK) {
    int j = t0 + threadIdx.x;
    sp[threadIdx.x] = (j < n) ? p[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    int cnt = min(BLK, n - t0);
    for (int k = 0; k < cnt; k++) {
      float4 q = sp[k];
      float dx = q.x - pi.x, dy = q.y - pi.y;
      float d2 = dx * dx + dy * dy + eps2;
      float w = weight3<P>(d2, g * q.z);
      axx += dx * w; ayy += dy * w;
    }
    __syncthreads();
  }
  ax[i] = axx; ay[i] = ayy;
}


// 每线程 4 个目标天体 + 共享 tile: 提高每条 shared 载入的算术量 (ILP)
template<int P, int BLK>
__global__ void k_direct_tile_aos4(const float4* __restrict__ p, float* ax, float* ay,
                                   int n, float g, float eps2) {
  __shared__ float4 sp[BLK];
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int i0 = t * 4;
  if (i0 >= n) return;
  float4 pi0 = p[i0];
  float4 pi1 = (i0 + 1 < n) ? p[i0 + 1] : make_float4(0,0,0,0);
  float4 pi2 = (i0 + 2 < n) ? p[i0 + 2] : make_float4(0,0,0,0);
  float4 pi3 = (i0 + 3 < n) ? p[i0 + 3] : make_float4(0,0,0,0);
  float a0x=0,a0y=0,a1x=0,a1y=0,a2x=0,a2y=0,a3x=0,a3y=0;
  for (int t0 = 0; t0 < n; t0 += BLK) {
    int j = t0 + threadIdx.x;
    sp[threadIdx.x] = (j < n) ? p[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    int cnt = min(BLK, n - t0);
    for (int k = 0; k < cnt; k++) {
      float4 q = sp[k];
      float qx = q.x, qy = q.y, gm = g * q.z;
      float dx, dy, d2, w;
      dx = qx - pi0.x; dy = qy - pi0.y; d2 = dx*dx + dy*dy + eps2; w = weight3<P>(d2, gm); a0x += dx*w; a0y += dy*w;
      dx = qx - pi1.x; dy = qy - pi1.y; d2 = dx*dx + dy*dy + eps2; w = weight3<P>(d2, gm); a1x += dx*w; a1y += dy*w;
      dx = qx - pi2.x; dy = qy - pi2.y; d2 = dx*dx + dy*dy + eps2; w = weight3<P>(d2, gm); a2x += dx*w; a2y += dy*w;
      dx = qx - pi3.x; dy = qy - pi3.y; d2 = dx*dx + dy*dy + eps2; w = weight3<P>(d2, gm); a3x += dx*w; a3y += dy*w;
    }
    __syncthreads();
  }
  ax[i0] = a0x; ay[i0] = a0y;
  if (i0 + 1 < n) { ax[i0+1] = a1x; ay[i0+1] = a1y; }
  if (i0 + 2 < n) { ax[i0+2] = a2x; ay[i0+2] = a2y; }
  if (i0 + 3 < n) { ax[i0+3] = a3x; ay[i0+3] = a3y; }
}

// ---------------- Barnes-Hut (GPU 建树) ----------------
// 节点 24B: float4 (mass, cx, cy, halfwidth) + int2 (cstart, ccount)
//   internal: ccount >= 0 (子节点 id 连续 [cstart, cstart+ccount))
//   leaf(单体): ccount == -1, cstart = 天体在排序后数组中的索引
//   多体叶(仅最深一层): ccount <= -2, count = -ccount-1, cstart = lastIdx 中的起始位置
__device__ __forceinline__ uint32_t part1by1(uint32_t v) {
  v &= 0xFFFFu;
  v = (v | (v << 8)) & 0x00FF00FFu;
  v = (v | (v << 4)) & 0x0F0F0F0Fu;
  v = (v | (v << 2)) & 0x33333333u;
  v = (v | (v << 1)) & 0x55555555u;
  return v;
}

__global__ void k_morton(uint32_t* keys, const float4* body, int n,
                         float xmin, float ymin, float inv_scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float4 b = body[i];
  uint32_t u = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (b.x - xmin) * inv_scale));
  uint32_t v = (uint32_t)fminf(65535.0f, fmaxf(0.0f, (b.y - ymin) * inv_scale));
  keys[i] = part1by1(u) | (part1by1(v) << 1);
}

// AoS 打包 (x,y,m,0): 随机聚集只碰 1 条 cache line, 而不是 3 条
__global__ void k_gather4(float4* sb, const float4* body, const int* order, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sb[i] = body[order[i]];
}

// ---- v2: 活跃集随层压实 (keys/parent/idx 一起搬运), 去掉随机 gidOf/gCnt/parentOf ----
__global__ void k_init0(const uint32_t* keysS, uint32_t* keysA, int* idxA, int* parA, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  keysA[i] = keysS[i]; idxA[i] = i; parA[i] = 0;
}

// 节点数据 + 父节点子区间一次算完 (层基址由上一层 levInfo 推出, 不再需要 bump/alloc 核)
__global__ void k_make_link(const int* starts, const int* d_nNodes, const int* idxA,
                            const int* gRankL, const int* boff, const int* d_nAlive,
                            const int* gAlive, const int* parA,
                            int2* levInfo, int L, float hw, int isLast,
                            const float4* sb, float4* nF, int2* nC) {
  int nNodes = *d_nNodes;
  int2 pl = levInfo[L - 1];
  int base = pl.x + pl.y;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    levInfo[L] = make_int2(base, *d_nAlive);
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
      // 最深一层仍有多体 → 多体叶, 遍历时逐体精确求对 (不损失精度)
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
    // 父节点的子区间: 四叉树每个父最多 4 个存活子组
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

// ---- 扫描: 块内 BlockScan + 单块算块偏移, 消费者自行加偏移 (确定性, 无自旋) ----
constexpr int SBLK = 256;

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

__global__ void k_block_off(int* boff, int* d_total, const int* btot, int nb) {
  typedef cub::BlockScan<int, 1024> BS;   // 注意: cub 按 blocked 顺序解释 items
  __shared__ typename BS::TempStorage tmp;
  const int IT = 8;
  int v[IT];
  #pragma unroll
  for (int k = 0; k < IT; k++) { int idx = threadIdx.x * IT + k; v[k] = (idx < nb) ? btot[idx] : 0; }
  int agg = 0;
  BS(tmp).ExclusiveSum(v, v, agg);
  #pragma unroll
  for (int k = 0; k < IT; k++) { int idx = threadIdx.x * IT + k; if (idx < nb) boff[idx] = v[k]; }
  if (threadIdx.x == 0 && d_total) *d_total = agg;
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

// 压实标志: 位置是否继续下潜 (cnt > 1)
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
    if (c.y <= 0) continue;            // 叶或多体叶: 已就绪
    float mt = 0.f, mx = 0.f, my = 0.f;
    for (int j = c.x; j < c.x + c.y; j++) {
      float4 f = nF[j];
      mt += f.x; mx += f.x * f.y; my += f.x * f.z;
    }
    if (mt <= 0.f) mt = 1e-30f;
    nF[id] = make_float4(mt, mx / mt, my / mt, nF[id].w);
  }
}

template<int P>
__global__ void k_bh_accel(const float4* __restrict__ nF, const int2* __restrict__ nC,
                           const int* __restrict__ lastIdx,
                           const float4* __restrict__ sb,
                           float* ax, float* ay, int n, float g, float eps2, float theta2,
                           unsigned long long* inter) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float4 bi = sb[i];
    const float xi = bi.x, yi = bi.y;
    float accx = 0.f, accy = 0.f;
    long long lc = 0;
    int st[64];
    int sp = 0;
    st[sp++] = 0;
    while (sp) {
      int id = st[--sp];
      float4 F = __ldg(&nF[id]);
      int2 C = __ldg(&nC[id]);
      float dx = F.y - xi, dy = F.z - yi;
      float d2 = dx * dx + dy * dy + eps2;
      if (C.y >= 0) {                    // 内部节点
        float s = 2.0f * F.w;
        if (s * s < theta2 * d2) {       // 远场: 整团多点展开
          float w = weight3<P>(d2, g * F.x);
          accx += dx * w; accy += dy * w;
          lc++;
        } else {                         // 近场: 展开子节点
          int c1 = C.x + C.y;
          for (int c = C.x; c < c1; c++) st[sp++] = c;
        }
      } else if (C.y == -1) {            // 单体叶
        if (C.x != i) {
          float w = weight3<P>(d2, g * F.x);
          accx += dx * w; accy += dy * w;
          lc++;
        }
      } else {                           // 多体叶(最深一层): 逐体精确
        int cnt = -C.y - 1;
        const int* pp = lastIdx + C.x;
        for (int k = 0; k < cnt; k++) {
          int j = pp[k];
          if (j == i) continue;
          float4 bj = sb[j];
          float ddx = bj.x - xi, ddy = bj.y - yi;
          float dd2 = ddx * ddx + ddy * ddy + eps2;
          float w = weight3<P>(dd2, g * bj.z);
          accx += ddx * w; accy += ddy * w;
          lc++;
        }
      }
    }
    ax[i] = accx; ay[i] = accy;
    if (inter) atomicAdd(inter, (unsigned long long)lc);
  }
}

// ---------------- 主机侧 ----------------
static void* g_scratch = nullptr;
static size_t g_scratch_sz = 0;
static void* scratch(size_t need) {
  if (need > g_scratch_sz) {
    if (g_scratch) CK(cudaFree(g_scratch));
    CK(cudaMalloc(&g_scratch, need));
    g_scratch_sz = need;
  }
  return g_scratch;
}

static uint64_t g_rng = 88172645463325252ull;
static inline double urand() {
  g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
  return (double)(g_rng >> 11) / 9007199254740992.0;   // [0,1)
}

struct Bodies {
  std::vector<float> x, y, m;
  int n;
};

// dist: 0=disk(demo 星云) 1=uniform 2=core+disk
Bodies gen_bodies(int n, int dist) {
  Bodies B; B.n = n;
  B.x.resize(n); B.y.resize(n); B.m.resize(n);
  for (int i = 0; i < n; i++) {
    double a = urand() * 6.283185307179586;
    double r, mm;
    if (dist == 1) {
      r = 1.4 * std::sqrt(urand()) + 1e-3;
    } else if (dist == 2) {
      bool core = urand() < 0.6;
      r = core ? 0.05 * std::sqrt(urand()) : 0.25 + 0.65 * std::sqrt(urand());
      r += 1e-3;
    } else {
      r = 0.25 + 0.65 * std::pow(urand(), 0.9);
    }
    double u = urand();
    mm = 0.4 + 1.6 * u * u;
    B.x[i] = (float)(r * std::cos(a));
    B.y[i] = (float)(r * std::sin(a));
    B.m[i] = (float)mm;
  }
  return B;
}

// 双精度参考解 (OpenMP)
static void cpu_ref(const Bodies& B, float g, float eps, std::vector<double>& ax, std::vector<double>& ay) {
  int n = B.n;
  ax.assign(n, 0.0); ay.assign(n, 0.0);
  const float* __restrict xx = B.x.data();
  const float* __restrict yy = B.y.data();
  const float* __restrict mm = B.m.data();
  const double e2 = (double)eps * eps, gd = g;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    double xi = xx[i], yi = yy[i], sxv = 0.0, syv = 0.0;
    for (int j = 0; j < n; j++) {
      if (j == i) continue;
      double dx = (double)xx[j] - xi, dy = (double)yy[j] - yi;
      double d2 = dx * dx + dy * dy + e2;
      double inv = 1.0 / std::sqrt(d2);
      double w = gd * mm[j] * inv * inv * inv;
      sxv += dx * w; syv += dy * w;
    }
    ax[i] = sxv; ay[i] = syv;
  }
}

struct Err2 { double rms_rel, max_rel; };

static Err2 compare(const float* ax, const float* ay, const double* rx, const double* ry, int n) {
  double num = 0.0, den = 0.0, maxrel = 0.0, rmsmag = 0.0;
  for (int i = 0; i < n; i++) {
    double ex = (double)ax[i] - rx[i], ey = (double)ay[i] - ry[i];
    double mag = std::hypot(rx[i], ry[i]);
    num += ex * ex + ey * ey;
    den += mag * mag;
    rmsmag += mag * mag;
  }
  rmsmag = std::sqrt(rmsmag / n);
  double thr = 0.1 * rmsmag;
  for (int i = 0; i < n; i++) {
    double mag = std::hypot(rx[i], ry[i]);
    if (mag < thr) continue;
    double e = std::hypot((double)ax[i] - rx[i], (double)ay[i] - ry[i]);
    double rel = e / mag;
    if (rel > maxrel) maxrel = rel;
  }
  Err2 r;
  r.rms_rel = den > 0 ? std::sqrt(num / den) : 0.0;
  r.max_rel = maxrel;
  return r;
}

static Err2 gpu_compare(const float* dAX, const float* dAY, const double* rx, const double* ry, int n) {
  std::vector<float> hx(n), hy(n);
  CK(cudaMemcpy(hx.data(), dAX, (size_t)n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hy.data(), dAY, (size_t)n * 4, cudaMemcpyDeviceToHost));
  return compare(hx.data(), hy.data(), rx, ry, n);
}

// 计时: 先估一次, 再按总时长自适应迭代
template <class F>
static double timeit(F f, double target_ms = 80.0, int min_iters = 3, int max_iters = 500) {
  f(); CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float t1 = 0; CK(cudaEventElapsedTime(&t1, a, b));
  int iters = (int)std::min((double)max_iters, std::max((double)min_iters, target_ms / std::max((double)t1, 0.001)));
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; i++) f();
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float t = 0; CK(cudaEventElapsedTime(&t, a, b));
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  return (double)t / iters;
}

// ---------------- BH 树对象 ----------------
struct BHTree {
  int maxN = 0, maxNodes = 0, maxDepth = 8;
  float rootHalf = 1.f;
  // 排序
  uint32_t* keys = nullptr; uint32_t* keysS = nullptr;
  int* order = nullptr; int* orderS = nullptr;
  float4* sb = nullptr;      // 排序后天体 (x,y,m,0)
  // 建树
  int* idx = nullptr; int* idx2 = nullptr;
  int* rank = nullptr; int* starts = nullptr;
  uint32_t* keysA[2] = {nullptr, nullptr}; int* parA[2] = {nullptr, nullptr};
  int* lastIdx = nullptr;
  int* gAlive = nullptr; int* gRank = nullptr;
  int* rankL = nullptr; int* rankL2 = nullptr; int* btot = nullptr;
  int *boffA = nullptr, *boffB = nullptr, *boffC = nullptr;
  int* d_nAlive = nullptr;
  float4* nF = nullptr; int2* nC = nullptr;
  int2* levInfo = nullptr;                 // 每层 (base, count)
  int* d_nNodes = nullptr; int* d_mActive = nullptr;
  int hostNodes = 0;
  int* h_mActive = nullptr;   // pinned
  int nodeCap = 0;
  // 统计
  int lastLevel = 0;
  int* hostLevBase = nullptr; int* hostLevCnt = nullptr;
  int* hostLevelM = nullptr;

  bool alloc(int N) {
    if (N <= maxN) return true;
    freeAll();
    maxN = N;
    maxNodes = (int)(2.5 * N) + 16;
    nodeCap = maxNodes;
    CK(cudaMalloc(&keys, N * 4)); CK(cudaMalloc(&keysS, N * 4));
    CK(cudaMalloc(&order, N * 4)); CK(cudaMalloc(&orderS, N * 4));
    CK(cudaMalloc(&sb, (size_t)N * sizeof(float4)));
    CK(cudaMalloc(&idx, N * 4)); CK(cudaMalloc(&idx2, N * 4));
    CK(cudaMalloc(&rank, N * 4));
    CK(cudaMalloc(&starts, (N + 1) * 4));
    CK(cudaMalloc(&keysA[0], N * 4)); CK(cudaMalloc(&keysA[1], N * 4));
    CK(cudaMalloc(&parA[0], N * 4)); CK(cudaMalloc(&parA[1], N * 4));
    CK(cudaMalloc(&gAlive, N * 4)); CK(cudaMalloc(&gRank, N * 4));
    int nb = (N + SBLK - 1) / SBLK + 1;
    CK(cudaMalloc(&rankL, N * 4)); CK(cudaMalloc(&rankL2, N * 4)); CK(cudaMalloc(&btot, nb * 4));
    CK(cudaMalloc(&boffA, nb * 4)); CK(cudaMalloc(&boffB, nb * 4)); CK(cudaMalloc(&boffC, nb * 4));
    CK(cudaMalloc(&d_nAlive, 4));
    CK(cudaMalloc(&nF, (size_t)maxNodes * sizeof(float4)));
    CK(cudaMalloc(&nC, (size_t)maxNodes * sizeof(int2)));
    CK(cudaMalloc(&levInfo, (size_t)20 * sizeof(int2)));   // 固定 18 层上限, 支持运行期调深度
    CK(cudaMalloc(&d_nNodes, 4)); CK(cudaMalloc(&d_mActive, 4));
    CK(cudaMallocHost(&h_mActive, 4));
    hostLevBase = (int*)malloc(20 * sizeof(int2));
    hostLevCnt = (int*)malloc(20 * 4);
    hostLevelM = (int*)malloc(20 * 4);
    return true;
  }
  void freeAll() {
    for (void** p : {(void**)&keys, (void**)&keysS, (void**)&order, (void**)&orderS,
                     (void**)&sb, (void**)&idx, (void**)&idx2,
                     (void**)&rank, (void**)&starts, (void**)&gAlive, (void**)&gRank,
                     (void**)&rankL, (void**)&rankL2, (void**)&btot, (void**)&boffA, (void**)&boffB,
                     (void**)&boffC, (void**)&d_nAlive,
                     (void**)&keysA[0], (void**)&keysA[1], (void**)&parA[0], (void**)&parA[1],
                     (void**)&nF, (void**)&nC,
                     (void**)&levInfo, (void**)&d_nNodes, (void**)&d_mActive})
      if (*p) { cudaFree(*p); *p = nullptr; }
    free(hostLevBase); free(hostLevCnt); free(hostLevelM);
    if (h_mActive) { cudaFreeHost(h_mActive); h_mActive = nullptr; }
    hostLevBase = hostLevCnt = hostLevelM = nullptr;
    maxN = 0;
  }
};

__global__ void k_iota(int* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = i;
}
__global__ void k_fill4(float4* p, const float* x, const float* y, const float* m, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = make_float4(x[i], y[i], m[i], 0.f);
}
__global__ void k_root(const float4* sb, int n, float rootHalf, float4* nF, int2* nC) {
  if (threadIdx.x || blockIdx.x) return;
  if (n == 1) { float4 b = sb[0]; nF[0] = make_float4(b.z, b.x, b.y, rootHalf); nC[0] = make_int2(0, -1); }
  else        { nF[0] = make_float4(0.f, 0.f, 0.f, rootHalf);     nC[0] = make_int2(0, 0); }
}

// ---------------- BH 建树 (含每层一次 D2H 活跃计数同步) ----------------
static void bh_build(BHTree& T, const float4* dBody, int n, float xmin, float ymin, float ext) {
  const int D = T.maxDepth;
  int G = (n + 255) / 256;
  k_morton<<<G, 256>>>(T.keys, dBody, n, xmin, ymin, 65535.f / ext);
  k_iota<<<G, 256>>>(T.order, n);
  size_t tmp = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, tmp, T.keys, T.keysS, T.order, T.orderS, n);
  cub::DeviceRadixSort::SortPairs(scratch(tmp), tmp, T.keys, T.keysS, T.order, T.orderS, n);
  k_gather4<<<G, 256>>>(T.sb, dBody, T.orderS, n);
  k_root<<<1, 1>>>(T.sb, n, T.rootHalf, T.nF, T.nC);
  int2 lev0 = make_int2(0, 1);
  CK(cudaMemcpy(T.levInfo, &lev0, 8, cudaMemcpyHostToDevice));
  int lastLevel = 0;
  T.hostLevelM[0] = n;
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
      float hw = T.rootHalf * (float)std::ldexp(1.0, -L);
      k_make_link<<<nb, SBLK>>>(T.starts, T.d_nNodes, T.idx, T.rankL2, T.boffB, T.d_nAlive,
                                T.gAlive, T.parA[cur], T.levInfo, L, hw, isLast,
                                T.sb, T.nF, T.nC);
      lastLevel = L;
      T.hostLevelM[L] = m;
      if (getenv("NBHDBG")) {
        int nn = 0; int2 li;
        CK(cudaMemcpy(&nn, T.d_nNodes, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&li, T.levInfo + L, 8, cudaMemcpyDeviceToHost));
        printf("    [L=%d] m=%d groups=%d nodes=%d hw=%.3e\n", L, m, nn, li.y, hw);
      }
      if (isLast) break;
      k_flags_compact<<<nb, SBLK>>>(T.rankL, T.btot, T.keysA[cur], T.rank, T.starts, shift, m);
      k_block_off<<<1, 1024>>>(T.boffC, T.d_mActive, T.btot, nb);
      k_scatter<<<nb, SBLK>>>(T.keysA[cur], T.idx, T.rankL, T.boffC, T.rank, T.starts,
                              T.rankL2, T.boffB, T.levInfo, L, shift,
                              T.keysA[cur ^ 1], T.idx2, T.parA[cur ^ 1], m);
      CK(cudaMemcpyAsync(T.h_mActive, T.d_mActive, 4, cudaMemcpyDeviceToHost));
      CK(cudaStreamSynchronize(0));
      int mNext = *T.h_mActive;
      if (mNext == 0) break;
      std::swap(T.idx, T.idx2);
      cur ^= 1;
      m = mNext;
    }
  }
  T.lastIdx = T.idx;          // 最后一层的活跃体列表 (多体叶按位置引用它)
  T.lastLevel = lastLevel;
  LASTCK();
  CK(cudaMemcpy(T.hostLevBase, T.levInfo, sizeof(int2) * (D + 2), cudaMemcpyDeviceToHost));
  T.hostNodes = (n <= 1) ? 1 : (T.hostLevBase[2 * lastLevel] + T.hostLevBase[2 * lastLevel + 1]);
  // 自底向上聚合 (叶已就绪)
  for (int L = lastLevel - 1; L >= 0; L--) {
    int cnt = T.hostLevBase[2 * L + 1];
    if (cnt <= 0) continue;
    k_aggregate<<<256, 256>>>(T.levInfo, L, T.nF, T.nC);
  }
  LASTCK();
}


// ---------------- 树校验 ----------------
static int bh_validate(BHTree& T, int n, const float* hx, const float* hy, const float* hm) {
  int nodes = 0;
  nodes = T.hostNodes;
  std::vector<float4> F(nodes);
  std::vector<int2> C(nodes);
  std::vector<int> hidx(n);
  CK(cudaMemcpy(hidx.data(), T.lastIdx, (size_t)n * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(F.data(), T.nF, (size_t)nodes * sizeof(float4), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(C.data(), T.nC, (size_t)nodes * sizeof(int2), cudaMemcpyDeviceToHost));
  std::vector<int> cnt(n, 0);
  std::vector<int> stk; stk.push_back(0);
  std::vector<int> depthOf(nodes, -1);
  depthOf[0] = 0;
  long long bad = 0, ints = 0, leaves = 0, multi = 0;
  double mass = 0;
  while (!stk.empty()) {
    int id = stk.back(); stk.pop_back();
    int2 c = C[id];
    int d = depthOf[id];
    if (c.y >= 0) {
      ints++;
      if (c.y == 0) { printf("  [!] internal id=%d depth=%d with 0 children\n", id, d); bad++; continue; }
      for (int k = c.x; k < c.x + c.y; k++) {
        if (k < 0 || k >= nodes) { printf("  [!] child out of range %d\n", k); bad++; continue; }
        depthOf[k] = d + 1;
        stk.push_back(k);
      }
    } else if (c.y == -1) {
      leaves++;
      if (c.x < 0 || c.x >= n) { printf("  [!] leaf body out of range %d\n", c.x); bad++; }
      else cnt[c.x]++;
      mass += F[id].x;
    } else {
      multi++;
      int k2 = -c.y - 1;
      for (int k = 0; k < k2; k++) { int b = hidx[c.x + k]; if (b >= 0 && b < n) cnt[b]++; }
      mass += F[id].x;
    }
  }
  long long missing = 0, dup = 0;
  for (int i = 0; i < n; i++) { if (cnt[i] == 0) missing++; else if (cnt[i] > 1) dup++; }
  // 质量校验: 根质量 vs 总和
  double ms = 0;
  for (int i = 0; i < n; i++) ms += hm[i];
  printf("  [validate n=%d] nodes=%d internal=%lld leaves=%lld multi=%lld bad=%lld missing=%lld dup=%lld "
         "rootMass=%.4f sumMass=%.4f relerr=%.2e\n",
         n, nodes, ints, leaves, multi, bad, missing, dup, (double)F[0].x, ms,
         std::fabs((double)F[0].x - ms) / ms);
  (void)hx; (void)hy;
  return bad == 0 && missing == 0 && dup == 0;
}

// ---------------- 结果输出 ----------------
static FILE* g_csv = nullptr;

static void row(const char* mode, const char* method, const char* dist, int n,
                float theta, int prec, double ms, double mpairs_s, double tflops,
                double rms, double mx, const char* note) {
  const char* pn = (prec >= 0) ? prec_name(prec) : "-";
  if (g_csv)
    fprintf(g_csv, "%s,%s,%s,%d,%.2f,%s,%.4f,%.2f,%.3f,%.3e,%.3e,%s\n",
            mode, method, dist, n, theta, pn, ms, mpairs_s, tflops, rms, mx, note);
  printf("%-26s %7s %8d %5.2f %-11s %9.4f ms %8.2f Mp/s %7.2f TFLOP/s  rms %.2e max %.2e  %s\n",
         method, dist, n, theta, pn, ms, mpairs_s, tflops, rms, mx, note);
}

// ---------------- 主流程 ----------------
int main(int argc, char** argv) {
  cudaSetDeviceFlags(cudaDeviceScheduleSpin);
  bool quick = false;
  int bhonly_n = 0, bhonly_it = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--quick")) quick = true;
    if (!strcmp(argv[i], "--bhonly") && i + 2 < argc) { bhonly_n = atoi(argv[i+1]); bhonly_it = atoi(argv[i+2]); }
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int clk_khz = 0;
  cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
  printf("GPU: %s  sm_%d%d  SM=%d  max.sm=%.2f GHz  mem=%.0f MB  L2=%.2f MB\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         clk_khz / 1e6, prop.totalGlobalMem / 1048576.0, prop.l2CacheSize / 1048576.0);
  printf("fp32, flop/pair=14 (convention)\n\n");
  const int SM = prop.multiProcessorCount;

  g_csv = fopen("results/bench.csv", "w");
  if (g_csv) fprintf(g_csv, "mode,method,dist,n,theta,prec,ms,mpairs_s,tflops,rms_rel,max_rel,note\n");

  const float G = 0.01f, EPS = 0.03f;
  int maxN = quick ? 262144 : 2097152;

  float *dX = nullptr, *dY = nullptr, *dM = nullptr, *dAX = nullptr, *dAY = nullptr;
  float4* dAoS = nullptr;
  if (bhonly_n > 0) {   // 只跑 BH, 便于 nsys 分析
    int n = bhonly_n;
    Bodies B = gen_bodies(n, 0);
    CK(cudaMalloc(&dX, (size_t)n * 4)); CK(cudaMalloc(&dY, (size_t)n * 4));
    CK(cudaMalloc(&dM, (size_t)n * 4)); CK(cudaMalloc(&dAX, (size_t)n * 4));
    CK(cudaMalloc(&dAY, (size_t)n * 4)); CK(cudaMalloc(&dAoS, (size_t)n * 16));
    CK(cudaMemcpy(dX, B.x.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dY, B.y.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dM, B.m.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    k_fill4<<<(n + 255) / 256, 256>>>(dAoS, dX, dY, dM, n);
    float xmin = B.x[0], xmax = B.x[0], ymin = B.y[0], ymax = B.y[0];
    for (int i = 1; i < n; i++) {
      xmin = std::min(xmin, B.x[i]); xmax = std::max(xmax, B.x[i]);
      ymin = std::min(ymin, B.y[i]); ymax = std::max(ymax, B.y[i]);
    }
    float ext = std::max(xmax - xmin, ymax - ymin);
    BHTree T2;
    T2.alloc(n);
    int travGrid = std::min((n + 255) / 256, SM * 8);
    for (int it = 0; it < bhonly_it; it++) {
      bh_build(T2, dAoS, n, xmin, ymin, ext);
      k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T2.nF, T2.nC, T2.lastIdx, T2.sb,
                                             dAX, dAY, n, G, 0.06f * 0.06f, 1.0f, nullptr);
    }
    CK(cudaDeviceSynchronize());
    printf("bhonly n=%d iters=%d done\n", n, bhonly_it);
    return 0;
  }
  CK(cudaMalloc(&dX, (size_t)maxN * 4)); CK(cudaMalloc(&dY, (size_t)maxN * 4));
  CK(cudaMalloc(&dM, (size_t)maxN * 4));
  CK(cudaMalloc(&dAX, (size_t)maxN * 4)); CK(cudaMalloc(&dAY, (size_t)maxN * 4));
  CK(cudaMalloc(&dAoS, (size_t)maxN * 16));

  BHTree T;
  if (const char* dv = getenv("NBHDEPTH")) T.maxDepth = atoi(dv);
  printf("BH tree max depth = %d (multi-leaf at the deepest level is exact)\n\n", T.maxDepth);
  unsigned long long* dInter = nullptr; CK(cudaMalloc(&dInter, 8));

  std::vector<double> rax, ray;

  auto upload = [&](const Bodies& B) {
    CK(cudaMemcpy(dX, B.x.data(), (size_t)B.n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dY, B.y.data(), (size_t)B.n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dM, B.m.data(), (size_t)B.n * 4, cudaMemcpyHostToDevice));
    k_fill4<<<(B.n + 255) / 256, 256>>>(dAoS, dX, dY, dM, B.n);
    LASTCK();
  };

  auto report = [&](const char* mode, const char* method, const char* dist, int n, float theta,
                    int prec, double ms, double& out_tflops, double rms, double mx, const char* note) {
    double pairs = 0.5 * (double)n * (n - 1);
    double mpairs = pairs / ms * 1e-3;
    double tf = 14.0 * pairs / ms * 1e-9;
    out_tflops = tf;
    row(mode, method, dist, n, theta, prec, ms, mpairs, tf, rms, mx, note);
  };

  // ===== 1) 小规模: 直和内存布局对比 =====
  printf("=== 小规模模式: 直和 (disk 分布, eps=%.2f) ===\n", EPS);
  int smallN[] = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
  for (int si = 0; si < 7; si++) {
    int n = smallN[si];
    if (n > maxN) break;
    Bodies B = gen_bodies(n, 0);
    upload(B);
    bool have_ref = (n <= 32768);
    if (have_ref) cpu_ref(B, G, EPS, rax, ray);
    int G_ = (n + 255) / 256;

    struct M { const char* name; std::function<void()> fn; int prec; };
    std::vector<M> ms;

    ms.push_back({"direct_naive_soa", [&]{ k_direct_naive<P_RSQRT><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS * EPS); }, P_RSQRT});
    ms.push_back({"direct_tile_soa",  [&]{ k_direct_tile<P_RSQRT, 256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS * EPS); }, P_RSQRT});
    ms.push_back({"direct_tile_aos",  [&]{ k_direct_tile_aos<P_RSQRT, 256><<<G_, 256>>>(dAoS, dAX, dAY, n, G, EPS * EPS); }, P_RSQRT});
    int G4 = (n + 4 * 256 - 1) / (4 * 256);
    ms.push_back({"direct_tile_aos4", [&]{ k_direct_tile_aos4<P_RSQRT, 256><<<G4, 256>>>(dAoS, dAX, dAY, n, G, EPS * EPS); }, P_RSQRT});

    for (auto& mm : ms) {
      double t = timeit(mm.fn, 80.0, 3, 200);
      LASTCK();
      double rms = -1, mx = -1;
      if (have_ref) { Err2 e = gpu_compare(dAX, dAY, rax.data(), ray.data(), n); rms = e.rms_rel; mx = e.max_rel; }
      double tf; report("small", mm.name, "disk", n, 0.f, mm.prec, t, tf, rms, mx, "");
    }
  }

  // ===== 2) 精度变体对比 (tile SoA) =====
  printf("\n=== 低精度函数对比 (direct_tile_soa, disk, eps=%.2f) ===\n", EPS);
  int precN[] = {16384, 65536};
  for (int pi = 0; pi < 2; pi++) {
    int n = precN[pi];
    if (n > maxN) continue;
    Bodies B = gen_bodies(n, 0);
    upload(B);
    bool have_ref = true;   // 65536 也做参考 (~4 Gpair, 多线程几秒)
    cpu_ref(B, G, EPS, rax, ray);
    int G_ = (n + 255) / 256;
    const int PV[5] = {P_SQRT, P_RSQRT, P_RN, P_FAST1, P_FAST0};
    for (int k = 0; k < 5; k++) {
      int pc = PV[k];
      double t;
      if (pc == P_SQRT)      t = timeit([&]{ k_direct_tile<P_SQRT, 256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS*EPS); }, 80.0);
      else if (pc == P_RSQRT)t = timeit([&]{ k_direct_tile<P_RSQRT,256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS*EPS); }, 80.0);
      else if (pc == P_RN)   t = timeit([&]{ k_direct_tile<P_RN,   256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS*EPS); }, 80.0);
      else if (pc == P_FAST1)t = timeit([&]{ k_direct_tile<P_FAST1,256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS*EPS); }, 80.0);
      else                   t = timeit([&]{ k_direct_tile<P_FAST0,256><<<G_, 256>>>(dX, dY, dM, dAX, dAY, n, G, EPS*EPS); }, 80.0);
      LASTCK();
      Err2 e = {0, 0};
      if (have_ref) e = gpu_compare(dAX, dAY, rax.data(), ray.data(), n);
      double tf; report("prec", "direct_tile_soa", "disk", n, 0.f, pc, t, tf, e.rms_rel, e.max_rel, "");
    }
  }

  // ===== 3) 大规模: Barnes-Hut =====
  printf("\n=== 大规模模式: Barnes-Hut (GPU 建树, disk, eps=0.06, theta=1.0) ===\n");
  const float BHEPS = 0.06f;
  int bigN[] = {4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152};
  int nb = 10;
  for (int bi = 0; bi < nb; bi++) {
    int n = bigN[bi];
    if (n > maxN) break;
    Bodies B = gen_bodies(n, 0);
    upload(B);
    size_t fr0 = 0, tot0 = 0, fr1 = 0, tot1 = 0;
    cudaMemGetInfo(&fr0, &tot0);
    T.alloc(n);
    cudaMemGetInfo(&fr1, &tot1);
    printf("     [VRAM n=%d] tree+buffers %.1f MB (free %.0f/%.0f MB)\n",
           n, (double)(fr0 - fr1) / 1048576.0, fr1 / 1048576.0, tot1 / 1048576.0);
    float xmin = B.x[0], xmax = B.x[0], ymin = B.y[0], ymax = B.y[0];
    for (int i = 1; i < n; i++) {
      xmin = std::min(xmin, B.x[i]); xmax = std::max(xmax, B.x[i]);
      ymin = std::min(ymin, B.y[i]); ymax = std::max(ymax, B.y[i]);
    }
    float ext = std::max(xmax - xmin, ymax - ymin);
    int G_ = (n + 255) / 256;
    int travGrid = std::min((n + 255) / 256, SM * 8);

    // 建树计时
    double tb = timeit([&]{ bh_build(T, dAoS, n, xmin, ymin, ext); }, 100.0, 3, 20);
    int nodes = 0;
    nodes = T.hostNodes;

    // 遍历计时 (不计交互), 再单独一次取交互数
    double tt = timeit([&]{
      k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                             dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, nullptr);
    }, 80.0, 3, 50);
    CK(cudaMemset(dInter, 0, 8));
    k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                           dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, dInter);
    unsigned long long inter = 0;
    CK(cudaMemcpy(&inter, dInter, 8, cudaMemcpyDeviceToHost));
    LASTCK();

    double pairs = 0.5 * (double)n * (n - 1);
    char note[200];
    double vram_mb = ((double)T.maxNodes * 24.0 + (double)n * 4.0 * 18.0) / 1048576.0;
    snprintf(note, sizeof(note), "build %.3f ms, nodes %d, lv %d, inter/body %.0f, vram %.1f MB, %.0f B/body",
             tb, nodes, T.lastLevel, (double)inter / n, vram_mb, T.maxNodes * 24.0 / n + 72.0);
    double tf = 14.0 * (double)inter / tt * 1e-9;
    row("large", "bh_traverse", "disk", n, 1.0f, P_RSQRT, tt, (double)inter / tt * 1e-3, tf, -1, -1, note);
    row("large", "bh_build", "disk", n, 0.f, -1, tb, 0, 0, -1, -1, "");
    row("large", "bh_total", "disk", n, 0.f, -1, tb + tt, 0, 0, -1, -1, "");
    printf("     [BH n=%d] direct 等价 %.2f Mp/s\n", n, pairs / (tb + tt) * 1e-3);

    if (quick && n == 16384) {
      Bodies S2; S2.n = n; S2.x.resize(n); S2.y.resize(n); S2.m.resize(n);
      { std::vector<float4> tmp(n); CK(cudaMemcpy(tmp.data(), T.sb, (size_t)n * 16, cudaMemcpyDeviceToHost));
        for (int q = 0; q < n; q++) { S2.x[q]=tmp[q].x; S2.y[q]=tmp[q].y; S2.m[q]=tmp[q].z; } }
      bh_validate(T, n, S2.x.data(), S2.y.data(), S2.m.data());
    }

    // 精度 (65k 与双精度对比) + θ 扫描
    if (n == 65536) {
      Bodies S; S.n = n; S.x.resize(n); S.y.resize(n); S.m.resize(n);
      { std::vector<float4> tmp(n); CK(cudaMemcpy(tmp.data(), T.sb, (size_t)n * 16, cudaMemcpyDeviceToHost));
        for (int q = 0; q < n; q++) { S.x[q]=tmp[q].x; S.y[q]=tmp[q].y; S.m[q]=tmp[q].z; } }
      cpu_ref(S, G, BHEPS, rax, ray);
      float th[4] = {0.5f, 0.75f, 1.0f, 1.25f};
      for (int k = 0; k < 4; k++) {
        double t = timeit([&]{
          k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                                 dAX, dAY, n, G, BHEPS * BHEPS, th[k] * th[k], nullptr);
        }, 80.0, 3, 50);
        CK(cudaMemset(dInter, 0, 8));
        k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                               dAX, dAY, n, G, BHEPS * BHEPS, th[k] * th[k], dInter);
        unsigned long long it2 = 0;
        CK(cudaMemcpy(&it2, dInter, 8, cudaMemcpyDeviceToHost));
        Err2 e = gpu_compare(dAX, dAY, rax.data(), ray.data(), n);
        char nn[96]; snprintf(nn, sizeof(nn), "inter/body %.0f", (double)it2 / n);
        row("large", "bh_theta", "disk", n, th[k], P_RSQRT, t, (double)it2 / t * 1e-3,
            14.0 * (double)it2 / t * 1e-9, e.rms_rel, e.max_rel, nn);
      }
      // 精度变体
      const int PV[5] = {P_SQRT, P_RSQRT, P_RN, P_FAST1, P_FAST0};
      for (int k = 0; k < 5; k++) {
        int pc = PV[k];
        auto run = [&](auto tag) {
          k_bh_accel<decltype(tag)::value><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
            dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, nullptr);
        };
        double t;
        if (pc == P_SQRT)  t = timeit([&]{ run(std::integral_constant<int, P_SQRT>{}); }, 80.0, 3, 50);
        else if (pc == P_RSQRT) t = timeit([&]{ run(std::integral_constant<int, P_RSQRT>{}); }, 80.0, 3, 50);
        else if (pc == P_RN) t = timeit([&]{ run(std::integral_constant<int, P_RN>{}); }, 80.0, 3, 50);
        else if (pc == P_FAST1) t = timeit([&]{ run(std::integral_constant<int, P_FAST1>{}); }, 80.0, 3, 50);
        else t = timeit([&]{ run(std::integral_constant<int, P_FAST0>{}); }, 80.0, 3, 50);
        Err2 e = gpu_compare(dAX, dAY, rax.data(), ray.data(), n);
        row("large", "bh_prec", "disk", n, 1.0f, pc, t, 0, 0, e.rms_rel, e.max_rel, "");
      }
    }

    // θ 在大 N 上的耗时扫描
    if (n == 262144) {
      float th[4] = {0.5f, 0.75f, 1.0f, 1.25f};
      for (int k = 0; k < 4; k++) {
        double t = timeit([&]{
          k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                                 dAX, dAY, n, G, BHEPS * BHEPS, th[k] * th[k], nullptr);
        }, 80.0, 3, 30);
        CK(cudaMemset(dInter, 0, 8));
        k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                               dAX, dAY, n, G, BHEPS * BHEPS, th[k] * th[k], dInter);
        unsigned long long it2 = 0;
        CK(cudaMemcpy(&it2, dInter, 8, cudaMemcpyDeviceToHost));
        char nn[96]; snprintf(nn, sizeof(nn), "inter/body %.0f", (double)it2 / n);
        row("large", "bh_theta", "disk", n, th[k], P_RSQRT, t, (double)it2 / t * 1e-3,
            14.0 * (double)it2 / t * 1e-9, -1, -1, nn);
      }
    }
  }

  // ===== 4) 建树深度调优 =====
  printf("\n=== 建树深度调优: BH@131072, disk, theta=1.0 ===\n");
  {
    int n = 131072;
    Bodies B = gen_bodies(n, 0);
    upload(B);
    T.alloc(n);
    float xmin = B.x[0], xmax = B.x[0], ymin = B.y[0], ymax = B.y[0];
    for (int i = 1; i < n; i++) {
      xmin = std::min(xmin, B.x[i]); xmax = std::max(xmax, B.x[i]);
      ymin = std::min(ymin, B.y[i]); ymax = std::max(ymax, B.y[i]);
    }
    float ext = std::max(xmax - xmin, ymax - ymin);
    int travGrid = std::min((n + 255) / 256, SM * 8);
    int depths[4] = {6, 8, 10, 12};
    for (int di = 0; di < 4; di++) {
      T.maxDepth = depths[di];
      double tb = timeit([&]{ bh_build(T, dAoS, n, xmin, ymin, ext); }, 100.0, 3, 20);
      double tt = timeit([&]{
        k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                               dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, nullptr);
      }, 80.0, 3, 50);
      int nodes = 0; nodes = T.hostNodes;
      char nn[96]; snprintf(nn, sizeof(nn), "build %.3f ms, nodes %d, nodes/body %.2f",
                            tb, nodes, (double)nodes / n);
      row("depth", "bh_traverse", "disk", n, (float)depths[di], P_RSQRT, tt, 0, 0, -1, -1, nn);
      row("depth", "bh_build", "disk", n, 0.f, -1, tb, 0, 0, -1, -1, nn);
    }
    T.maxDepth = 8;
  }

  // ===== 5) 分布鲁棒性 (disk / uniform / core+disk) =====
  printf("\n=== 分布鲁棒性: BH@131072 (theta=1.0), direct@32768 ===\n");
  const char* dname[3] = {"disk", "uniform", "core"};
  for (int di = 0; di < 3; di++) {
    int n = 131072;
    Bodies B = gen_bodies(n, di);
    upload(B);
    T.alloc(n);
    float xmin = B.x[0], xmax = B.x[0], ymin = B.y[0], ymax = B.y[0];
    for (int i = 1; i < n; i++) {
      xmin = std::min(xmin, B.x[i]); xmax = std::max(xmax, B.x[i]);
      ymin = std::min(ymin, B.y[i]); ymax = std::max(ymax, B.y[i]);
    }
    float ext = std::max(xmax - xmin, ymax - ymin);
    int travGrid = std::min((n + 255) / 256, SM * 8);
    double tb = timeit([&]{ bh_build(T, dAoS, n, xmin, ymin, ext); }, 100.0, 3, 20);
    double tt = timeit([&]{
      k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                             dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, nullptr);
    }, 80.0, 3, 50);
    CK(cudaMemset(dInter, 0, 8));
    k_bh_accel<P_RSQRT><<<travGrid, 256>>>(T.nF, T.nC, T.lastIdx, T.sb,
                                           dAX, dAY, n, G, BHEPS * BHEPS, 1.0f, dInter);
    unsigned long long it2 = 0;
    CK(cudaMemcpy(&it2, dInter, 8, cudaMemcpyDeviceToHost));
    int nodes = 0; nodes = T.hostNodes;
    char nn[128]; snprintf(nn, sizeof(nn), "build %.3f ms, nodes %d, inter/body %.0f", tb, nodes, (double)it2 / n);
    row("dist", "bh_traverse", dname[di], n, 1.0f, P_RSQRT, tt, (double)it2 / tt * 1e-3,
        14.0 * (double)it2 / tt * 1e-9, -1, -1, nn);
    row("dist", "bh_build", dname[di], n, 0.f, -1, tb, 0, 0, -1, -1, "");

    int n2 = 32768;
    Bodies B2 = gen_bodies(n2, di);
    upload(B2);
    int G_ = (n2 + 255) / 256;
    double td = timeit([&]{ k_direct_tile_aos<P_RSQRT, 256><<<G_, 256>>>(dAoS, dAX, dAY, n2, G, EPS*EPS); }, 80.0, 3, 100);
    double pairs2 = 0.5 * (double)n2 * (n2 - 1);
    row("dist", "direct_tile_aos", dname[di], n2, 0.f, P_RSQRT, td, pairs2 / td * 1e-3,
        14.0 * pairs2 / td * 1e-9, -1, -1, "");
  }

  printf("\n提示: 小规模(<=N*)用直和, 大规模用 BH; 交叉点见 direct/bh 各行.\n");
  if (g_csv) fclose(g_csv);
  printf("\n完成. 结果已写入 results/bench.csv\n");
  return 0;
}