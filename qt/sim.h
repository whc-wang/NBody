#pragma once
#include <cstdint>
#include <cstdio>

// CUDA N 体物理 + 渲染缓冲 (供 Qt/GL 使用)
// 世界坐标: 屏幕高度对应 2/zoom 个世界单位
namespace sim {

struct Stats {
  int n = 0;          // 天体数
  int nodes = 0;      // BH 节点数 (直和时为 0)
  int mode = 0;       // 0=直和 1=Barnes-Hut
  int lastLevel = 0;  // 树深
  float step_ms = 0;  // 最近一次物理步 (含建树)
};

void init(int maxN);
void shutdown();
// 引擎支持的最大粒子数: 按空闲显存与每体内存占用估算 (状态数组+BH树+合并累加器+排序临时)
long long engine_max_bodies();

void clear();
// 批量追加天体 (一次拷贝, 星云团用); 返回实际添加数
int add_bodies(const float* x, const float* y, const float* vx, const float* vy,
               const float* m, int count);
// 带粒子种类 (species: 0=上夸克u 1=下夸克d 2=电子e- 3=正电子e+ 4=光子γ 5=胶子g 6=中微子ν)
int add_bodies_kind(const float* x, const float* y, const float* vx, const float* vy,
                    const float* m, const int* species, int count);
// 带种类 + 色荷 (color: 夸克 0/1/2=R/G/B, 非夸克 -1); 用于自然形成色单态重子
int add_bodies_full(const float* x, const float* y, const float* vx, const float* vy,
                    const float* m, const int* species, const int* color, int count);
// 3D 版: 带 z/vz (粒子物理模式真 3D)
int add_bodies_full3(const float* x, const float* y, const float* z,
                     const float* vx, const float* vy, const float* vz,
                     const float* m, const int* species, const int* color, int count);
int add_body(float x, float y, float vx, float vy, float m);
void zero_momentum();
void remove_outside(float bound);

// 粒子物理模式 (小规模直和, 仅验证可行性): 库仑+洛伦兹+强+弱, 不建树/不合并
// alphaS/sigma: 强作用 Cornell 势 V=-4αs/3r+σr 的库仑项与弦张力; rConf 截断; rWeak 弱作用程
void set_particle_mode(bool on);
bool particle_mode();
void set_particle_params(float kE, float kB, float alphaS, float sigma, float kW,
                         float rConf, float rWeak);

// 一个子步 (内部按 N 选直和 / BH)
void step(float dt, float g, float eps);
void set_preview_exact(bool on);   // true = 预览忽略 BH 树
int max_bodies();

// 发射预览轨迹: 写入内部缓冲, 返回点数; 主机指针
// eps 必须与实际 step() 的软化长度一致 (预设不同 eps 不同)
int preview(float x0, float y0, float vx0, float vy0, float dt, int steps, float g, float eps);
const float* preview_pts();

// 把 (x, y, z, m) 交织写入 CUDA 映射到的 GL 缓冲 (每体 16 字节)
// (test 3D 模式; staging 回退用 fetch_render_buffer 显式 D2H 交织)
void fill_render_buffer(float* mapped, int cap);
// staging 回退路径: 把 (x, y, m) 交织取回到主机缓冲; 返回天体数。
// (不能把主机指针直接传给写设备的 kernel)
int fetch_render_buffer(float* host, int cap);

Stats stats();
int count();
float max_speed();   // 当前最大速率, 供自动限速用
// 相对速率的 q 分位数 (0..1; 0.75 = 上四分位数)。先按网格估计局域平均流速,
// 再统计 |v - v_local| 的直方图分位数 (256 bin, bin 内线性插值)。
// 整体漂移/旋转/膨胀属于局域共同运动, 不触发限速; 只限制粒子相对邻近流体的运动。
float speed_percentile(float q);

// 碰撞合并开关: 默认只有重天体 (m >= 2) 参与; 打开后轻粒子 (星云/撒团) 也合并
void set_light_merge(bool on);
bool light_merge();

// 粒子密度 ρ: 碰撞半径 r = 0.0032·∛(m/ρ)。ρ 越大同质量半径越小, ρ=1 为原版表现。
void set_rho(float rho);
float rho();

// ---- 存档物理参数元数据 (NBSV v4, 固定 128 字节) ----
// 保存"当前选中的物理/模拟参数"：引力 G、软化 eps、时间流速、空间边界、粒子密度 ρ、
// 轻粒子合并、自动限速、质量/发射团/预设粒子数，以及 test 分支的粒子物理强度等。
// 读档时恢复到 sim 与 GUI 控件；旧 v1 存档无参数块，保留当前参数且仍可读。
constexpr int PHYS_FLAG_AUTOSPEED   = 1 << 0;   // P.autoSpeed 自动限速
constexpr int PHYS_FLAG_LIGHTMERGE  = 1 << 1;   // 轻粒子也合并
constexpr int PHYS_FLAG_CLOUDMULTI  = 1 << 2;   // 星云多团模式
constexpr int PHYS_FLAG_PARTICLEMODE= 1 << 3;   // test 分支: 微观粒子物理模式标志 (main 无此模式，仅保留元数据兼容位)
constexpr int PHYS_FLAG_FIRECLUSTER = 1 << 4;   // test: 右键发射粒子团
constexpr int PHYS_FLAG_NUCANTI     = 1 << 5;   // test: 反物质放置
constexpr int PHYS_FLAG_LATTICEMODE = 1 << 6;   // test: 显示 SU(2) 格点规范场
struct PhysicsParams {
  // 引力沙盘/通用模拟参数
  float gravity;       // 引力 G (P.g)
  float softening;     // 软化 eps (P.eps)
  float timeScale;     // 时间流速
  float bound;         // 空间边界 (remove_outside)
  float rho;           // 粒子密度 ρ (碰撞/渲染半径 r=0.0032·∛(m/ρ))
  float cloudMass;     // 带速度星云团单粒子质量
  float cloudDensity;  // 星云团密度
  // test 分支: 微观粒子作用强度 / 弦张力 / 截断 / 格点 beta
  float pkE, pkB, pAlphaS, pSigma, pkW, prConf, prWeak, latticeBeta;
  int massSlider;      // UI 质量滑块位置 0..100 (sliderToMass)
  int preset;          // 最近选中的预设 0..5 (-1=自定义)
  int flags;           // PHYS_FLAG_*
  int cloudCount;      // 多团数量
  int nebulaN;         // 星云预设粒子数
  int universeN;       // 宇宙预设粒子数
  // test 分支粒子/核/格点选中参数
  int particleN;
  int fireSpecies;     // 选中发射种类 id
  int fireCount, fireRU, fireRD, fireRE;
  int nucZ, nucN, nucQ;
  int latticeSweeps;
  // NBSV v4 兼容槽位 (旧称 reserved): 天数小数部分，单位 1e-6 天 (四舍五入，范围 ±500000)。
  // 头部 int32 days 仍为最近整数天；读档 exact = days + daysFrac*1e-6；旧档为 0。
  int daysFrac;
};
static_assert(sizeof(PhysicsParams) == 128, "NBSV v4 物理参数块固定 128 字节");

PhysicsParams default_physics_params();
void set_save_params(const PhysicsParams& p);     // 保存前由应用层设置当前选中的物理参数
PhysicsParams get_save_params();
const PhysicsParams& loaded_params();             // 最近一次 v4 load_state 读到的参数
bool last_load_had_params();                      // 最近一次读档是否带参数块 (v4=true; v1=false)

// 二进制存档 (小端):
//   v1: 魔数 NBSV + int32 版本=1 + int32 天数 + n×20B (x,y,vx,vy,m)
//   v4: 魔数 NBSV + int32 版本=4 + int32 天数 + int32 bodyStride + int32 metaSize
//       + metaSize 字节 PhysicsParams(128B) + n×bodyStride 天体记录
//       main bodyStride=20 (5 float); test bodyStride=32 (含 3D/种类/色荷等)
// 返回写入/读出的整数天数 (兼容旧接口), 失败返回 -1; 精确天数用 loaded_days()
void sim_set_days(double days);   // 主机侧把模拟天数 (可带小数) 喂给存档层
double loaded_days();             // 最近一次成功读档恢复的精确天数 (v4 含小数, v1 为整数)
int save_state(FILE* fp);
int load_state(FILE* fp);
// 最近一次 save_state 实际写出的字节数 (含 v4 头+参数块 =148B 或 v1 头 12B; 失败为 0)
long long last_save_bytes();

// 测试钩子: 单独跑一次碰撞合并, 并把状态拷回主机做数值核对
void merge_once();
int fetch_all(float* x, float* y, float* vx, float* vy, float* m, int cap);
int fetch_species(int* sp, int cap);
// 色流管: 输出可成色单态且禁闭的夸克对连线端点 (x0,y0,z0,x1,y1,z1)*n 到 hostOut; 返回线段数
int build_flux(float* hostOut, int capSeg);

// CUDA-GL 互操作 (在 GL 上下文中调用)
int gl_register(unsigned vbo, void** res);
void gl_unregister(void* res);
int gl_map(void* res, void** ptr, size_t* size);
int gl_unmap(void* res);

}  // namespace sim