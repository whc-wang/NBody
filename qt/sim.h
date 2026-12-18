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
int add_body(float x, float y, float vx, float vy, float m);
void zero_momentum();
void remove_outside(float bound);

// 一个子步 (内部按 N 选直和 / BH)
void step(float dt, float g, float eps);
void set_preview_exact(bool on);   // true = 预览忽略 BH 树
int max_bodies();

// 发射预览轨迹: 写入内部缓冲, 返回点数; 主机指针
int preview(float x0, float y0, float vx0, float vy0, float dt, int steps, float g);
const float* preview_pts();

// 把 (x, y, m) 交织写入 CUDA 映射到的 GL 缓冲 (每体 12 字节)
void fill_render_buffer(float* mapped, int cap);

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

// 二进制存档 (小端): 魔数 NBSV + 版本 + 天数 + 每体 (x,y,vx,vy,m) float32
// 返回写入/读出的天数, 失败返回 -1
void sim_set_days(int days);   // 主机侧把模拟天数喂给存档层
int save_state(FILE* fp);
int load_state(FILE* fp);
// 最近一次 save_state 实际写出的字节数 (含 12 字节头; 失败为 0), 供存档日志/历史记录使用
long long last_save_bytes();

// 测试钩子: 单独跑一次碰撞合并, 并把状态拷回主机做数值核对
void merge_once();
int fetch_all(float* x, float* y, float* vx, float* vy, float* m, int cap);

// CUDA-GL 互操作 (在 GL 上下文中调用)
int gl_register(unsigned vbo, void** res);
void gl_unregister(void* res);
int gl_map(void* res, void** ptr, size_t* size);
int gl_unmap(void* res);

}  // namespace sim