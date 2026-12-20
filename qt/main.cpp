// N 体引力沙盘 · Qt5 + OpenGL 3.3 + CUDA
// 渲染优化: ①CUDA-GL 互操作零拷贝 ②精灵纹理 vs 解析辉光 ③四边形缩放可调 ④blit 拷贝
#include <QApplication>
#include <QWidget>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QGridLayout>
#include <QSlider>
#include <QLabel>
#include <QPushButton>
#include <QCheckBox>
#include <QTimer>
#include <QElapsedTimer>
#include <QOpenGLWidget>
#include <QOpenGLFunctions_3_3_Core>
#include <QSurfaceFormat>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QImage>
#include <QFileDialog>
#include <QSplitter>
#include <QFileInfo>
#include <QDateTime>
#include <QInputDialog>
#include <QListWidget>
#include <QComboBox>
#include <QSpinBox>
#include <QKeyEvent>
#include <QMenu>
#include <QDir>
#include <QFile>
#include <QRegularExpression>
#include <QJsonArray>
#include <QJsonObject>
#include <QJsonDocument>
#include <QMessageBox>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <cmath>
#include <cstring>
#include <string>
#include <cerrno>
#include <vector>
#include <algorithm>
#include <array>
#include <functional>
#include <cstdint>
#include "sim.h"
#include <csignal>
#include <cstdlib>

// 命令行数值安全解析: 拒绝非数字/NaN/Inf/越界, 避免 lround/atoi 溢出 UB
static bool parse_finite_double(const char* s, double& out) {
  if (!s || !*s) return false;
  errno = 0;
  char* endp = nullptr;
  double v = strtod(s, &endp);
  if (errno == ERANGE || endp == s || *endp != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}
static bool parse_bounded_arg(const char* s, double lo, double hi, double& out) {
  double v = 0;
  if (!parse_finite_double(s, v) || v < lo || v > hi) return false;
  out = v;
  return true;
}

// ---- 调试: 崩溃定位 ----
// 段错误时仅使用 async-signal-safe 的 write/_exit, 不在信号处理器里 fprintf/backtrace
static const char* g_phase = "start";
static void dbg_phase(const char* p) { g_phase = p; fprintf(stderr, "[phase] %s\n", p); fflush(stderr); }
static void dbg_crash(int sig) {
  const char msg[] = "[crash] fatal signal received\n";
  ssize_t r = write(STDERR_FILENO, msg, sizeof(msg) - 1);
  (void)r;
  _exit(128 + sig);
}
static void dbg_install() {
  signal(SIGSEGV, dbg_crash);
  signal(SIGABRT, dbg_crash);
  signal(SIGBUS, dbg_crash);
  signal(SIGFPE, dbg_crash);
}

static bool g_bench = false;
static bool g_staging = false;
static bool g_analytic = true;
static float g_quad_scale = 0.f;   // 0 = 按天体规模自动选 (越大光晕越亮但片元越多)
static float g_rscale = 1.f;      // 拖尾 FBO 相对窗口的分辨率倍率
static bool g_cull = true;
static bool g_oldglow = false;
static bool g_nophys = false;   // 基准时冻结物理, 只测渲染
static const char* g_png = nullptr;   // 自截屏 (grabFramebuffer), 用于视觉验收
static int g_preset = 5;   // test 版默认进"粒子"(微观)预设
static int g_addN = 0;
static bool g_prevexact = false;   // 轨迹预览走逐体精确 (对照/回退用)
static bool g_invertwheel = false; // 反转滚轮方向 (命令行初值, UI 可切换)
static bool g_invertpan = false;   // 反转左键平移方向 (命令行初值, UI 可切换)
static bool g_invHoriz = false;    // 3D: 反转水平视角输入 (轨道 yaw)
static bool g_invVert = false;     // 3D: 反转垂直视角输入 (轨道 pitch)
static bool g_noautospeed = false; // 关闭自动限速 (默认开启)
static bool g_lightmerge = false;  // 轻粒子 (星云) 是否参与碰撞合并 (命令行初值, UI 可切换)
static float g_rho = 1.0f;         // 粒子密度: 碰撞半径 r=0.0032·∛(m/ρ), ρ=1 为原版
static float g_lastLimiter = 1.f;  // 最近一帧的限速系数, 供 HUD 显示
// ---- 存档/读档 ----
static bool g_nowindow = false;   // 无窗口模式 (配合 --save/--loop-save 脚本化)
static double g_saveAt = -1;      // --save t: t 秒后保存一次
static double g_loopSave = -1;    // --loop-save t: 每隔 t 秒保存
static bool g_stdout = false;     // 保存内容打到 stdout 而非文件
static const char* g_saveFile = nullptr;   // 默认存档路径 (nbody.save)
static const char* g_loadFrom = nullptr;   // --load-from 文件 (缺省 stdin)
static double g_simDays = 0;              // 累计模拟天数 (写入存档)
static QWidget* g_win = nullptr;          // 主窗口 (供无窗口模式判断)
static bool g_loadFailed = false;         // --load-from 失败标记 (启动后检查退出)
static bool g_fromStdin = false;          // --load-from 是否来自 stdin (全局, 避免 lambda 捕获异常)
static QSlider* g_boundSlider = nullptr;  // 供预设同步空间边界显示
static int g_nebulaN = 6000;   // 星云预设初始粒子数 (滑块上限 = 引擎最大, 见 g_nebulaMax)
static int g_universeN = 20000; // 宇宙预设初始粒子数 (独立滑块, 同星云对数映射)
static int g_particleN = 400;   // 粒子物理预设目标粒子数 (小规模直和; 由簇数间接控制)
// 微观粒子力强度 (可由 UI 滑块调节)
static float g_pkE = 0.05f;      // 库仑
static float g_pAlphaS = 0.05f;  // 强作用 Cornell 库仑项
static float g_pSigma = 0.5f;    // 强作用弦张力
static float g_pkB = 0.005f;     // 洛伦兹 (磁场)
static float g_pkW = 0.0002f;    // 弱作用
// 发射设置 (右键拖动发射)
static int  g_fireSpecies = 0;          // 0..5 = u/d/e-/e+/γ/ν
static bool g_fireCluster = false;      // 粒子团模式
static int  g_fireCount = 60;           // 团粒子数
static int  g_fireRU = 45, g_fireRD = 30, g_fireRE = 25;  // 团内 u/d/e⁻ 比例 (%)
static int  g_colorCounter = 0;         // 夸克色荷循环 (R/G/B)
static const float g_spMass[13] = {0.6f, 0.6f, 0.2f, 0.2f, 0.02f, 0.02f, 0.01f, 1.0f, 1.0f, 1.0f, 1.0f, 0.6f, 0.6f};
static const char* g_spName[8] = {"上夸克 u", "下夸克 d", "电子 e-", "正电子 e+", "光子 γ", "中微子 ν", "反上夸克 ū", "反下夸克 d̄"};
// 发射下拉: 顺序 → 种类 id
static const int g_fireIds[8] = {0, 1, 2, 3, 4, 5, 11, 12};
// 夸克/反夸克色荷分配 (R/G/B=0/1/2, 反色=3/4/5); 非色荷 -1
static int colorForSpecies(int s) {
  if (s == 0 || s == 1)   return g_colorCounter++ % 3;
  if (s == 11 || s == 12) return 3 + (g_colorCounter++ % 3);
  return -1;
}
// 元素符号 Z=1..118
static const char* g_elemSym[118] = {
  "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar","K","Ca",
  "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr","Rb","Sr","Y","Zr",
  "Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe","Cs","Ba","La","Ce","Pr","Nd",
  "Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
  "Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm",
  "Md","No","Lr","Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"};
// 核/离子放置
static int g_nucZ = 6, g_nucN = 6, g_nucQ = 0;
static bool g_nucAnti = false;
static int g_lastPreset = -1;  // 最近应用的预设 (星云数滑块变化时即时刷新用)
static long long g_nebulaMax = 1000000;   // 星云滑块上限, main 里按引擎显存更新
// ---- 功能3: 带速度的粒子团放置 ----
static bool g_cloudMulti = false;     // false=单团(跟随拖拽半径), true=多团(固定数量散布)
static int g_cloudCount = 200;        // 多团模式: 团数 (对数滑块 10~5000)
static float g_cloudMass = 1.0f;      // 单粒子质量 (对数滑块 0.1~100)
static float g_cloudDensity = 1.0f;   // 星云密度 (滑块, 对数 0.1~100); ρ=1 时半径=基准 0.3 (未添加该功能时的表现)
static constexpr float CLOUD_BASE_R = 0.3f;   // 密度=1 时的基准分布半径
// ---- 功能4: 保存历史 ----
struct SaveEntry { QString path; QString name; qint64 bytes; int n; QString time; qint64 msec; };
static std::vector<SaveEntry> g_saveHistory;
static QListWidget* g_histList = nullptr;  // 左侧底部历史列表 (按最近保存排序)
static void refreshHistList();
static void saveHistoryToDisk();
static void loadHistoryFromDisk();
// GUI 存档目录: 统一放在 ~/saves/ (与可执行文件位置和启动 cwd 无关)
static QString savesDir() {
  QString d = QDir::homePath() + "/saves";
  QDir().mkpath(d);
  return d;
}
// 历史条目路径安全校验: 仅允许存档目录内 .save 文件, 防篡改 history.json 指向任意路径
static bool isSafeSavePath(const QString& path) {
  if (path.isEmpty()) return false;
  const QString dir = QDir::cleanPath(QDir(savesDir()).absolutePath());
  const QString abs = QDir::cleanPath(QFileInfo(path).absoluteFilePath());
  if (!abs.startsWith(dir + "/")) return false;
  if (!abs.endsWith(".save", Qt::CaseInsensitive)) return false;
  QFileInfo fi(abs);
  if (fi.exists()) {
    const QString real = fi.canonicalFilePath();
    const QString realDir = QFileInfo(dir).canonicalFilePath();
    if (real.isEmpty() || realDir.isEmpty() || !real.startsWith(realDir + "/")) return false;
  }
  return true;
}
// 保存到新文件: 名称消毒后作为文件名; 已存在则依次加 -1/-2… 后缀
static QString uniqueSavePath(const QString& baseName) {
  QString clean = baseName;
  clean.replace(QRegularExpression(QString::fromUtf8("[\\\\/:*?\"<>|\\x00-\\x1f]")), "_");
  clean = clean.trimmed();
  if (clean.isEmpty()) clean = QString::fromUtf8("存档");
  const QString dir = savesDir();
  QString path = dir + "/" + clean + ".save";
  int k = 1;
  while (QFile::exists(path)) path = dir + "/" + QString::fromUtf8("%1-%2.save").arg(clean).arg(k++);
  return path;
}
// ---- 功能5: 面板宽度 ----
static int g_panelWidth = 280;
static int g_benchN = 0;
static double g_benchSecs = 0;
// 启动时的原始命令行 (QApplication 会改写 argv, 切换测试版时用它重建)
static std::vector<std::string> g_origArgv;

/* ---------------- GL 工具 ---------------- */
static const char* VS_QUAD = R"(#version 330 core
out vec2 v_uv;
void main(){
  vec2 c = vec2((gl_VertexID==1||gl_VertexID==3)?1.0:-1.0, (gl_VertexID>=2)?1.0:-1.0);
  v_uv = c*0.5+0.5; gl_Position = vec4(c,0,1);
})";
static const char* FS_FADE = R"(#version 330 core
uniform sampler2D u_prev; uniform float u_mul; uniform float u_decay;
in vec2 v_uv; out vec4 o;
void main(){ vec3 p = texture(u_prev, v_uv).rgb;
  p = max(p*u_mul - vec3(u_decay), vec3(0.0)); o = vec4(p,1.0); })";
static const char* VS_BODY = R"(#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in float a_m;
layout(location=2) in int a_kind;
uniform vec2 u_scale; uniform vec2 u_center; uniform float u_rmin; uniform float u_rho; uniform float u_quad; uniform int u_cull;
uniform int u_palette; uniform float u_rscale;
out vec2 v_uv; out vec3 v_col; flat out int v_kind;
vec3 palette(int k){   // 粒子种类颜色 (硬编码, 避免数组 uniform 兼容问题)
  if (k == 0) return vec3(1.00, 0.30, 0.25);   // 上夸克 u 红
  if (k == 1) return vec3(0.30, 0.55, 1.00);   // 下夸克 d 蓝
  if (k == 2) return vec3(0.30, 1.00, 0.95);   // 电子 e-  青
  if (k == 3) return vec3(1.00, 0.90, 0.30);   // 正电子 e+ 黄
  if (k == 4) return vec3(1.00, 1.00, 1.00);   // 光子 γ   白
  if (k == 5) return vec3(0.35, 1.00, 0.45);   // 胶子 g   绿
  if (k == 7) return vec3(1.00, 0.55, 0.15);   // 质子 p   橙
  if (k == 8) return vec3(0.85, 0.85, 0.90);   // 中子 n   灰白
  if (k == 9) return vec3(1.00, 0.20, 0.80);   // 反质子   品红
  if (k == 10) return vec3(0.60, 0.60, 0.60);  // 反中子   灰
  if (k == 11) return vec3(1.00, 0.65, 0.55);  // 反上夸克 ū 浅红
  if (k == 12) return vec3(0.55, 0.75, 1.00);  // 反下夸克 d̄ 浅蓝
  return vec3(0.75, 0.60, 1.00);               // 中微子 ν 紫
}
vec3 colorOf(float m){
  float t = clamp((log2(m)-1.5)/9.0, 0.0, 1.0);
  vec3 c;
  if (t < 0.35) { float k=t/0.35; c = vec3(0.15+k*0.85, 0.75+k*0.20, 1.0-k*0.15); }
  else if (t < 0.7) { float k=(t-0.35)/0.35; c = vec3(1.0, 0.95-k*0.50, 0.85-k*0.70); }
  else { float k=(t-0.7)/0.3; c = vec3(1.0, 0.45-k*0.25, 0.15-k*0.05); }
  return c;
}
void main(){
  vec2 c = vec2((gl_VertexID==1||gl_VertexID==3)?1.0:-1.0, (gl_VertexID>=2)?1.0:-1.0);
  float r = max(0.0032*pow(a_m / u_rho, 1.0/3.0), u_rmin) * u_rscale;   // 半径 = k·∛(m/ρ); u_rscale 粒子模式放大以便可见
  vec2 ndc = (a_pos.xy - u_center)*u_scale;
  // 视口外实例整块推出裁剪区: 片元与混合开销为零
  if (u_cull != 0) {
    vec2 hs = r*u_quad*u_scale;
    if (abs(ndc.x) > 1.0+abs(hs.x) || abs(ndc.y) > 1.0+abs(hs.y)) {
      gl_Position = vec4(3.0, 3.0, 0.0, 1.0); v_uv = c; v_col = vec3(0.0); v_kind = 0; return;
    }
  }
  gl_Position = vec4(ndc + c*r*u_quad*u_scale, 0.0, 1.0);
  v_uv = c;
  v_kind = (a_kind < 0 || a_kind > 12) ? 0 : a_kind;
  v_col = (u_palette != 0) ? palette(v_kind) : colorOf(a_m);   // 粒子模式按种类上色, 引力模式按质量
})";
// 3D 透视 billboard (粒子模式)
static const char* VS_BODY3D = R"(#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in float a_m;
layout(location=2) in int a_kind;
uniform mat4 u_viewProj;
uniform float u_size;     // 预除尺寸 (世界半径×投影尺度)
uniform float u_aspect;   // H/W, 抵消 NDC 非等比
uniform float u_refW;     // 参考距离 (≈camDist): 该处尺寸不变, 近处更大/远处更小
out vec2 v_uv; out vec3 v_col; flat out int v_kind;
vec3 palette(int k){
  if (k == 0) return vec3(1.00, 0.30, 0.25);
  if (k == 1) return vec3(0.30, 0.55, 1.00);
  if (k == 2) return vec3(0.30, 1.00, 0.95);
  if (k == 3) return vec3(1.00, 0.90, 0.30);
  if (k == 4) return vec3(1.00, 1.00, 1.00);
  if (k == 5) return vec3(0.35, 1.00, 0.45);
  if (k == 7) return vec3(1.00, 0.55, 0.15);   // 质子
  if (k == 8) return vec3(0.85, 0.85, 0.90);   // 中子
  if (k == 9) return vec3(1.00, 0.20, 0.80);   // 反质子
  if (k == 10) return vec3(0.60, 0.60, 0.60);  // 反中子
  if (k == 11) return vec3(1.00, 0.65, 0.55);  // 反上夸克
  if (k == 12) return vec3(0.55, 0.75, 1.00);  // 反下夸克
  return vec3(0.75, 0.60, 1.00);
}
void main(){
  vec4 clip = u_viewProj * vec4(a_pos, 1.0);
  vec2 off = vec2((gl_VertexID==1||gl_VertexID==3)?1.0:-1.0, (gl_VertexID>=2)?1.0:-1.0);
  off.x *= u_aspect;
  float w = max(clip.w, 0.2);
  clip.xy += off * u_size * (u_refW / w);   // 透视加强: ndc ∝ 1/w² (近大远小更明显)
  gl_Position = clip;
  v_uv = off;
  v_kind = (a_kind < 0 || a_kind > 12) ? 0 : a_kind;
  v_col = palette(v_kind);
})";
// 放置平面 (半透明 xOy 平行面)
static const char* VS_PLANE = R"(#version 330 core
layout(location=0) in vec3 a_pos;
uniform mat4 u_viewProj;
void main(){ gl_Position = u_viewProj * vec4(a_pos, 1.0); })";
static const char* FS_PLANE = R"(#version 330 core
uniform vec4 u_color;
out vec4 o;
void main(){ o = u_color; })";
// 格点规范场: 链接线段 (位置 + 颜色)
static const char* VS_LATTICE = R"(#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_col;
uniform mat4 u_viewProj;
out vec3 v_col;
void main(){ gl_Position = u_viewProj * vec4(a_pos, 1.0); v_col = a_col; })";
static const char* FS_LATTICE = R"(#version 330 core
in vec3 v_col; out vec4 o;
void main(){ o = vec4(v_col, 1.0); })";
static const char* FS_BODY = R"(#version 330 core
uniform float u_bright;
in vec2 v_uv; in vec3 v_col; out vec4 o;
void main(){
  float d2 = dot(v_uv, v_uv);
  if (d2 > 1.0) discard;                 // 圆外不产生混合
  float d = sqrt(d2);
  float core = clamp((0.22 - d) * 5.882f, 0.0, 1.0);
  core = core*core*(3.0 - 2.0*core);     // 平滑核
  float h = 1.0 - d;
  float glow = h*h*h*h * 0.6;            // 近似 exp(-4d)(1-d)*0.55 剖面
  o = vec4(v_col*(core*1.3 + glow) * u_bright, 1.0);
})";
static const char* FS_BODY_OLD = R"(#version 330 core
uniform float u_bright;
in vec2 v_uv; in vec3 v_col; out vec4 o;
void main(){
  float d = length(v_uv);
  float core = smoothstep(0.22, 0.05, d);
  float glow = exp(-d*4.0)*(1.0-d)*0.55;
  o = vec4(v_col*(core*1.3+glow) * u_bright, 1.0);
})";
static const char* FS_BODY_TEX = R"(#version 330 core
uniform sampler2D u_sprite; uniform float u_bright;
in vec2 v_uv; in vec3 v_col; out vec4 o;
void main(){
  float d = length(v_uv);
  float g = texture(u_sprite, v_uv*0.5+0.5).r;
  o = vec4(v_col*g*u_bright, 1.0);
})";
static const char* VS_LINE = R"(#version 330 core
layout(location=0) in vec2 a_pos; uniform vec2 u_scale; uniform vec2 u_center;
void main(){ gl_Position = vec4((a_pos - u_center)*u_scale, 0.0, 1.0); })";
static const char* FS_LINE = R"(#version 330 core
uniform vec4 u_color; out vec4 o;
void main(){ o = vec4(u_color.rgb*u_color.a, 1.0); })";



/* ---------------- 3D 数学工具 (列主序 mat4) ---------------- */
static void m4_mul(float* o, const float* a, const float* b) {  // o = a * b (列主序)
  float t[16];
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < 4; r++) {
      float s = 0;
      for (int k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      t[c * 4 + r] = s;
    }
  for (int i = 0; i < 16; i++) o[i] = t[i];
}
static void m4_perspective(float* o, float fovy, float aspect, float zn, float zf) {
  float f = 1.f / tanf(fovy * 0.5f);
  for (int i = 0; i < 16; i++) o[i] = 0.f;
  o[0] = f / aspect; o[5] = f; o[10] = (zf + zn) / (zn - zf); o[11] = -1.f;
  o[14] = (2.f * zf * zn) / (zn - zf);
}
static void m4_lookAt(float* o, float ex, float ey, float ez, float cx, float cy, float cz) {
  float fx = cx - ex, fy = cy - ey, fz = cz - ez;
  float fl = sqrtf(fx * fx + fy * fy + fz * fz) + 1e-9f; fx /= fl; fy /= fl; fz /= fl;
  // right = forward × worldUp(0,0,1)
  float rx = fy * 1.f - fz * 0.f, ry = fz * 0.f - fx * 1.f, rz = fx * 0.f - fy * 0.f;
  float rl = sqrtf(rx * rx + ry * ry + rz * rz) + 1e-9f; rx /= rl; ry /= rl; rz /= rl;
  // up = right × forward
  float ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  o[0] = rx; o[1] = ux; o[2] = -fx; o[3] = 0.f;
  o[4] = ry; o[5] = uy; o[6] = -fy; o[7] = 0.f;
  o[8] = rz; o[9] = uz; o[10] = -fz; o[11] = 0.f;
  o[12] = -(rx * ex + ry * ey + rz * ez);
  o[13] = -(ux * ex + uy * ey + uz * ez);
  o[14] = (fx * ex + fy * ey + fz * ez);
  o[15] = 1.f;
}

/* ---------------- SU(2) 格点规范场 (3D, Metropolis) ---------------- */
// 链接 U_μ(x) ∈ SU(2), 用单位四元数表示 (w,x,y,z)。Wilson 作用量 S=β·Σ_p(1-w_p)。
static double urand();   // 前置声明 (定义在下方)
struct Quat { float w, x, y, z; };
static inline Quat qmul(const Quat& a, const Quat& b) {
  return { a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
           a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
           a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
           a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w };
}
static inline Quat qconj(const Quat& q) { return { q.w, -q.x, -q.y, -q.z }; }
static inline Quat qnorm(Quat q) {
  float n = sqrtf(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z) + 1e-9f;
  return { q.w/n, q.x/n, q.y/n, q.z/n };
}
static const int LATT_L = 12;                    // 格点边长 L (L³)
static std::vector<Quat> g_links;                // 3*L³ 链接
static std::vector<float> g_latStr;              // 每链接场强 (着色)
static bool g_latticeInit = false;
static bool g_latticeMode = false;               // 是否显示格点规范场模式
static float g_beta = 2.3f;                      // 逆耦合 β
static int g_sweepsPerFrame = 2;
static int lIdx(int d, int x, int y, int z) {
  const int L = LATT_L;
  x = (x % L + L) % L; y = (y % L + L) % L; z = (z % L + L) % L;
  return ((d * L + z) * L + y) * L + x;
}
static Quat& lGet(int d, int x, int y, int z) { return g_links[lIdx(d, x, y, z)]; }
static Quat lPlaquette(int mu, int nu, int x, int y, int z) {
  int xm = x + (mu == 0), ym = y + (mu == 1), zm = z + (mu == 2);
  int xn = x + (nu == 0), yn = y + (nu == 1), zn = z + (nu == 2);
  Quat a = lGet(mu, x, y, z), b = lGet(nu, xm, ym, zm);
  Quat c = qconj(lGet(mu, xn, yn, zn)), d = qconj(lGet(nu, x, y, z));
  return qmul(qmul(a, b), qmul(c, d));
}
static float latLocalAction(int mu, int x, int y, int z) {   // 该链接参与的 plaquette Σ(1-w_p)
  float s = 0.f;
  for (int nu = 0; nu < 3; nu++) {
    if (nu == mu) continue;
    s += 1.f - lPlaquette(mu, nu, x, y, z).w;
    s += 1.f - lPlaquette(mu, nu, x - (nu == 0), y - (nu == 1), z - (nu == 2)).w;
  }
  return s;
}
static void latticeInit() {
  const int L = LATT_L;
  g_links.assign((size_t)3 * L * L * L, {1.f, 0.f, 0.f, 0.f});
  for (auto& q : g_links) {          // 初始给一点随机扰动
    float e = 0.6f;
    q = qnorm({ 1.f, e*((float)urand()-0.5f), e*((float)urand()-0.5f), e*((float)urand()-0.5f) });
  }
  g_latStr.assign((size_t)3 * L * L * L, 0.f);
  g_latticeInit = true;
}
static void latticeSweep(float beta) {
  const int L = LATT_L;
  for (int d = 0; d < 3; d++)
    for (int z = 0; z < L; z++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
      Quat old = lGet(d, x, y, z);
      float s0 = latLocalAction(d, x, y, z);
      float e = 0.4f;
      Quat r = qnorm({ 1.f, e*((float)urand()-0.5f), e*((float)urand()-0.5f), e*((float)urand()-0.5f) });
      Quat neu = qmul(old, r);
      lGet(d, x, y, z) = neu;
      float s1 = latLocalAction(d, x, y, z);
      float dS = beta * (s1 - s0);
      if (dS > 0.f && expf(-dS) < (float)urand()) lGet(d, x, y, z) = old;   // Metropolis 拒绝
    }
}
static void latticeStrength() {     // 每链接场强 (用于着色): 平均 (1-w_p)
  const int L = LATT_L;
  for (int d = 0; d < 3; d++)
    for (int z = 0; z < L; z++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
      float s = 0.f; int c = 0;
      for (int nu = 0; nu < 3; nu++) {
        if (nu == d) continue;
        s += 1.f - lPlaquette(d, nu, x, y, z).w; c++;
        s += 1.f - lPlaquette(d, nu, x - (nu == 0), y - (nu == 1), z - (nu == 2)).w; c++;
      }
      g_latStr[lIdx(d, x, y, z)] = c ? s / c : 0.f;
    }
}

/* ---------------- 共享参数 ---------------- */
struct Params {
  float zoom = 1.f, g = 0.01f, timeScale = 1.f, fade = 0.12f, bound = 200.f;
  float eps = 0.03f;
  bool paused = false;
  bool invertWheel = false;
  bool invertPan = false;
  bool autoSpeed = true;      // 预测位移过大时自动降低本帧时间流速
  float viewX = 0.f, viewY = 0.f;  // 视图中心 (世界坐标), 左键拖动平移
  int massSlider = 59;   // 0..100 对数映射 2..2000
};
static Params* g_P = nullptr;      // 全局访问当前 Params (do_save 写入物理参数用)
static bool g_restoringParams = false;   // 读档恢复控件时抑制预设重建等副作用
static std::function<void(const sim::PhysicsParams&)> g_applyLoadedParams;

static float sliderToMass(int t) { return 2.f * powf(10.f, (t / 100.f) * log10f(1000.f)); }
// 引力 G: 0..100 对数映射 0.001..1 (与 UI 滑块一致)
static float sliderToG(int t) { return powf(10.f, -3.f + t / 100.f * 3.f); }
static int gToSlider(float g) { return (int)lroundf((log10f(std::max(1e-3f, g)) + 3.f) / 3.f * 100.f); }
// 空间边界: 10..100000 对数映射 (跨 4 个数量级, 宇宙预设需要大边界)
static float sliderToBound(int t) { return 10.f * powf(10000.f, t / 100.f); }
static int boundToSlider(float b) { return (int)lroundf(logf(std::max(10.f, b) / 10.f) / logf(10000.f) * 100.f); }
// 星云粒子数: 1e3..g_nebulaMax 对数映射 (上限 = 引擎显存估算的最大容量, main 里更新)
static float sliderToNebulaN(int t) { return 1000.f * powf((float)g_nebulaMax / 1000.f, t / 100.f); }
static int nebulaNToSlider(float n) { return (int)lroundf(logf(std::max(1000.f, n) / 1000.f) / logf((float)g_nebulaMax / 1000.f) * 100.f); }
// 粒子物理模式粒子数: 100..3000 对数映射 (小规模直和)
static float sliderToParticleN(int t) { return 100.f * powf(30.f, t / 100.f); }
static int particleNToSlider(float n) { return (int)lroundf(logf(std::max(100.f, n) / 100.f) / logf(30.f) * 100.f); }
// 粒子团数量: 10..5000 对数映射
static float sliderToCloudCount(int t) { return 10.f * powf(500.f, t / 100.f); }
static int cloudCountToSlider(float n) { return (int)lroundf(logf(std::max(10.f, n) / 10.f) / logf(500.f) * 100.f); }
// 粒子团单粒子质量: 0.1..100 对数映射
static float sliderToCloudMass(int t) { return 0.1f * powf(1000.f, t / 100.f); }
static int cloudMassToSlider(float m) { return (int)lroundf(logf(std::max(0.1f, m) / 0.1f) / logf(1000.f) * 100.f); }
// 星云密度: 0.01..10000 对数映射 (跨 6 个数量级, ρ=1 居中); 半径 = CLOUD_BASE_R / ∛ρ
static constexpr float CLOUD_DENS_MIN = 0.01f, CLOUD_DENS_MAX = 10000.f;
static float sliderToCloudDensity(int t) { return CLOUD_DENS_MIN * powf(CLOUD_DENS_MAX / CLOUD_DENS_MIN, t / 100.f); }
static int cloudDensityToSlider(float d) { return (int)lroundf(logf(std::max(CLOUD_DENS_MIN, d) / CLOUD_DENS_MIN) / logf(CLOUD_DENS_MAX / CLOUD_DENS_MIN) * 100.f); }

// ---- 保存历史列表 ----
// 列表项: 显示名 + 天体数/时间/大小; 按最近保存时间倒序 (recordSave 维护)
static QString humanBytes(qint64 b) {
  if (b < 1024) return QString::fromUtf8("%1 B").arg(b);
  if (b < 1024 * 1024) return QString::fromUtf8("%1 KB").arg((b + 512) / 1024);
  return QString::fromUtf8("%1 MB").arg(QString::number(b / (1024.0 * 1024.0), 'f', 1));
}
static void refreshHistList() {
  if (!g_histList) return;
  g_histList->clear();
  if (g_saveHistory.empty()) {
    auto* it = new QListWidgetItem(QString::fromUtf8("(暂无存档)"));
    it->setFlags(Qt::NoItemFlags);
    g_histList->addItem(it);
    return;
  }
  for (int i = 0; i < (int)g_saveHistory.size(); i++) {
    const auto& e = g_saveHistory[i];
    QString txt = QString::fromUtf8("%1\n  n=%2 · %3 · %4")
        .arg(e.name).arg(e.n).arg(e.time).arg(humanBytes(e.bytes));
    auto* it = new QListWidgetItem(txt);
    it->setData(Qt::UserRole, i);   // 索引到 g_saveHistory
    it->setToolTip(QString::fromUtf8("%1\n双击打开 · 右键重命名").arg(e.path));
    g_histList->addItem(it);
  }
}
static void recordSave(const QString& path, qint64 bytes, int n) {
  SaveEntry e;
  e.path = path;
  e.name = QFileInfo(path).completeBaseName();   // 默认显示名 = 文件名去扩展
  e.bytes = bytes;
  e.n = n;
  e.time = QDateTime::currentDateTime().toString("HH:mm:ss");
  e.msec = QDateTime::currentMSecsSinceEpoch();
  // 同一文件重复保存: 更新该条并保留用户重命名过的显示名, 再置顶 (避免历史堆满同名条目)
  for (auto it = g_saveHistory.begin(); it != g_saveHistory.end(); ++it) {
    if (it->path == path) { e.name = it->name; g_saveHistory.erase(it); break; }
  }
  g_saveHistory.push_back(e);
  if (g_saveHistory.size() > 50) g_saveHistory.erase(g_saveHistory.begin());
  // 排序: 最近保存在前
  std::stable_sort(g_saveHistory.begin(), g_saveHistory.end(),
      [](const SaveEntry& a, const SaveEntry& b) { return a.msec > b.msec; });
  refreshHistList();
  if (g_histList) saveHistoryToDisk();   // 仅 GUI 模式持久化 (无窗口 CLI 不写盘)
}
// 历史持久化: <saves>/history.json, 重启后恢复列表
static QString historyJsonPath() { return savesDir() + "/history.json"; }
static void saveHistoryToDisk() {
  QJsonArray arr;
  for (const auto& e : g_saveHistory) {
    QJsonObject o;
    o["path"] = e.path; o["name"] = e.name; o["bytes"] = (double)e.bytes;
    o["n"] = e.n; o["time"] = e.time; o["msec"] = (double)e.msec;
    arr.append(o);
  }
  QFile f(historyJsonPath());
  if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) return;
  f.write(QJsonDocument(arr).toJson(QJsonDocument::Compact));
}
static void loadHistoryFromDisk() {
  QFile f(historyJsonPath());
  if (!f.open(QIODevice::ReadOnly)) return;
  QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
  if (!doc.isArray()) return;
  g_saveHistory.clear();
  for (const QJsonValue& v : doc.array()) {
    QJsonObject o = v.toObject();
    SaveEntry e;
    e.path = o["path"].toString();
    e.name = o["name"].toString();
    e.bytes = (qint64)o["bytes"].toDouble();
    e.n = o["n"].toInt();
    e.time = o["time"].toString();
    e.msec = (qint64)o["msec"].toDouble();
    if (!e.path.isEmpty() && isSafeSavePath(e.path)) g_saveHistory.push_back(e);
  }
  std::stable_sort(g_saveHistory.begin(), g_saveHistory.end(),
      [](const SaveEntry& a, const SaveEntry& b) { return a.msec > b.msec; });
}
// 粒子密度 ρ: 0.01..100 对数映射 (ρ=1 为原版碰撞体积, 居中)
static constexpr float RHO_MIN = 0.01f, RHO_MAX = 100.f;
static float sliderToRho(int t) { return RHO_MIN * powf(RHO_MAX / RHO_MIN, t / 100.f); }
static int rhoToSlider(float r) { return (int)lroundf(logf(std::max(RHO_MIN, r) / RHO_MIN) / logf(RHO_MAX / RHO_MIN) * 100.f); }
// 视野缩放: 0.001..5000 对数映射 (跨 500 万倍)
static constexpr float ZOOM_MIN = 0.001f, ZOOM_MAX = 5000.f;
static float sliderToZoom(int t) { return ZOOM_MIN * powf(ZOOM_MAX / ZOOM_MIN, t / 100.f); }

// 基准模式计时
struct StageTiming { double physics = 0, fade = 0, body = 0, lines = 0, copyp = 0; long frames = 0; };

/* ---------------- GL 视图 ---------------- */
class GLView : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
 public:
  explicit GLView(Params* p, QWidget* parent = nullptr) : QOpenGLWidget(parent), P(p) {
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(true);
    setContextMenuPolicy(Qt::NoContextMenu);   // 右键用于发射, 屏蔽系统菜单
  }
  ~GLView() override { makeCurrent(); releaseGL(); doneCurrent(); }

  StageTiming timing;
  void applyPreset(int which);
  void placeAtom(int Z, int N, int Q, bool anti);   // 放置核/离子 (核子级)
  void advancePhysics(double dt);   // 单帧物理推进 (窗口 paintGL 与无窗口定时器共用)
  void resetStats() { timing = StageTiming(); }
  bool useInterop() const { return interop; }
  float effQuad = 8.f;

 protected:
  void initializeGL() override;
  void resizeGL(int w, int h) override;
  void paintGL() override;
  void mousePressEvent(QMouseEvent*) override;
  void mouseMoveEvent(QMouseEvent*) override;
  void mouseReleaseEvent(QMouseEvent*) override;
  void wheelEvent(QWheelEvent*) override;
  void keyPressEvent(QKeyEvent*) override;

 private:
  GLuint compileShader(GLenum t, const char* src);
  GLuint linkProgram(const char* vs, const char* fs);
  void ensureTargets(int w, int h);
  void releaseGL();
  void buildAimLines();
  void paintLattice();   // 格点规范场模式渲染
  void spawnCloud(float cx, float cy, float r, float* xs, float* ys, float* vxs, float* vyvs, float* ms, int* cnt);
  // 功能3: 带速度的粒子团 (单团=拖拽半径内; 多团=固定数量散布)
  void spawnVelCloud(float cx, float cy, float vx, float vy,
                     std::vector<float>& xs, std::vector<float>& ys,
                     std::vector<float>& vxs, std::vector<float>& vys, std::vector<float>& ms, int* cnt);
  void toWorld(QPointF pos, float* wx, float* wy);
  // 3D: 屏幕像素 → 与 z=zPlane 平面的交点 (out[3]); 相机基向量
  void rayToPlane(float sx, float sy, float zPlane, float* out);
  void camBasis(float* eye, float* fwd, float* right, float* up);

  Params* P;
  QElapsedTimer clock;
  qint64 lastNs = 0;
  // GL 对象
  GLuint fadeProg = 0, bodyProg = 0, bodyTexProg = 0, lineProg = 0;
  GLuint body3DProg = 0, planeProg = 0;    // 3D 粒子 + 放置平面
  GLuint latticeProg = 0, vaoLat = 0, vboLat = 0;   // 格点规范场
  GLint uLatVP = -1;
  std::vector<float> latVerts;             // 格点线段 (pos3+col3)*2/链接
  GLuint vaoQuad = 0, vaoBody = 0, vaoLine = 0, vaoPlane = 0, vaoFlux = 0;
  GLuint vboRender = 0, vboLine = 0, spriteTex = 0, vboPlane = 0, vboFlux = 0;
  std::vector<float> fluxHost;             // 色流管线段主机缓冲
  // 3D 相机
  float camYaw = 0.6f, camPitch = 0.45f, camDist = 6.0f;
  float camTarget[3] = {0.f, 0.f, 0.f};
  float placeZ = 0.f;                      // 放置平面 z (平行 xOy)
  float lastMX = 0.f, lastMY = 0.f;        // 轨道旋转上次鼠标
  float fireStart[3] = {0.f, 0.f, 0.f};    // 3D 发射起点 (平面上)
  float firePressX = 0.f, firePressY = 0.f; // 3D 发射按下屏幕坐标 (算速度)
  GLint uVP3D = -1, uSize3D = -1, uAspect3D = -1, uRefW = -1, uBright3D = -1, uPlaneVP = -1, uPlaneColor = -1;
  GLuint vboKind = 0;               // 粒子种类 (int/体), 仅粒子物理模式用
  int kindCap = 65536;              // 种类 VBO 容量 (粒子模式 N 很小, 固定即可)
  std::vector<int> kindHost;        // 主机侧种类镜像 (与 body 顺序一致)
  bool kindDirty = false;           // 需要重新上传种类 VBO
  GLuint fbo[2] = {0, 0}, tex[2] = {0, 0};
  int tw = 0, th = 0;
  GLint uPrev, uMul, uDecay, uBodyScale, uBodyCenter, uBodyRMin, uBodyRho, uBodyQuad, uBodyCull, uLineScale, uLineCenter, uLineColor, uSprite;
  GLint uPalette = -1, uRScale = -1, uBright = -1;   // 粒子模式: 种类着色开关 + 半径倍率 + 亮度
  bool interop = false;
  void* cudaRes = nullptr;          // cudaGraphicsResource_t
  std::vector<float> hostStage;     // staging 回退
  std::vector<float> lineBuf;
  int lineCount = 0;
  // 交互
  int dragMode = 0;                 // 0 无, 1 瞄准(右键), 2 星云(Shift+左键), 3 平移(左键)
  float dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0, dcx = 0, dcy = 0, dr = 0;
  float panSX = 0, panSY = 0, panCX = 0, panCY = 0;  // 左键平移起点(屏幕坐标 + 视图中心)
  int previewN = 0;
  float fps = 60.f;
  // 基准: 计时查询结果延后一帧取回 (GL_QUERY_RESULT_AVAILABLE), 否则每帧强制同步, 测的就不再是真实吞吐
  struct QSlot { GLuint q = 0; bool on = false, pending = false; double sum = 0, last = 0; long cnt = 0; };
  QSlot sFade, sBody, sLine, sAll;
  bool take(QSlot& sl) {   // 回收上帧结果; 没回来则本帧不测 (既不阻塞也不丢样本)
    if (sl.pending) {
      GLuint avail = 0;
      glGetQueryObjectuiv(sl.q, GL_QUERY_RESULT_AVAILABLE, &avail);
      if (!avail) return false;
      GLuint ns = 0;
      glGetQueryObjectuiv(sl.q, GL_QUERY_RESULT, &ns);
      sl.sum += ns * 1e-6; sl.cnt++; sl.last = ns * 1e-6;
      sl.pending = false;
    }
    return true;
  }
};

static GLView* g_view = nullptr;
static QLabel* g_stats = nullptr;
static int g_frameCount = 0;

static int64_t g_benchStartNs = 0;

GLuint GLView::compileShader(GLenum t, const char* src) {
  GLuint s = glCreateShader(t);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) { char log[2048]; glGetShaderInfoLog(s, 2048, nullptr, log); fprintf(stderr, "%s\n", log); exit(1); }
  return s;
}
GLuint GLView::linkProgram(const char* vs, const char* fs) {
  GLuint p = glCreateProgram();
  glAttachShader(p, compileShader(GL_VERTEX_SHADER, vs));
  glAttachShader(p, compileShader(GL_FRAGMENT_SHADER, fs));
  glLinkProgram(p);
  GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) { char log[2048]; glGetProgramInfoLog(p, 2048, nullptr, log); fprintf(stderr, "%s\n", log); exit(1); }
  return p;
}

void GLView::initializeGL() {
  initializeOpenGLFunctions();
  clock.start();
  printf("GL: %s | %s\n", (const char*)glGetString(GL_VERSION), (const char*)glGetString(GL_RENDERER));
  const char* bodyFs = g_analytic ? (g_oldglow ? FS_BODY_OLD : FS_BODY) : FS_BODY_TEX;
  fadeProg = linkProgram(VS_QUAD, FS_FADE);
  bodyProg = linkProgram(VS_BODY, bodyFs);
  body3DProg = linkProgram(VS_BODY3D, bodyFs);   // 3D 粒子 (复用 FS_BODY: u_bright + 圆盘辉光)
  planeProg = linkProgram(VS_PLANE, FS_PLANE);
  latticeProg = linkProgram(VS_LATTICE, FS_LATTICE);
  lineProg = linkProgram(VS_LINE, FS_LINE);
  uPrev = glGetUniformLocation(fadeProg, "u_prev");
  uMul = glGetUniformLocation(fadeProg, "u_mul");
  uDecay = glGetUniformLocation(fadeProg, "u_decay");
  uBodyScale = glGetUniformLocation(bodyProg, "u_scale");
  uBodyCenter = glGetUniformLocation(bodyProg, "u_center");
  uBodyRMin = glGetUniformLocation(bodyProg, "u_rmin");
  uBodyRho = glGetUniformLocation(bodyProg, "u_rho");
  uBodyQuad = glGetUniformLocation(bodyProg, "u_quad");
  uBodyCull = glGetUniformLocation(bodyProg, "u_cull");
  uLineScale = glGetUniformLocation(lineProg, "u_scale");
  uLineCenter = glGetUniformLocation(lineProg, "u_center");
  uLineColor = glGetUniformLocation(lineProg, "u_color");
  uSprite = glGetUniformLocation(bodyProg, "u_sprite");
  uPalette = glGetUniformLocation(bodyProg, "u_palette");
  uRScale = glGetUniformLocation(bodyProg, "u_rscale");
  uBright = glGetUniformLocation(bodyProg, "u_bright");
  uVP3D = glGetUniformLocation(body3DProg, "u_viewProj");
  uSize3D = glGetUniformLocation(body3DProg, "u_size");
  uAspect3D = glGetUniformLocation(body3DProg, "u_aspect");
  uRefW = glGetUniformLocation(body3DProg, "u_refW");
  uBright3D = glGetUniformLocation(body3DProg, "u_bright");
  uPlaneVP = glGetUniformLocation(planeProg, "u_viewProj");
  uPlaneColor = glGetUniformLocation(planeProg, "u_color");
  uLatVP = glGetUniformLocation(latticeProg, "u_viewProj");

  glGenVertexArrays(1, &vaoQuad);
  glGenVertexArrays(1, &vaoBody);
  glGenVertexArrays(1, &vaoLine);
  glGenBuffers(1, &vboRender);
  // 无窗口模式不渲染: 跳过 hostStage (cap*12 字节) 与实例 VBO (cap*12 字节) 的分配,
  // 大粒子数下这两块是主机内存的主要消耗 (多进程并发时曾致 OOM)。
  if (!g_nowindow) {
    int cap = sim::max_bodies();
    hostStage.resize((size_t)cap * 4);   // (x,y,z,m)
    glBindVertexArray(vaoBody);
    glBindBuffer(GL_ARRAY_BUFFER, vboRender);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)cap * 16, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 16, (void*)0);   // vec3 pos
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 16, (void*)12);  // float m
    glVertexAttribDivisor(0, 1);
    glVertexAttribDivisor(1, 1);
    // 粒子种类: 独立 int VBO (仅粒子物理模式用, 固定小容量; 引力模式 u_palette=0 忽略)
    glGenBuffers(1, &vboKind);
    glBindBuffer(GL_ARRAY_BUFFER, vboKind);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)kindCap * 4, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(2);
    glVertexAttribIPointer(2, 1, GL_INT, 0, (void*)0);
    glVertexAttribDivisor(2, 1);
  }

  glGenBuffers(1, &vboLine);
  glBindVertexArray(vaoLine);
  glBindBuffer(GL_ARRAY_BUFFER, vboLine);
  glBufferData(GL_ARRAY_BUFFER, 8192 * 2 * 4, nullptr, GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, (void*)0);

  // 放置平面: 4 个角 (x,y,z) 每帧更新
  glGenVertexArrays(1, &vaoPlane);
  glGenBuffers(1, &vboPlane);
  glBindVertexArray(vaoPlane);
  glBindBuffer(GL_ARRAY_BUFFER, vboPlane);
  glBufferData(GL_ARRAY_BUFFER, 4 * 3 * 4, nullptr, GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, (void*)0);

  // 色流管线段 (GL_LINES, 每段 2 端点 vec3)
  glGenVertexArrays(1, &vaoFlux);
  glGenBuffers(1, &vboFlux);
  glBindVertexArray(vaoFlux);
  glBindBuffer(GL_ARRAY_BUFFER, vboFlux);
  glBufferData(GL_ARRAY_BUFFER, 65536 * 6 * 4, nullptr, GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, (void*)0);
  fluxHost.resize(65536 * 6);

  // 格点规范场线段 (pos3+col3 per vertex, 2 vertex/link, 3*L³ links)
  glGenVertexArrays(1, &vaoLat);
  glGenBuffers(1, &vboLat);
  glBindVertexArray(vaoLat);
  glBindBuffer(GL_ARRAY_BUFFER, vboLat);
  size_t latBytes = (size_t)3 * LATT_L * LATT_L * LATT_L * 2 * 6 * 4;
  glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)latBytes, nullptr, GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
  latVerts.resize((size_t)3 * LATT_L * LATT_L * LATT_L * 2 * 6);

  // CUDA-GL 互操作 (无窗口模式无 VBO 数据, 跳过)
  if (!g_staging && !g_nowindow) {
    if (sim::gl_register((unsigned)vboRender, &cudaRes) == 0) interop = true;
  }
  printf("render path: %s, glow: %s, quad=%s\n",
         interop ? "CUDA-GL interop (zero copy)" : "staging copy",
         g_analytic ? "analytic" : "sprite texture",
         g_quad_scale > 0.f ? "" : "auto");

  // 精灵纹理 (与解析式同一剖面)
  if (!g_analytic) {
    const int S = 64;
    std::vector<unsigned char> img(S * S);
    for (int y = 0; y < S; y++)
      for (int x = 0; x < S; x++) {
        float u = (x + 0.5f) / S * 2.f - 1.f, v = (y + 0.5f) / S * 2.f - 1.f;
        float d = sqrtf(u * u + v * v);
        float core = d <= 0.05f ? 1.f : (d >= 0.22f ? 0.f : (0.22f - d) / 0.17f);
        core = core * core * (3.f - 2.f * core);
        float glow = expf(-d * 4.f) * fmaxf(0.f, 1.f - d) * 0.55f;
        float val = core * 1.3f + glow;
        img[y * S + x] = (unsigned char)(255.f * fminf(1.f, val));
      }
    glGenTextures(1, &spriteTex);
    glBindTexture(GL_TEXTURE_2D, spriteTex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, S, S, 0, GL_RED, GL_UNSIGNED_BYTE, img.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  }

  // 基准模式计时查询
  if (g_bench) {
    // 不能把 4 个 query 写进 &sFade.q (QSlot 非连续数组, 会覆盖 on/pending/sum 字段)
    GLuint qs[4] = {0, 0, 0, 0};
    glGenQueries(4, qs);
    sFade.q = qs[0]; sBody.q = qs[1]; sLine.q = qs[2]; sAll.q = qs[3];
    sFade.on = sBody.on = sLine.on = sAll.on = true;
  }

  glDisable(GL_DEPTH_TEST);
  glDisable(GL_CULL_FACE);
  lastNs = clock.nsecsElapsed();
  g_benchStartNs = lastNs;
}

void GLView::releaseGL() {
  if (cudaRes) { if (interop) sim::gl_unregister(cudaRes); cudaRes = nullptr; }
  // 释放全部 GL 对象, 避免析构泄漏
  if (fadeProg) { glDeleteProgram(fadeProg); fadeProg = 0; }
  if (bodyProg) { glDeleteProgram(bodyProg); bodyProg = 0; }
  if (bodyTexProg) { glDeleteProgram(bodyTexProg); bodyTexProg = 0; }
  if (lineProg) { glDeleteProgram(lineProg); lineProg = 0; }
  if (vboRender) { glDeleteBuffers(1, &vboRender); vboRender = 0; }
  if (latticeProg) { glDeleteProgram(latticeProg); latticeProg = 0; }
  if (vaoLat) { glDeleteVertexArrays(1, &vaoLat); vaoLat = 0; }
  if (vboLat) { glDeleteBuffers(1, &vboLat); vboLat = 0; }
  if (vboKind) { glDeleteBuffers(1, &vboKind); vboKind = 0; }
  if (vboLine) { glDeleteBuffers(1, &vboLine); vboLine = 0; }
  if (vaoQuad) { glDeleteVertexArrays(1, &vaoQuad); vaoQuad = 0; }
  if (vaoBody) { glDeleteVertexArrays(1, &vaoBody); vaoBody = 0; }
  if (vaoLine) { glDeleteVertexArrays(1, &vaoLine); vaoLine = 0; }
  if (spriteTex) { glDeleteTextures(1, &spriteTex); spriteTex = 0; }
  for (int i = 0; i < 2; i++) {
    if (tex[i]) { glDeleteTextures(1, &tex[i]); tex[i] = 0; }
    if (fbo[i]) { glDeleteFramebuffers(1, &fbo[i]); fbo[i] = 0; }
  }
  for (GLuint q : {sFade.q, sBody.q, sLine.q, sAll.q}) if (q) glDeleteQueries(1, &q);
  sFade.q = sBody.q = sLine.q = sAll.q = 0;
  tw = th = 0;
  interop = false;
}

void GLView::ensureTargets(int w, int h) {
  if (w == tw && h == th && tw > 0) return;
  for (int i = 0; i < 2; i++) {
    if (tex[i]) glDeleteTextures(1, &tex[i]);
    if (fbo[i]) glDeleteFramebuffers(1, &fbo[i]);
  }
  tw = w; th = h;
  for (int i = 0; i < 2; i++) {
    glGenTextures(1, &tex[i]);
    glBindTexture(GL_TEXTURE_2D, tex[i]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &fbo[i]);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
    // 新 FBO 内容未定义 (resize 后可能花屏/脏画面): 清零
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
  }
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void GLView::toWorld(QPointF pos, float* wx, float* wy) {
  float w = width(), h = height();
  float aspect = w / h;
  *wx = ((float)pos.x() / w * 2.f - 1.f) * aspect / P->zoom + P->viewX;
  *wy = (1.f - (float)pos.y() / h * 2.f) / P->zoom + P->viewY;
}

static uint64_t g_rng = 88172645463325252ull;
static double urand() {
  g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
  return (double)(g_rng >> 11) / 9007199254740992.0;
}

// 功能3: 带速度的星云。数量 = g_cloudCount (粒子总数); 整体平移速度 (vx,vy) 由右键拖动决定。
// 分布半径 = CLOUD_BASE_R / ∛g_cloudDensity (密度=1 时半径=基准 0.3, 即未添加密度功能时的表现)。
// 单星云: 全部粒子均匀撒在半径内; 多星云: 分成小群 (每群 ~30) 散布在半径内。
// 每个粒子速度 = 整体平动 (vx,vy) + 绕各自群心的切向分量 (内部旋转, 预设)。
void GLView::spawnVelCloud(float cx, float cy, float vx, float vy,
                           std::vector<float>& xs, std::vector<float>& ys,
                           std::vector<float>& vxs, std::vector<float>& vys, std::vector<float>& ms, int* cnt) {
  float R = std::max(CLOUD_BASE_R / cbrtf(std::max(0.01f, g_cloudDensity)), 0.02f);
  int total = std::max(1, g_cloudCount);
  xs.clear(); ys.clear(); vxs.clear(); vys.clear(); ms.clear();
  xs.reserve(total); ys.reserve(total); vxs.reserve(total); vys.reserve(total); ms.reserve(total);
  if (!g_cloudMulti) {
    for (int i = 0; i < total; i++) {
      double a = urand() * 6.283185307179586;
      float rr = R * sqrtf((float)urand());
      float tv = 0.35f * rr * (1.f + ((float)urand() - 0.5f) * 0.5f);   // 内部旋转 (预设)
      xs.push_back(cx + rr * cosf((float)a)); ys.push_back(cy + rr * sinf((float)a));
      vxs.push_back(vx - sinf((float)a) * tv); vys.push_back(vy + cosf((float)a) * tv);
      ms.push_back(g_cloudMass);
    }
  } else {
    const int per = 30;
    int nClusters = std::max(1, (total + per - 1) / per);
    float subR = std::max(0.03f, R * 0.15f);
    int placed = 0;
    for (int c = 0; c < nClusters && placed < total; c++) {
      double ca = urand() * 6.283185307179586;
      float cr = R * sqrtf((float)urand());
      float ccx = cx + cr * cosf((float)ca), ccy = cy + cr * sinf((float)ca);
      int nHere = std::min(per, total - placed);
      for (int i = 0; i < nHere; i++) {
        double a = urand() * 6.283185307179586;
        float rr = subR * sqrtf((float)urand());
        float tv = 0.35f * rr * (1.f + ((float)urand() - 0.5f) * 0.5f);
        xs.push_back(ccx + rr * cosf((float)a)); ys.push_back(ccy + rr * sinf((float)a));
        vxs.push_back(vx - sinf((float)a) * tv); vys.push_back(vy + cosf((float)a) * tv);
        ms.push_back(g_cloudMass);
      }
      placed += nHere;
    }
  }
  *cnt = (int)xs.size();
}
void GLView::spawnCloud(float cx, float cy, float r, float* xs, float* ys, float* vxs,
                        float* vyvs, float* ms, int* cnt) {
  float R = std::max(r, 0.05f);
  int N = std::min(2000, std::max(15, (int)lroundf(3.14159265f * R * R * 350.f)));
  *cnt = N;
  for (int i = 0; i < N; i++) {
    double a = urand() * 6.283185307179586;
    float rr = R * sqrtf((float)urand());
    float m = 0.3f + 0.9f * (float)urand();
    float vt = 0.35f * rr * (1.f + ((float)urand() - 0.5f) * 0.5f);
    xs[i] = cx + rr * cosf((float)a); ys[i] = cy + rr * sinf((float)a);
    vxs[i] = -sinf((float)a) * vt; vyvs[i] = cosf((float)a) * vt;
    ms[i] = m;
  }
}

void GLView::applyPreset(int which) {
  g_lastPreset = which;
  sim::set_particle_mode(which == 5);   // 只有"粒子"预设进粒子物理模式
  const float G = P->g;
  std::vector<float> x, y, vx, vy, m;
  std::vector<int> sp;                  // 粒子种类 (仅 which==5 填充)
  std::vector<int> col;                 // 色荷 R/G/B=0/1/2, 非夸克 -1 (仅 which==5 填充)
  std::vector<float> zs, vzs;           // 3D z / vz (仅 which==5 填充)
  auto push = [&](float X, float Y, float VX, float VY, float M) {
    x.push_back(X); y.push_back(Y); vx.push_back(VX); vy.push_back(VY); m.push_back(M);
  };
  auto push3 = [&](float X, float Y, float Z, float VX, float VY, float VZ, float M) {
    x.push_back(X); y.push_back(Y); zs.push_back(Z);
    vx.push_back(VX); vy.push_back(VY); vzs.push_back(VZ); m.push_back(M);
  };
  sim::clear();
  if (which == 0) {            // 双星
    P->eps = 0.03f; P->bound = 200.f;
    float M = 150, d = 0.8f;
    float v = sqrtf(G * M / (2 * d));
    push(d / 2, 0, 0, v, M);
    push(-d / 2, 0, 0, -v, M);
  } else if (which == 1) {     // 八字三体
    P->eps = 0.008f; P->bound = 200.f;
    float M = 1.f / G, s = 0.30f, k = 1.f / sqrtf(s);
    float Pp = 0.97000436f, Q = 0.24308753f;
    push(Pp * s, -Q * s, 0.4662036850f * k, 0.4323657300f * k, M);
    push(-Pp * s, Q * s, 0.4662036850f * k, 0.4323657300f * k, M);
    push(0, 0, -0.9324073700f * k, -0.8647314600f * k, M);
  } else if (which == 2) {     // 星团
    P->eps = 0.05f; P->bound = 200.f;
    int n = 120;
    std::vector<std::array<float,3>> items;
    float mtot = 0;
    for (int i = 0; i < n; i++) {
      float a = (float)(urand() * 6.2831853);
      float r = 0.2f + 0.7f * powf((float)urand(), 0.7f);
      float mm = 2 + 18 * (float)(urand() * urand());
      mtot += mm;
      items.push_back({r * cosf(a), r * sinf(a), mm});
    }
    for (auto& it : items) {
      float r = std::max(0.01f, hypotf(it[0], it[1]));
      float menc = mtot * std::min(1.f, r / 0.9f) * 0.9f;
      float v = sqrtf(G * menc / r) * (0.92f + 0.16f * (float)urand());
      push(it[0], it[1], -it[1] / r * v, it[0] / r * v, it[2]);
    }
  } else if (which == 4) {     // 宇宙: 均匀盘 + 哈勃膨胀 + 位移场扰动 → 引力不稳定性成纤成团
    P->eps = 0.06f; P->bound = 1500.f;
    P->zoom = 0.35f;   // 视野适配宇宙半径 3.0
    int n = std::max(1000, std::min((int)g_nebulaMax, g_universeN));
    const float R_UNIV = 3.0f;      // 宇宙半径 (世界单位, 适配默认视野)
    const float H = 0.02f;          // 哈勃膨胀分量 (轻微径向)
    const float AMP = 0.08f;        // 位移场幅度 (初始密度扰动种子)
    const float MTOT_U = 1200.f;    // 总质量
    // 均匀盘旋转支撑: M(r)=Mtot·(r/R)² → v_circ = r·√(G·Mtot/R²) (刚体旋转)
    const float OMEGA = sqrtf(G * MTOT_U / (R_UNIV * R_UNIV));
    // 若干低波数正弦波叠加成位移场 psi(r) (2D 无旋位移)
    const int NW = 6;
    std::array<float, NW> kx, ky, kz, px, py;
    for (int w = 0; w < NW; w++) {
      float ang = (float)(urand() * 6.2831853);
      float rk = 1.0f + 2.0f * (float)urand();
      kx[w] = rk * cosf(ang); ky[w] = rk * sinf(ang); kz[w] = (float)(urand() * 6.2831853);
      px[w] = (float)(urand() * 6.2831853); py[w] = (float)(urand() * 6.2831853);
    }
    auto psi = [&](float X, float Y, float* dx, float* dy) {
      float sx = 0.f, sy = 0.f;
      for (int w = 0; w < NW; w++) {
        float c = cosf(kx[w] * X + ky[w] * Y + kz[w] + px[w]);
        sx += cosf(ky[w] * 3.1f) * c; sy += sinf(kx[w] * 3.1f + py[w]) * c;
      }
      *dx = AMP * sx / NW; *dy = AMP * sy / NW;
    };
    float mm = MTOT_U / n;
    for (int i = 0; i < n; i++) {
      double a = urand() * 6.283185307179586;
      float rr = R_UNIV * sqrtf((float)urand());          // 均匀面密度
      float X0 = rr * cosf((float)a), Y0 = rr * sinf((float)a);
      float dxp, dyp; psi(X0, Y0, &dxp, &dyp);
      float X = X0 + dxp, Y = Y0 + dyp;                    // Zeldovich 位移: 位置扰动
      // 旋转支撑 + 轻微哈勃 + 小热弥散: 防止全球塌缩, 让扰动长成纤维/团块
      float th = 0.05f * ((float)urand() - 0.5f);
      float vx = -OMEGA * Y0 + H * X0 + th;
      float vy =  OMEGA * X0 + H * Y0 + th;
      push(X, Y, vx, vy, mm);
    }
  } else if (which == 5) {     // 粒子物理 (test, 3D): 质子簇(u,u,d)+电子 + e+e- 对, 球状分布
    P->eps = 0.03f; P->bound = 10.f; P->zoom = 0.4f; P->timeScale = 0.3f;
    sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f);
    camDist = 6.f; camYaw = 0.6f; camPitch = 0.45f;
    camTarget[0] = camTarget[1] = camTarget[2] = 0.f;
    const float R = 2.0f;
    const float MU = 0.6f, MD = 0.6f, ME = 0.2f;
    auto rndDir = [&](float* ux, float* uy, float* uz) {   // 均匀球面方向
      float ct = 2.f * (float)urand() - 1.f, st = sqrtf(std::max(0.f, 1.f - ct * ct));
      float ph = (float)(urand() * 6.2831853);
      *ux = st * cosf(ph); *uy = st * sinf(ph); *uz = ct;
    };
    int ncl = std::max(12, std::min(400, g_particleN / 5));
    for (int c = 0; c < ncl; c++) {
      float ux, uy, uz; rndDir(&ux, &uy, &uz);
      float rr = R * cbrtf((float)urand());
      float cx = rr * ux, cy = rr * uy, cz = rr * uz;
      const int qk[3] = {0, 0, 1};   // 质子 = u,u,d (净电荷 +1)
      for (int q = 0; q < 3; q++) {
        float qx, qy, qz; rndDir(&qx, &qy, &qz);
        float dr = 0.06f + 0.02f * (float)urand();
        push3(cx + dr * qx, cy + dr * qy, cz + dr * qz, 0.f, 0.f, 0.f, qk[q] ? MD : MU);
        sp.push_back(qk[q]);
        col.push_back(q);              // 三个夸克分别 R/G/B → 色单态重子
      }
      float ex, ey, ez; rndDir(&ex, &ey, &ez);
      float er = 0.5f + 0.2f * (float)urand();
      push3(cx + er * ex, cy + er * ey, cz + er * ez, 0.f, 0.f, 0.f, ME);
      sp.push_back(2); col.push_back(-1);   // 电子 (库仑吸引)
    }
    int npair = std::max(4, ncl / 4);
    for (int i = 0; i < npair; i++) {
      float ux, uy, uz; rndDir(&ux, &uy, &uz);
      float rr = R * cbrtf((float)urand());
      float X = rr * ux, Y = rr * uy, Z = rr * uz;
      push3(X, Y, Z, 0.f, 0.f, 0.f, ME); sp.push_back(3); col.push_back(-1);            // e+
      push3(X + 0.4f, Y, Z, 0.f, 0.f, 0.f, ME); sp.push_back(2); col.push_back(-1);     // e-
    }
  } else {                     // 星云 (粒子数由滑块决定, 1e3~1e6)
    P->eps = 0.06f; P->bound = 50.f;   // 星云仍用较小边界, 保持 BH 包围盒紧凑
    int n = std::max(1000, std::min((int)g_nebulaMax, g_nebulaN));
    const float MTOT = 280.f;
    struct P3 { float r, a, m; };
    std::vector<P3> it(n);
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
    std::vector<float> stair(n);
    float cum = 0;
    for (int i = 0; i < n; i++) { stair[i] = cum + sorted[i].m * 0.5f; cum += sorted[i].m; }
    std::vector<float> mencOf(n);
    {
      std::vector<std::pair<const P3*, float>> pos(n);
      for (int i = 0; i < n; i++) pos[i] = {&it[i], 0.f};
      std::sort(pos.begin(), pos.end(), [](auto& a, auto& b) { return a.first->r < b.first->r; });
      const int SW = 5;
      for (int i = 0; i < n; i++) {
        float s = 0; int c = 0;
        for (int k = std::max(0, i - SW); k <= std::min(n - 1, i + SW); k++) { s += stair[k]; c++; }
        pos[i].second = s / c;
      }
      for (int i = 0; i < n; i++) mencOf[(size_t)(pos[i].first - it.data())] = pos[i].second;
    }
    for (int i = 0; i < n; i++) {
      const P3& e = it[i];
      float v = sqrtf(G * mencOf[i] * kk / e.r);
      float jit = 1.f + ((float)urand() - 0.5f) * 0.08f;
      float X = e.r * cosf(e.a), Y = e.r * sinf(e.a);
      push(X, Y, -Y / e.r * v * jit, X / e.r * v * jit, e.m * kk);
    }
  }
  if (which == 5 && (int)sp.size() == (int)x.size() && (int)zs.size() == (int)x.size()) {
    sim::add_bodies_full3(x.data(), y.data(), zs.data(), vx.data(), vy.data(), vzs.data(),
                          m.data(), sp.data(), col.data(), (int)x.size());
    kindHost = sp;        // 种类镜像 → 上传到 kind VBO
    kindDirty = true;
  } else {
    sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), (int)x.size());
    kindHost.clear();
  }
  sim::zero_momentum();
  fprintf(stderr, "PRESET %d bodies=%zu\n", which, x.size());   // 供脚本化验证粒子数 (stderr: 不污染 --stdout 存档管道)
  fflush(stderr);
  if (g_boundSlider) g_boundSlider->setValue(boundToSlider(P->bound));
}

// 放置核/离子: 基于夸克 —— 每个核子拆成 3 个夸克 (质子=uud, 中子=udd), 加 (Z-Q) 个电子
void GLView::placeAtom(int Z, int N, int Q, bool anti) {
  if (!sim::particle_mode()) sim::set_particle_mode(true);
  int A = Z + N;
  if (A <= 0) return;
  auto rndDir = [&](float* ux, float* uy, float* uz) {
    float ct = 2.f * (float)urand() - 1.f, st = sqrtf(std::max(0.f, 1.f - ct * ct));
    float ph = (float)(urand() * 6.2831853);
    *ux = st * cosf(ph); *uy = st * sinf(ph); *uz = ct;
  };
  float Rn = 0.06f * cbrtf((float)A);                 // 核半径
  std::vector<float> xs, ys, zs, vxs, vys, vzs, ms;
  std::vector<int> sps, cols;
  int uSp = anti ? 11 : 0, dSp = anti ? 12 : 1;        // 反物质用反夸克
  int colBase = anti ? 3 : 0;                          // 反色 3/4/5
  for (int a = 0; a < A; a++) {
    float ux, uy, uz; rndDir(&ux, &uy, &uz);
    float rr = Rn * cbrtf((float)urand());
    float cx = camTarget[0] + rr * ux, cy = camTarget[1] + rr * uy, cz = camTarget[2] + rr * uz;
    bool proton = (a < Z);
    int qk[3];
    if (proton) { qk[0] = 0; qk[1] = 0; qk[2] = 1; }    // uud
    else        { qk[0] = 0; qk[1] = 1; qk[2] = 1; }    // udd
    for (int q = 0; q < 3; q++) {
      float qx, qy, qz; rndDir(&qx, &qy, &qz);
      float dr = 0.03f + 0.02f * (float)urand();
      xs.push_back(cx + dr * qx); ys.push_back(cy + dr * qy); zs.push_back(cz + dr * qz);
      vxs.push_back(0.f); vys.push_back(0.f); vzs.push_back(0.f);
      sps.push_back(qk[q] == 0 ? uSp : dSp);
      ms.push_back(0.6f);
      cols.push_back(colBase + q);                      // 三个夸克 R/G/B (色单态)
    }
  }
  int ne = Z - Q; if (ne < 0) ne = 0;
  int eSp = anti ? 3 : 2;                             // 反物质: 正电子
  float Re = std::max(0.7f, Rn * 2.2f);
  for (int i = 0; i < ne; i++) {
    float ux, uy, uz; rndDir(&ux, &uy, &uz);
    float rr = Re * (0.85f + 0.15f * (float)urand());
    xs.push_back(camTarget[0] + rr * ux);
    ys.push_back(camTarget[1] + rr * uy);
    zs.push_back(camTarget[2] + rr * uz);
    vxs.push_back(0.f); vys.push_back(0.f); vzs.push_back(0.f);
    sps.push_back(eSp); ms.push_back(0.2f); cols.push_back(-1);
  }
  sim::add_bodies_full3(xs.data(), ys.data(), zs.data(), vxs.data(), vys.data(), vzs.data(),
                        ms.data(), sps.data(), cols.data(), (int)xs.size());
  fprintf(stderr, "ATOM(quark) Z=%d N=%d Q=%d anti=%d -> nucleons=%d quarks=%d electrons=%d\n",
          Z, N, Q, (int)anti, A, A * 3, ne);
  fflush(stderr);
}

void GLView::mousePressEvent(QMouseEvent* e) {
  e->accept();
  setFocus();   // 保证键盘 (WASD/Space/Ctrl/[/]) 事件到本控件
  if (sim::particle_mode() || g_latticeMode) {   // 3D: 左键轨道旋转, 右键发射
    if (e->button() == Qt::LeftButton) {
      dragMode = 5; lastMX = (float)e->localPos().x(); lastMY = (float)e->localPos().y();
    } else if (e->button() == Qt::RightButton) {
      dragMode = 1; firePressX = (float)e->localPos().x(); firePressY = (float)e->localPos().y();
      rayToPlane(firePressX, firePressY, placeZ, fireStart);
    }
    return;
  }
  float wx, wy; toWorld(e->localPos(), &wx, &wy);
  if (e->button() == Qt::LeftButton && (e->modifiers() & Qt::ShiftModifier)) {
    dragMode = 2; dcx = wx; dcy = wy; dr = 0;              // Shift+左键: 星云团
  } else if (e->button() == Qt::RightButton && g_cloudMulti) {
    // 粒子团模式: 右键按下=定团中心, 拖动=调速度向量 (箭头), 松开放置
    dragMode = 4; dcx = wx; dcy = wy; dx0 = wx; dy0 = wy; dx1 = wx; dy1 = wy;
  } else if (e->button() == Qt::RightButton) {
    dragMode = 1; dx0 = dx1 = wx; dy0 = dy1 = wy; previewN = 0;  // 右键: 发射
  } else if (e->button() == Qt::LeftButton) {
    dragMode = 3;                                          // 左键: 平移视图
    panSX = (float)e->localPos().x(); panSY = (float)e->localPos().y();
    panCX = P->viewX; panCY = P->viewY;
  }
}

void GLView::mouseMoveEvent(QMouseEvent* e) {
  if (!dragMode) return;
  if (sim::particle_mode() || g_latticeMode) {   // 3D 轨道旋转
    if (dragMode == 5) {
      float x = (float)e->localPos().x(), y = (float)e->localPos().y();
      float sy = g_invHoriz ? -1.f : 1.f, sv = g_invVert ? -1.f : 1.f;
      camYaw -= (x - lastMX) * 0.008f * sy;
      camPitch = std::min(1.5f, std::max(-1.5f, camPitch + (y - lastMY) * 0.008f * sv));
      lastMX = x; lastMY = y;
    }
    return;
  }
  float wx, wy; toWorld(e->localPos(), &wx, &wy);
  if (dragMode == 1) {
    dx1 = wx; dy1 = wy;
    previewN = sim::preview(dx0, dy0, (dx1 - dx0) * 2.f, (dy1 - dy0) * 2.f, 1.f / 60.f, 480, P->g, P->eps);
  } else if (dragMode == 2) {
    dr = hypotf(wx - dcx, wy - dcy);
  } else if (dragMode == 4) {
    dx1 = wx; dy1 = wy;   // 速度向量终点 (起点=团中心 dcx,dcy)
  } else if (dragMode == 3) {
    float w = (float)width(), h = (float)height();
    float sx = (float)e->localPos().x() - panSX;
    float sy = (float)e->localPos().y() - panSY;
    float sgn = P->invertPan ? -1.f : 1.f;
    // 抓取式平移: 鼠标右移→内容右移→视图中心左移; 屏幕 y 与世界 y 反向
    P->viewX = panCX - sgn * sx * 2.f * (w / h) / (w * P->zoom);
    P->viewY = panCY + sgn * sy * 2.f / (h * P->zoom);
  }
}

void GLView::mouseReleaseEvent(QMouseEvent* e) {
  if (!dragMode) return;
  if (sim::particle_mode() || g_latticeMode) {   // 3D 发射
    if (dragMode == 1) {
      float dpx = (float)e->localPos().x() - firePressX, dpy = (float)e->localPos().y() - firePressY;
      float eye[3], fwd[3], right[3], up[3]; camBasis(eye, fwd, right, up);
      float kk = camDist * 0.0022f;
      float vx = right[0] * dpx * kk - up[0] * dpy * kk;
      float vy = right[1] * dpx * kk - up[1] * dpy * kk;
      float vz = right[2] * dpx * kk - up[2] * dpy * kk;
      float px = fireStart[0], py = fireStart[1], pz = fireStart[2];
      if (g_fireCluster) {
        int cnt = std::max(1, g_fireCount);
        std::vector<float> xs(cnt), ys(cnt), zs(cnt), vxs(cnt), vys(cnt), vzs(cnt), ms(cnt);
        std::vector<int> sps(cnt), cols(cnt);
        float ru = (float)g_fireRU, rd = (float)g_fireRD, re = (float)g_fireRE;
        float sum = ru + rd + re; if (sum <= 0.f) { ru = rd = re = 1.f; sum = 3.f; }
        for (int i = 0; i < cnt; i++) {
          float a = (float)(urand() * 6.2831853), rad = 0.08f * sqrtf((float)urand());
          xs[i] = px + rad * cosf(a); ys[i] = py + rad * sinf(a); zs[i] = pz + ((float)urand() - 0.5f) * 0.05f;
          float t = (float)urand() * sum; int k = (t < ru) ? 0 : (t < ru + rd ? 1 : 2);
          sps[i] = k; ms[i] = g_spMass[k]; cols[i] = (k == 0 || k == 1) ? (g_colorCounter++ % 3) : -1;
          vxs[i] = vx + 0.1f * ((float)urand() - 0.5f);
          vys[i] = vy + 0.1f * ((float)urand() - 0.5f);
          vzs[i] = vz + 0.1f * ((float)urand() - 0.5f);
        }
        sim::add_bodies_full3(xs.data(), ys.data(), zs.data(), vxs.data(), vys.data(), vzs.data(),
                              ms.data(), sps.data(), cols.data(), cnt);
      } else {
        int k = g_fireSpecies; float m = g_spMass[k]; int c = colorForSpecies(k);
        sim::add_bodies_full3(&px, &py, &pz, &vx, &vy, &vz, &m, &k, &c, 1);
      }
    }
    dragMode = 0;
    return;
  }
  if (dragMode == 1) {
    float vx = (dx1 - dx0) * 2.f, vy = (dy1 - dy0) * 2.f;
    if (g_fireCluster) {
      // 粒子团: 按 u/d/e⁻ 比例撒一批, 夸克循环赋色荷
      int cnt = std::max(1, g_fireCount);
      std::vector<float> xs(cnt), ys(cnt), vxs(cnt), vys(cnt), ms(cnt);
      std::vector<int> sps(cnt), cols(cnt);
      float ru = (float)g_fireRU, rd = (float)g_fireRD, re = (float)g_fireRE;
      float sum = ru + rd + re; if (sum <= 0.f) { ru = rd = re = 1.f; sum = 3.f; }
      for (int i = 0; i < cnt; i++) {
        float a = (float)(urand() * 6.2831853), rad = 0.08f * sqrtf((float)urand());
        xs[i] = dx0 + rad * cosf(a); ys[i] = dy0 + rad * sinf(a);
        float t = (float)urand() * sum;
        int k = (t < ru) ? 0 : (t < ru + rd ? 1 : 2);
        sps[i] = k; ms[i] = g_spMass[k];
        cols[i] = (k == 0 || k == 1) ? (g_colorCounter++ % 3) : -1;
        vxs[i] = vx + 0.12f * ((float)urand() - 0.5f);
        vys[i] = vy + 0.12f * ((float)urand() - 0.5f);
      }
      sim::add_bodies_full(xs.data(), ys.data(), vxs.data(), vys.data(), ms.data(), sps.data(), cols.data(), cnt);
    } else {
      // 单粒子: 选定种类
      int k = g_fireSpecies;
      float m = g_spMass[k];
      int c = colorForSpecies(k);
      float px = dx0, py = dy0;
      sim::add_bodies_full(&px, &py, &vx, &vy, &m, &k, &c, 1);
    }
    previewN = 0;
  } else if (dragMode == 2) {
    static std::vector<float> xs(2000), ys(2000), vxs(2000), vys(2000), ms(2000);
    int cnt = 0;
    spawnCloud(dcx, dcy, std::max(dr, 0.05f), xs.data(), ys.data(), vxs.data(), vys.data(), ms.data(), &cnt);
    sim::add_bodies(xs.data(), ys.data(), vxs.data(), vys.data(), ms.data(), cnt);
  } else if (dragMode == 4) {
    // 功能3: 带速度粒子团。速度 = 拖动向量 (dx1-dx0, dy1-dy0) × 系数; 半径用默认
    static std::vector<float> xs, ys, vxs, vys, ms;
    int cnt = 0;
    float cvx = (dx1 - dx0) * 2.f, cvy = (dy1 - dy0) * 2.f;   // 与发射单粒子同系数
    spawnVelCloud(dcx, dcy, cvx, cvy, xs, ys, vxs, vys, ms, &cnt);
    sim::add_bodies(xs.data(), ys.data(), vxs.data(), vys.data(), ms.data(), cnt);
  }
  dragMode = 0;
}

void GLView::wheelEvent(QWheelEvent* e) {
  float dy = (float)e->angleDelta().y();   // Qt: 上滚为正
  if (P->invertWheel) dy = -dy;   // 可选: 反转滚轮输入方向
  if (sim::particle_mode()) {     // 3D: 调相机距离
    camDist = std::min(200.f, std::max(0.3f, camDist * expf(-dy * 0.0015f)));
    return;
  }
  float f = expf(dy * 0.0015f);   // 默认: 上滚=放大 (原 exp(-dy) 方向是反的)
  P->zoom = std::min(ZOOM_MAX, std::max(ZOOM_MIN, P->zoom * f));
}

void GLView::camBasis(float* eye, float* fwd, float* right, float* up) {
  float cp = cosf(camPitch), sp = sinf(camPitch);
  eye[0] = camTarget[0] + camDist * cp * sinf(camYaw);
  eye[1] = camTarget[1] + camDist * cp * cosf(camYaw);
  eye[2] = camTarget[2] + camDist * sp;
  float f[3] = { camTarget[0] - eye[0], camTarget[1] - eye[1], camTarget[2] - eye[2] };
  float fl = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) + 1e-9f;
  fwd[0] = f[0] / fl; fwd[1] = f[1] / fl; fwd[2] = f[2] / fl;
  // right = fwd × worldUp(0,0,1)
  float r[3] = { fwd[1], -fwd[0], 0.f };
  float rl = sqrtf(r[0] * r[0] + r[1] * r[1]) + 1e-9f;
  right[0] = r[0] / rl; right[1] = r[1] / rl; right[2] = 0.f;
  up[0] = right[1] * fwd[2] - right[2] * fwd[1];
  up[1] = right[2] * fwd[0] - right[0] * fwd[2];
  up[2] = right[0] * fwd[1] - right[1] * fwd[0];
}

void GLView::rayToPlane(float sx, float sy, float zPlane, float* out) {
  int w = std::max(1, width()), h = std::max(1, height());
  float nx = (2.f * sx / w - 1.f);
  float ny = (1.f - 2.f * sy / h);
  float eye[3], fwd[3], right[3], up[3];
  camBasis(eye, fwd, right, up);
  float th = tanf(0.45f);   // fov 0.9/2
  float asp = (float)w / h;
  float dir[3];
  for (int k = 0; k < 3; k++) dir[k] = fwd[k] + right[k] * (nx * th * asp) + up[k] * (ny * th);
  float dl = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]) + 1e-9f;
  for (int k = 0; k < 3; k++) dir[k] /= dl;
  float t = (fabsf(dir[2]) > 1e-6f) ? (zPlane - eye[2]) / dir[2] : 1000.f;
  if (t < 0.f) t = 0.f;
  for (int k = 0; k < 3; k++) out[k] = eye[k] + dir[k] * t;
}

void GLView::keyPressEvent(QKeyEvent* e) {
  if (!sim::particle_mode() && !g_latticeMode) { QOpenGLWidget::keyPressEvent(e); return; }
  float step = camDist * 0.08f;
  // 水平前向 = -(sin yaw, cos yaw); 右向 = (-cos yaw, sin yaw)
  float fhx = -sinf(camYaw), fhy = -cosf(camYaw);
  float rx = -cosf(camYaw), ry = sinf(camYaw);
  switch (e->key()) {
    case Qt::Key_W: camTarget[0] += fhx * step; camTarget[1] += fhy * step; break;
    case Qt::Key_S: camTarget[0] -= fhx * step; camTarget[1] -= fhy * step; break;
    case Qt::Key_A: camTarget[0] -= rx * step; camTarget[1] -= ry * step; break;
    case Qt::Key_D: camTarget[0] += rx * step; camTarget[1] += ry * step; break;
    case Qt::Key_Space: camTarget[2] += step; break;
    case Qt::Key_Control: camTarget[2] -= step; break;
    case Qt::Key_BracketLeft: placeZ += step * 0.5f; break;   // [ 平面上升
    case Qt::Key_BracketRight: placeZ -= step * 0.5f; break;  // ] 平面下降
    default: QOpenGLWidget::keyPressEvent(e); return;
  }
  e->accept();
}

void GLView::buildAimLines() {
  lineBuf.clear();
  auto seg = [&](float x1, float y1, float x2, float y2) {
    if (lineBuf.size() + 4 > 8192 * 2) return;
    lineBuf.push_back(x1); lineBuf.push_back(y1); lineBuf.push_back(x2); lineBuf.push_back(y2);
  };
  if (previewN > 0) {
    const float* pb = sim::preview_pts();
    for (int i = 0; i + 1 < previewN; i += 4) seg(pb[2*i], pb[2*i+1], pb[2*(i+1)], pb[2*(i+1)+1]);
  }
  if (dragMode == 2) {
    int nseg = 48; float rr = std::max(dr, 0.02f);
    for (int i = 0; i < nseg; i++) {
      float a1 = (float)i / nseg * 6.2831853f, a2 = (float)(i + 1) / nseg * 6.2831853f;
      seg(dcx + cosf(a1) * rr, dcy + sinf(a1) * rr, dcx + cosf(a2) * rr, dcy + sinf(a2) * rr);
    }
    seg(dcx - 0.03f, dcy, dcx + 0.03f, dcy);
    seg(dcx, dcy - 0.03f, dcx, dcy + 0.03f);
  } else if (dragMode == 1 || dragMode == 4) {
    // 发射瞄准线 (1) / 粒子团速度箭头 (4): 起点→终点 + 箭头翼
    float x0 = (dragMode == 4) ? dcx : dx0, y0 = (dragMode == 4) ? dcy : dy0;
    seg(x0, y0, dx1, dy1);
    float ddx = dx1 - x0, ddy = dy1 - y0;
    float len = hypotf(ddx, ddy);
    if (len > 1e-6f) {
      float ux = ddx / len, uy = ddy / len, nx = -uy, ny = ux;
      float hs = std::min(0.035f, len * 0.25f);
      seg(dx1, dy1, dx1 - (ux + nx) * hs * 2, dy1 - (uy + ny) * hs * 2);
      seg(dx1, dy1, dx1 - (ux - nx) * hs * 2, dy1 - (uy - ny) * hs * 2);
    }
    if (dragMode == 4) {
      // 团中心十字标记
      seg(dcx - 0.03f, dcy, dcx + 0.03f, dcy);
      seg(dcx, dcy - 0.03f, dcx, dcy + 0.03f);
    }
  }
  lineCount = (int)lineBuf.size() / 2;
}

// 天体越多, 单个光晕四边形越小: 保证大规模时渲染不吃掉物理的时间预算
static inline float autoQuad(int n) {
  float q = 8.f * sqrtf(100000.f / (float)std::max(1, n));
  return std::min(8.f, std::max(2.f, q));
}

void GLView::paintLattice() {
  if (!g_latticeInit) latticeInit();
  for (int s = 0; s < g_sweepsPerFrame; s++) latticeSweep(g_beta);
  latticeStrength();
  const int L = LATT_L; const float S = 2.6f; const float cell = 2.f * S / L;
  const float ox = -S, oy = -S, oz = -S;
  size_t vi = 0;
  for (int d = 0; d < 3; d++)
    for (int z = 0; z < L; z++) for (int y = 0; y < L; y++) for (int x = 0; x < L; x++) {
      float st = g_latStr[lIdx(d, x, y, z)];
      float t = std::min(1.f, st * 3.5f);
      float r = 0.12f + t * 0.95f, g = 0.20f + t * 0.85f, b = 0.85f - t * 0.55f;
      float x0 = ox + x * cell, y0 = oy + y * cell, z0 = oz + z * cell;
      float x1 = x0 + (d == 0 ? cell : 0.f), y1 = y0 + (d == 1 ? cell : 0.f), z1 = z0 + (d == 2 ? cell : 0.f);
      latVerts[vi++] = x0; latVerts[vi++] = y0; latVerts[vi++] = z0; latVerts[vi++] = r; latVerts[vi++] = g; latVerts[vi++] = b;
      latVerts[vi++] = x1; latVerts[vi++] = y1; latVerts[vi++] = z1; latVerts[vi++] = r; latVerts[vi++] = g; latVerts[vi++] = b;
    }
  int nLines = (int)(vi / 12);
  int w = width() * devicePixelRatioF(), h = height() * devicePixelRatioF();
  int fw = std::max(2, (int)lroundf(w * g_rscale)), fh = std::max(2, (int)lroundf(h * g_rscale));
  ensureTargets(fw, fh);
  float cp = cosf(camPitch), sp = sinf(camPitch);
  float ex = camTarget[0] + camDist * cp * sinf(camYaw);
  float ey = camTarget[1] + camDist * cp * cosf(camYaw);
  float ez = camTarget[2] + camDist * sp;
  float view[16], proj[16], vp[16];
  m4_lookAt(view, ex, ey, ez, camTarget[0], camTarget[1], camTarget[2]);
  m4_perspective(proj, 0.9f, (float)fw / std::max(1, fh), 0.05f, 500.f);
  m4_mul(vp, proj, view);
  glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
  glViewport(0, 0, fw, fh);
  glClearColor(0.f, 0.f, 0.f, 1.f);
  glClear(GL_COLOR_BUFFER_BIT);
  glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE);
  glUseProgram(latticeProg);
  glUniformMatrix4fv(uLatVP, 1, GL_FALSE, vp);
  glBindVertexArray(vaoLat);
  glBindBuffer(GL_ARRAY_BUFFER, vboLat);
  glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)vi * 4, latVerts.data());
  glDrawArrays(GL_LINES, 0, nLines * 2);
  glDisable(GL_BLEND);
  glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, defaultFramebufferObject());
  glBlitFramebuffer(0, 0, fw, fh, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
  glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());
  std::swap(tex[0], tex[1]); std::swap(fbo[0], fbo[1]);
  g_frameCount++;
  if (g_stats && (g_frameCount % 15 == 0)) {
    float avg = 0; for (float v : g_latStr) avg += v; avg /= std::max<size_t>(1, g_latStr.size());
    char buf[200];
    snprintf(buf, sizeof(buf), "格点 SU(2) | L=%d | β=%.2f\n链接 %d | 平均场强 %.4f\n(a⁴ 格点 · Wilson 作用量 · Metropolis)",
             LATT_L, g_beta, 3 * LATT_L * LATT_L * LATT_L, avg);
    g_stats->setText(QString::fromUtf8(buf));
  }
}

void GLView::advancePhysics(double dt) {
  if (!P || P->paused || (g_bench && g_nophys)) return;
  int n0 = sim::count();
  double total = dt * P->timeScale;
  // 自动限速: 预测本帧最大位移 v*total 超过阈值则等比缩小时间步长 (可关闭)
  // 判据用"相对速度" (扣除网格局域平均流速后的 p75): 整体漂移/旋转/膨胀是共同运动,
  // 不该被限速器当成误差; 只有粒子相对邻近流体的运动才限制, 因此不同预设/尺度下
  // 推进速率一致, 也不会被引力加热后的整体流速抬升拖慢。
  float limiter = 1.f;
  if (P->autoSpeed && n0 > 0) {
    const float MAX_DISP = 0.02f;  // 单帧允许的最大世界位移
    float disp = sim::speed_percentile(0.75f) * (float)total;
    if (disp > MAX_DISP) limiter = MAX_DISP / disp;
  }
  g_lastLimiter = limiter;
  total *= limiter;
  int rate = n0 > 1500 ? 120 : 240;
  int sub = std::min(n0 > 1500 ? 4 : 32, std::max(1, (int)lround(total * rate)));
  float d = (float)(total / sub);
  for (int s = 0; s < sub; s++) sim::step(d, P->g, P->eps);
  if (!sim::particle_mode()) sim::remove_outside(P->bound);   // 粒子模式不重排 (保持种类对齐)
  g_simDays += total;
}

void GLView::paintGL() {
  if (g_nowindow) return;   // 无窗口模式不渲染; 物理由主机定时器 advancePhysics 推进
  if (g_latticeMode) { paintLattice(); return; }
  // 上一帧的计时结果先收走 (帧首取, 保证不阻塞且能覆盖每帧)
  bool cFade = false, cBody = false, cLine = false, cAll = false;
  if (g_bench) {   // 先收上帧结果, 收到才给本帧起新查询
    cFade = take(sFade); cBody = take(sBody); cLine = take(sLine); cAll = take(sAll);
  }
  int64_t now = clock.nsecsElapsed();
  double dt = std::min(1.0 / 30.0, (now - lastNs) * 1e-9);
  lastNs = now;
  fps += ((float)(1.0 / std::max(dt, 1e-4)) - fps) * 0.05f;

  // ---- 物理 ----
  double tPhys0 = (double)clock.nsecsElapsed();
  advancePhysics(dt);
  sim::Stats st = sim::stats();

  // ---- 填充实例缓冲 ----
  int n = st.n;
  if (interop) {
    void* ptr = nullptr; size_t sz = 0;
    if (sim::gl_map(cudaRes, &ptr, &sz) == 0) {
      sim::fill_render_buffer((float*)ptr, n);
      sim::gl_unmap(cudaRes);
    }
  } else {
    sim::fetch_render_buffer(hostStage.data(), n);
    glBindBuffer(GL_ARRAY_BUFFER, vboRender);
    glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)n * 16, hostStage.data());
  }
  double tPhys1 = (double)clock.nsecsElapsed();

  // ---- 渲染 ----
  int w = width() * devicePixelRatioF(), h = height() * devicePixelRatioF();
  int fw = std::max(2, (int)lroundf(w * g_rscale)), fh = std::max(2, (int)lroundf(h * g_rscale));
  ensureTargets(fw, fh);
  float aspect = (float)w / std::max(1, h);
  float pxPerWorld = (h * 0.5f) * P->zoom;   // 按显示分辨率定尺寸, 低分辨率渲染只降采样不变形
  // 半径严格按 k·∛m 映射到世界单位, 不设屏幕上/下限: 大天体大、小天体小, 尺寸如实反映质量。
  // 下限只防 r=0 导致点完全消失 (缩到极小时仍可见一个像素)。
  float rMin = 0.5f / pxPerWorld;

  // 粒子种类 VBO: 粒子模式每帧同步 (湮灭会改种类); 引力模式仅预设切换时
  if (vboKind) {
    if (sim::particle_mode()) {
      int kc = std::min(n, kindCap);
      if (kc > 0) {
        kindHost.resize(kc);
        sim::fetch_species(kindHost.data(), kc);
        glBindBuffer(GL_ARRAY_BUFFER, vboKind);
        glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)kc * 4, kindHost.data());
      }
    } else if (kindDirty) {
      int kc = std::min((int)kindHost.size(), kindCap);
      if (kc > 0) {
        glBindBuffer(GL_ARRAY_BUFFER, vboKind);
        glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)kc * 4, kindHost.data());
      }
      kindDirty = false;
    }
  }

  glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
  glViewport(0, 0, fw, fh);
  if (cAll) { sAll.pending = true; glBeginQuery(GL_TIME_ELAPSED, sAll.q); }

  if (sim::particle_mode()) {
    // ===== 3D 透视渲染 =====
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    float cp = cosf(camPitch), sp = sinf(camPitch);
    float ex = camTarget[0] + camDist * cp * sinf(camYaw);
    float ey = camTarget[1] + camDist * cp * cosf(camYaw);
    float ez = camTarget[2] + camDist * sp;
    float view[16], proj[16], vp[16];
    m4_lookAt(view, ex, ey, ez, camTarget[0], camTarget[1], camTarget[2]);
    m4_perspective(proj, 0.9f, (float)fw / std::max(1, fh), 0.05f, 500.f);
    m4_mul(vp, proj, view);
    // 放置平面 (半透明, 平行 xOy, z=placeZ)
    float half = 8.f;
    float pc[12] = { -half, -half, placeZ,  half, -half, placeZ,
                     -half,  half, placeZ,  half,  half, placeZ };
    glUseProgram(planeProg);
    glUniformMatrix4fv(uPlaneVP, 1, GL_FALSE, vp);
    glUniform4f(uPlaneColor, 0.35f, 0.55f, 0.9f, 0.12f);
    glBindVertexArray(vaoPlane);
    glBindBuffer(GL_ARRAY_BUFFER, vboPlane);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(pc), pc);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    // 粒子 (加法辉光, 透视 billboard)
    glBlendFunc(GL_ONE, GL_ONE);
    if (cBody) { sBody.pending = true; glBeginQuery(GL_TIME_ELAPSED, sBody.q); }
    glUseProgram(body3DProg);
    glUniformMatrix4fv(uVP3D, 1, GL_FALSE, vp);
    glUniform1f(uAspect3D, (float)fh / std::max(1, fw));
    glUniform1f(uRefW, camDist);                                // 参考距离=相机距离
    glUniform1f(uSize3D, 0.03f * (1.f / tanf(0.45f)) * 2.2f);   // 世界半径×投影尺度
    glUniform1f(uBright3D, 0.5f);
    glBindVertexArray(vaoBody);
    if (n > 0) glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, n);
    if (cBody) glEndQuery(GL_TIME_ELAPSED);
    // 色流管: 禁闭夸克对连线
    int fc = sim::build_flux(fluxHost.data(), 65536);
    if (fc > 0) {
      glUseProgram(planeProg);
      glUniformMatrix4fv(uPlaneVP, 1, GL_FALSE, vp);
      glUniform4f(uPlaneColor, 0.45f, 0.75f, 1.0f, 0.5f);
      glBindVertexArray(vaoFlux);
      glBindBuffer(GL_ARRAY_BUFFER, vboFlux);
      glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)fc * 6 * 4, fluxHost.data());
      glDrawArrays(GL_LINES, 0, fc * 2);
    }
  } else {
    // ===== 2D 正交渲染 (引力) =====
    glDisable(GL_BLEND);
    if (cFade) { sFade.pending = true; glBeginQuery(GL_TIME_ELAPSED, sFade.q); }
    glUseProgram(fadeProg);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glUniform1i(uPrev, 0);
    glUniform1f(uMul, 1.f - P->fade);
    glUniform1f(uDecay, 1.f / 255.f);
    glBindVertexArray(vaoQuad);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    if (cFade) glEndQuery(GL_TIME_ELAPSED);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    if (cBody) { sBody.pending = true; glBeginQuery(GL_TIME_ELAPSED, sBody.q); }
    glUseProgram(bodyProg);
    glUniform2f(uBodyScale, P->zoom / aspect, P->zoom);
    glUniform2f(uBodyCenter, P->viewX, P->viewY);
    glUniform1f(uBodyRMin, rMin);
    glUniform1f(uBodyRho, sim::rho());
    effQuad = g_quad_scale > 0.f ? g_quad_scale : autoQuad(n);
    glUniform1f(uBodyQuad, effQuad);
    glUniform1i(uBodyCull, g_cull ? 1 : 0);
    glUniform1i(uPalette, 0);
    glUniform1f(uRScale, 1.0f);
    glUniform1f(uBright, 1.0f);
    if (!g_analytic) { glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, spriteTex); glUniform1i(uSprite, 0); }
    glBindVertexArray(vaoBody);
    if (n > 0) glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, n);
    if (cBody) glEndQuery(GL_TIME_ELAPSED);
    // 瞄准线
    buildAimLines();
    if (lineCount > 0) {
      if (cLine) { sLine.pending = true; glBeginQuery(GL_TIME_ELAPSED, sLine.q); }
      glBindBuffer(GL_ARRAY_BUFFER, vboLine);
      glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)lineBuf.size() * 4, lineBuf.data());
      glUseProgram(lineProg);
      glUniform2f(uLineScale, P->zoom / aspect, P->zoom);
      glUniform2f(uLineCenter, P->viewX, P->viewY);
      glUniform4f(uLineColor, 0.55f, 0.9f, 1.0f, 0.85f);
      glBindVertexArray(vaoLine);
      glDrawArrays(GL_LINES, 0, lineCount);
      if (cLine) glEndQuery(GL_TIME_ELAPSED);
    }
  }
  // 4) 拷贝到屏幕 (blit)
  glDisable(GL_BLEND);
  glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, defaultFramebufferObject());
  glBlitFramebuffer(0, 0, fw, fh, 0, 0, w, h, GL_COLOR_BUFFER_BIT,
                    g_rscale < 0.999f ? GL_LINEAR : GL_NEAREST);
  glBindFramebuffer(GL_FRAMEBUFFER, defaultFramebufferObject());
  if (cAll) glEndQuery(GL_TIME_ELAPSED);
  std::swap(tex[0], tex[1]);
  std::swap(fbo[0], fbo[1]);

  // ---- 计时/统计 ----
  if (g_bench) {
    timing.physics += (tPhys1 - tPhys0) / 1e6;
    timing.frames++;
    double el = (now - g_benchStartNs) * 1e-9;
    if (el >= g_benchSecs) {
      double fr = timing.frames;
      auto avg = [](const QSlot& sl) { return sl.cnt ? sl.sum / sl.cnt : 0.0; };
      printf("BENCH %dx%d n=%d path=%s glow=%s quad=%.0f rscale=%.2f cull=%d frames=%ld fps=%.1f | "
             "phys+upload=%.2f gpu=%.2f (fade=%.2f body=%.2f lines=%.2f) ms/frame [样本 %ld/%ld]\n",
             fw, fh, n, interop ? "interop" : "staging",
             g_analytic ? (g_oldglow ? "analytic-old" : "analytic-fast") : "sprite",
             effQuad, g_rscale, (int)g_cull, timing.frames, fr / el,
             timing.physics / fr, avg(sAll), avg(sFade), avg(sBody), avg(sLine),
             sBody.cnt, timing.frames);
      fflush(stdout);
      qApp->quit();
    }
  }
  g_frameCount++;

  if (!g_bench && g_stats && (g_frameCount % 15 == 0)) {
    char buf[256];
    char limStr[32] = "";
    if (g_lastLimiter < 0.999f)
      snprintf(limStr, sizeof(limStr), " | 限速 x%.2f", g_lastLimiter);
    const char* modeStr = st.mode == 2 ? "粒子·4力" : (st.mode ? "Barnes-Hut" : "直和");
    snprintf(buf, sizeof(buf), "天体 %d | FPS %.0f\n%s | 步 %.2f ms%s\n节点 %d | 光晕 x%.1f",
             n, fps, modeStr, st.step_ms, limStr, st.nodes, effQuad);
    g_stats->setText(QString::fromUtf8(buf));
  }
}

void GLView::resizeGL(int, int) { tw = th = 0; }

/* ---------------- 主窗口 ---------------- */
static QSlider* mkSlider(QWidget* parent, int lo, int hi, int val, QGridLayout* grid, int row,
                        const char* name, QLabel** valLabel) {
  auto* lab = new QLabel(QString::fromUtf8(name), parent);
  auto* sl = new QSlider(Qt::Horizontal, parent);
  sl->setRange(lo, hi);
  sl->setValue(val);
  auto* v = new QLabel(parent);
  v->setMinimumWidth(56);
  v->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  grid->addWidget(lab, row, 0);
  grid->addWidget(sl, row, 1);
  grid->addWidget(v, row, 2);
  *valLabel = v;
  return sl;
}

static float g_benchZoom = 1.f;

/* ---------------- 存档/读档 ---------------- */
// 保存一行日志: SAVE <目标> ok/FAILED n=<天体数> days=<模拟天数> bytes=<字节>
// fromUi: GUI 按钮触发 — 忽略 --stdout (二进制不能喷终端), 并刷新统计标签反馈
static void do_save(const char* path, bool fromUi = false) {
  sim::sim_set_days(g_simDays);
  if (g_P) {
    // 选中物理参数随 NBSV v4 存档写入 (读档时恢复; test 含粒子模式/作用强度/发射/核/格点参数)
    sim::PhysicsParams pp = sim::default_physics_params();
    pp.gravity = g_P->g;
    pp.softening = g_P->eps;
    pp.timeScale = g_P->timeScale;
    pp.bound = g_P->bound;
    pp.rho = g_rho;
    pp.cloudMass = g_cloudMass;
    pp.cloudDensity = g_cloudDensity;
    pp.pkE = g_pkE; pp.pkB = g_pkB; pp.pAlphaS = g_pAlphaS;
    pp.pSigma = g_pSigma; pp.pkW = g_pkW;
    pp.prConf = 0.16f; pp.prWeak = 0.05f;
    pp.latticeBeta = g_beta;
    pp.massSlider = g_P->massSlider;
    pp.preset = (g_lastPreset >= 0) ? g_lastPreset : g_preset;
    pp.flags = (g_P->autoSpeed ? sim::PHYS_FLAG_AUTOSPEED : 0)
             | (g_lightmerge ? sim::PHYS_FLAG_LIGHTMERGE : 0)
             | (g_cloudMulti ? sim::PHYS_FLAG_CLOUDMULTI : 0)
             | (sim::particle_mode() ? sim::PHYS_FLAG_PARTICLEMODE : 0)
             | (g_fireCluster ? sim::PHYS_FLAG_FIRECLUSTER : 0)
             | (g_nucAnti ? sim::PHYS_FLAG_NUCANTI : 0)
             | (g_latticeMode ? sim::PHYS_FLAG_LATTICEMODE : 0);
    pp.cloudCount = g_cloudCount;
    pp.nebulaN = g_nebulaN;
    pp.universeN = g_universeN;
    pp.particleN = g_particleN;
    pp.fireSpecies = g_fireSpecies;
    pp.fireCount = g_fireCount;
    pp.fireRU = g_fireRU; pp.fireRD = g_fireRD; pp.fireRE = g_fireRE;
    pp.nucZ = g_nucZ; pp.nucN = g_nucN; pp.nucQ = g_nucQ;
    pp.latticeSweeps = g_sweepsPerFrame;
    sim::set_save_params(pp);
  }
  if (g_stdout && !fromUi) {
    // 二进制走 stdout; 日志行走 stderr, 避免污染数据流
    int days = sim::save_state(stdout);
    fflush(stdout);
    long bytes = days >= 0 ? (long)sim::last_save_bytes() : 0L;
    fprintf(stderr, "SAVE stdout %s n=%d days=%d bytes=%ld\n", days >= 0 ? "ok" : "FAILED",
            sim::count(), (int)lround(g_simDays), bytes);
    fflush(stderr);
    return;
  }
  QString defPath = savesDir() + "/nbody.save";
  QByteArray pbuf = (path && *path) ? QByteArray(path) : defPath.toUtf8();
  const char* p = pbuf.constData();
  // 原子保存: 同目录临时文件写完并 flush/close 成功后再 rename 覆盖, 防中断/并发损坏目标档
  QByteArray tmp = pbuf + ".tmp." + QByteArray::number((qlonglong)getpid());
  FILE* fp = fopen(tmp.constData(), "wb");
  if (!fp) { fprintf(stderr, "SAVE %s FAILED (cannot open tmp)\n", p); fflush(stderr); return; }
  int days = sim::save_state(fp);
  long bytes = days >= 0 ? (long)sim::last_save_bytes() : 0L;
  bool ioOk = (fflush(fp) == 0);
  if (fclose(fp) != 0) ioOk = false;
  bool ok = days >= 0 && ioOk;
  if (ok && rename(tmp.constData(), p) != 0) ok = false;
  if (!ok) { std::remove(tmp.constData()); days = -1; bytes = 0; }
  fprintf(stderr, "SAVE %s %s n=%d days=%d bytes=%ld\n", p, ok ? "ok" : "FAILED",
          sim::count(), (int)lround(g_simDays), bytes);
  fflush(stderr);
  if (ok && !g_nowindow) recordSave(QString::fromUtf8(p), bytes, sim::count());   // 仅 GUI 记入历史 (CLI 不污染)
}

// 从已打开的流读档; srcDesc 仅用于日志
static void do_load(FILE* fp, const char* srcDesc) {
  int days = sim::load_state(fp);
  if (days < 0) { fprintf(stderr, "LOAD %s FAILED (bad format)\n", srcDesc); fflush(stderr); return; }
  g_simDays = sim::loaded_days();   // 恢复精确小数天 (v4 daysFrac; v1 整数)
  if (sim::last_load_had_params() && g_applyLoadedParams) g_applyLoadedParams(sim::loaded_params());
  fprintf(stderr, "LOAD %s ok n=%d days=%d params=%s\n", srcDesc, sim::count(), days,
          sim::last_load_had_params() ? "restored" : "legacy-keep-current");
  fflush(stderr);
}

static void print_help() {
  printf(
    "N 体引力沙盘 · Qt + CUDA\n"
    "用法: nbodyqt [选项]\n"
    "\n帮助:\n"
    "  -h, --help, -?        显示本帮助\n"
    "\n窗口:\n"
    "  --no-window           无窗口模式 (只跑物理, 配合 --save/--loop-save 脚本化)\n"
    "\n存档 (二进制 NBSV v4 格式, 含当前选中的物理参数):\n"
    "  --save t              t 秒后自动保存到 ~/saves/nbody.save; 无窗口时保存后退出\n"
    "  --loop-save t         每隔 t 秒自动保存一次\n"
    "  --stdout              把存档内容打印到 stdout 而非写文件\n"
    "  --load-from [file]    从 file 读档; 未指定文件时从 stdin 读\n"
    "\n模拟:\n"
    "  --preset N            初始预设 0=双星 1=八字三体 2=星团 3=星云 4=宇宙 5=粒子 (默认 0)\n"
    "  --nebula N            星云预设粒子数 1e3~引擎上限 (默认 6000, 支持 1e7 写法)\n"
    "  --universe N          宇宙预设粒子数 1e3~引擎上限 (默认 20000, 与星云独立)\n"
    "  --add N               追加 N 个盘面粒子\n"
    "  --rho F               粒子密度 (碰撞/渲染半径 r=k·∛(m/ρ))\n"
    "  --light-merge         轻粒子也参与碰撞合并\n"
    "\n渲染/基准:\n"
    "  --bench N 秒          基准模式: N 粒子跑指定秒数后输出统计并退出\n"
    "  --nophys              基准时冻结物理只测渲染\n"
    "  --staging             禁用 CUDA-GL 互操作, 用 staging 拷贝\n"
    "  --sprite              用精灵纹理代替解析辉光\n"
    "  --quad F              光晕四边形倍率 (0=自动)\n"
    "  --rscale F            拖尾 FBO 分辨率倍率\n"
    "  --zoom F              基准模式初始缩放\n"
    "  --nocull              禁用视口外裁剪\n"
    "  --oldglow             旧版辉光剖面\n"
    "  --png 路径            运行 1.5s 后截屏保存并退出\n"
    "  --prevexact           轨迹预览用逐体精确 (不走 BH 树)\n"
    "  --invert-wheel        反转滚轮方向\n"
    "  --invert-pan          反转左键平移方向\n"
    "  --no-autospeed        关闭自动限速\n");
  fflush(stdout);
}

// 用另一个二进制替换当前进程 (execv)。exec 会销毁本进程的 GL/CUDA 上下文,
// 内核回收显存, 无需手动清理。失败 (返回) 时弹框提示。
static bool relaunchAs(const char* binName) {
  const QString exe = QCoreApplication::applicationDirPath() + "/" + QString::fromUtf8(binName);
  if (!QFile::exists(exe)) {
    QMessageBox::warning(nullptr, QString::fromUtf8("切换到测试版"),
        QString::fromUtf8("未找到 %1。\n\n请先构建测试版:\n  git checkout test\n  bash qt/build_test.sh\n  git checkout main")
            .arg(QString::fromUtf8(binName)));
    return false;
  }
  std::vector<std::string> args = g_origArgv;
  if (args.empty()) args.push_back(binName);
  args[0] = exe.toStdString();
  std::vector<char*> av;
  av.reserve(args.size() + 1);
  for (auto& s : args) av.push_back(const_cast<char*>(s.c_str()));
  av.push_back(nullptr);
  fflush(stdout); fflush(stderr);
  execv(av[0], av.data());
  const int e = errno;
  perror("execv");
  QMessageBox::critical(nullptr, QString::fromUtf8("切换到测试版"),
      QString::fromUtf8("启动 %1 失败: %2").arg(QString::fromUtf8(binName), QString::fromLocal8Bit(strerror(e))));
  return false;
}

int main(int argc, char** argv) {
  dbg_install();
  dbg_phase("main-enter");
  // 保存原始 argv (QApplication 会改写 argv); 切换测试版时用它重建命令行
  for (int i = 0; i < argc; i++) g_origArgv.emplace_back(argv[i]);
  // --load-from 统一在预解析处理: QApplication 构造会消费/改写 argv, 文件参数必须
  // 在其之前取出; 主循环里不再有 --load-from 分支 (两处并存会互相覆盖)
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--load-from")) {
      if (i + 1 < argc && argv[i+1][0] != '-') g_loadFrom = argv[++i];
      else g_loadFrom = "-";   // 无文件参数 → stdin
    }
  }

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help") || !strcmp(argv[i], "-?")) { print_help(); return 0; }
    if (!strcmp(argv[i], "--bench") && i + 2 < argc) { g_bench = true; g_benchN = atoi(argv[i+1]); g_benchSecs = atof(argv[i+2]); }
    if (!strcmp(argv[i], "--staging")) g_staging = true;
    if (!strcmp(argv[i], "--sprite")) g_analytic = false;
    if (!strcmp(argv[i], "--quad") && i + 1 < argc) g_quad_scale = (float)atof(argv[i+1]);
    if (!strcmp(argv[i], "--rscale") && i + 1 < argc) g_rscale = (float)atof(argv[i+1]);
    if (!strcmp(argv[i], "--zoom") && i + 1 < argc) g_benchZoom = (float)atof(argv[i+1]);
    if (!strcmp(argv[i], "--nocull")) g_cull = false;
    if (!strcmp(argv[i], "--oldglow")) g_oldglow = true;
    if (!strcmp(argv[i], "--nophys")) g_nophys = true;
    if (!strcmp(argv[i], "--png") && i + 1 < argc) g_png = argv[++i];
    if (!strcmp(argv[i], "--preset") && i + 1 < argc) g_preset = atoi(argv[i+1]);
    if (!strcmp(argv[i], "--add") && i + 1 < argc) {
      double v = 0;
      if (!parse_bounded_arg(argv[i+1], 0.0, 1.0e8, v)) {
        fprintf(stderr, "error: --add N 需为 [0, 1e8] 内有限整数\n"); return 1;
      }
      g_addN = (int)llround(v);
    }
    if (!strcmp(argv[i], "--prevexact")) g_prevexact = true;
    if (!strcmp(argv[i], "--invert-wheel")) g_invertwheel = true;
    if (!strcmp(argv[i], "--invert-pan")) g_invertpan = true;
    if (!strcmp(argv[i], "--no-autospeed")) g_noautospeed = true;
    if (!strcmp(argv[i], "--light-merge")) g_lightmerge = true;
    if (!strcmp(argv[i], "--rho") && i + 1 < argc) g_rho = (float)atof(argv[i+1]);
    if (!strcmp(argv[i], "--nebula") && i + 1 < argc) {
      double v = 0;
      if (!parse_bounded_arg(argv[i+1], 0.0, 1.0e9, v)) {
        fprintf(stderr, "error: --nebula N 数值非法或过大\n"); return 1;
      }
      g_nebulaN = (int)llround(v);   // 支持 1e7 科学计数法, 先校验范围防 lround 溢出
    }
    if (!strcmp(argv[i], "--universe") && i + 1 < argc) {
      double v = 0;
      if (!parse_bounded_arg(argv[i+1], 0.0, 1.0e9, v)) {
        fprintf(stderr, "error: --universe N 数值非法或过大\n"); return 1;
      }
      g_universeN = (int)llround(v); // 宇宙预设粒子数
    }
    if (!strcmp(argv[i], "--no-window")) g_nowindow = true;
    if (!strcmp(argv[i], "--save") && i + 1 < argc) g_saveAt = atof(argv[i+1]);
    if (!strcmp(argv[i], "--loop-save") && i + 1 < argc) g_loopSave = atof(argv[i+1]);
    if (!strcmp(argv[i], "--stdout")) g_stdout = true;
  }
  QSurfaceFormat fmt;
  fmt.setVersion(3, 3);
  fmt.setProfile(QSurfaceFormat::CoreProfile);
  fmt.setDepthBufferSize(0);
  fmt.setSamples(0);
  fmt.setSwapInterval(g_bench ? 0 : 1);
  QSurfaceFormat::setDefaultFormat(fmt);

  QApplication app(argc, argv);
  dbg_phase("qapp-created");
  // 容量 = 引擎支持的最大粒子数 (按空闲显存估算), 不再是固定 2M
  g_nebulaMax = (int)std::min<long long>(sim::engine_max_bodies(), 100000000LL);
  // 输入验证: 非法值报错退出, 不静默钳制 (避免 "存了个空档" 之类的困惑)
  if (g_bench && g_benchN < 1) { fprintf(stderr, "error: --bench N 需要正整数\n"); return 1; }
  if (g_saveAt == 0.f || g_loopSave == 0.f) { fprintf(stderr, "error: --save/--loop-save 的值需 > 0\n"); return 1; }
  if (g_nebulaN < 1000) { fprintf(stderr, "error: --nebula 最小 1000\n"); return 1; }
  int capN = g_bench ? std::min<long long>(g_benchN, g_nebulaMax)
           : g_nowindow ? std::min<long long>(std::max(std::max((long long)g_nebulaN, (long long)g_universeN), 65536LL), g_nebulaMax)
           : (long long)g_nebulaMax;
  if (g_bench && (long long)g_benchN > g_nebulaMax)
    fprintf(stderr, "warning: --bench %d 超过引擎上限 %lld, 已钳制\n", g_benchN, g_nebulaMax);
  sim::init((int)capN);
  dbg_phase("sim-init");

  // --load-from: 读档。文件: singleShot(0) 即可。
  // stdin 管道: 对端进程可能尚未启动, 用 O_NONBLOCK + 轮询等待 (最多 5s):
  // 有数据就读, 对端关闭(EOF)也结束; 避免固定延迟的竞态。
  // 失败记录到 g_loadFailed, 在 app.exec() 后检查退出。
  if (g_loadFrom) {
    g_fromStdin = !strcmp(g_loadFrom, "-");
    QTimer::singleShot(0, qApp, [&]() {
      if (g_fromStdin) {
        // 管道场景: 发送方可能尚未启动 (读端立即 EOF)。O_NONBLOCK + 轮询 (最多 5s):
        // 读到数据 → 收入内存缓冲 → 经临时文件走统一读档路径; EOF 且无数据 → 失败。
        int fd = fileno(stdin);
        int fl = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        // 不再在内存里无限累积 stdin: 分块直写临时文件, 并限制总字节数 (<= 当前引擎容量对应 main stride20 存档)
        FILE* tf = tmpfile();
        if (!tf) {
          fcntl(fd, F_SETFL, fl);
          fprintf(stderr, "LOAD stdin FAILED (tmpfile)\n"); fflush(stderr);
          g_loadFailed = true;
        } else {
          const long long maxBytes = 148LL + (long long)sim::max_bodies() * 20LL + 64LL;
          long long total = 0;
          bool eof = false, tooBig = false, ioErr = false;
          for (int waitMs = 0; waitMs < 5000 && !eof && !tooBig && !ioErr; waitMs += 20) {
            fd_set rf; FD_ZERO(&rf); FD_SET(fd, &rf);
            struct timeval tv {0, 20000};
            if (select(fd + 1, &rf, nullptr, nullptr, &tv) <= 0) continue;
            char tmp[65536];
            ssize_t got = read(fd, tmp, sizeof(tmp));
            if (got > 0) {
              if (total + (long long)got > maxBytes) { tooBig = true; break; }
              if (fwrite(tmp, 1, (size_t)got, tf) != (size_t)got) { ioErr = true; break; }
              total += got;
            } else if (got == 0) {
              eof = true;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
              ioErr = true;
            }
          }
          fcntl(fd, F_SETFL, fl);
          if (tooBig) {
            fprintf(stderr, "LOAD stdin FAILED (input exceeds %lld bytes limit)\n", maxBytes); fflush(stderr);
            g_loadFailed = true;
            fclose(tf);
          } else if (ioErr) {
            fprintf(stderr, "LOAD stdin FAILED (I/O error)\n"); fflush(stderr);
            g_loadFailed = true;
            fclose(tf);
          } else if (total == 0) {
            fprintf(stderr, "LOAD stdin FAILED (no data within 5s)\n"); fflush(stderr);
            g_loadFailed = true;
            fclose(tf);
          } else {
            rewind(tf);
            do_load(tf, "stdin");
            fclose(tf);
          }
        }
      } else {
        FILE* fp = fopen(g_loadFrom, "rb");
        if (!fp) { fprintf(stderr, "LOAD %s FAILED (cannot open)\n", g_loadFrom); fflush(stderr); g_loadFailed = true; return; }
        do_load(fp, g_loadFrom);
        fclose(fp);
      }
      if (sim::count() == 0) { fprintf(stderr, "LOAD 后无天体, 退出\n"); fflush(stderr); g_loadFailed = true; qApp->quit(); }
      // 无窗口 + 无保存计划: 读档即完成 (纯转换/验证用途)
      else if (g_nowindow && g_saveAt <= 0 && g_loopSave <= 0) qApp->quit();
    });
  }

  Params P;
  g_P = &P;
  QWidget win;
  g_win = &win;
  win.setWindowTitle("N 体引力沙盘 · Qt + CUDA");
  win.setStyleSheet("QWidget { background:#0a1019; color:#cfd8ea; font-size:12px; }"
                    "QSlider::groove:horizontal { height:3px; background:#22314d; }"
                    "QSlider::handle:horizontal { width:12px; margin:-5px 0; border-radius:6px; background:#5aa2ff; }"
                    "QPushButton { background:#16233a; border:1px solid #2b4772; border-radius:6px; padding:5px 9px; }"
                    "QPushButton:hover { background:#1f3352; }");
  auto* root = new QHBoxLayout(&win);
  root->setContentsMargins(0, 0, 0, 0);
  root->setSpacing(0);

  // 功能5: QSplitter 使面板宽度可调 (拖动分隔条); 初始 g_panelWidth
  auto* splitter = new QSplitter(Qt::Horizontal, &win);
  // 分割条加宽并显色: 全局 QWidget 样式会把 handle 涂成与背景同色 → 看不见/抓不住, 需显式覆盖
  splitter->setHandleWidth(6);
  splitter->setChildrenCollapsible(false);
  splitter->setStyleSheet(
      "QSplitter::handle { background:#243a5e; }"
      "QSplitter::handle:hover { background:#3a5c92; }");
  auto* panel = new QWidget(splitter);
  panel->setMinimumWidth(180);
  auto* pv = new QVBoxLayout(panel);
  pv->setContentsMargins(14, 14, 14, 12);
  dbg_phase("panel-layout");
  auto* title = new QLabel(QString::fromUtf8("微观粒子沙盘"), panel);
  title->setStyleSheet("font-size:15px; font-weight:600; color:#e8eefc;");
  pv->addWidget(title);
  auto* sub = new QLabel(QString::fromUtf8("测试版 · 电荷/洛伦兹/强/弱相互作用"), panel);
  sub->setStyleSheet("color:#64769a; font-size:10px;");
  pv->addWidget(sub);

  // ---- 微观粒子: 视图/时间控制 ----
  auto* grid = new QGridLayout();
  QLabel *tsV, *trV, *zoomV;
  dbg_phase("sliders-grid");
  auto* sTS = mkSlider(panel, 10, 300, 30, grid, 0, "时间流速", &tsV);   // 0.3× (粒子模式稳定步长)
  auto* sTr = mkSlider(panel, 2, 50, 12, grid, 1, "拖尾", &trV);
  auto* sZoom = mkSlider(panel, 0, 100, 39, grid, 2, "缩放", &zoomV);   // ≈0.4× 框住粒子
  pv->addLayout(grid);

  auto syncLabels = [&]() {
    tsV->setText(QString::number(P.timeScale, 'f', 2) + QString::fromUtf8("×"));
    trV->setText(QString::number(P.fade, 'f', 2));
    zoomV->setText(QString::number(P.zoom, 'g', 3) + QString::fromUtf8("×"));
  };
  QObject::connect(sTS, &QSlider::valueChanged, [&](int v) { P.timeScale = v / 100.f; syncLabels(); });
  QObject::connect(sTr, &QSlider::valueChanged, [&](int v) { P.fade = v / 100.f; syncLabels(); });
  QObject::connect(sZoom, &QSlider::valueChanged, [&](int v) { P.zoom = sliderToZoom(v); syncLabels(); });
  P.zoom = sliderToZoom(sZoom->value());
  P.timeScale = sTS->value() / 100.f;
  syncLabels();

  auto* btns = new QHBoxLayout();
  auto* bPause = new QPushButton(QString::fromUtf8("暂停"), panel);
  auto* bClear = new QPushButton(QString::fromUtf8("清空"), panel);
  auto* bMom = new QPushButton(QString::fromUtf8("动量清零"), panel);
  btns->addWidget(bPause); btns->addWidget(bClear); btns->addWidget(bMom);
  pv->addLayout(btns);
  QObject::connect(bPause, &QPushButton::clicked, [&]() {
    P.paused = !P.paused;
    bPause->setText(P.paused ? QString::fromUtf8("继续") : QString::fromUtf8("暂停"));
  });
  QObject::connect(bClear, &QPushButton::clicked, []() { sim::clear(); });
  QObject::connect(bMom, &QPushButton::clicked, []() { sim::zero_momentum(); });

  // 保存 / 导入 (二进制 NBSV 格式)
  auto* bSave = new QPushButton(QString::fromUtf8("保存"), panel);
  auto* bLoad = new QPushButton(QString::fromUtf8("导入"), panel);
  btns->addWidget(bSave); btns->addWidget(bLoad);
  QObject::connect(bSave, &QPushButton::clicked, [panel]() {
    // 弹框预填名称; 保存到 saves/ 下的新文件, 重名自动加后缀
    QString def = QString::fromUtf8("存档_%1").arg(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss"));
    bool ok = false;
    QString name = QInputDialog::getText(panel, QString::fromUtf8("保存存档"),
        QString::fromUtf8("名称:"), QLineEdit::Normal, def, &ok).trimmed();
    if (!ok || name.isEmpty()) return;
    QString path = uniqueSavePath(name);
    do_save(path.toUtf8().constData(), true);
    if (g_stats) g_stats->setText(QString::fromUtf8("已保存 %1").arg(QFileInfo(path).fileName()));
  });
  QObject::connect(bLoad, &QPushButton::clicked, [panel]() {
    QString fn = QFileDialog::getOpenFileName(panel, QString::fromUtf8("导入存档"), QString(),
                                              QString::fromUtf8("NBody 存档 (*.save);;所有文件 (*)"));
    if (fn.isEmpty()) return;
    FILE* fp = fopen(fn.toUtf8().constData(), "rb");
    if (!fp) {
      fprintf(stderr, "LOAD %s FAILED (cannot open)\n", fn.toUtf8().constData()); fflush(stderr);
      if (g_stats) g_stats->setText(QString::fromUtf8("导入失败: 无法打开文件"));
      return;
    }
    int before = sim::count();
    do_load(fp, fn.toUtf8().constData());
    fclose(fp);
    if (g_stats)
      g_stats->setText(sim::count() != before
          ? QString::fromUtf8("已导入 %1 个天体").arg(sim::count())
          : QString::fromUtf8("导入失败: 格式错误"));
  });

  // 切换到测试版 (execv 用 nbodyqt-test 替换当前进程; 无窗口/基准模式或已是测试版时禁用)
  auto* testRow = new QHBoxLayout();
  auto* bTest = new QPushButton(QString::fromUtf8("切换到测试版"), panel);
  if (QCoreApplication::applicationFilePath().contains("nbodyqt-test")) {
    bTest->setText(QString::fromUtf8("已是测试版"));
    bTest->setEnabled(false);
  } else if (g_nowindow || g_bench) {
    bTest->setEnabled(false);
  }
  testRow->addWidget(bTest);
  pv->addLayout(testRow);
  QObject::connect(bTest, &QPushButton::clicked, []() { relaunchAs("nbodyqt-test"); });

  dbg_phase("buttons-row");
  auto* wheelRow = new QHBoxLayout();
  auto* cbInvWheel = new QCheckBox(QString::fromUtf8("反转滚轮"), panel);
  cbInvWheel->setChecked(g_invertwheel);
  P.invertWheel = g_invertwheel;
  wheelRow->addWidget(cbInvWheel);
  auto* cbInvPan = new QCheckBox(QString::fromUtf8("反转左键"), panel);
  cbInvPan->setChecked(g_invertpan);
  P.invertPan = g_invertpan;
  wheelRow->addWidget(cbInvPan);
  auto* cbAuto = new QCheckBox(QString::fromUtf8("自动限速"), panel);
  cbAuto->setChecked(!g_noautospeed);
  P.autoSpeed = !g_noautospeed;
  cbAuto->setToolTip(QString::fromUtf8("预测到星体单帧位移过大时自动降低时间流速\n(按相对速度的上四分位数: 扣除整体漂移/旋转/膨胀, 只限局部相对运动)"));
  wheelRow->addWidget(cbAuto);
  pv->addLayout(wheelRow);
  QObject::connect(cbInvWheel, &QCheckBox::toggled, [&](bool on) { P.invertWheel = on; });
  QObject::connect(cbInvPan, &QCheckBox::toggled, [&](bool on) { P.invertPan = on; });
  QObject::connect(cbAuto, &QCheckBox::toggled, [&](bool on) { P.autoSpeed = on; });

  // 3D 视角输入反转
  auto* invRow = new QHBoxLayout();
  auto* cbInvH = new QCheckBox(QString::fromUtf8("反转水平"), panel);
  cbInvH->setChecked(g_invHoriz);
  invRow->addWidget(cbInvH);
  auto* cbInvV = new QCheckBox(QString::fromUtf8("反转垂直"), panel);
  cbInvV->setChecked(g_invVert);
  invRow->addWidget(cbInvV);
  pv->addLayout(invRow);
  QObject::connect(cbInvH, &QCheckBox::toggled, [](bool on) { g_invHoriz = on; });
  QObject::connect(cbInvV, &QCheckBox::toggled, [](bool on) { g_invVert = on; });

  // ---- 格点规范场 (SU(2) Wilson + Metropolis) ----
  auto* latTitle = new QLabel(QString::fromUtf8("格点规范场 (SU(2))"), panel);
  latTitle->setStyleSheet("color:#8aa0c6; font-size:11px; border-top:1px solid #1b2a44; padding-top:6px;");
  pv->addWidget(latTitle);
  auto* cbLat = new QCheckBox(QString::fromUtf8("显示格点规范场 (Metropolis 更新)"), panel);
  cbLat->setChecked(g_latticeMode);
  pv->addWidget(cbLat);
  QObject::connect(cbLat, &QCheckBox::toggled, [](bool on) { g_latticeMode = on; if (on && !g_latticeInit) latticeInit(); });
  auto* latGrid = new QGridLayout();
  QLabel *betaV, *swV;
  auto* sBeta = mkSlider(panel, 10, 60, (int)lroundf(g_beta * 10.f), latGrid, 0, "β×10", &betaV);
  auto* sSw = mkSlider(panel, 1, 20, g_sweepsPerFrame, latGrid, 1, "每帧扫描", &swV);
  pv->addLayout(latGrid);
  auto syncLat = [&]() { betaV->setText(QString::number(g_beta, 'f', 2)); swV->setText(QString::number(g_sweepsPerFrame)); };
  syncLat();
  QObject::connect(sBeta, &QSlider::valueChanged, [&](int v) { g_beta = v / 10.f; syncLat(); });
  QObject::connect(sSw, &QSlider::valueChanged, [&](int v) { g_sweepsPerFrame = v; syncLat(); });

  dbg_phase("checkboxes");

  // (微观面板: 已移除宏观专用的粒子密度/星云/宇宙/星云团控件)

  // ---- 微观粒子: 粒子数 + 力强度 (可调) ----
  dbg_phase("micro-controls");
  auto* pgrid = new QGridLayout();
  QLabel *partV, *kEV, *asV, *sgV, *bV, *wV;
  auto* sPart = mkSlider(panel, 0, 100, particleNToSlider(g_particleN), pgrid, 0, "粒子数", &partV);
  auto* sKE = mkSlider(panel, 0, 100, (int)lroundf(g_pkE / 0.5f * 100.f), pgrid, 1, "库仑", &kEV);
  auto* sAS = mkSlider(panel, 0, 100, (int)lroundf(g_pAlphaS / 0.5f * 100.f), pgrid, 2, "强作用", &asV);
  auto* sSG = mkSlider(panel, 0, 100, (int)lroundf(g_pSigma / 5.f * 100.f), pgrid, 3, "弦张力", &sgV);
  auto* sBK = mkSlider(panel, 0, 100, (int)lroundf(g_pkB / 0.05f * 100.f), pgrid, 4, "洛伦兹", &bV);
  auto* sWK = mkSlider(panel, 0, 100, (int)lroundf(g_pkW / 0.01f * 100.f), pgrid, 5, "弱作用", &wV);
  pv->addLayout(pgrid);
  auto syncMicro = [&]() {
    partV->setText(QString::number((int)g_particleN));
    kEV->setText(QString::number(g_pkE, 'g', 2));
    asV->setText(QString::number(g_pAlphaS, 'g', 2));
    sgV->setText(QString::number(g_pSigma, 'g', 2));
    bV->setText(QString::number(g_pkB, 'g', 2));
    wV->setText(QString::number(g_pkW, 'g', 2));
  };
  syncMicro();
  QObject::connect(sPart, &QSlider::valueChanged, [&](int v) {
    g_particleN = (int)lroundf(sliderToParticleN(v)); syncMicro();
    if (!g_restoringParams && g_view && g_lastPreset == 5) g_view->applyPreset(5);
  });
  QObject::connect(sKE, &QSlider::valueChanged, [&](int v) { g_pkE = v / 100.f * 0.5f; syncMicro(); sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f); });
  QObject::connect(sAS, &QSlider::valueChanged, [&](int v) { g_pAlphaS = v / 100.f * 0.5f; syncMicro(); sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f); });
  QObject::connect(sSG, &QSlider::valueChanged, [&](int v) { g_pSigma = v / 100.f * 5.f; syncMicro(); sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f); });
  QObject::connect(sBK, &QSlider::valueChanged, [&](int v) { g_pkB = v / 100.f * 0.05f; syncMicro(); sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f); });
  QObject::connect(sWK, &QSlider::valueChanged, [&](int v) { g_pkW = v / 100.f * 0.01f; syncMicro(); sim::set_particle_params(g_pkE, g_pkB, g_pAlphaS, g_pSigma, g_pkW, 0.16f, 0.05f); });

  // ---- 发射设置 (右键拖动发射) ----
  auto* fireRow = new QHBoxLayout();
  auto* labFire = new QLabel(QString::fromUtf8("发射"), panel);
  labFire->setStyleSheet("color:#cfd8ea;");
  auto* combo = new QComboBox(panel);
  for (int i = 0; i < 8; i++) combo->addItem(QString::fromUtf8(g_spName[i]), g_fireIds[i]);
  combo->setCurrentIndex(0);
  fireRow->addWidget(labFire); fireRow->addWidget(combo, 1);
  pv->addLayout(fireRow);
  QObject::connect(combo, QOverload<int>::of(&QComboBox::currentIndexChanged), [combo](int idx) { g_fireSpecies = combo->itemData(idx).toInt(); });

  auto* cbCluster = new QCheckBox(QString::fromUtf8("发射粒子团 (右键拖动)"), panel);
  cbCluster->setChecked(g_fireCluster);
  pv->addWidget(cbCluster);
  QObject::connect(cbCluster, &QCheckBox::toggled, [](bool on) { g_fireCluster = on; });

  auto* fgrid = new QGridLayout();
  QLabel *fcnV, *ruV, *rdV, *reV;
  auto* sFC = mkSlider(panel, 10, 300, g_fireCount, fgrid, 0, "团数量", &fcnV);
  auto* sRU = mkSlider(panel, 0, 100, g_fireRU, fgrid, 1, "u 占比", &ruV);
  auto* sRD = mkSlider(panel, 0, 100, g_fireRD, fgrid, 2, "d 占比", &rdV);
  auto* sRE = mkSlider(panel, 0, 100, g_fireRE, fgrid, 3, "e⁻占比", &reV);
  pv->addLayout(fgrid);
  auto syncFire = [&]() {
    fcnV->setText(QString::number(g_fireCount));
    ruV->setText(QString::number(g_fireRU) + "%");
    rdV->setText(QString::number(g_fireRD) + "%");
    reV->setText(QString::number(g_fireRE) + "%");
  };
  syncFire();
  QObject::connect(sFC, &QSlider::valueChanged, [&](int v) { g_fireCount = v; syncFire(); });
  QObject::connect(sRU, &QSlider::valueChanged, [&](int v) { g_fireRU = v; syncFire(); });
  QObject::connect(sRD, &QSlider::valueChanged, [&](int v) { g_fireRD = v; syncFire(); });
  QObject::connect(sRE, &QSlider::valueChanged, [&](int v) { g_fireRE = v; syncFire(); });

  // ---- 放置核/离子 (核子级) ----
  auto* nucTitle = new QLabel(QString::fromUtf8("放置核/离子"), panel);
  nucTitle->setStyleSheet("color:#8aa0c6; font-size:11px; border-top:1px solid #1b2a44; padding-top:6px;");
  pv->addWidget(nucTitle);
  auto* nrow1 = new QHBoxLayout();
  auto* labZ = new QLabel(QString::fromUtf8("元素 Z"), panel);
  auto* spZ = new QSpinBox(panel); spZ->setRange(1, 118); spZ->setValue(g_nucZ);
  auto* labSym = new QLabel(QString::fromUtf8(g_elemSym[g_nucZ - 1]), panel);
  labSym->setStyleSheet("color:#e8eefc; font-weight:600;");
  nrow1->addWidget(labZ); nrow1->addWidget(spZ); nrow1->addWidget(labSym, 1);
  pv->addLayout(nrow1);
  auto* nrow2 = new QHBoxLayout();
  auto* labN = new QLabel(QString::fromUtf8("中子 N"), panel);
  auto* spN = new QSpinBox(panel); spN->setRange(0, 250); spN->setValue(g_nucN);
  nrow2->addWidget(labN); nrow2->addWidget(spN);
  auto* labQ = new QLabel(QString::fromUtf8("电荷 Q"), panel);
  auto* spQ = new QSpinBox(panel); spQ->setRange(-3, g_nucZ); spQ->setValue(g_nucQ);
  nrow2->addWidget(labQ); nrow2->addWidget(spQ);
  pv->addLayout(nrow2);
  auto* nrow3 = new QHBoxLayout();
  auto* cbAnti = new QCheckBox(QString::fromUtf8("反物质"), panel); cbAnti->setChecked(g_nucAnti);
  nrow3->addWidget(cbAnti);
  auto* bPlace = new QPushButton(QString::fromUtf8("放置"), panel);
  nrow3->addWidget(bPlace);
  pv->addLayout(nrow3);
  QObject::connect(spZ, QOverload<int>::of(&QSpinBox::valueChanged), [&](int v) {
    g_nucZ = v; labSym->setText(QString::fromUtf8(g_elemSym[v - 1])); spQ->setRange(-3, v);
  });
  QObject::connect(spN, QOverload<int>::of(&QSpinBox::valueChanged), [&](int v) { g_nucN = v; });
  QObject::connect(spQ, QOverload<int>::of(&QSpinBox::valueChanged), [&](int v) { g_nucQ = v; });
  QObject::connect(cbAnti, &QCheckBox::toggled, [](bool on) { g_nucAnti = on; });
  QObject::connect(bPlace, &QPushButton::clicked, [&]() {
    if (g_view) g_view->placeAtom(g_nucZ, g_nucN, g_nucQ, g_nucAnti);
  });

  // 重置粒子 (按当前参数重建初始态)
  auto* bReset = new QPushButton(QString::fromUtf8("重置粒子"), panel);
  pv->addWidget(bReset);
  QObject::connect(bReset, &QPushButton::clicked, [&]() { if (g_view) g_view->applyPreset(5); syncLabels(); });

  // 读档恢复选中的物理参数: 同步 test 专用 globals/sim 与全部控件 (v4 存档; v1-v3 旧档不触发)
  g_applyLoadedParams = [&](const sim::PhysicsParams& sp) {
    g_restoringParams = true;
    const bool autoSpeed = (sp.flags & sim::PHYS_FLAG_AUTOSPEED) != 0;
    const bool lightMerge = (sp.flags & sim::PHYS_FLAG_LIGHTMERGE) != 0;
    const bool particleMode = (sp.flags & sim::PHYS_FLAG_PARTICLEMODE) != 0;
    const bool fireCluster = (sp.flags & sim::PHYS_FLAG_FIRECLUSTER) != 0;
    const bool nucAnti = (sp.flags & sim::PHYS_FLAG_NUCANTI) != 0;
    const bool latticeMode = (sp.flags & sim::PHYS_FLAG_LATTICEMODE) != 0;
    const int preset = (sp.preset >= 0 && sp.preset <= 5) ? sp.preset : -1;
    // 控件位置 (信号回调会量化, 之后用存档精确值覆盖)
    sTS->setValue(std::clamp((int)lroundf(sp.timeScale * 100.f), 10, 300));
    cbAuto->setChecked(autoSpeed);
    cbLat->setChecked(latticeMode);
    sBeta->setValue(std::clamp((int)lroundf(sp.latticeBeta * 10.f), 10, 60));
    sSw->setValue(std::clamp(sp.latticeSweeps, 1, 20));
    sPart->setValue(std::clamp((int)lroundf(particleNToSlider((float)std::max(1, sp.particleN))), 0, 100));
    sKE->setValue(std::clamp((int)lroundf(sp.pkE / 0.5f * 100.f), 0, 100));
    sAS->setValue(std::clamp((int)lroundf(sp.pAlphaS / 0.5f * 100.f), 0, 100));
    sSG->setValue(std::clamp((int)lroundf(sp.pSigma / 5.f * 100.f), 0, 100));
    sBK->setValue(std::clamp((int)lroundf(sp.pkB / 0.05f * 100.f), 0, 100));
    sWK->setValue(std::clamp((int)lroundf(sp.pkW / 0.01f * 100.f), 0, 100));
    cbCluster->setChecked(fireCluster);
    sFC->setValue(std::clamp(sp.fireCount, 10, 300));
    sRU->setValue(std::clamp(sp.fireRU, 0, 100));
    sRD->setValue(std::clamp(sp.fireRD, 0, 100));
    sRE->setValue(std::clamp(sp.fireRE, 0, 100));
    {
      int fi = 0;
      for (int i = 0; i < combo->count(); i++)
        if (combo->itemData(i).toInt() == sp.fireSpecies) { fi = i; break; }
      combo->setCurrentIndex(fi);
    }
    spZ->setValue(std::clamp(sp.nucZ, 1, 118));
    spN->setValue(std::clamp(sp.nucN, 0, 250));
    spQ->setRange(-3, std::max(1, sp.nucZ));
    spQ->setValue(std::clamp(sp.nucQ, -3, std::max(1, sp.nucZ)));
    cbAnti->setChecked(nucAnti);
    // 存档精确值覆盖所有滑块量化值, 并直接同步 sim/全局
    P.g = sp.gravity;
    P.eps = sp.softening;
    P.timeScale = sp.timeScale;
    P.bound = sp.bound;
    P.autoSpeed = autoSpeed;
    g_rho = sp.rho;
    sim::set_rho(g_rho);
    g_lightmerge = lightMerge;
    sim::set_light_merge(g_lightmerge);
    g_cloudMulti = (sp.flags & sim::PHYS_FLAG_CLOUDMULTI) != 0;
    g_cloudCount = sp.cloudCount;
    g_cloudMass = sp.cloudMass;
    g_cloudDensity = sp.cloudDensity;
    g_nebulaN = sp.nebulaN;
    g_universeN = sp.universeN;
    g_preset = preset;
    g_lastPreset = preset;
    sim::set_particle_mode(particleMode);
    sim::set_particle_params(sp.pkE, sp.pkB, sp.pAlphaS, sp.pSigma, sp.pkW, sp.prConf, sp.prWeak);
    g_pkE = sp.pkE; g_pkB = sp.pkB; g_pAlphaS = sp.pAlphaS;
    g_pSigma = sp.pSigma; g_pkW = sp.pkW;
    g_particleN = sp.particleN;
    g_fireSpecies = sp.fireSpecies;
    g_fireCluster = fireCluster;
    g_fireCount = sp.fireCount;
    g_fireRU = sp.fireRU; g_fireRD = sp.fireRD; g_fireRE = sp.fireRE;
    g_nucZ = sp.nucZ; g_nucN = sp.nucN; g_nucQ = sp.nucQ;
    g_nucAnti = nucAnti;
    g_beta = sp.latticeBeta;
    g_sweepsPerFrame = sp.latticeSweeps;
    g_latticeMode = latticeMode;
    syncLabels();
    syncLat();
    syncMicro();
    syncFire();
    g_restoringParams = false;
  };

  // 图例: 7 种粒子颜色
  auto* legend = new QLabel(panel);
  legend->setTextFormat(Qt::RichText);
  legend->setText(QString::fromUtf8(
      "<span style='color:#ff4d40'>●上夸克 u</span> <span style='color:#4d8cff'>●下夸克 d</span> "
      "<span style='color:#4dfff2'>●电子 e⁻</span> <span style='color:#ffe64d'>●正电子 e⁺</span><br>"
      "<span style='color:#ffffff'>●光子 γ</span> <span style='color:#59ff73'>●胶子 g</span> "
      "<span style='color:#bf99ff'>●中微子 ν</span>"));
  legend->setStyleSheet("font-size:11px; border-top:1px solid #1b2a44; padding-top:6px; color:#9fb2d4;");
  legend->setWordWrap(true);
  pv->addWidget(legend);

  // (微观面板: 已移除宏观的星云团/预设控件)

  dbg_phase("stats-label");
  g_stats = new QLabel(panel);
  g_stats->setStyleSheet("color:#7f92b5; border-top:1px solid #1b2a44; padding-top:8px;");
  pv->addWidget(g_stats);
  pv->addStretch(1);
  auto* hint = new QLabel(QString::fromUtf8("左键拖动=旋转视角 · WASD=平移 · 空格/Ctrl=升降 · [ ]=升降放置平面 · 右键拖动=发射"), panel);
  hint->setStyleSheet("color:#53637f; font-size:11px;");
  hint->setWordWrap(true);
  pv->addWidget(hint);

  // 功能4: 保存历史列表 (左侧底部)。按最近保存排序; 双击打开存档, 右键重命名/移除。
  auto* histTitle = new QLabel(QString::fromUtf8("保存历史"), panel);
  histTitle->setStyleSheet("color:#8aa0c6; font-size:11px; border-top:1px solid #1b2a44; padding-top:6px;");
  pv->addWidget(histTitle);
  g_histList = new QListWidget(panel);
  g_histList->setStyleSheet(
      "QListWidget { background:#0f1726; color:#9fb2d4; font-size:11px;"
      "  border:1px solid #1b2a44; border-radius:4px; }"
      "QListWidget::item { padding:3px 4px; }"
      "QListWidget::item:selected { background:#1d3355; color:#dbe6fb; }");
  g_histList->setMaximumHeight(150);
  g_histList->setWordWrap(true);
  g_histList->setContextMenuPolicy(Qt::CustomContextMenu);
  pv->addWidget(g_histList);
  loadHistoryFromDisk();   // 恢复上次会话保存的列表
  refreshHistList();
  // 打开一条存档 (双击 / 右键"打开"共用)
  auto openEntry = [](int idx) {
    if (idx < 0 || idx >= (int)g_saveHistory.size()) return;
    const SaveEntry& e = g_saveHistory[idx];
    if (!isSafeSavePath(e.path)) {
      if (g_stats) g_stats->setText(QString::fromUtf8("打开失败: 路径不在存档目录"));
      return;
    }
    FILE* fp = fopen(e.path.toUtf8().constData(), "rb");
    if (!fp) {
      if (g_stats) g_stats->setText(QString::fromUtf8("打开失败: 文件不存在 (%1)").arg(e.name));
      return;
    }
    int before = sim::count();
    do_load(fp, e.path.toUtf8().constData());
    fclose(fp);
    if (g_stats)
      g_stats->setText(sim::count() != before
          ? QString::fromUtf8("已打开「%1」· %2 个天体").arg(e.name).arg(sim::count())
          : QString::fromUtf8("打开失败: 格式错误"));
  };
  // 双击条目 → 打开 (载入) 该存档
  QObject::connect(g_histList, &QListWidget::itemDoubleClicked,
                   [openEntry](QListWidgetItem* it) { openEntry(it->data(Qt::UserRole).toInt()); });
  // 右键菜单 → 打开 / 重命名 / 从列表移除
  QObject::connect(g_histList, &QListWidget::customContextMenuRequested, [openEntry](const QPoint& pos) {
    QListWidgetItem* it = g_histList->itemAt(pos);
    if (!it) return;
    int idx = it->data(Qt::UserRole).toInt();
    if (idx < 0 || idx >= (int)g_saveHistory.size()) return;
    QMenu menu;
    QAction* aOpen = menu.addAction(QString::fromUtf8("打开"));
    QAction* aRename = menu.addAction(QString::fromUtf8("重命名"));
    menu.addSeparator();
    QAction* aDel = menu.addAction(QString::fromUtf8("从列表移除"));
    QAction* act = menu.exec(g_histList->viewport()->mapToGlobal(pos));
    if (act == aOpen) {
      openEntry(idx);
    } else if (act == aRename) {
      bool ok = false;
      QString name = QInputDialog::getText(g_histList, QString::fromUtf8("重命名存档"),
          QString::fromUtf8("显示名称:"), QLineEdit::Normal, g_saveHistory[idx].name, &ok);
      if (ok && !name.isEmpty()) { g_saveHistory[idx].name = name; refreshHistList(); saveHistoryToDisk(); }
    } else if (act == aDel) {
      g_saveHistory.erase(g_saveHistory.begin() + idx);
      refreshHistList();
      saveHistoryToDisk();
    }
  });

  // 功能5: splitter 组装 (面板 | 视图), 初始宽度 g_panelWidth
  splitter->addWidget(panel);
  sim::set_preview_exact(g_prevexact);
  auto* view = new GLView(&P, &win);
  g_view = view;
  view->setMinimumSize(400, 300);
  view->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
  view->setFocus();
  dbg_phase("view-added");
  splitter->addWidget(view);
  splitter->setStretchFactor(0, 0);
  splitter->setStretchFactor(1, 1);
  splitter->setSizes({g_panelWidth, 900});
  if (auto* h = splitter->handle(1)) h->setCursor(Qt::SplitHCursor);   // 悬停分割线显示左右调整光标
  root->addWidget(splitter);

  auto* timer = new QTimer(&win);
  QObject::connect(timer, &QTimer::timeout, [&]() { view->update(); });
  // 无窗口模式不依赖隐藏 QOpenGLWidget 的 paintGL, 用 16ms 定时器直接推进物理
  timer->start(g_nowindow ? 16 : (g_bench ? 0 : 1));

  win.resize(1180, 760);
  if (g_bench) {
    view->show();
    win.show();
    // 等 GL 初始化完成后布置天体
    QTimer::singleShot(300, [&]() {
      std::vector<float> x, y, vx, vy, m;
      int n = g_benchN;
      int r = (int)ceilf(sqrtf((float)n));
      for (int i = 0; i < n; i++) {   // 太阳系式盘面 (密度可调)
        double a = urand() * 6.283185, rr = 0.25 + 0.65 * sqrt(urand());
        x.push_back((float)(rr * cos(a))); y.push_back((float)(rr * sin(a)));
        vx.push_back(0); vy.push_back(0); m.push_back(0.4f + 1.6f * (float)urand());
      }
      (void)r;
      sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), n);
      P.zoom = g_benchZoom; P.fade = 0.12f; P.bound = 30.f;
    });
  } else if (!g_nowindow) {
    dbg_phase("applyPreset");
    view->applyPreset(g_preset);
    if (g_addN > 0) {
      // 分块生成并受引擎剩余容量钳制: 大 N 不再一次性分配 5×N×4B 主机内存/ bad_alloc
      const int room = std::max(0, sim::max_bodies() - sim::count());
      const int addN = std::min(g_addN, room);
      constexpr int CH = 65536;
      std::vector<float> x(CH), y(CH), vx(CH), vy(CH), m(CH);
      for (int base = 0; base < addN; base += CH) {
        int cnt = std::min(CH, addN - base);
        for (int i = 0; i < cnt; i++) {
          double a = urand() * 6.283185, rr = 0.25 + 0.65 * sqrt(urand());
          x[i] = (float)(rr * cos(a)); y[i] = (float)(rr * sin(a));
          vx[i] = 0; vy[i] = 0; m[i] = 0.4f + 1.6f * (float)urand();
        }
        sim::add_bodies(x.data(), y.data(), vx.data(), vy.data(), m.data(), cnt);
      }
    }
    if (g_png) QTimer::singleShot(1500, [view]() {
      QImage img = view->grabFramebuffer();
      bool ok = img.save(QString::fromUtf8(g_png));
      printf("SHOT %s %s %dx%d\n", g_png, ok ? "ok" : "FAILED", img.width(), img.height());
      fflush(stdout);
      qApp->quit();
    });
  }
  // ---- 无窗口模式 ----
  // 不 show 窗口时 QOpenGLWidget 可能不会触发 paintGL, 因此物理由本定时器直接推进
  // (advancePhysics), 不渲染/不碰 GL/不填渲染缓冲; 保存计划仍按墙钟计时。
  if (g_nowindow) {
    if (!g_loadFrom && sim::count() == 0) view->applyPreset(g_preset);
    QElapsedTimer st;
    st.start();
    QElapsedTimer physClock;
    physClock.start();
    double lastPhysSec = 0.0;
    bool loadDone = !g_loadFrom;   // 读档未完成前不启动保存计时 (避免存到空状态)
    double nextLoopSave = g_loopSave > 0 ? g_loopSave : 1e300;
    QObject::connect(timer, &QTimer::timeout, [&]() {
      double physNow = physClock.nsecsElapsed() * 1e-9;
      if (!loadDone) {
        lastPhysSec = physNow;
        if (g_loadFailed) { qApp->quit(); return; }
        if (sim::count() > 0 || !g_loadFrom) { loadDone = true; st.start(); }
        else return;
      }
      double pdt = std::min(1.0 / 30.0, std::max(0.0, physNow - lastPhysSec));
      lastPhysSec = physNow;
      if (pdt > 0.0) view->advancePhysics(pdt);
      double el = st.elapsed() * 1e-3;
      if (g_loopSave > 0 && el >= nextLoopSave) { do_save(nullptr); nextLoopSave += g_loopSave; }
      if (g_saveAt > 0 && el >= g_saveAt) { do_save(nullptr); qApp->quit(); }
    });
  } else {
    win.show();
  }
  int rc = app.exec();
  Q_UNUSED(rc);
  return g_loadFailed ? 1 : 0;
}