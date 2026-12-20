# NBody · N 体引力沙盘

> **AI 生成声明**：本仓库的全部代码、文档与构建脚本均由 AI 生成（开发过程使用了多款
> Agent，故不标出具体 Agent）；本人（whc-wang）仅提出需求、描述期望行为并做验收测试。
> 代码未经本人手写，质量与正确性以随附测试与实测数据为准。

用鼠标"发射"质点的 N 体引力模拟器。Qt CUDA 桌面版与 Web Rust/WASM 版是**两套独立实现**
（不是共享同一份物理代码，默认参数与简化程度有差异，详见「三端实现差异与限制」）：

| 前端 | 技术栈 | 状态 |
|---|---|---|
| **Qt 桌面版** (`qt/`) | Qt5 + OpenGL 3.3 + CUDA（Barnes-Hut 四叉树全 GPU 建树） | 最完整，实测 100k 粒子 164 FPS（RTX 3050） |
| **Web 版** (根目录) | WebGL2 + Rust→WASM（CPU Barnes-Hut，简化物理） | 星云 6000 粒子 ≈ 80 FPS |

可复现的物理长时基准：`qt/nbody_bench.cu`（与 Qt 每帧流程一致，不含渲染/上传；`nebula` 对齐预设3
eps=0.06/bound=50，`disk` 对齐 `--bench` 默认 eps=0.03/bound=30；见「性能要点」）。

## 功能

- **发射质点**：拖动瞄准（虚线为预测轨迹，拖得越远初速度越大）。Qt：右键拖动瞄准/发射，左键平移；
  Web：左键拖动瞄准/发射
- **批量星云**：按圆撒轻粒子（气体行为，绕团心缓旋）。Qt：Shift+左键（多团模式见界面）；Web：右键或 Shift+左键
- **星云 / 宇宙预设粒子数各自可调**：各有一个 1e3~引擎上限对数滑块（Qt 版），相互独立；
  上限按空闲显存自动估算（RTX 3050 6GB 实测 ≈1250 万），`--nebula` / `--universe` 支持 `5e6` 科学计数法写法
- **缩放视野**：Qt 0.001×~5000×；Web 0.1×~20×。渲染半径：Web 按屏幕空间钳制 2~25px；Qt 无屏幕半径上限
- **预设**：双星（稳定绕转）、八字三体（Chenciner–Montgomery 周期解）、星团（旋转盘）、星云（气体盘）、
  宇宙（均匀盘 + 位移场扰动 + 哈勃膨胀，膨胀中形成纤维/团块结构）
- **碰撞合并**：`dist < r_A+r_B` 判据，动量守恒合并；轻粒子默认不参与（气体行为），可开关
- **粒子密度 ρ**：碰撞与渲染半径 `r = k·∛(m/ρ)` 同式可调
- 引力常数 G、时间流速、拖尾长度、空间边界可调；自动限速防大位移穿透
- **存档/读档**：二进制 NBSV **v4** 格式：`魔数+版本+天数+bodyStride+metaSize+128B 物理参数块+每体记录`；
  存档**包含当前选中的物理/模拟参数**并在读档时恢复（同步 sim 与 GUI 控件）：
  引力 G、软化 eps、时间流速、空间边界、粒子密度 ρ、轻粒子合并、自动限速、质量滑块、
  星云/宇宙预设粒子数、预设编号、发射团参数（质量/密度/数量/多团）；test 版另含粒子物理模式、
  库仑/洛伦兹/强作用/弦张力/弱作用/截断、发射种类与核/反物质、SU(2) 格点 β/扫描数等。
  旧 **v1** 存档（12B 头 + n×20B，无参数块）仍可读，此时保留当前参数；
  界面"保存"弹框输入名称，写入 `~/saves/` 下的**新文件**（重名自动加 `-1/-2` 后缀），
  左侧"保存历史"列表持久化到 `~/saves/history.json`（重启后仍在，双击打开、右键重命名/移除）；
  存档日志与历史里的 `bytes` 取实际写出的字节数（v4 main：`148 + n×20`；v4 test：`148 + n×32`；v1：`12 + n×20`）；
  "导入"按钮可读任意 `.save`；
  命令行 `--save t` / `--loop-save t` / `--stdout` / `--load-from [file]`（缺省从 stdin，支持管道链）；
  `--no-window` 无窗口模式（不渲染/不碰 GL，由 16ms 定时器按墙钟直接推进物理再存档，不写保存历史）；
  `-h/--help/-?` 查看帮助

## 构建与运行

### Qt 桌面版（推荐）

依赖：Qt5（`libqt5widgets5` / `qtbase5-dev`）、CUDA Toolkit、NVIDIA GPU（计算能力 ≥ 3.5，建议 Ampere+）。

```bash
cd qt
./build.sh          # 自动探测 nvcc 与 GPU 架构; 可用 NVCC=... ARCH=sm_89 覆盖
./nbodyqt           # 或 ./nbodyqt --preset 3 --nebula 100000
```

常用命令行参数：`--bench N 秒数`（基准模式）、`--nophys`（冻结物理只测渲染）、
`--light-merge`（轻粒子也合并）、`--rho F`（粒子密度）、`--nebula N`（星云粒子数）、`--universe N`（宇宙粒子数，与星云独立）、`--png 路径`（自截屏）。

存档示例（二进制可管道串联）：

```bash
./nbodyqt --no-window --preset 3 --nebula 100000 --save 30        # 跑 30s 存档后退出 (~/saves/nbody.save)
./nbodyqt --no-window --load-from ~/saves/nbody.save --save 5     # 读档续跑 5s 再存
./nbodyqt --no-window --load-from a.save --stdout 2>/dev/null | \
  ./nbodyqt --no-window --load-from --save 1                      # 管道转换/验证
./nbodyqt --no-window --loop-save 10                              # 每 10s 自动存档到 ~/saves/
```

每次保存输出一行日志：`SAVE <路径> ok n=<天体数> days=<模拟天数> bytes=<字节>`（stderr）；
每次成功读档输出 `LOAD <来源> ok n=<天体数> days=<天数> params=restored|legacy-keep-current`。

**NBSV v4 存档布局（小端）**：
`"NBSV"` | `int32 ver=4` | `int32 days` | `int32 bodyStride` | `int32 metaSize=128` |
`PhysicsParams[128B]` | `n × bodyStride`：
- `PhysicsParams`（全部 4B 定长）：`float gravity, softening, timeScale, bound, rho, cloudMass, cloudDensity,
  pkE, pkB, pAlphaS, pSigma, pkW, prConf, prWeak, latticeBeta`；`int massSlider, preset, flags, cloudCount,
  nebulaN, universeN, particleN, fireSpecies, fireCount, fireRU, fireRD, fireRE, nucZ, nucN, nucQ,
  latticeSweeps, daysFrac (旧称 reserved)`；`flags` bit0..6 = 自动限速/轻粒子合并/多团/粒子模式/发射团/反物质/格点模式。
- **精确天数**：头部 `int32 days` 存最近整数天，`daysFrac` 存小数部分（微天，±500000 = ±0.5天）。
  读档 `exact = days + daysFrac*1e-6` 无损恢复小数（旧 v4 `daysFrac=0` 与 v1 仍按整数天）。
- main `bodyStride=20`：`(x,y,vx,vy,m)` float32；test `bodyStride=32`：含 3D/种类/色荷等。
- 读档校验 `bodyStride/metaSize`、参数合法性及天体长度，损坏/截断/未知版本直接拒绝；空天体存档仍写参数块
  （main 固定 148B）。`PhysicsParams` 在 `qt/sim.h` 定义，`sim::set_save_params()` / `loaded_params()` /
  `last_load_had_params()` 供应用层读写；main GUI 读档后由回调把值同步回滑块/复选/全局 P 与 `sim::set_rho/
  set_light_merge`，并抑制预设滑块的即时重建副作用（`g_restoringParams`）。test 版读档后同步粒子数 /
  库仑 / 强作用 / 弦张力 / 洛伦兹 / 弱作用滑块、发射种类与团参数、核放置（Z/N/Q/反物质）、格点 β /
  扫描数与显示开关，以及 `sim::set_particle_mode/set_particle_params`；旧 v1~v3 仍可读（保留当前参数）。

回归测试：`bash run_merge_tests.sh`（数值核对含质量/位置/速度/动量 + 端到端 + 旋转盘长期行为 +
存档物理参数元数据 v4/v1/损坏/小数天 + 轻合并开关区分断言 + ρ 网格容量切换 + 性能守恒断言；任何断言失败退出码非零）。
`run_merge_tests.sh` / `qt/build.sh` 均自动探测 nvcc/架构并支持 `NVCC=/path ARCH=sm_89` 覆盖；
`qt/build_test.sh` 检测源码含测试版特性，主分支运行会报错而不是伪造测试版二进制。

### 2026-12-19 审查修复（仅修真实缺陷，设计取舍保留并注明）

- **无窗口/ staging**：`--no-window` 不再依赖隐藏 QOpenGLWidget 的 `paintGL`，物理由主机定时器
  `GLView::advancePhysics()` 按墙钟推进（实测 `--save 1` 天数=1、状态演化）；staging 回退新增
  `sim::fetch_render_buffer()` 显式 D2H 交织，不再把主机指针传给写设备的 kernel；`paintGL` 在无窗口时直接返回。
- **预览轨迹**：`sim::preview()` / JS `preview()` 增加 eps 参数并传实际预设值（不再硬编码 0.03）；
  `g_treeValid` 在 `clear/add_bodies/remove_outside/load_state/merge` 后失效，暂停中加/删/读档后瞄准改用当前点集精确预览。
- **建树越界**：`k_make_link` 在写入 `nF/nC` 前检查 `baseL+nNodes` 容量，超限不写节点并置溢出标志；
  `bh_accel` 自动扩容节点数组（6N→9N 档，理论 D≤16 上界）并从头重建，扩容失败则降低树深重试；补测不再产生半成品内部节点。
- **轻合并网格**：实现 GPU 均匀网格（AABB/rmax 统计 → head/next 原子链 → 8 邻格 claim，10⁶ 桶上限回退），
  替换此前不可达的“虚构网格”说明与死 kernel；200k 轻粒子开关开 merge 6.3ms（原 O(N²) 不可用），
  质量守恒断言通过。轻合并关闭时的重天体分段路径仍为 O(nH²)（nH 通常很小）。
- **Web**：删除链接后 shader；FBO 重建清零；pointerId/pointercancel 校验；WebGL context lost/restored 处理；
  fetch 检查 HTTP 状态；预览 30ms 节流；移除缩放联动放大边界；Rust panic 改 `unreachable` trap；
  Rust `add_body` 去掉 0.01 质量钳制；修正 THETA2 注释（θ=1.0）；WASM 树分裂同象限多旧天体复用子节点
  （不再覆盖槽位产生孤儿）；`preview` 传 eps。
- **Qt 资源**：`releaseGL` 删除全部 program/VAO/VBO/FBO/texture/query；修正 `glGenQueries(4,&sFade.q)`
  写穿 `QSlot` 结构的问题；崩溃处理器仅用 async-signal-safe `write/_exit`；`--rho` 精确值不再被滑块量化覆盖；
  删除只写死变量 `g_fpsAccum/g_physAccum`。
- **测试/脚本/仓库**：`test_merge.cu` 逐体比较质量+坐标+速度并验动量；`test_light_merge.cu` 失守返回非零；
  `test_merge_perf.cu` 加数量/质量断言；移除 `gpu/` 过时 bench/结果/日志，基准改 `qt/nbody_bench.cu`；
  `render_matrix2.sh` 不再硬编码开发机路径。
- **保留的设计取舍**：BH θ=1 单极近似（公开误差）；墙钟步长非严格辛；
  Qt 星团/Web星团等默认值和 Rust 64 合并预算差异已如实文档化，未强行统一以免改变既有手感/性能。

### 2026-12-19 补充核查与修复（第二轮报告）

逐条基于当前源码核查，只修改确认成立的问题：
- **轻合并网格容量（报告疑越界）**：未复现/不存在。`static d_head/capHead` 中 `capHead` 是已分配
  元素容量；`capHead < cells` 才重分配、否则旧缓冲必 ≥ 新 `cells`，且分配在 `cudaMemsetAsync`/
  `k_grid_link`/`k_merge_claim_grid` 之前。为防回归，`test_light_merge.cu` 新增 ρ=0.05→100→0.05→100
  序列（cells 跨数量级增长→复用→同尺寸不重分配）并校验质量/数量（`compute-sanitizer` 可复跑）。
- **`test_light_merge.cu` 断言无区分力**：属实已修。现在除质量守恒外，断言开关关 `n==6000`、
  开关开 `n < 0.8*6000` 且最大单体 > 开关关的 5 倍；并加入上述 ρ 网格容量回归。
- **`sim.h` 残留测试声明**：当前 main 并未声明 `set_particle_mode/particle_mode`（仅 `PHYS_FLAG_PARTICLEMODE`
  元数据兼容位与一处注释提到该名）；已将注释明确为“test 分支标志，main 无此模式”，避免误判可调用。
- **天数小数截断**：属实已修。`sim_set_days(double)` + `loaded_days()`；v4 用 `daysFrac`（原 reserved，
  微天）存小数、头 `days` 保持最近整数天；旧 v4/v1 `daysFrac=0` 兼容；GUI 读档 `g_simDays=loaded_days()`
  保留小数；`test_save_params` 覆盖 2.375 与 1.8 往返及非法 daysFrac 拒绝。
- **`nbody_bench.cu` eps 不一致**：属实已修。`nebula` 用 0.06（预设3），`disk`/`heavy` 用默认 0.03
  （对齐 `--bench` 默认 Params.eps）；README 同步说明。
- **`render_matrix2.sh` 静默空结果**：属实已修。加 `set -euo pipefail`、`nbodyqt` 可执行检查、
  每次运行必须包含 `^BENCH` 否则非零退出，并确保锁 fd 退出清理。
- **README 引用已删除的 `gpu/build.sh`**：属实已修，改为当前仅 `run_merge_tests.sh`/`qt/build.sh` 自动探测。
- **Rust 9 条编译警告**：已清零（移除多余 `unsafe`、`RCNT` 下标写替代 `static_mut_refs` 迭代、
  删除 `accel_bh` 死赋值），根 `build.sh` 加 `-D warnings` 防回归；两套独立物理实现仍如实文档化，
  WASM 端有 `physics/test_wasm.mjs` 冒烟，不强行合并实现。

### 2026-12-20 安全审计修复（22 文件审查报告核实）

- **WASM 四叉树越界写（中危，属实）**：`make_child` 原先无容量检查，内部节点下降两处调用点
  （`insert_body`）可在 `TN == NODE_CAP` 时写越界到 `NCX/NYC`。现在 `make_child` 内统一检查
  `TN >= NODE_CAP`，返回哨兵并置 `TREE_OVERFLOW`；建树中止，`step` 自动回退精确 O(N²) 直和，
  不产生越界且物理结果正确；所有调用点处理哨兵。用临时 `NODE_CAP=16` 强触发树满路径验证
  （200 体步进无 NaN、质量 200 守恒）。
- **存档加载内存耗尽（中危，属实）**：`load_state` 不再先分配 `n×(20/32)B + n×5×4B`；改为
  **固定 16k 体分块两趟读取**（先流式校验全部天体数值，再流式上传 GPU），峰值主机内存
  O(CHUNK) 与 n 无关；恶意稀疏文件（0 质量空洞/NaN/Inf/负质量/超范围）在首块即被拒绝，
  不覆盖当前状态。测试新增零/负/NaN/Inf 质量与 Inf/NaN 坐标拒绝。
- **`--load-from` stdin 无限缓冲（中危，属实）**：不再把 stdin 累积进 `std::vector`；分块直写
  临时文件，并限制总量 `148 + max_bodies×20 + 64` 字节，超限/IO 错/无数据均报错退出。
- **Web 部署加固**：`index.html` 增加最小权限 CSP（`script-src 'self' 'wasm-unsafe-eval'`，
  禁止内联脚本/外部连接/object）；移除内联调试脚本与 `window.__dbg`；顶层/加载错误界面仅显示
  通用提示，详细信息只写控制台。`build.sh` 同时生成 `wasm/nbody.wasm.sha384`，`main.js` 用
  SubtleCrypto 校验 SHA-384 后才实例化 wasm（localhost/HTTPS 安全上下文）；公网部署仍建议 HTTPS
  与响应头固定该清单/资源。
- **CLI 数值解析**：`--nebula/--universe` 先 `strtod` 校验有限与范围再 `llround`（杜绝 `lround`
  整数溢出 UB）；`--add` 校验 `[0,1e8]` 并分块生成、受引擎剩余容量钳制，不再一次性大分配
  `bad_alloc`。
- **历史路径**：`history.json` 读入与双击打开均校验路径位于 `~/saves/` 且为 `.save`（含符号链接
  canonical 检查），篡改的任意路径被忽略/拒绝。
- **空档与原子保存**：`load_state` 空档重置 `g_heavyCount=0`；`do_save` 改为同目录临时文件
  `fflush/fclose` 成功后 `rename` 原子替换，失败清理临时文件且不写历史。
- **非漏洞附注**：`physics/test_wasm.mjs` preview 参数错位已修正为 9 参数
  `(x,y,vx,vy,m,dt,steps,g,eps)` 并断言真实 10 步输出 11 个点；信号处理器保留为调试定位用。

### Web 版

```bash
./build.sh                                # rustup + wasm32-unknown-unknown; 开启 -D warnings
node physics/test_wasm.mjs                # WASM 冒烟: 分裂/预览 eps/质量守恒/无 NaN
python3 -m http.server 8823 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8823/  (WASM 需 HTTP, 不能 file:// 直开)
```

### 三端实现差异与限制（如实记录）

- **参数/预设**：Qt 星团 120 个重天体、直和阈值 N≤6000、默认边界 200（星云 50）；
  Web 星团 50 个重天体、直和阈值 64、默认边界 30（星云 8，且缩放不再联动放大边界）。
- **物理简化**：Web 版固定 ρ=1、仅重天体合并且每步最多 64 次、无轻合并/自动限速/自适应树深/存档；
  Qt CUDA 版含上述全部。两者都是半隐式欧拉，但步长由墙钟帧驱动，**不是严格辛积分**
  （bt 固定步长才是辛；墙钟 dt/限速/子步取整会引入能量漂移，自动限速下更明显）。
- **Barnes-Hut 精度**：两端均 θ=1.0、单极近似、无四极矩；公开误差量级 θ=1 时 RMS 3.8%、
  max 49.5%（均匀盘基准）。这是性能/精度取舍，未改成高阶展开。
- **Web 交互**：拖动瞄准预览会全遍历 480 步，已做 30ms 节流并且只在拖动时计算；WebGL 上下文丢失
  进入暂停并提示，恢复后重建资源。
- **Rust 后端**：`collide()` 只处理重天体且带 64 次合并预算（与 Qt 全量网格合并不一致），
  不能期待同初值两前端逐体一致。

### 可复现基准

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -I qt qt/nbody_bench.cu qt/sim.cu -o qt/nbody_bench
qt/nbody_bench 3000000 200 nebula      # 3M 星云 200 帧: avg/late20 ms/帧
```
（`gpu/` 下旧独立管线基准与一次性 RTX 3050 日志已删除——它们测的是重构前内核，结果无法复现。）

## 架构

```
qt/sim.cu        CUDA 物理: 直和 (N≤6000) / GPU Barnes-Hut (Morton 排序 + CUB 基数排序建树,
                 节点容量守卫+自动扩容重建), 轻合并均匀网格 claim, 双精度累加器, 质量守恒
qt/main.cpp      Qt5 + OpenGL 3.3 渲染: CUDA-GL 互操作零拷贝, 实例化点精灵, ping-pong FBO 拖尾
qt/nbody_bench.cu 可复现长时物理基准 (与 Qt 帧流程一致, 无渲染)
physics/lib.rs   Rust no_std 物理引擎 → WASM (Web 版简化内核, 半隐式欧拉)
main.js          WebGL2 渲染 + 交互 (Web 版)
```

### 性能要点（Qt 版实测，RTX 3050，2026-12-19 第二轮优化后）

星云预设（全轻粒子、总质量 280、旋转气体盘）长时演化，物理+自动限速（不含渲染/上传），
每"帧"=1/60s 模拟时间、2 子步；avg=全程均值，late20%=最后 20% 帧均值（反映结构形成后期）：

| 粒子数 | 演化帧数 | avg ms/帧 | late20% ms/帧 | 等效 FPS |
|---|---|---|---|---|
| 1k | 1200 | 0.20 | 0.17 | 4989 |
| 10k | 1200 | 0.92 | 1.13 | 1082 |
| 50k | 900 | 1.77 | 3.10 | 565 |
| 100k | 600 | 2.12 | 2.40 | 472 |
| 200k | 400 | 3.46 | 3.79 | 288 |
| 500k | 300 | 7.52 | 8.24 | 133 |
| 1M | 200 | 13.69 | 14.66 | 73 |
| 2M | 100 | 26.84 | 27.48 | 37 |
| 3M | 200 | 41.16 | 43.31 | 24 |
| 5M | 40 | 70.25 | 67.29 | 14 |
| 10M | 20 | 142.57 | 140.39 | 7.0 |

相对最初基线（同样的长时帧数，10k~10M）：平均 1.9×~6.2× 提速；后期（late20%）最高 7.0×
（100k 16.85→2.40ms）。相对第一轮优化（a5e1771）：1M 1.76×、2M 1.86×、3M 1.95×、
5M 1.91×、10M 1.91×。瓶颈在物理侧（占 90%+）；纯渲染可达 560+ FPS。光晕四边形随粒子数
自动降档（quad 8→4）。

### 算法缺陷分析与 2026-12-19 优化

**发现并修复的正确性缺陷**

- `k_direct`（N ≤ 6000 直和）末块部分线程提前 `return` 后又进入 `__syncthreads()`，且共享
  tile 中退出线程负责的槽位从未填充 → 读到 NaN/残留，随机把整批天体清空（N 非 256 倍数时）。
  改为全体线程参与 barrier、仅用 `active` 控制读写。

**算力 / 带宽瓶颈（nsys 实测，100k / 1M 星云）**

- 优化前 100k：BH 建树占 kernel 时间 ~50%+（每层 9 个 kernel + 3 次全局扫描 + 每层 2 次 D2H
  同步，共 108 次 launch/步）；`k_bh_accel` 仅 ~14%。典型大 kernel（`k_scatter`、`k_starts`、
  `k_make_link`）在 1M 时已达 ~100–150 GB/s，接近 RTX 3050 带宽上限（~168 GB/s），属于
  O(N·D) 多趟显存流量受限；小 N 则受 launch/同步延迟限制。
- 合并流水每子步前后各调用一次 `merge()`；星云/宇宙等全轻粒子场景开关关闭时 `g_heavyCount<2`，
  改动前仍执行 7~10 个 kernel + D2H 同步（含 40B/体清零与整表拷贝），纯浪费。
- 合并写回、`remove_outside` 对每个天体一次全局 `atomicAdd` 竞争；已改为块内 CUB `BlockScan`
  前缀 + 每块一次原子预留。
- 长时演化后期性能悬崖：浅树（如 50k 用 depth=8）在结构形成后最深层 multi-leaf 聚集大量
  粒子，逐体精确两两求和使单帧退化 ~5×；提高最浅树深至 10 后消除。

**内核融合与访存优化（同一树深下保持结果一致，已用排序逐体比对验证 0 误差）**

- `pack_aos + morton + iota` → 单 kernel `k_pack_morton`；`gather + init0 + root + levInfo[0]`
  → 单 kernel `k_gather_init`（去掉每步一次 H2D 拷贝）。
- `k_flags_compact` 不再随机读 `starts`：用相邻 key 前缀相等判多体组，并把父节点号预写入
  `rank[i]`；`k_scatter` 退化为纯流式拷贝，去掉逐元素随机查表。删除 kernel 内调试 `printf`。
- `k_merge_writeback` / `k_remove_outside` 全局原子改块级前缀扫描；重天体数由设备端
  `k_count_heavy` 维护，`merge()` 在无重天体时 O(1) 跳过。
- `k_aggregate` 按层节点数动态网格；自适应树深改为 `10 起步，每 4× 粒子数 +1`（≤1M→10，
  ≤4M→11，≤16M→12，上限 16；`NBHDEPTH` 可覆盖）。

### 长时演化掉速定位：3M 前期 ~60ms/step → 后期 500+ms/step（2026-12-19 修复）

**复现与量化（星云 3M，RTX 3050，`/tmp/probe3m` 单帧=1/60s 模拟、按限速 1~2 子步）**

- 旧固定树深规则给 3M → `D=11`。前期（f=0~300）`~0.00082` 的 16bit 均匀网格单元、叶子很小：
  建树 26.5ms + 加速 8.5ms/step，整帧 77~84ms（约 40ms/step）。
- f=600（simT≈9.3s）：逃逸晕粒子把 AABB 从 `ext=1.74` 撑到 `25.5`（rootHalf 14），均匀网格
  单元同步放大 **33×**（`ext/2^11=0.0125`）；同时引力坍缩使中心出现致密核：
  3M 中 2.1M 体在 `r<1`、23.2 万体在 `r<0.5`（局部 0.01 邻域中位 400+ 颗）。最深 multi-leaf
  `leafMax=5998`，`Σk²=2.7e9`，加速段已涨到 15.1ms。
- f=1182（simT≈17.0s，首次触发探测慢帧）：`rootHalf=31`、`ext=56.4`（单元 0.0275，初始 33×），
  `leafMax=24,739`，`Σk²=1.27e10`，单步 build 32.5ms + accel 168ms，整帧 296→341ms。
- 继续演化到 simT≈22.4（`ext=77`，存档 `/tmp/late3m_d12.save`）时用旧 `D=11` 回放：
  `leafMax=40,819`、`Σk²=2.17e10`，`k_bh_accel` 单步 **2281ms**、整步 **2320ms**（较前期慢
  ~56×）——与用户观察到的后期 500+ms/step 及持续恶化一致。

**根因（三层叠加，不是带宽峰值而是算法复杂度失控）**

1. 根包围盒取全体粒子 AABB：少量被甩到 `±50` 边界的晕粒子把 `ext` 从 1.7 推到 56~100；
   16bit Morton 均匀网格在固定 D 下所有单元一起变粗（D=11 时单元=ext/2048）。
2. 引力不稳定性长时形成致密核（2M 体挤进 r<1），浅层最深处出现 2 万~4 万体/单元的 multi-leaf。
3. `k_bh_accel` 对 multi-leaf 用逐体精确两两循环 `O(Σk²)`，且无叶节点 MAC：不仅叶内体，
   附近到达该叶的体也会遍历全叶成员。`Σk²=2.17e10` 次 float4 读取+rsqrt/FMA，约 350GB
   缓存访问量；跨过缓存/并行阈值后单步从几十 ms 爆到 2.3s，建树仅 37ms，占比 <2%。
   旁证：抽样 8192 体检查 BH 精度，θ=1 下更深树 RMS 误差 2.0%~3.2%，与仓库既有 θ=1
   基准（均匀盘 3.80% RMS，max 49.5%）同量级——瓶颈确实来自性能悬崖而非精度设置。

**优化：按最深叶子规模自适应加深树（`qt/sim.cu`）**

- 新增 `k_leaf_max`：每步尾随扫描 `nC[0..hostNodes)`（每节点 8B），块内归约 max 后一次
  `atomicMax`；结果异步 D2H 到 pinned 内存。下一步建树 level-1 的既有 `cudaStreamSynchronize`
  顺带等待，无额外阻塞同步。
- 若上一步 `leafMax > 2048`，按 `ceil(log4(leafMax/2048))` 加深当前/后续树深（2D 四叉树每层
  叶子约 /4），上限 16（16bit/轴 Morton 用满）；`hostNodes >= maxNodes/2` 时不再加深防溢出。
  树深只增不减，跨过阈值才改变；建树循环在 level-1 同步后即可用新 D 继续本步更深层。
- 早/中期 `leafMax` 很小，树深维持基线；`NBHADAPT=0` 可关闭自适应，`NBHDEPTH=n` 固定深度
  （并自动关闭自适应）。`shutdown()` 释放 pinned/设备统计缓冲。

**结果**

| 场景 | 旧固定 D=11 | 自适应树深 |
|---|---|---|
| 3M 初始 60 帧均值 | 72.7ms/帧 | 72.9ms/帧（开销 <0.3%） |
| 3M 初始→2500 帧（simT 34.3s，约 4.1min） | 首次慢帧后持续数百 ms→逐步 >2s/step | 全程无任何帧 >150ms；L11→12@f400→13@f700→14@f1200；后期 2 子步帧 110~118ms（55~59ms/step，子步=1 时 59.5ms/帧） |
| 晚态 `ext=77` 存档单步 | 2320ms（`leafMax=40819`） | 1 步滞后后 D=14：49~51ms（约 **46×**） |

- 小/中规模无额外开销（配对实测 100k 600 帧 3.01 vs 2.94ms/帧；10k 1.13 vs 1.09ms/帧；
  1M 600 帧 26.45 vs 26.29ms/帧；2M 300 帧 51.26 vs 51.13ms/帧；10M 100 帧 266.8ms/帧）。
- 质量/正确性：`qt/run_merge_tests.sh` 全部通过；`nbodyqt --no-window --preset 3 --nebula
  3000000 --save 1` 正常（v4 存档 bytes=60,000,148 = 148+3M×20；旧版为 60,000,012）；自适应仅在
  `leafMax>2048` 时触发，常规场景树深不变。

### 各部分理论下界 vs 实际表现（3M 星云，RTX 3050，2026-12-19 第二轮）

理论峰值取 RTX 3050 6GB 显存带宽 **168 GB/s**（实测可达成 ~150GB/s：`k_pack_morton` 89%、
`k_integrate` 90%）。下表为 3M 星云初始 `D=11`、单物理步（2 子步/帧）的 nsys kernel 时间与
最小必要流量/工作量下界（流量下界 = 必需读写的全局字节 ÷168GB/s；随机访问按 32B sector 估）：

| 部分 | 关键 kernel | 每步必要流量/工作量（估） | 下界 ms | 实测 ms | 达成率 / 限制 |
|---|---|---|---|---|---|
| 包围盒 | `k_bbox` | 读 x,y 24MB | 0.143 | 0.185 | 77%，近带宽极限 |
| Morton/打包 | `k_pack_morton` | 读 36MB + 写 aos/keys/order 72MB =108MB | 0.643 | 0.718 | 89%，近带宽极限 |
| 基数排序 | CUB RadixSort | 4 sweep + histogram ≈200MB | 1.19 | 1.89 | 63%，CUB 固定 4 趟（D≤12 也需 4 趟；不冒自适应加深后序失效风险） |
| 重排 gather | `k_gather_init` | order 12MB + aos 随机 16B≈96MB + 写 sb/idx 60MB ≈168MB | 1.00 | 2.63 | 38%，随机 16B gather 延迟受限（改成 radix 携带 16B payload 会使排序流量 4 趟×20B 更慢） |
| 分组计数 | `k_count_groups` | 读 keys Σm·4B ≈120MB | 0.71 | 1.02 | 70%，warp ballot+popc 替代 CUB BlockScan |
| 层前哨扫描 | `k_block_off`×2/层 | 20 个小 launch（≤48KB scan） | launch 受限 | 0.25 | 已接近固定 launch 下界 |
| 单趟建层+压缩 | `k_build_level` | 读 keys/idx 8B + 写下一层 keys/idx/par 12B，≈20B×29M≈580MB | 3.45 | 4.16 | 83%，**已近带宽极限**；融合取代旧 4 趟 |
| 建节点/链接 | `k_make_link` | 写节点 24B×2.76M=66MB + 读 starts/par/idx/sb | ~1.0 | 1.35 | 75%，叶节点 sb 访问偏随机 |
| 自底向上聚合 | `k_aggregate` | 节点质量/质心读写 ≈50MB | 0.30 | 0.46 | 65% |
| 树遍历 | `k_bh_accel` | 55 节点/体=165M 次访问；输出 float2 随机写 96MB+order 12MB，逻辑节点数据 4.0GB（依赖 L1/L2 命中） | 纯输出 0.64 | 4.30 | 100% 数据依赖/分支发散 + 随机写延迟；去掉 1GB/步 local stack 后较旧版 6.33ms 降 32% |
| 自适应当前叶 | `k_leaf_max` | 扫节点 nC 22MB | 0.13 | ~0.2 | warp max 归约 + 满 grid |
| 积分 | `k_integrate` | x,y,vx,vy 读+写 32B + acc 8B=120MB | 0.714 | 0.795 | 90%，近带宽极限 |
| 自动限速(每帧) | `k_frame_stats`+`k_hist_speed_rel`+`k_grid_flow` | 两遍 4 数组扫描 ≈96MB | 0.57 | 0.73/帧 | 78%，单遍已 93%/94% 带宽；grid_flow 采样 131k 粒子 |
| 越界移除(每帧) | `k_remove_outside` | 读 5 数组 60MB + 写 5 数组 60MB=120MB | 0.714 | 0.80/帧 | 88%，近带宽极限 |
| 主机同步/launch 间隙 | — | 每步 10 层 stream sync + ~70 次 kernel launch | 延迟受限 | ~1.9/步 (~9%) | 下一阶段可做 persistent 建树/CUDA Graph；本轮保留逐层同步以支持自适应/防溢出 |

**结论**：建树/压缩（≈83-90% 带宽）、积分/限速/移除（≈80-94%）已接近 roofline；
仍显著高于理想下界的只有 **随机 gather（38%）**、**基数排序固定趟数（63%）** 与
**树遍历（缓存/发散受限）**；剩余 ~9% 为逐层主机同步/launch 间延迟。

### 本轮优化（a5e1771 → 当前，物理结果逐体一致）

1. **去 `k_unscatter` + 交错加速度直写**：加速度改 `float2 dA`（替换 `dAX/dAY` 与
   `dAXs/dAYs`），`k_bh_accel` 直接按 `orderS` 写原序 `float2`（8B 随机写只占 1 个 32B
   sector），删除独立 `k_unscatter` 与中间缓冲；`k_direct`/`k_integrate` 同步改为 float2。
   `k_bh_accel + unscatter`：3.11+5.38=8.49ms → **4.30ms/步**（含遍历本身优化）。
2. **建树流水线重构**：
   - 删除冗余 `k_flags_alive`：被压缩的活跃元素父节点必为内部节点（节点数实测不变），
     节点号直接 `baseL+g`、`k_make_link` 去掉 `gAlive/gRankL/boffB` 查表。
   - `k_starts + k_flags_compact + k_scatter` 融合为 `k_build_level`：一次读 keys(+邻域)/idx，
     双 `block_excl_bits`（warp ballot+popc，一次 `__syncthreads`，替代 CUB BlockScan）求
     组头/活跃前缀，块间用 `k_count_groups + k_block_off` 两趟；一趟写出 `starts` 并散射
     下一层 keys/idx/par。每层旧 6~7 个 kernel/4 趟读写 → 2 kernel/1~2 趟。
   - 删除 `keysA[0]` 拷贝、`parA[0]` 初始化（L=1 父节点固定 0）与未用缓冲
     （rank/rankL/rankL2/gAlive/gRank/boffB/d_nAlive 等）。
   - 建树单步关键路径：旧 flags_head+starts+flags_alive+flags_compact+scatter+make_link
     ≈17.3ms → 新 count+build+make+block_off ≈6.8ms。
3. **遍历栈与调度**：
   - 原 `int st[64]` 每线程 256B local stack：3M 每步 40 push+55 visit/体 ≈1GB 本地栈读写。
     改共享内存栈 `sst[32][SBLK]`（步长 256，无 bank 冲突，D11 max 深 17、D14/D16 28）+ 极
     少数 >32 层用 `ov[64]` 溢出回退（总深度上限 ≤48），正确性保持。
   - 子节点最高优先级直接下探（少一次 push/pop，访问顺序不变）；遍历 grid 取消 160 块上限
     （用满 n/256 块，随机写/读延迟隐藏更好）；`k_make_link` grid 限 512 块 grid-stride；
     `k_leaf_max` 改 warp max + 满 grid。
4. **未采用（实测负收益，均回退）**：
   - 单趟 decoupled lookback 替代 count+block_off：11k blocks 的 lookback 自旋/屏障使
     3M 20 帧 46.3→54.4ms（慢约 8ms/帧），回退两趟。
   - 32B AoS 节点结构（合并 nF/nC）：遍历 sector 减少但建树写合并变差，3M 40.7→44.7ms、1M 变慢，
     回退 SoA。

**第二轮结果**

| 指标 | 第一轮（a5e1771） | 本轮 | 提升 |
|---|---|---|---|
| 3M 20 帧起始均值 | 74.5 ms/帧 | 40.9 ms/帧 | 1.82× |
| 3M 2500 帧（simT 34.3s）采样均值 | 101.1 ms/帧 | 54.9 ms/帧 | 1.84× |
| 3M 2500 帧后期 10 采样均值 | 109.9 ms/帧（max117.8） | 57.9 ms/帧（max62.0） | 1.90× |
| 3M 长时单步 | ~55ms/step（早期~40ms/step） | 早期~21ms/step，后期~29ms/step | ~1.9× |
| 1M 600 帧 | 26.1 ms/帧 | 15.6 ms/帧 | 1.67× |
| 10M 20 帧 | 272.4 ms/帧 | 142.6 ms/帧 | 1.91× |

- 3M 2500 帧全程仍无 >150ms 帧；深度切换 L11→12@f400→13@f600→14@f1200。
- 正确性：100k 5 步优化前后逐体坐标/速度 `max abs diff = 0`（bit-identical）；
  `qt/run_merge_tests.sh` 全部通过；`qt/build.sh` + 3M 无窗口存档 `bytes=60,000,148`（v4）正常。

### 踩坑记录（摘自开发过程）

1. `preserveDrawingBuffer:true` + 大量加法混合实例会挂死 GPU 合成器 → 改 ping-pong FBO
2. 画布 `alpha:true` 的 premultiplied 合成使加法辉光变黑框 → `alpha:false`
3. 合并必须分两趟：链式吞并（A吞B、B吞C）若单趟处理会丢质量（实测 300→200）
4. `cudaMemset` 按字节填充对 int 数组是 0x01010101，`atomicCAS` 会失效 → 用 kernel 填充
5. 紧凑写回必须双缓冲：原地写会覆盖其它线程尚未读取的槽位
6. 冷旋转盘天然存在引力不稳定性（Jeans 碎裂），观察到的级联合并多数是真实物理
7. 长时演化 BH 掉速不能只靠固定树深：逃逸晕把 AABB 撑大 + 中心坍缩同时压缩网格分辨率，
   必须按实际最深叶子规模自适应加深（3M 案例 `leafMax` 从 10 → 4 万，旧 D=11 单步 2.3s；
   自适应 D14 回到 ~50ms）
8. CUDA 里动态下标的 `int st[64]` 会落到 local memory（每线程 256B）；3M 遍历每步
   40 push/55 visit/体 ≈1GB 本地栈访存，改共享内存栈（+极少数溢出回退）后遍历 -25%~-35%
9. 实测负收益要果断回退：11k blocks 上的 decoupled lookback 比两次 warp scan 慢（自旋/同步）；
   32B AoS 节点遍历 sector 更省但建树写合并损失更大（早/中规模变慢）

## 许可证

[MIT](LICENSE) © 2026 whc-wang