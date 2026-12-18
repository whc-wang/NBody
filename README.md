# NBody · N 体引力沙盘

> **AI 生成声明**：本仓库的全部代码、文档与构建脚本均由 AI 生成（开发过程使用了多款
> Agent，故不标出具体 Agent）；本人（whc-wang）仅提出需求、描述期望行为并做验收测试。
> 代码未经本人手写，质量与正确性以随附测试与实测数据为准。

用鼠标"发射"质点的 N 体引力模拟器，同一物理内核的三个前端：

| 前端 | 技术栈 | 状态 |
|---|---|---|
| **Qt 桌面版** (`qt/`) | Qt5 + OpenGL 3.3 + CUDA（Barnes-Hut 四叉树全 GPU 建树） | 最完整，实测 100k 粒子 164 FPS（RTX 3050） |
| **Web 版** (根目录) | WebGL2 + Rust→WASM（CPU Barnes-Hut） | 星云 3000 粒子 ≈ 80 FPS |
| **CUDA 基准** (`gpu/`) | 独立 bench 程序 | 渲染/物理耗时对照 |

## 功能

- **发射质点**：右键/左键拖动瞄准（虚线为预测轨迹，拖得越远初速度越大）
- **批量星云**：Shift+左键按圆撒轻粒子（气体行为，绕团心缓旋）
- **星云 / 宇宙预设粒子数各自可调**：各有一个 1e3~引擎上限对数滑块（Qt 版），相互独立；
  上限按空闲显存自动估算（RTX 3050 6GB 实测 ≈1250 万），`--nebula` / `--universe` 支持 `5e6` 科学计数法写法
- **缩放视野**：0.001×~5000×（Qt 版），渲染半径按屏幕空间钳制
- **预设**：双星（稳定绕转）、八字三体（Chenciner–Montgomery 周期解）、星团（旋转盘）、星云（气体盘）、
  宇宙（均匀盘 + 位移场扰动 + 哈勃膨胀，膨胀中形成纤维/团块结构）
- **碰撞合并**：`dist < r_A+r_B` 判据，动量守恒合并；轻粒子默认不参与（气体行为），可开关
- **粒子密度 ρ**：碰撞与渲染半径 `r = k·∛(m/ρ)` 同式可调
- 引力常数 G、时间流速、拖尾长度、空间边界可调；自动限速防大位移穿透
- **存档/读档**：二进制 NBSV 格式（魔数+版本+天数+每体 x,y,vx,vy,m float32）；
  界面"保存"弹框输入名称，写入 `~/saves/` 下的**新文件**（重名自动加 `-1/-2` 后缀），
  左侧"保存历史"列表持久化到 `~/saves/history.json`（重启后仍在，双击打开、右键重命名/移除）；
  存档日志与历史里的 `bytes` 取实际写出的字节数（版本相关：v1 = 12 + n×20）；
  "导入"按钮可读任意 `.save`；
  命令行 `--save t` / `--loop-save t` / `--stdout` / `--load-from [file]`（缺省从 stdin，支持管道链）；
  `--no-window` 无窗口模式（脚本化跑物理+存档，不写入保存历史）；`-h/--help/-?` 查看帮助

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

每次保存输出一行日志：`SAVE <路径> ok n=<天体数> days=<模拟天数> bytes=<字节>`（stderr）。

回归测试：`bash run_merge_tests.sh`（16 项数值核对 + 端到端 + 旋转盘长期行为 + 性能）。

### Web 版

```bash
./build.sh                                # 需要 rustup + wasm32-unknown-unknown 目标
python3 -m http.server 8823 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8823/  (WASM 需 HTTP, 不能 file:// 直开)
```

## 架构

```
qt/sim.cu        CUDA 物理: 直和 (N≤6000) / GPU Barnes-Hut (Morton 排序 + CUB 基数排序建树)
                 碰撞合并两趟算法 (claim 建链 → 按根聚合), 双精度累加器, 质量严格守恒
qt/main.cpp      Qt5 + OpenGL 3.3 渲染: CUDA-GL 互操作零拷贝, 实例化点精灵, ping-pong FBO 拖尾
physics/lib.rs   Rust no_std 物理引擎 → WASM (Web 版内核, 半隐式欧拉辛积分)
main.js          WebGL2 渲染 + 交互 (Web 版)
gpu/bench.cu     独立 CUDA 基准
```

### 性能要点（Qt 版实测，RTX 3050，2026-12-19 优化后）

星云预设（全轻粒子、总质量 280、旋转气体盘）长时演化，物理+自动限速（不含渲染/上传），
每"帧"=1/60s 模拟时间、2 子步；avg=全程均值，late20%=最后 20% 帧均值（反映结构形成后期）：

| 粒子数 | 演化帧数 | avg ms/帧 | late20% ms/帧 | 等效 FPS |
|---|---|---|---|---|
| 1k | 1200 | 0.21 | 0.17 | 4769 |
| 10k | 1200 | 1.10 | 1.24 | 913 |
| 50k | 900 | 2.13 | 3.27 | 469 |
| 100k | 600 | 2.96 | 3.35 | 338 |
| 200k | 400 | 5.26 | 5.63 | 190 |
| 500k | 300 | 12.53 | 13.37 | 80 |
| 1M | 200 | 24.04 | 25.13 | 42 |
| 2M | 100 | 49.82 | 50.55 | 20 |
| 5M | 40 | 133.98 | 129.80 | 7.5 |
| 10M | 20 | 272.37 | 268.70 | 3.7 |

相对优化前基线（同样的长时帧数，10k~10M）：平均 1.2×~5.1× 提速；后期（late20%）最高 5.7×。
瓶颈在物理侧（占 90%+）；纯渲染可达 560+ FPS。光晕四边形随粒子数自动降档（quad 8→4）。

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

### 踩坑记录（摘自开发过程）

1. `preserveDrawingBuffer:true` + 大量加法混合实例会挂死 GPU 合成器 → 改 ping-pong FBO
2. 画布 `alpha:true` 的 premultiplied 合成使加法辉光变黑框 → `alpha:false`
3. 合并必须分两趟：链式吞并（A吞B、B吞C）若单趟处理会丢质量（实测 300→200）
4. `cudaMemset` 按字节填充对 int 数组是 0x01010101，`atomicCAS` 会失效 → 用 kernel 填充
5. 紧凑写回必须双缓冲：原地写会覆盖其它线程尚未读取的槽位
6. 冷旋转盘天然存在引力不稳定性（Jeans 碎裂），观察到的级联合并多数是真实物理

## 许可证

[MIT](LICENSE) © 2026 whc-wang