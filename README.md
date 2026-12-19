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
  3000000 --save 1` 正常（bytes=60,000,012 = 12+3M×20）；自适应仅在 `leafMax>2048` 时触发，
  常规场景树深不变。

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

## 许可证

[MIT](LICENSE) © 2026 whc-wang