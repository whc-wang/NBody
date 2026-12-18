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
  `--no-window` 无窗口模式（脚本化跑物理+存档）；`-h/--help/-?` 查看帮助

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
./nbodyqt --no-window --preset 3 --nebula 100000 --save 30        # 跑 30s 存档后退出
./nbodyqt --no-window --load-from nbody.save --save 5             # 读档续跑 5s 再存
./nbodyqt --no-window --load-from a.save --stdout 2>/dev/null | \
  ./nbodyqt --no-window --load-from --save 1                      # 管道转换/验证
./nbodyqt --no-window --loop-save 10                              # 每 10s 自动存档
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

### 性能要点（Qt 版实测，RTX 3050）

| 粒子数 | FPS | 物理+上传 |
|---|---|---|
| 50k | 201 | 4.6 ms |
| 100k | 164 | 5.7 ms |
| 200k | 110 | 8.7 ms |
| 500k | 86 | 11.0 ms |

瓶颈在物理侧（占 90%+）；纯渲染可达 560+ FPS。光晕四边形随粒子数自动降档（quad 8→4）。

### 踩坑记录（摘自开发过程）

1. `preserveDrawingBuffer:true` + 大量加法混合实例会挂死 GPU 合成器 → 改 ping-pong FBO
2. 画布 `alpha:true` 的 premultiplied 合成使加法辉光变黑框 → `alpha:false`
3. 合并必须分两趟：链式吞并（A吞B、B吞C）若单趟处理会丢质量（实测 300→200）
4. `cudaMemset` 按字节填充对 int 数组是 0x01010101，`atomicCAS` 会失效 → 用 kernel 填充
5. 紧凑写回必须双缓冲：原地写会覆盖其它线程尚未读取的槽位
6. 冷旋转盘天然存在引力不稳定性（Jeans 碎裂），观察到的级联合并多数是真实物理

## 许可证

[MIT](LICENSE) © 2026 whc-wang