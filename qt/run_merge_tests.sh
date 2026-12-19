#!/usr/bin/env bash
# 碰撞合并回归测试: 数值正确性 + 端到端 + 性能
set -euo pipefail
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
OUT=${OUT:-/tmp/nbody_merge_tests}
mkdir -p "$OUT"

build() {
  echo "=== 编译 $1 ==="
  "$NVCC" -O2 -std=c++17 -arch=sm_86 "$1" sim.cu -o "$OUT/${1%.cu}"
}

build test_merge.cu
build test_merge_e2e.cu
build test_merge_perf.cu
build test_light_merge.cu
build test_save_params.cu

echo
echo "=== 数值正确性 (GPU vs CPU 参考解) ==="
"$OUT/test_merge"
echo
echo "=== 端到端 (经 step() 全流程) ==="
"$OUT/test_merge_e2e"
echo
echo "=== 轻粒子合并 (真实旋转盘) ==="
"$OUT/test_light_merge"
echo
echo "=== 存档物理参数元数据 (NBSV v4) ==="
"$OUT/test_save_params"
echo
echo "=== 性能 ==="
"$OUT/test_merge_perf"