#!/usr/bin/env bash
# 碰撞合并回归测试: 数值正确性 + 端到端 + 性能
set -euo pipefail
cd "$(dirname "$0")"
# nvcc/架构自动探测 (环境变量 NVCC/ARCH 可覆盖)
if [[ -z "${NVCC:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then NVCC=$(command -v nvcc)
  else
    for d in /usr/local/cuda*/bin/nvcc; do [[ -x $d ]] && NVCC=$d && break; done
  fi
fi
[[ -n "${NVCC:-}" && -x "$NVCC" ]] || { echo "error: nvcc not found (set NVCC=/path/to/nvcc)" >&2; exit 1; }
if [[ -z "${ARCH:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CA=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
    [[ -n "$CA" ]] && ARCH=sm_${CA}
  fi
fi
ARCH=${ARCH:-sm_86}
OUT=${OUT:-/tmp/nbody_merge_tests}
mkdir -p "$OUT"

build() {
  echo "=== 编译 $1 (nvcc=$NVCC arch=$ARCH) ==="
  "$NVCC" -O2 -std=c++17 -arch="$ARCH" "$1" sim.cu -o "$OUT/${1%.cu}"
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