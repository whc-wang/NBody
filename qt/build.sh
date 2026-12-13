#!/usr/bin/env bash
# Qt5 + CUDA 构建 (可移植: 自动探测 nvcc 与 GPU 架构)
set -euo pipefail
cd "$(dirname "$0")"

# nvcc: 优先环境变量, 其次 PATH, 再探测常见安装目录
if [[ -z "${NVCC:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then NVCC=$(command -v nvcc)
  else
    for d in /usr/local/cuda*/bin/nvcc; do [[ -x $d ]] && NVCC=$d && break; done
  fi
fi
[[ -n "${NVCC:-}" && -x "$NVCC" ]] || { echo 'error: nvcc not found (set NVCC=/path/to/nvcc)' >&2; exit 1; }

# GPU 架构: 用户指定 > nvidia-smi 探测 > 默认 sm_86 (Ampere)
if [[ -z "${ARCH:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CA=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
    [[ -n "$CA" ]] && ARCH=sm_${CA}
  fi
fi
ARCH=${ARCH:-sm_86}

QT=$(pkg-config --cflags --libs Qt5Widgets)
OUT=${OUT:-nbodyqt}                 # 输出名: 默认 nbodyqt; 测试版用 OUT=nbodyqt-test
SRCS=${SRCS:-"sim.cu main.cpp"}     # 源文件集: 可覆盖
echo "building: nvcc=$NVCC arch=$ARCH -> $OUT"
"$NVCC" -O3 -std=c++17 -arch="$ARCH" -Xcompiler -fPIC $QT $SRCS -o "$OUT" -lGL
echo "OK: $(stat -c%s "$OUT") bytes"