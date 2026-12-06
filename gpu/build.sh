#!/usr/bin/env bash
# 构建 CUDA 基准 (RTX 3050 = sm_86)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
NVCC=${NVCC:-/usr/local/cuda-13.2/bin/nvcc}
"$NVCC" -O3 -std=c++17 -arch=sm_86 -Xcompiler -fopenmp -lineinfo \
  -Xptxas -v bench.cu -o bench 2>&1 | grep -Ev "^$" | tail -40
echo "OK: $(ls -l bench | awk '{print $5}') bytes"
