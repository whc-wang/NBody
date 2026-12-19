#!/usr/bin/env bash
# 构建测试版二进制 nbodyqt-test (main 的"切换到测试版"按钮会 exec 它)
# 只应在 test 分支上运行 (main 分支没有粒子物理等测试特性, 会造出假测试版)
set -euo pipefail
cd "$(dirname "$0")"
if ! grep -q "g_particleMode" sim.cu 2>/dev/null && ! grep -q "set_particle_mode(bool" sim.h 2>/dev/null; then
  echo "error: 当前源码不含测试版特性 (请先 git checkout test; 或 NB_FORCE_TEST_BUILD=1 强制)" >&2
  [[ "${NB_FORCE_TEST_BUILD:-0}" == "1" ]] || exit 2
fi
OUT=nbodyqt-test SRCS="${SRCS:-sim.cu main.cpp}" ./build.sh
