#!/usr/bin/env bash
# 构建测试版二进制 nbodyqt-test (main 的"切换到测试版"按钮会 exec 它)
# 注意: 应在 test 分支上运行本脚本 (那里才有粒子物理等测试特性)
set -euo pipefail
cd "$(dirname "$0")"
OUT=nbodyqt-test SRCS="${SRCS:-sim.cu main.cpp}" ./build.sh
