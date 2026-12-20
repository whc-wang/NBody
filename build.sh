#!/usr/bin/env bash
# 构建: 把 Rust 物理引擎编译为 WASM (需要 rustc 且已安装 wasm32-unknown-unknown 目标)
set -e
cd "$(dirname "$0")"
mkdir -p wasm
# rustup 可能不在 PATH (如非交互 shell): 探测常见位置
RUSTUP=${RUSTUP:-$(command -v rustup || true)}
if [[ -z "$RUSTUP" && -x "$HOME/.cargo/bin/rustup" ]]; then RUSTUP="$HOME/.cargo/bin/rustup"; fi
if [[ -z "$RUSTUP" ]]; then echo 'error: rustup not found (set RUSTUP=/path/to/rustup)' >&2; exit 1; fi
"$RUSTUP" run stable rustc --edition 2021 --crate-type cdylib \
  --target wasm32-unknown-unknown \
  -C opt-level=3 -C panic=abort -C strip=debuginfo -D warnings \
  -o wasm/nbody.wasm physics/src/lib.rs
echo "OK: wasm/nbody.wasm ($(stat -c%s wasm/nbody.wasm) bytes)"