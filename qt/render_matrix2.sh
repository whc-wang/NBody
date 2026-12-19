#!/usr/bin/env bash
# 纯渲染对照 (物理冻结, 天体数/位置完全一致)。用法: render_matrix2.sh [N] [secs]
# 不再硬编码开发机路径: 默认切到脚本所在目录 (可用 QT_DIR 覆盖)
set -euo pipefail
QT_DIR=${QT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$QT_DIR" || { echo "error: QT_DIR not found: $QT_DIR" >&2; exit 1; }
[[ -x ./nbodyqt ]] || { echo "error: $QT_DIR/nbodyqt missing or not executable (run qt/build.sh)" >&2; exit 1; }
N=${1:-100000}; SECS=${2:-4}
LOG=/tmp/qt_render_$N.log

exec 9>/tmp/qt_matrix.lock; flock -n 9 || { echo "error: another render_matrix2 is running" >&2; exit 1; }
: > "$LOG"
run() {
  local tag="$1"; shift
  local out
  # pipefail + grep 无匹配会失败, 不再把缺失二进制/启动报错静默吞成空结果
  if ! out=$(timeout 120 stdbuf -o0 ./nbodyqt --bench "$N" "$SECS" --nophys "$@" 2>&1 |
             grep -E "^BENCH|^CUDA|^interop" | tail -2) || [[ "$out" != *BENCH* ]]; then
    echo "error: render matrix run '$tag' produced no BENCH output" >&2
    exit 1
  fi
  { printf '%-12s %s\n%s\n' "$tag" "$*" "$out"; } >> "$LOG"
}
trap 'exec 9>&-' EXIT
run "q8"         --quad 8
run "q5"         --quad 5
run "q3"         --quad 3
run "q2"         --quad 2
run "q20"        --quad 20
run "q8_nocull"  --quad 8 --nocull
run "q8_oldglow" --quad 8 --oldglow
run "q8_sprite"  --quad 8 --sprite
run "q8_staging" --quad 8 --staging
run "q8_r07"     --quad 8 --rscale 0.7
run "q8_r05"     --quad 8 --rscale 0.5
run "q5_r07"     --quad 5 --rscale 0.7
run "z6_cull"    --quad 8 --zoom 6
run "z6_nocull"  --quad 8 --zoom 6 --nocull
echo "DONE n=$N" >> "$LOG"
