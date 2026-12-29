#!/usr/bin/env bash
# 一键复现 ATMO 的四个 MuJoCo 行为 demo
set -e
cd "$(dirname "$0")"
PY="$HOME/项目/机器人/atmo_simv/bin/python"
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl}
mkdir -p out
echo "== demo ① 行驶中起飞 -> 飞行 -> 着陆 -> 行驶 =="
$PY demo_takeoff.py 2>/dev/null | tail -2
echo "== demo ② 动轮着陆（GE on/off） =="
$PY landing.py --ge both 2>/dev/null | grep summary
echo "== demo ③ 25° 斜坡着陆 =="
$PY demo_slope.py 2>/dev/null | tail -2
echo "== demo ⑤ split 模式：四臂分裂 + 协调上坡 =="
$PY demo_split.py 2>/dev/null | tail -2
$PY plot_compare.py >/dev/null 2>&1 || true
echo "OK -> out/*.png"
