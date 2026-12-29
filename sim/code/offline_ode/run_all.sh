#!/usr/bin/env bash
# 一键复现 ATMO 动轮着陆闭环仿真
set -e
cd "$(dirname "$0")"
mkdir -p out
python3 -u run_landing.py --ge on  2>&1 | tee out/log_ge.txt   | tail -3
python3 -u run_landing.py --ge off 2>&1 | tee out/log_noge.txt | tail -3
python3 -u plot_compare.py
echo "OK -> sim/out/{landing_ge,landing_noge,compare_ge}.png"
