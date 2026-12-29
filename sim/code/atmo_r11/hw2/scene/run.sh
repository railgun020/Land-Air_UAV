#!/bin/bash
set -eu
R=/home/zy/data/zy-data/学校/课设
D="$R/deliverables/r11/hw2/scene"
[[ $1 =~ ^[A-Za-z0-9_-]+$ ]]
mkdir "$D/$1"
cd "$D/$1"
shift
set -eu
R=/home/zy/data/zy-data/学校/课设
test "$(df -B1 --output=avail . | tail -1)" -ge 26843545600
export HOME="$PWD" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
export PYTHONPATH="$R:$R/atmo_repro/.venv/lib/python3.10/site-packages" MUJOCO_GL=egl LP_NUM_THREADS=1 MESA_SHADER_CACHE_DISABLE=true
PY="$R/deliverables/vlm/venv/bin/python"
ref="$R/deliverables/r11/hw2/physics/HW2.json"
test -s "$ref"
sha256sum "$ref" > physics.sha256
cp "$ref" snapshot.json
sha256sum "$R"/atmo_r11/hw2/{scene,physics}/*.py "$R"/atmo_r11/scene/{__init__,dev,fields}.py "$R/docs/forge/45-handoffs/R11-HW2.md" > run.sha256
printf '%q ' "$@" > args.txt
"$PY" -B -m atmo_r11.hw2.scene."$@" > results.txt 2> problems.txt
sha256sum -c physics.sha256 > frozen.txt
sha256sum -c run.sha256 >> frozen.txt
