#!/bin/bash
set -eu
R=/home/zy/data/zy-data/学校/课设
[[ $1 =~ ^[A-Za-z0-9_-]+$ && $2 =~ ^[A-Za-z0-9_-]+$ ]]
root="$R/deliverables/r11/hw2/scene"
mkdir "$root/$2"
cd "$root/$2"
export HOME=$PWD XDG_CACHE_HOME=$PWD TMPDIR=$PWD
[[ $(df -B1 --output=avail . | tail -1) -ge 26843545600 ]]
p="$root/$1/single_test"
set -eu
R=/home/zy/data/zy-data/学校/课设
test "$(df -B1 --output=avail . | tail -1)" -ge 26843545600
export HOME="$PWD" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
export PYTHONPATH="$R:$R/atmo_repro/.venv/lib/python3.10/site-packages" MUJOCO_GL=egl LP_NUM_THREADS=1 MESA_SHADER_CACHE_DISABLE=true
PY="$R/deliverables/vlm/venv/bin/python"
"$PY" -B -m atmo_r11.hw2.scene.hud "$p"
ffmpeg -v error -nostdin -filter_complex_threads 1 -threads 1 -framerate 10 -i "$p/onboard/%05d.png" -threads 1 -framerate 10 -i "$p/external/%05d.png" -filter_complex_script hud.txt -threads 1 -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart scripted.mp4
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration -of json scripted.mp4 > probe.json
sha256sum scripted.mp4 > movie.sha256
sha256sum power.csv hud.txt "$p/frames.jsonl" "$p/steps.jsonl" "$p/../snapshot.json" > evidence.sha256
