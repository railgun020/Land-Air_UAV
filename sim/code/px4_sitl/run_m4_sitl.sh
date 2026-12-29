#!/usr/bin/env bash
# Explicit m4 SITL launcher: avoids make-target environment ambiguity.
set -euo pipefail
ROOT="/home/zy/学校/课设"
PX4="/home/zy/data/zy-data/PX4-Autopilot"
BUILD="$PX4/build/px4_sitl_default"
export DISPLAY="${GAZEBO_DISPLAY:-:99}"
unset LD_LIBRARY_PATH
export LIBGL_ALWAYS_SOFTWARE=1
export OGRE_RESOURCE_PATH=/usr/lib/x86_64-linux-gnu/OGRE-1.9.0
export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11
export GAZEBO_PLUGIN_PATH="$BUILD/build_gazebo-classic:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins"
export GAZEBO_MODEL_PATH="$ROOT/gazebo_sim/px4_models:$PX4/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models:/home/zy/.gazebo/models"
export PX4_SIM_MODEL=gazebo-classic_m4
export TMPDIR=/home/zy/data/zy-data/tmp
mkdir -p "$ROOT/gazebo_sim/out/m4_chase_frames"
rm -f "$ROOT/gazebo_sim/out/m4_chase_frames"/*.jpg
pkill -9 -x gzserver 2>/dev/null || true
pkill -9 -f "$BUILD/bin/px4" 2>/dev/null || true

cd "$BUILD/rootfs"
/usr/bin/gzserver --verbose "$PX4/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/empty.world" > "$ROOT/gazebo_sim/out/m4_gzserver.log" 2>&1 &
GZ=$!
for _ in $(seq 1 120); do
  if /usr/bin/gz model --verbose --spawn-file="$ROOT/gazebo_sim/px4_models/m4/m4.sdf" --model-name=m4 -x 1.01 -y 0.98 -z 0.83 > "$ROOT/gazebo_sim/out/m4_spawn.log" 2>&1; then
    break
  fi
  sleep 0.2
done
exec "$BUILD/bin/px4" -d "$BUILD/etc"
