#!/usr/bin/env bash
# Record one iris flight through MAVROS and plot the telemetry.
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/out"
mkdir -p "$OUT"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
source /opt/ros/humble/setup.bash
set -u
export GEOGRAPHICLIB_DATA="${GEOGRAPHICLIB_DATA:-/home/zy/data/zy-data/geographiclib}"
export PX4_LOG_CSV="${PX4_LOG_CSV:-$OUT/px4_flight.csv}"
LOG_DUR="${LOG_DUR:-45}" /usr/bin/python3 "$ROOT/px4_flight_logger.py" > "$OUT/logger.log" 2>&1 &
LPID=$!
sleep 2
bash "$ROOT/flight_test.sh"
wait "$LPID" || true
env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 /home/zy/项目/机器人/atmo_simv/bin/python "$ROOT/plot_flight.py" "$PX4_LOG_CSV" "$OUT/px4_flight_plot.png"
echo "wrote $PX4_LOG_CSV and $OUT/px4_flight_plot.png"
