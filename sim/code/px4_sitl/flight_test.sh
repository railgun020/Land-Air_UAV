#!/usr/bin/env bash
# Reproduce the official PX4 iris baseline: arm, AUTO.TAKEOFF, hover, AUTO.LAND.
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
source /opt/ros/humble/setup.bash
export GEOGRAPHICLIB_DATA="${GEOGRAPHICLIB_DATA:-/home/zy/data/zy-data/geographiclib}"

call() { echo "--- $*"; "$@"; }

call ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.TAKEOFF}"
sleep 1
call ros2 service call /mavros/cmd/arming mavros_msgs/srv/CommandBool "{value: true}"
sleep 10
echo "--- hover: /mavros/global_position/rel_alt"
ros2 topic echo /mavros/global_position/rel_alt --once
call ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.LAND}"
sleep 14
echo "--- final state"
ros2 topic echo /mavros/state --once
