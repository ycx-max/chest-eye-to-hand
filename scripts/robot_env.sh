#!/usr/bin/env bash
set -e
handeye_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
handeye_ros_setup="${HANDEYE_ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
handeye_vendor_setup="${HANDEYE_VENDOR_SETUP:-/opt/anyverse-robot/ros2/setup.bash}"
handeye_dds_setup="${HANDEYE_DDS_SETUP:-/usr/share/anyverse-robot-ros2/dds-client-env.sh}"
for handeye_setup in "$handeye_ros_setup" "$handeye_vendor_setup"; do
    if [[ ! -f "$handeye_setup" ]]; then
        echo "Missing installed ROS environment: $handeye_setup" >&2
        exit 2
    fi
    source "$handeye_setup"
done
if [[ -f "$handeye_dds_setup" ]]; then source "$handeye_dds_setup"; fi
handeye_python="${HANDEYE_PYTHON:-$handeye_project/.venv/bin/python}"
if [[ ! -x "$handeye_python" ]]; then handeye_python=/usr/bin/python3; fi
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export PYTHONPATH="$handeye_project/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$handeye_python" -m chest_handeye "$@"
