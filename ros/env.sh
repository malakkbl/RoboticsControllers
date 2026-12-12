# Source this in EVERY terminal that talks to the CC robot (the launch files use CycloneDDS, so everything must):
#     source ros/env.sh
# Do NOT also source a robot workspace here: the Pi half and the desktop half both contain a package called
# `articubot_one`, so each half gets its own terminal with only its own workspace sourced.
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export ROS_LOCALHOST_ONLY=0
