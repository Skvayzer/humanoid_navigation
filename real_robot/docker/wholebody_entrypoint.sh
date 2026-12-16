#!/usr/bin/env bash
# validate | run <ros_executor args> | fake <ros_fake_robot args> | sim <sim_loop args> | shell
set -eo pipefail
source /opt/ros/foxy/setup.bash
source /opt/wb/messages/setup.bash
set -u
case "${1:-validate}" in
  validate)
    cd /opt/wb
    python3 -c "import numpy, scipy, skfmm, onnxruntime; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'onnxruntime', onnxruntime.__version__)"
    python3 -c "from unitree_hg.msg import LowCmd, LowState; print('unitree_hg LowCmd/LowState: ok')"
    python3 -m unittest discover -s /opt/wb/cat/tests -p 'test_wholebody.py' -v
    exec python3 -m unittest discover -s /opt/wb/tests -v ;;
  run)              # exit 75 = restart asked from the viewer (IDLE / DAMP / SHADOW only): same arguments, fresh process.
    shift            # docker stop's SIGTERM (and SIGINT) go on to the executor, which damps before it exits
    while true; do
      python3 -m g1_wholebody.ros_executor "$@" & child=$!
      trap 'kill -TERM "$child" 2>/dev/null; stopping=1' TERM; trap 'kill -INT "$child" 2>/dev/null; stopping=1' INT
      stopping=0; set +e        # a trapped signal ends `wait` early (status > 128): wait again until the child is gone
      while true; do wait "$child"; rc=$?; kill -0 "$child" 2>/dev/null || break; done
      set -e
      [[ "$rc" == 75 && "$stopping" == 0 ]] || exit "$rc"
      echo "executor restart (viewer): same arguments"
    done ;;
  fake) shift; exec python3 -m g1_wholebody.ros_fake_robot "$@" ;;
  sim) shift; exec python3 -m g1_wholebody.sim_loop "$@" ;;
  shell) shift; exec bash "$@" ;;
  *) echo "usage: validate | run ... | fake ... | sim ... | shell" >&2; exit 2 ;;
esac
