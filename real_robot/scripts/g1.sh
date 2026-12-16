#!/usr/bin/env bash
# One entry point for the whole-body pipeline on the G1 (run on the Jetson, from the repo checkout).
#
#   g1.sh build [slam|wholebody|demo|foxglove|all]   images (robot needs internet: README "Rebuilding")
#   g1.sh load <archive.tar.gz>               slam + wholebody images built on the laptop (laptop.sh build-robot); the
#                                             viewer and demo images are built on the robot: g1.sh build foxglove | demo
#   g1.sh validate                            offline tests of this checkout's code inside the executor image (no network)
#   g1.sh planner-engines                     TensorRT engines of planner v1 (once per Jetson; needed by wb ... --plan)
#   g1.sh slam odom | mapping <name> | localize <name>      SLAM container g1-rr-slam (detached)
#   g1.sh slam stop                           stop SLAM (mapping: waits for the map to be written)
#   g1.sh wb shadow <executor args>           policy on live data, motors untouched
#   g1.sh wb active <executor args>           policy may drive the motors (gantry checklist!)
#   g1.sh wb stop                             stop the executor (it damps for 0.5 s first if active)
#   g1.sh wb restart [--reanchor]             same arguments, fresh process; only in IDLE / DAMP / SHADOW. The scene keeps the
#                                             anchor of this SLAM session (--reanchor: at the robot again). Also the viewer's
#                                             'Restart executor' button (exit 75 -> the container's entrypoint starts it again)
#   g1.sh op <stand|balance|go|stop|damp|reset|shadow|idle>   operator command to the executor
#   g1.sh up [--geofence XMIN XMAX YMIN YMAX] [--map NAME] [--motors] [executor args]   whole stack once, then the remote
#                                             (stops livox.service first: our SLAM image runs its own LiDAR driver; runs jetson_clocks;
#                                             --motors: also the full-rate motor log, ~0.9 core of Python)
#                                             (--map: localize in NAME, real obstacles = its static ESDF + last 0.5 s of lidar)
#   g1.sh static-esdf <map> [--extent XMIN XMAX YMIN YMAX]   static ESDF of a saved map (once per map, and again when the
#                                             obstacle height band changes: the file records it and a stale one is refused)
#   g1.sh down                                stop all of it
#   g1.sh demo [start|stop] [--fps 10]        AR camera video + bag of what the robot sees, one take per walk
#   g1.sh viz [start|stop]                    Foxglove bridge (foxglove_bridge behind domain_bridge, ws://localhost:8765 through
#                                             an SSH tunnel); the viewer may write only /g1_wb/{operator,scene,obstacle_mode,
#                                             goal_pose,speed,obstacles,click_point,obstacle_pose} and /initialpose. G1_VIZ=rosbridge:
#                                             the old bridge on 9090. Viewer: real_robot/lichtblick/run.sh on the laptop
#   g1.sh record-motors [start|stop]          full-rate /lowstate + /lowcmd log (read-only)
#   g1.sh status | logs [slam|wb]             status also checks the Wi-Fi link of the viewer (band, signal, bridge drops)
# executor args (python -m g1_wholebody.ros_executor --help for all):
#   --scene NAME (--anchor X Y YAW | --anchor-at-robot) [--geofence XMIN XMAX YMIN YMAX]   (optional: DAMP outside it)
#   --policy NAME          a folder of cat/wholebody: robust_delay_v1_u150 (default), stationary_hands_*, dynamic_V7r_u400, ...
#   --speed M_S            operator-speed policies (V7, V7r): 0.1-0.6, also from the viewer's slider
#   --plan                 plan-tracking policies (combo_fix_seed0_u150): planner v1 in the loop on the GPU (/g1_wb/plan)
#   --obstacles virtual|real|both   [--static-map FILE] [--rope-radius 0.5] [--self-filter both|mesh|capsules]
#   --upper-filter avg4    waist/arm command filter (default: ros_executor ROBOT_FILTERS, else the contract's; avg4: 12.5 Hz)
#   --leg-filter avg2      leg command filter (default: ROBOT_FILTERS, combo_fix = avg2; none = as trained)
#   --max-tilt-deg 25      fall watchdog   --pitch-bias-deg 0   lean-forward workaround   --no-mount-autocal
#   --pose-latency 0.01    --mount unitree_urdf|robot_xml
# Everything on disk stays in $G1_WORKSPACE (default: the directory that contains this checkout).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace="${G1_WORKSPACE:-$(dirname "$repo")}"
runtime="$workspace/runtime"
slam_image=g1-rr-slam:latest; wb_image=g1-rr-wholebody:latest
slam_name=g1-rr-slam; wb_name=g1-rr-wholebody
dds="$repo/config/cyclonedds.xml"
mkdir -p "$runtime/slam/maps" "$runtime/slam/logs" "$runtime/wholebody/logs" "$runtime/wholebody/scenes"
# every check below goes through sudo docker; a failed password prompt would read as "container not running"
sudo -n true 2>/dev/null || sudo -v || { echo "g1.sh needs sudo for docker: run it from a terminal (ssh -t)" >&2; exit 4; }

exists() { sudo docker container inspect "$1" >/dev/null 2>&1; }
running() { [[ "$(sudo docker container inspect --format '{{.State.Running}}' "$1" 2>/dev/null)" == true ]]; }
owned() {
  [[ "$(sudo docker container inspect --format '{{index .Config.Labels "com.g1-real-robot.role"}}' "$1")" == "$2" ]] \
    || { echo "refusing to touch $1: not a real_robot $2 container" >&2; exit 3; }
}
clear_stopped() { if exists "$1" && ! running "$1"; then owned "$1" "$2"; sudo docker logs "$1" > "$runtime/$3/logs/$1_previous.log" 2>&1 || true; sudo docker rm "$1" >/dev/null; fi; }
common=(--network host --restart no --user "$(id -u):$(id -g)" --read-only --cap-drop ALL
        --security-opt no-new-privileges:true --tmpfs /tmp:rw,nosuid,nodev,size=256m
        --mount "type=bind,src=$dds,dst=/opt/cyclonedds.xml,readonly=true"
        -e CYCLONEDDS_URI=/opt/cyclonedds.xml -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
        --log-opt max-size=20m --log-opt max-file=3)
# The executor's code comes from this checkout, not from the image (no rebuild for a code change). Everything that runs
# that code takes the same mounts: wb, static-esdf and validate (they used to run whatever the image was built with).
wb_code=(--mount "type=bind,src=$repo/real_robot/wholebody/g1_wholebody,dst=/opt/wb/g1_wholebody,readonly=true"
         --mount "type=bind,src=$repo/cat/wholebody,dst=/opt/wb/cat/wholebody,readonly=true")
for f in state_core perception_core wholebody_core wholebody_fields wholebody_sim plan_tracker flow_plan trt_nets; do
  wb_code+=(--mount "type=bind,src=$repo/cat/$f.py,dst=/opt/wb/cat/$f.py,readonly=true"); done
# The executor image is ros:foxy (no CUDA). With --plan it gets the Jetson's own TensorRT 8.5 / CUDA 11.4 / cuDNN 8 and the
# TensorRT Python bindings (host python3.8 = the image's), read-only: the nvidia runtime's l4t.csv mounts only the driver.
# /dev/nvmap and the GPU nodes are root:video, so the container user needs the video group. LD_LIBRARY_PATH keeps the image's
# /usr/local/lib first (Unitree's libddsc; ROS's own Cyclone rejects cyclonedds.xml's <Interfaces>).
gpu=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all --group-add "$(getent group video | cut -d: -f3)"
     --mount "type=bind,src=/usr/local/cuda-11.4,dst=/usr/local/cuda-11.4,readonly=true"
     --mount "type=bind,src=/usr/lib/python3.8/dist-packages/tensorrt,dst=/usr/lib/python3/dist-packages/tensorrt,readonly=true"
     -e LD_LIBRARY_PATH=/usr/local/lib:/opt/hostlib:/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu/tegra:/opt/ros/foxy/lib/aarch64-linux-gnu:/opt/ros/foxy/lib)
for f in /usr/lib/aarch64-linux-gnu/lib{nvinfer,nvinfer_plugin,nvonnxparser,nvparsers}.so.8 /usr/lib/aarch64-linux-gnu/libcudnn*.so.8; do
  [[ -e "$f" ]] && gpu+=(--mount "type=bind,src=$(readlink -f "$f"),dst=/opt/hostlib/$(basename "$f"),readonly=true"); done
wb_mode() {      # the executor's mode from /g1_wb/status (empty if it does not answer within 3 s)
  running "$wb_name" || return 0
  sudo docker exec "$wb_name" bash -c "source /opt/ros/foxy/setup.bash && source /opt/wb/messages/setup.bash && timeout 3 ros2 topic echo --full-length /g1_wb/status" 2>/dev/null \
    | sed -n 's/^data: //p' | head -1 | grep -oE '"mode": "[A-Z_]+"' | grep -oE '[A-Z_]+"$' | tr -d '"' || true
}
wifi_check() {   # the viewer's link (16 Dec: 2.4 GHz gave ~0.4 MB/s for ~1.2 MB/s of viewer data -> growing lag)
  local dev="${G1_WIFI_DEV:-wlan0}" link ssid freq sig rate full warn=
  link="$(iw dev "$dev" link 2>/dev/null || true)"
  grep -q '^Connected' <<<"$link" || { echo "Wi-Fi: $dev not connected (viewer only over the wire)"; return 0; }
  ssid=$(sed -n 's/^[[:space:]]*SSID: //p' <<<"$link"); freq=$(sed -n 's/^[[:space:]]*freq: \([0-9]*\).*/\1/p' <<<"$link")
  sig=$(sed -n 's/^[[:space:]]*signal: \(-\{0,1\}[0-9]*\).*/\1/p' <<<"$link"); rate=$(sed -n 's/^[[:space:]]*tx bitrate: \([0-9.]*\).*/\1/p' <<<"$link")
  [[ -n "$freq" && "$freq" -lt 3000 ]] && warn+=" 2.4 GHz band (shared and slow: the viewer may lag; prefer the 5 GHz network);"
  [[ -n "$sig" && "$sig" -lt -70 ]] && warn+=" weak signal;"
  if running g1-rr-foxglove; then
    full=$(sudo docker logs --since 2m g1-rr-foxglove 2>&1 | grep -c 'outbox for client .* full' || true)
    [[ "${full:-0}" -gt 0 ]] && warn+=" the viewer bridge dropped messages ${full}x in 2 min (link too slow for the viewer);"
  fi
  echo "Wi-Fi: $ssid, ${freq} MHz, signal ${sig} dBm, tx ${rate} Mbit/s${warn:+  WARNING:$warn}"
}
need_image() { sudo docker image inspect "$1" >/dev/null 2>&1 || { echo "no $1 image: $2" >&2; exit 3; }; }

dockerfile() {   # BuildKit: as is; legacy builder (robot's Docker 24 without buildx): cache mounts stripped
  if sudo docker buildx version >/dev/null 2>&1; then echo "$1"; return; fi
  local legacy="$repo/real_robot/docker/.legacy"; mkdir -p "$legacy"
  sed 's#--mount=type=cache,target=/ccache ##' "$1" > "$legacy/$(basename "$1")"; echo "$legacy/$(basename "$1")"
}

case "${1:-status}" in
  build)
    what="${2:-all}"
    bash "$repo/scripts/fetch_runtime.sh"
    if [[ "$what" == slam || "$what" == all ]]; then
      sudo docker build --platform linux/arm64 -f "$(dockerfile "$repo/real_robot/docker/slam.Dockerfile")" --target runtime -t "$slam_image" "$repo"; fi
    if [[ "$what" == wholebody || "$what" == all ]]; then
      sudo docker build --platform linux/arm64 -f "$(dockerfile "$repo/real_robot/docker/wholebody.Dockerfile")" --target runtime -t "$wb_image" "$repo"; fi
    if [[ "$what" == demo || "$what" == all ]]; then
      sudo docker build --platform linux/arm64 -f "$(dockerfile "$repo/real_robot/docker/demo.Dockerfile")" --target runtime -t g1-rr-demo:latest "$repo"; fi
    if [[ "$what" == foxglove || "$what" == all ]]; then
      sudo docker build --platform linux/arm64 -f "$repo/real_robot/docker/foxglove.Dockerfile" -t g1-rr-foxglove:latest "$repo/real_robot/docker"; fi ;;
  load)             # images built on the laptop (laptop.sh build-robot): no robot internet, no compile here
    archive="${2:?archive from laptop.sh build-robot}"
    [[ "$(uname -m)" == aarch64 ]] || { echo "load is for the robot (arm64)" >&2; exit 2; }
    sudo docker load -i "$archive"
    for i in "$slam_image" "$wb_image"; do sudo docker image inspect "$i" --format "$i: {{.Architecture}} {{.Created}}"; done ;;
  planner-engines)  # TensorRT engines of planner v1 for this Jetson (once per TensorRT version), from cat/wholebody/planner_v1
    out="${G1_PLANNER_ENGINES:-$runtime/wholebody/planner_engines}"; mkdir -p "$out"
    trtexec=/usr/src/tensorrt/bin/trtexec; [[ -x "$trtexec" ]] || { echo "no $trtexec (JetPack TensorRT)" >&2; exit 3; }
    for n in scene vel; do
      "$trtexec" --onnx="$repo/cat/wholebody/planner_v1/$n.onnx" --saveEngine="$out/${n}_fp16.engine" --fp16 > "$out/$n.log" 2>&1 \
        || { tail -5 "$out/$n.log"; exit 1; }
      grep -E "GPU Compute Time: min" "$out/$n.log" | head -1; done
    echo "engines in $out" ;;
  validate)
    sudo docker run --rm --network none --read-only --cap-drop ALL --tmpfs /tmp:rw,size=256m "${wb_code[@]}" \
      --mount "type=bind,src=$repo/real_robot/wholebody/tests,dst=/opt/wb/tests,readonly=true" \
      --mount "type=bind,src=$repo/cat/tests,dst=/opt/wb/cat/tests,readonly=true" "$wb_image" validate ;;
  slam)
    sub="${2:-}"
    if [[ "$sub" == stop ]]; then
      exists "$slam_name" || { echo "SLAM not running"; exit 0; }
      owned "$slam_name" slam
      sudo docker stop --time 90 "$slam_name" >/dev/null       # SIGTERM -> map_builder saves (can take a while)
      sudo docker logs "$slam_name" > "$runtime/slam/logs/last_container.log" 2>&1 || true
      sudo docker rm "$slam_name" >/dev/null
      echo "SLAM stopped. Maps: $runtime/slam/maps  Logs: $runtime/slam/logs"; exit 0
    fi
    [[ "$sub" =~ ^(odom|mapping|localize)$ ]] || { echo "usage: g1.sh slam odom | mapping <name> | localize <name> | stop" >&2; exit 2; }
    if exists g1-cat-bridge && [[ "$(sudo docker inspect --format '{{index .Config.Cmd 0}}' g1-cat-bridge 2>/dev/null)" == run ]]; then
      echo "the CAT preview's stationary pose (g1-cat-bridge run) is publishing map->body: stop it first" >&2; exit 3; fi
    clear_stopped "$slam_name" slam slam
    exists "$slam_name" && { echo "SLAM already running ($(sudo docker inspect --format '{{.Args}}' $slam_name))" >&2; exit 3; }
    echo "Keep the robot STILL on the start mark until the floor anchor / NDT is ready."
    sudo docker run --detach --name "$slam_name" "${common[@]}" --cpus "${G1_SLAM_CPUS:-3}" --memory 4g \
      --mount "type=bind,src=$runtime/slam/maps,dst=/data/maps" --mount "type=bind,src=$runtime/slam/logs,dst=/data/logs" \
      --mount "type=bind,src=$repo/real_robot/config,dst=/opt/real_robot/config,readonly=true" \
      --mount "type=bind,src=$repo/real_robot/slam,dst=/opt/real_robot/slam,readonly=true" \
      --stop-signal SIGINT "$slam_image" "$sub" ${3:+"$3"} >/dev/null
    for _ in $(seq 1 90); do
      if sudo docker logs "$slam_name" 2>&1 | grep -qE '^(ODOM|MAPPING|LOCALIZE)'; then sudo docker logs "$slam_name" 2>&1 | tail -3; exit 0; fi
      running "$slam_name" || { sudo docker logs "$slam_name" 2>&1 | tail -20; echo "SLAM failed; logs: $runtime/slam/logs" >&2; exit 4; }
      sleep 1
    done
    echo "SLAM not ready after 90 s; see $runtime/slam/logs" >&2; exit 4 ;;
  wb)
    sub="${2:-}"; shift 2 || true
    if [[ "$sub" == stop ]]; then
      exists "$wb_name" || { echo "executor not running"; exit 0; }
      owned "$wb_name" wholebody
      sudo docker stop --time 10 "$wb_name" >/dev/null; sudo docker logs "$wb_name" > "$runtime/wholebody/logs/last_container.log" 2>&1 || true
      sudo docker rm "$wb_name" >/dev/null; echo "executor stopped; logs in $runtime/wholebody/logs"; exit 0
    fi
    if [[ "$sub" == restart ]]; then
      running "$wb_name" || { echo "executor not running" >&2; exit 3; }
      owned "$wb_name" wholebody
      mode="$(wb_mode)"
      [[ "$mode" =~ ^(IDLE|DAMP|SHADOW)$ ]] || { echo "refusing to restart in mode '${mode:-no status}': DAMP (L2+B) or IDLE first" >&2; exit 3; }
      mapfile -t prev < <(sudo docker inspect --format '{{json .Args}}' "$wb_name" | python3 -c 'import json, sys; [print(a) for a in json.load(sys.stdin)]')
      args=(); kind=shadow; i=1             # prev[0] = run; drop what wb adds itself (--active, --start X, --log-dir X)
      while (( i < ${#prev[@]} )); do
        case "${prev[$i]}" in --active) kind=active; i=$((i + 1)) ;; --start|--log-dir) i=$((i + 2)) ;; --reanchor) i=$((i + 1)) ;;
          *) args+=("${prev[$i]}"); i=$((i + 1)) ;; esac; done
      echo "restart in $mode: wb $kind ${args[*]} $*"
      "$0" wb stop
      if [[ "$kind" == active ]]; then echo ACTIVE | "$0" wb active "${args[@]}" "$@"; else "$0" wb shadow "${args[@]}" "$@"; fi
      exit $?
    fi
    [[ "$sub" == shadow || "$sub" == active ]] || { echo "usage: g1.sh wb shadow|active <executor args> | restart [--reanchor] | stop" >&2; exit 2; }
    running "$slam_name" || { echo "start SLAM first (g1.sh slam odom | localize <map>)" >&2; exit 3; }
    clear_stopped "$wb_name" wholebody wholebody
    exists "$wb_name" && { echo "executor already running" >&2; exit 3; }
    extra=(--start shadow)
    if [[ "$sub" == active ]]; then
      echo "ACTIVE: the policy may drive all 29 joints. Robot on the gantry, E-stop in hand, area clear."
      read -r -p "Type ACTIVE to continue: " answer; [[ "$answer" == ACTIVE ]] || { echo aborted; exit 1; }
      extra=(--active --start idle)
    fi
    plan=()   # --plan (plan-tracking policies): planner v1 on the GPU = NVIDIA runtime (TensorRT, CUDA) + the engines built here
    if printf '%s\n' "$@" | grep -qx -- '--plan'; then
      engines="${G1_PLANNER_ENGINES:-$runtime/wholebody/planner_engines}"
      [[ -f "$engines/scene_fp16.engine" && -f "$engines/vel_fp16.engine" ]] || {
        echo "no planner engines in $engines: g1.sh planner-engines" >&2; exit 3; }
      plan=(--mount "type=bind,src=$engines,dst=/data/planner_engines,readonly=true" -e G1_PLANNER_ENGINES=/data/planner_engines
            "${gpu[@]}")
    fi
    # real-time control loop (the executor puts its loop thread in SCHED_FIFO): the kernel has RT group scheduling, so
    # the container needs an RT budget (per CPU, per 1 s), and its parent cgroup "docker" has none after a reboot (0)
    rt=(--ulimit rtprio=50 --ulimit nice=30)          # unprivileged user in the container: FIFO up to 50, nice down to -10
    parent=/sys/fs/cgroup/cpu,cpuacct/docker/cpu.rt_runtime_us
    if [[ "${G1_WB_RT:-1}" == 1 && -f "$parent" ]]; then
      (( $(cat "$parent") >= 900000 )) || echo 900000 | /usr/bin/sudo -n tee "$parent" >/dev/null 2>&1 || true
      if (( $(cat "$parent") >= 900000 )); then rt+=(--cpu-rt-runtime 800000)
      else echo "WARNING: no RT budget for docker ($parent = $(cat "$parent")): the loop falls back to nice -10" >&2; fi
    fi
    sudo docker run --detach --name "$wb_name" "${common[@]}" "${plan[@]}" "${rt[@]}" --cpus "${G1_WB_CPUS:-6}" ${G1_WB_CPUSET:+--cpuset-cpus "$G1_WB_CPUSET"} \
      --memory 3g --shm-size 512m --mount "type=bind,src=$runtime/wholebody/logs,dst=/data/logs" \
      --mount "type=bind,src=$runtime/wholebody/scenes,dst=/data/scenes,readonly=true" -e G1_SCENES_DIR=/data/scenes \
      --mount "type=bind,src=$runtime/slam/maps,dst=/data/maps,readonly=true" "${wb_code[@]}" \
      --mount "type=bind,src=$repo/real_robot/docker/wholebody_entrypoint.sh,dst=/opt/wb/entrypoint.sh,readonly=true" \
      -e G1_SLAM_SESSION="$(sudo docker inspect --format '{{.State.StartedAt}}' "$slam_name")" \
      "$wb_image" run "$@" "${extra[@]}" --log-dir /data/logs >/dev/null
    sleep 3; sudo docker logs "$wb_name" 2>&1 | tail -5 ;;
  viz)              # Foxglove bridge, writable only for /g1_wb/{operator,scene,obstacle_mode,goal_pose,speed,obstacles,click_point}
    fg=g1-rr-foxglove
    if [[ "${G1_VIZ:-foxglove}" == foxglove ]]; then   # foxglove_bridge (C++, raw CDR): Foxglove "Foxglove WebSocket" ws://localhost:8765
      if [[ "${2:-start}" == stop ]]; then
        exists "$fg" && { sudo docker stop --time 3 "$fg" >/dev/null; sudo docker rm "$fg" >/dev/null; }
        exists g1-rr-rosbridge && { sudo docker stop --time 3 g1-rr-rosbridge >/dev/null; sudo docker rm g1-rr-rosbridge >/dev/null; }
        echo "viewer bridge stopped"; exit 0
      fi
      need_image g1-rr-foxglove:latest "g1.sh build foxglove (needs internet), or G1_VIZ=rosbridge g1.sh viz"
      exists "$fg" && ! running "$fg" && sudo docker rm "$fg" >/dev/null
      if ! exists "$fg"; then
        sudo docker run --detach --name "$fg" "${common[@]}" --cpus 1.5 --memory 768m --tmpfs /tmp:rw,nosuid,nodev,size=64m \
          --mount "type=bind,src=$repo/real_robot/config/foxglove_bridge.yaml,dst=/opt/foxglove_bridge.yaml,readonly=true" \
          --mount "type=bind,src=$repo/real_robot/config/viz_domain_bridge.yaml,dst=/opt/viz_domain_bridge.yaml,readonly=true" \
          --mount "type=bind,src=$repo/real_robot/config/cyclonedds_viz.xml,dst=/opt/cyclonedds_viz.xml,readonly=true" \
          --mount "type=bind,src=$repo/real_robot/docker/viz_entrypoint.sh,dst=/opt/viz_entrypoint.sh,readonly=true" \
          --mount "type=bind,src=$repo/real_robot/foxglove/marker_relay.py,dst=/opt/viz/marker_relay.py,readonly=true" \
          --mount "type=bind,src=$repo/real_robot/demo/bagread.py,dst=/opt/viz/bagread.py,readonly=true" \
          -e CYCLONEDDS_URI=/opt/cyclonedds_viz.xml g1-rr-foxglove:latest >/dev/null
      fi
      for _ in $(seq 1 20); do ss -lnt | grep -q "127.0.0.1:8765 " && { echo "foxglove_bridge on 127.0.0.1:8765 (tunnel: ssh -L 8765:127.0.0.1:8765; writable: /g1_wb/operator, scene, obstacle_mode, goal_pose, speed, obstacles, click_point)"; exit 0; }; sleep 1; done
      echo "foxglove_bridge did not start" >&2; sudo docker logs --tail 20 "$fg" >&2; exit 5
    fi
    # G1_VIZ=rosbridge: the old Python rosbridge (CAT viewer image) on 9090
    vz=g1-rr-rosbridge
    # only our topics in Foxglove's list (the robot has ~150, mostly Unitree's /api/* and /lf/*); G1_VIZ_TOPICS='[*]' = all
    viz_topics="${G1_VIZ_TOPICS:-[/g1_wb/*, /g1_slam/*, /tf, /tf_static, /rosout, /utlidar/cloud_livox_mid360, /initialpose]}"
    if [[ "${2:-start}" == stop ]]; then
      exists "$vz" && { sudo docker stop --time 3 "$vz" >/dev/null; sudo docker rm "$vz" >/dev/null; }; echo "viewer bridge stopped"; exit 0
    fi
    if exists g1-cat-rosbridge; then sudo docker stop --time 3 g1-cat-rosbridge >/dev/null; sudo docker rm g1-cat-rosbridge >/dev/null; fi   # same port
    exists "$vz" && ! running "$vz" && sudo docker rm "$vz" >/dev/null
    if ! exists "$vz"; then
      sudo docker run --detach --name "$vz" --network host --restart no --user "$(id -u):$(id -g)" --read-only --cap-drop ALL \
        --security-opt no-new-privileges:true --pids-limit 128 --cpus 1 --memory 2g --log-opt max-size=10m --log-opt max-file=2 \
        --tmpfs /tmp:rw,nosuid,nodev,size=64m --mount "type=bind,src=$dds,dst=/opt/cyclonedds.xml,readonly=true" \
        --mount "type=bind,src=$repo/real_robot/foxglove/rosbridge_protocol_wb.py,dst=/opt/rosbridge_overlay/python/rosbridge_library/rosbridge_protocol.py,readonly=true" \
        -e CYCLONEDDS_URI=/opt/cyclonedds.xml -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" --entrypoint bash g1-cat-rosbridge:latest -c \
        "source /opt/ros/foxy/setup.bash; export PYTHONPATH=/opt/rosbridge_overlay/python:\$PYTHONPATH; exec ros2 launch rosbridge_server \
         rosbridge_websocket_launch.xml port:=9090 address:=127.0.0.1 'topics_glob:=\"$viz_topics\"' \
         'services_glob:=\"[/rosapi/*]\"' 'params_glob:=\"[/__disabled__]\"'" >/dev/null
    fi
    for _ in $(seq 1 20); do ss -lnt | grep -q "127.0.0.1:9090 " && { echo "viewer bridge on 127.0.0.1:9090 (writable: /g1_wb/operator, scene, obstacle_mode, goal_pose, speed, obstacles, click_point)"; exit 0; }; sleep 1; done
    echo "viewer bridge did not start" >&2; sudo docker logs --tail 20 "$vz" >&2; exit 5 ;;
  demo)             # AR camera + bag of the viewer topics, one take per walk -> runtime/demo/<time>/{ar.mp4,bag}
    dm=g1-rr-demo; mkdir -p "$workspace/runtime/demo"
    if [[ "${2:-start}" == stop ]]; then
      exists "$dm" && { sudo docker stop --time 15 "$dm" >/dev/null; sudo docker logs "$dm" > "$workspace/runtime/demo/last_container.log" 2>&1; sudo docker rm "$dm" >/dev/null; }
      echo "demo recorder stopped: $workspace/runtime/demo"; exit 0
    fi
    need_image g1-rr-demo:latest "g1.sh build demo (needs internet)"
    exists "$dm" && ! running "$dm" && sudo docker rm "$dm" >/dev/null
    exists "$dm" || sudo docker run --detach --name "$dm" "${common[@]}" --cpus 1.5 --memory 1g \
      --mount "type=bind,src=$repo/real_robot/demo/ar_demo.py,dst=/opt/demo/ar_demo.py,readonly=true" \
      --mount "type=bind,src=$workspace/runtime/demo,dst=/data/demo" g1-rr-demo:latest --out /data/demo "${@:3}" >/dev/null
    sleep 4; sudo docker logs --tail 3 "$dm" 2>&1 ;;
  static-esdf)      # after g1.sh slam mapping <name>: the map's floor frame (<name>_floor.json, for localize) and its static
                    # ESDF layer (<name>_esdf.npz, for up --map <name>)
    name="${2:?map name in runtime/slam/maps}"; shift 2
    maps="$runtime/slam/maps"
    for f in "$name.vmap" "${name}_raw.pcd" "${name}_path.csv" "${name}_info.json"; do
      [[ -r "$maps/$f" ]] || { echo "no $maps/$f (record the map with g1.sh slam mapping $name)" >&2; exit 2; }; done
    sudo docker run --rm "${common[@]}" --memory 2g --mount "type=bind,src=$maps,dst=/data/maps" \
      --mount "type=bind,src=$repo/real_robot/slam,dst=/opt/real_robot/slam,readonly=true" \
      --entrypoint python3 "$slam_image" /opt/real_robot/slam/map_floor.py /data/maps "$name"
    sudo docker run --rm "${common[@]}" --memory 4g --mount "type=bind,src=$maps,dst=/data/maps" "${wb_code[@]}" \
      --entrypoint python3 -w /opt/wb "$wb_image" -m g1_wholebody.esdf_layers "/data/maps/${name}_static.pcd" \
      "/data/maps/${name}_esdf.npz" --path "/data/maps/${name}_static_path.csv" "$@" ;;
  up)               # the whole stack once (SLAM odom, executor active in IDLE, Foxglove bridge); then the remote drives it
    shift
    printf '%s\n' "$@" | grep -q -- '--scene' || set -- --scene flat_walk_4m --anchor-at-robot "$@"
    # before anything starts: the viewer image is built apart from the two that g1.sh load brings
    [[ "${G1_VIZ:-foxglove}" != foxglove ]] || need_image g1-rr-foxglove:latest "g1.sh build foxglove (needs internet), or G1_VIZ=rosbridge g1.sh up ..."
    map=; motors=0; args=()        # --map NAME: SLAM localize in NAME + its static ESDF for real obstacles
    while (($#)); do case "$1" in --map) map="$2"; shift 2 ;; --motors) motors=1; shift ;; *) args+=("$1"); shift ;; esac; done
    set -- "${args[@]}"
    if [[ -n "$map" ]]; then
      [[ -r "$runtime/slam/maps/${map}_esdf.npz" ]] || { echo "no ${map}_esdf.npz: g1.sh static-esdf $map" >&2; exit 2; }
      set -- "$@" --static-map "/data/maps/${map}_esdf.npz"
    fi
    # livox.service (wbc_teleoperation's driver, enabled) costs ~1 core in CustomMsg serialization, and after a reboot it
    # came up before the clock and sent ~96 points per scan. Stopped, never disabled; our SLAM image runs its own driver.
    if ! running "$slam_name" && [[ "${G1_KEEP_LIVOX:-0}" != 1 ]] && systemctl is-active --quiet livox.service 2>/dev/null; then
      echo "stopping livox.service (stop only, it stays enabled): our SLAM image runs its own LiDAR driver"
      /usr/bin/sudo -n systemctl stop livox.service 2>/dev/null || {
        echo "cannot stop livox.service without a password: sudo systemctl stop livox, then g1.sh up again (G1_KEEP_LIVOX=1: keep it)" >&2; exit 3; }
      echo "waiting 12 s: DDS discovery keeps the stopped driver's topics that long"; sleep 12
    fi
    # fixed max clocks, no deep CPU idle (jetson_clocks, until the next reboot): less step-time jitter; G1_NO_CLOCKS=1 skips it
    if [[ "${G1_NO_CLOCKS:-0}" != 1 && "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)" != performance ]]; then
      if /usr/bin/sudo -n jetson_clocks 2>/dev/null; then echo "jetson_clocks: max clocks fixed until reboot"
      else echo "WARNING: jetson_clocks needs sudo without a prompt: run 'sudo jetson_clocks' (step-time jitter is higher without it)" >&2; fi
    fi
    if [[ -n "$map" ]]; then running "$slam_name" || "$0" slam localize "$map"; fi
    running "$slam_name" || "$0" slam odom
    "$0" wb active "$@"
    "$0" viz
    if (( motors )); then "$0" record-motors start || true; fi
    "$0" demo || true
    wifi_check
    cat <<'EOF'
Remote (hold 0.5 s; L2+B acts at once):
  L2+B  DAMP, from any state        L1+Y  reset: DAMP -> IDLE
  L1+A  stand: IDLE -> STAND (3 s)  L1+X  balance: STAND -> policy, goal = here (keep the rope until it stands still)
  R1+A  go: walk the scene          R1+B  stop: goal = here
Finish: g1.sh down
EOF
    ;;
  down)
    "$0" demo stop; "$0" wb stop; "$0" record-motors stop; "$0" slam stop; "$0" viz stop ;;
  record-motors)    # full-rate /lowstate + /lowcmd log, read-only (never publishes) -> runtime/wholebody/motor_logs
    mr_name=g1-rr-motorlog; mr_dir="$runtime/wholebody/motor_logs"
    if [[ "${2:-start}" == stop ]]; then
      exists "$mr_name" || { echo "motor log not running"; exit 0; }
      sudo docker stop "$mr_name" >/dev/null; sudo docker logs "$mr_name" 2>&1 | tail -2; sudo docker rm "$mr_name" >/dev/null
      echo "motor log stopped: $mr_dir"; exit 0
    fi
    clear_stopped "$mr_name" wholebody wholebody
    exists "$mr_name" && { echo "motor log already running" >&2; exit 3; }
    mkdir -p "$mr_dir"
    sudo docker run --detach --name "$mr_name" "${common[@]}" --cpus 1 --memory 1g \
      --mount "type=bind,src=$repo/real_robot/wholebody/tools,dst=/opt/tools,readonly=true" \
      --mount "type=bind,src=$mr_dir,dst=/data/motor_logs" --entrypoint bash "$wb_image" \
      -c "source /opt/ros/foxy/setup.bash && source /opt/wb/messages/setup.bash && exec python3 /opt/tools/motor_recorder.py /data/motor_logs" >/dev/null
    sleep 3; sudo docker logs "$mr_name" 2>&1 | tail -2 ;;
  op)
    cmd="${2:?operator command}"
    [[ "$cmd" =~ ^(stand|balance|go|stop|damp|reset|shadow|idle)$ ]] || { echo "unknown command $cmd" >&2; exit 2; }
    running "$wb_name" || { echo "executor not running" >&2; exit 3; }
    sudo docker exec "$wb_name" bash -c "source /opt/ros/foxy/setup.bash && ros2 topic pub --once /g1_wb/operator std_msgs/msg/String '{data: \"$cmd:g1 op\"}'" >/dev/null
    sleep 0.5; sudo docker logs --tail 3 "$wb_name" 2>&1 ;;
  status)
    for c in "$slam_name" "$wb_name" g1-rr-foxglove g1-rr-rosbridge g1-rr-demo g1-rr-motorlog g1-cat-bridge g1-cat-perception-preview g1-cat-rosbridge; do
      exists "$c" && echo "$c: $(sudo docker inspect --format '{{.State.Status}} {{.Args}}' "$c")" || echo "$c: -"; done
    if running "$wb_name"; then
      sudo docker exec "$wb_name" bash -c "source /opt/ros/foxy/setup.bash && source /opt/wb/messages/setup.bash && timeout 3 ros2 topic echo --full-length /g1_wb/status" 2>/dev/null | sed -n 's/^data: //p' | head -1 || true; fi   # Foxy: no --once; || true: head's SIGPIPE under pipefail
    wifi_check ;;
  logs)
    which="${2:-wb}"; [[ "$which" == slam ]] && { tail -n 30 "$runtime/slam/logs/"*.log; exit 0; }
    sudo docker logs --tail 40 "$wb_name" ;;
  *) sed -n '2,42p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
