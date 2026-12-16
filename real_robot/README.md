# real_robot — the CAT whole-body policy on our G1

Branch `feature/g1-real-robot` (from `feature/cat-wholebody-policy`). Everything needed to run the
sim-trained whole-body policy (`cat/wholebody`, 226 observations → 29 joints) on our Unitree G1: the robot
walks and localises in the real room, and the policy sees **virtual scenes** (boxes of a training scene placed in
the map), the **real obstacles** from the head LiDAR, or both.

What changed in the repository on this branch:

| Path | Change |
|---|---|
| `src/fast_lio` | replaced by **FAST_LIO_G1** (commit `70dcd80`, imported 2026-11-17: voxel map, IMU restamp, localization and relocalization on a saved `.vmap`; see `UPSTREAM_REVISION`, `manifests/fast_lio_g1.sha256`) |
| `src/g1_sensor_restamp` | IMU restamping node by R. Voronov, MIT; no longer built (FAST_LIO_G1 restamps itself) |
| `real_robot/` | new: everything below |
| `tests/test_repository.py` | checks `src/fast_lio` against the FAST_LIO_G1 manifest instead of the old snapshot |

The old snapshot pipeline (`docker/Dockerfile`, `scripts/run_stack.sh`, `config/mid360_g1.yaml`) is left as
captured but is **superseded here**: it waits for the old Fast-LIO's gravity-aligned `world` frame, which
FAST_LIO_G1 does not publish.

## Pipeline

```text
vendor main board ── /utlidar/cloud_livox_mid360 (10 Hz), /utlidar/imu_livox_mid360     (stamps: the board's clock)
                                   │
g1-rr-slam       FAST_LIO_G1 ── camera_init→body (/g1_slam/odometry, 50 Hz), /g1_slam/cloud_registered
                 floor_anchor ── TF map→slam_map (odom: the floor at the start mark; localize: the saved map's floor frame)
                 cloud_relay ─── /g1_slam/obstacles (last 0.5 s, 4 cm voxels, each point's scan time), /g1_slam/map
                                   │
/lowstate ────── g1-rr-wholebody   pelvis pose = SLAM body · mount⁻¹ · waist FK⁻¹ (mount calibrated online);
(500 Hz)                           position from SLAM, roll/pitch from the pelvis IMU, heading from SLAM carried
                                   by the IMU between poses
                                   obstacles: virtual scene | real (static map + lidar layer, self-filtered) | both
                                   → fields (solver processes + 10 Hz lidar refresh) → observation → ONNX policy
                                   → targets + kp/kd + gravity ff → watchdogs → /lowcmd (only with --active)
                                   │
g1-rr-foxglove   domain_bridge (robot domain 0 ⇄ viewer domain 7) + foxglove_bridge ── ws://localhost:8765 (SSH tunnel)
```

## Layout

| Path | What |
|---|---|
| `wholebody/g1_wholebody/` | executor: `lowlevel` (LowCmd+CRC, raw LowState, remote), `frames` (pelvis chain, LiDAR-mount calibration), `kinematics` (fast FK), `fields` (virtual scenes, solver and refresh processes), `esdf_layers` (static map and lidar ESDF layers, mesh self-filter), `runner` (modes, watchdogs, control step), `ros_executor` (ROS node) |
| `wholebody/g1_wholebody/` (dev) | `fake_robot` (MuJoCo G1 behind LowCmd/LowState), `sim_loop` (closed loop on simulated time), `sim_matrix`, `ros_fake_robot` |
| `wholebody/tests/` | 59 tests: CRC vs the Unitree SDK library, CDR layout, chain vs MuJoCo, FK identical to training, fields vs the sim, safety behaviour, self-filter, mount calibration, pose age |
| `wholebody/tools/` | `motor_recorder` (full-rate /lowstate + /lowcmd log), self-filter simulation and its figures, `make_body_points` |
| `slam/` | `run_slam.sh` (odom / mapping / localize), `floor_anchor.py`, `cloud_relay.py`, `map_builder.py`, `map_floor.py`, tests |
| `config/` | `fastlio_g1.yaml` (colleague's config + `[RR]` lines), `foxglove_bridge.yaml`, `viz_domain_bridge.yaml`, `cyclonedds_viz.xml` (viewer), `cyclonedds_laptop.xml`; `ndt_g1.yaml` is unused since FAST_LIO_G1 localizes itself |
| `foxglove/` | layout `wholebody_layout_v3.2.json` (current), the `g1_panels` extension, `esdf_slice.ts` (the layout's ESDF-slice script), `marker_relay.py` (Foxy → Humble markers), layout generators |
| `demo/` | `ar_demo.py` (AR camera + a bag per walk), `render_take.py` / `replay_take.py` (videos of a take), `bagread.py` |
| `scenes/` | extra virtual scenes (beams, hurdle): copy into `runtime/wholebody/scenes/` on the robot |
| `ros/unitree_hg/` | G1 messages incl. LowCmd/MotorCmd (executor image only; the CAT image keeps its telemetry-only copy) |
| `docker/` | `slam.Dockerfile`, `wholebody.Dockerfile` (targets `runtime`, `dev`), `demo.Dockerfile`, `foxglove.Dockerfile` (ROS 2 Humble: foxglove_bridge + domain_bridge) |
| `cat_bridge/` | CAT perception preview (ESDF in Foxglove): LiDAR converter, stationary pose, rosbridge |
| `scripts/g1.sh` | robot entry point · `scripts/laptop.sh` laptop entry point |

## Safety design of the executor

Modes: `IDLE` (publishes nothing) · `SHADOW` (policy on live data, never publishes) · `STAND_UP` (3 s ramp to
the nominal pose, kp 20 → 100 %) · `STAND` (PD hold, **gantry only**, no balance) · `POLICY` · `DAMP`
(kp = 0, kd = 2 × contract kd, latched until `reset`). Active modes publish every step, DAMP included: the motor
drivers keep executing the last command they received.

| Watchdog → DAMP | Threshold (`runner.Limits`) |
|---|---|
| LowState stale / non-finite (joints, IMU quaternion) | > 50 ms |
| SLAM pose stale (POLICY) | > 0.35 s |
| SLAM pose jump (POLICY) | > 0.15 m + 1.5 m/s·dt or 10° + 300 °/s·dt between updates |
| fields stale (POLICY) | > 8 s |
| real obstacles stale (POLICY, `real` / `both` with the lidar layer) | > 2 s without a lidar update of the fields in use |
| control step overrun | > 40 ms once, or > 18 ms for 5 steps in a row |
| pelvis tilt (STAND, POLICY) | > 25° (pelvis IMU; `--max-tilt-deg`. 45° never fired: the rope holds a falling robot up) |
| pelvis height (POLICY) | < 0.45 m |
| joints beyond soft limits (STAND, POLICY) | > 0.2 rad |
| outside the geofence (POLICY) | only with `--geofence` / `--geofence-from-scene` (optional since 2026-12-16) |
| motor temperature | > 90 °C |
| policy output | non-finite / wrong size |
| any other exception in the control step | at once (`internal error: …`) |

There is no run-time limit any more (`Limits.max_policy_s = 0`; it was 180 s for the first gantry runs). In a step the
remote is read first and a latched DAMP is sent before any perception runs, so neither can be delayed by it.
`go` and `balance` are **refused**, not damped, on stale fields, stale real obstacles, no fresh SLAM pose, or a route
that leaves the geofence when one is set (a scene laid out at the robot may: its status line says so).

Remote (Unitree controller, read from `LowState.wireless_remote`): **L2+B = DAMP at any time** ·
L1+Y = reset (DAMP → IDLE) · L1+A = stand · L1+X = balance (policy, goal = here) · R1+A = go · R1+B = stop ·
R1+X = joystick (left stick places the goal 0.5–1.5 m out with the deflection, 'forward' = the heading when the stick
left the dead zone; centred = stand; two solvers give a new goal every ~0.35 s, each 0.7 s old; R1+B leaves it)
(stand in place); all but L2+B must be held 0.5 s. The whole session from the remote:

```bash
real_robot/scripts/g1.sh up                          # SLAM odom + executor (active, IDLE) + Foxglove bridge (--motors: + motor log)
# remote: L1+A stand -> lower the crane -> L1+X balance -> rope slack -> R1+A go ... L2+B damp -> L1+Y reset -> L1+A ...
real_robot/scripts/g1.sh down
```
Without `--active` the `/lowcmd` publisher is never created. `g1.sh wb active` asks to type `ACTIVE`; `--geofence`
is optional. Stopping the node while active sends 0.5 s of damping first.

`g1.sh up` first stops `livox.service` (stop only; it stays enabled) and waits 12 s for DDS discovery to drop its
topics, so that SLAM starts our own LiDAR driver (after a reboot that service came up before the clock and sent ~96
points per scan). It needs sudo without a prompt; otherwise stop it by hand. `G1_KEEP_LIVOX=1` keeps it.
It also runs `jetson_clocks` (max fixed CPU/GPU/EMC clocks until reboot: less step-time jitter; `G1_NO_CLOCKS=1`
skips it). Sudo without a prompt for just these two commands, once per robot (validated with visudo):
`unitree ALL=(root) NOPASSWD: /usr/bin/jetson_clocks, /usr/bin/systemctl stop livox.service, /usr/bin/tee /sys/fs/cgroup/cpu\,cpuacct/docker/cpu.rt_runtime_us`
in `/etc/sudoers.d/g1-rr`. The last one gives docker an RT budget (0 after a reboot), so `wb` can run the control loop
in SCHED_FIFO (`--rt-priority`, default 40); without it the loop runs at nice -10. `g1 status` -> `margin`: worst loop gap and
gc pause over the last 10 s, CPU throttling count since start.
`g1.sh wb restart [--reanchor]` (or the viewer's **Restart executor** button, two clicks) runs the executor again with the
same arguments, only in IDLE / DAMP / SHADOW. With `--anchor-at-robot` the scene keeps the anchor of the current SLAM
session (`runtime/wholebody/logs/scene_anchor.json`), even if the robot has moved; `--reanchor` or a new SLAM session
measures it again. `g1.sh status` and `up` end with a Wi-Fi line (band, signal, viewer bridge drops);
`real_robot/lichtblick/run.sh link` checks the laptop side. On 2.4 GHz the viewer lagged: use the 5 GHz network or a cable.

Not covered by software: a fall in DAMP (that is why the gantry), motors that ignore commands, the vendor
controller still running (the operator puts the robot in development mode, see the checklist).

## Laptop

```bash
cd g1_traversal_policy/modules/humanoid_navigation
PYTHONPATH=real_robot/wholebody:cat ../../.venv/bin/python -m unittest discover -s real_robot/wholebody/tests
(cd real_robot/slam && PYTHONPATH=. ../../../../.venv/bin/python -m unittest discover -s tests)
PYTHONPATH=real_robot/wholebody:cat ../../.venv/bin/python -m g1_wholebody.sim_loop --procedure gantry \
    --scene sidegap_corridor_048 --video out.mp4 --assets ../../data/third_party/unitree_ros/robots/g1_description/meshes
PYTHONPATH=real_robot/wholebody:cat ../../.venv/bin/python -m g1_wholebody.sim_matrix --out ../../results/closed_loop
# with Docker (ROS 2 Foxy amd64):
real_robot/scripts/laptop.sh build && real_robot/scripts/laptop.sh validate
real_robot/scripts/laptop.sh map ../../data/robot_bags/20261021_013309_walk1 walk1     # map from the bag
real_robot/scripts/laptop.sh localize ../../data/robot_bags/20261021_013309_walk1 walk1
real_robot/scripts/laptop.sh sim                                                       # ROS loop vs simulated G1
```

## Robot (from the checkout in `~/workspace/artemvoronov`)

**Images, preferred: build on the laptop, load on the robot** (no robot internet, no compile on the Jetson):

```bash
# laptop, once: sudo apt install qemu-user-static binfmt-support   (arm64 emulation for Docker)
real_robot/scripts/laptop.sh build-robot      # arm64 images under QEMU, emulated tests, archive
rsync -P ../../results/laptop/images/g1_rr_images_arm64.tar.gz g1:workspace/artemvoronov/cache/
# robot:
real_robot/scripts/g1.sh load ~/workspace/artemvoronov/cache/g1_rr_images_arm64.tar.gz
real_robot/scripts/g1.sh validate             # native tests incl. the timing checks skipped under QEMU
```

The archive holds the SLAM and executor images. The viewer bridge and the demo recorder have their own, built on
the robot (need internet): `g1.sh build foxglove`, `g1.sh build demo`; `g1.sh up` checks for the viewer image before
it starts anything. The executor's Python code is bind-mounted from the checkout (`wb`, `static-esdf` and `validate`
all run the checkout's code): a code change needs a `git pull` on the robot, not a rebuild.

SLAM image: 1.6 GB (was 3.7 GB): the runtime stage installs only the 12 PCL libraries the binaries link; `pcl_ros`/`pcl_conversions` are not linked but pulled all of `libpcl-dev` (PCL/VTK/Qt headers). rosbag2 is in the laptop-only `dev` stage. `build-robot` builds both images in parallel.
Full emulated build from scratch: 97 min (`lidar_localization_ros2` alone 43 min); arm64 SLAM image 1.45 GB, executor 0.95 GB, archive for the robot 0.6 GB. A rebuild without changes takes seconds (all layers cached). The SLAM builder has one layer per
package, ordered from stable/expensive to frequently changed: `livox_ros_driver2` → `ndt_omp_ros2` →
`lidar_localization_ros2` (~40 min under QEMU) → `g1_sensor_restamp` → `fast_lio` (the one being updated). A change rebuilds only that
package and the ones after it, and ccache (BuildKit cache mount) recompiles only the files that changed.
Changes in `real_robot/` touch only light copy layers. On the robot's Docker 24 without buildx, `g1.sh build`
strips the cache mounts (per-package layers still apply, ccache does not persist).
Under QEMU the code runs ~10–17× slower, so `build-robot` runs the tests with `G1_TIMING_TESTS=0`; the
step-time watchdog itself is covered by a deterministic test.

Alternative (needs robot internet): `real_robot/scripts/g1.sh build all`, then `g1.sh validate`.

1. **Perception check, standing still.** `g1.sh slam odom`, then
   `real_robot/cat_bridge/scripts/perception.sh start-with-slam` for the CAT ESDF in Foxglove.
   Walk the robot with the Unitree remote: the ESDF and the pose must stay consistent.
2. **Map.** Robot on the floor mark, still. `g1.sh slam mapping room1`, walk slowly through the room and
   back to the mark, `g1.sh slam stop` (writes `runtime/slam/maps/room1.vmap` for FAST-LIO and
   `room1{_raw.pcd,.pcd,_path.csv,_info.json}`), then `g1.sh static-esdf room1` (the map's floor frame
   `room1_floor.json` and its static ESDF `room1_esdf.npz`; again whenever the obstacle height band changes).
   Next sessions: `g1.sh slam localize room1` from anywhere on the map (relocalization; in a symmetric room give
   it a hint: Foxglove 3D panel → pose estimate), or `g1.sh up --map room1 …` for the whole stack with the static
   layer. Alongside, `g1.sh wb shadow --scene flat_walk_4m --anchor-at-robot` and walk the robot along the scene
   once: its log gives the Jetson step time while fields are solved.
3. **Shadow.** `g1.sh wb shadow --scene sidegap_corridor_048 --anchor-at-robot`. Walk the robot with the
   Unitree controller; check `/g1_wb/status` (latency, step time, fields) and the logs. No motor output.
   **Foxglove**: `g1.sh viz` (part of `g1.sh up`), `ssh -N -L 8765:127.0.0.1:8765 <robot>`, Open connection →
   Foxglove WebSocket → `ws://localhost:8765`. Install the extension `foxglove/g1_panels/g1-wholebody-panels.foxe`
   and import `foxglove/wholebody_layout_v3.2.json` (the older layout files in the folder cannot read the compressed
   ESDF cube). The same view in shadow and active runs:
   * **G1 controls** panel: operator buttons with a large DAMP, **obstacles virtual / real / both** (what the fields
     are made of: the scene's boxes, the real obstacles between 0.25 and 1.40 m, or both), a **scene** drop-down with
     top-view previews (`/g1_wb/scene`: laid out in front of the robot where it stands; a JSON dropped into
     `runtime/wholebody/scenes/` on the robot is found by name, no rebuild), the **speed** slider for operator-speed
     policies, and a warning line when the head (LiDAR) is off its URDF mount. Scene and obstacle changes are refused
     while walking; 'real' is refused without a fresh cloud.
   * a **goal by click**: 3D panel → Publish → Pose on the floor → `/g1_wb/goal_pose` → a straight route from the robot
     (with a geofence set: refused unless 0.3 m inside it); standing robots wait for `go` (R1+A), a walking robot turns to it.
   * 3D, following the robot (TF `map → g1_wb_pelvis`): the virtual boxes (orange), the lidar the fields use
     (`/g1_wb/obstacles_band`), the ESDF slice at the height of the **ESDF height** slider (the layout's
     `esdf_slice` script cuts it from `/g1_wb/esdf_cube`, the policy's whole window, zlib-compressed), the 13 body
     sites the policy samples (`/g1_wb/sites`, red = touching … green ≥ 0.3 m), waypoints and path (green), geofence
     (red, only when set), pelvis and goal arrows. `/g1_slam/map`, `/g1_slam/obstacles`, the live scan and (in localize mode)
     `/g1_slam/prior_map` can be switched on; heavy topics cross the bridge only while subscribed.
   * Indicators: executor mode, and **rope** (`KEEP ROPE: stiff stand / policy waiting / settling`, then
     `standing: rope may slacken`, `walking`, `DAMP`), derived from `/g1_wb/status` by the layout's user script.
   * Plots: step and LowState→command time (budget 18 ms), fields age / solve time / pelvis-to-field-goal distance;
     the status as fields; `/rosout` of the executor (mode changes, DAMP reasons).
   The viewer can write only `/g1_wb/{operator,scene,obstacle_mode,goal_pose,speed,obstacles,click_point,obstacle_pose}` and `/initialpose`:
   foxglove_bridge runs in its own DDS domain and `config/viz_domain_bridge.yaml` is the only way back to the robot.
   `G1_VIZ=rosbridge g1.sh viz` still starts the old rosbridge on 9090 (Python, one core, its queue grew to 2 GB).
4. **Virtual scenes, active** — follow the checklist below; first run with `flat_walk_4m`.

### Checklist for the first active run (gantry)

- [x] `g1.sh validate` passes on the robot; `g1.sh wb shadow` ran ≥ 5 min: step < 15 ms, no overruns, latency < 20 ms
      (2026-10-21, 15 min: p99 9.7 ms, max 19.1 ms, no watchdog trip — see open items)
- [x] LiDAR mount decided: `fit_2026_12_16` on the real robot (fitted 2026-12-16, open item 3)
- [ ] Gantry holds the robot, feet ~3 cm above the floor; a second person holds the E-stop
- [x] Robot in **development (debug) mode** with the Unitree remote, so the vendor controller no longer commands
      (2026-10-21: `/lowcmd` 0 messages in 8 s, one idle vendor endpoint left; `/lowstate` 968 Hz, `mode_machine` 5)
- [ ] Free floor measured in the map; the virtual scene inside it (optional `--geofence` with ≥ 0.5 m margin)
- [ ] `g1.sh slam localize <map>` (or `odom`) running, pose checked in Foxglove
- [ ] `g1.sh wb active --scene flat_walk_4m --anchor-at-robot`, then: `g1.sh op stand` (3 s) →
      lower until the feet carry weight → `g1.sh op balance` → **wait for the rope indicator
      `standing: rope may slacken`** (status `policy_wait: null`, `latch: 0`: the policy holds the robot and has come
      to rest; it takes ~1–3 s of steps and up to ~0.25 m first) → slacken the rope → `g1.sh op go`
- [ ] Any doubt: **L2+B** on the remote or `g1.sh op damp`. `stop` (R1+B) is not immediate: the robot walks on
      until the fields of the hold point are solved (up to ~5 s on the Jetson)

## Verified so far (laptop, 2026-10-21)

| Check | Result |
|---|---|
| Repository tests (incl. FAST_LIO_G1 manifest) | 8/8 |
| Branch's `test_wholebody` | 8/8 |
| Executor package tests | 30/30 |
| SLAM tool tests | 5/5 |
| `g1_sensor_restamp` offline eval on walk1 vs the live `/g1/imu` in the bag | 99.97 % of stamps within 0.1 ms |
| Floor anchor on walk1's first 4 s | IMU 1.274 m above the floor, floor RMS 0.9 cm, slope 0.44° |
| LowCmd CRC vs the SDK's `crc_amd64.so` | identical on 50 random commands |
| Pelvis chain vs MuJoCo FK | < 1e-9 m |
| Fast FK vs training FK | identical (1e-12), 1.7 ms vs 5.9 ms per call |

### Closed loop: the robot executor against a simulated G1 (`g1_wholebody.sim_matrix`)

Each run does the full gantry procedure (hanging, motors off → `stand` → lower → `balance` → slacken → `go`)
under robot-like conditions: SLAM pose at **10 Hz, held in between**, 60 ms latency, 1 cm / 0.01 rad noise per
update; fields delivered 2.5 s after the request (expected Jetson solve time); commands reach the motors 10 ms
late; motors 10 % weaker (kp × 0.9); virtual scene rotated 0.4 rad in the map. Timing watchdog active.

| Set / policy | flat 4 m | gap 0.47 | corridor 0.48 | gap 0.44 |
|---|---|---|---|---|
| robot-like / `robust_delay_v1_u150` | 3/3 | 3/3 | 3/3 | 3/3 |
| robot-like / `u596` | 3/3 | 3/3 | 3/3 (1 run: elbow probe 2 steps in a wall) | 3/3 |
| true mount = URDF, executor assumes `robot_xml` | 2/2 | 2/2 | 2/2 (1 run: elbow probe 9 steps in a wall) | 2/2 |
| full 20 ms command latency | 2/2 | 2/2 | 2/2 | 2/2 |

40/40 reached the goal, 0 falls, 0 watchdog trips. Longest control step 15.5 ms with 6 simulations sharing the
laptop; alone: POLICY step 2.9 ms median, 3.9 ms max (was 23.5 ms before `FastKinematics`).
**This table was too optimistic** (seeds 0–2 only): 8 seeds per cell later showed two executor bugs, both in
both mounts (flat 4 m 6–8/8, corridor 6/8 reached), fixed on 2026-10-21 (last two items below). After the fix,
smoke check with the URDF mount: flat 4 m and corridor 0.48, seeds 0–1, 4/4 reached, 0 falls, 0 contacts,
0.14–0.16 m drift during `balance` (was up to 1.1 m).

What it took (each found by this loop, none visible in `cat/wholebody_sim.py`, which updates the pose every step):
* **IMU heading between SLAM updates.** With the 10 Hz held, noisy pose alone the policy clipped the corridor
  walls in 2 of 2 runs and fell once; with heading propagated by the pelvis IMU: 0 contacts.
* **Prefetching the next waypoint's fields.** With 2.5 s solves the robot reached a waypoint before its fields,
  the training stop latch froze it (flat 4 m: 0/3 reached); prefetch + re-arm on new fields: all reached.
* **Fast kinematics.** The training FK re-parsed the MJCF on every call (~6 ms, 3 calls per step) and tripped
  the overrun watchdog; same results, 10x faster.
* **New goal while stopping.** The worker solves one request at a time. When a waypoint switch came before its
  fields, the policy stopped on the old fields (goal = the waypoint just reached); fields for the new goal arriving
  during the 1 s stop phase were ignored (re-arm only after a full stop), and from then on the goal never changed:
  standing for good, 15–25 % of runs. Now a new goal during the stop phase walks on (gait phase kept).
* **`balance` walked.** The hold request at `balance` was refused while the worker was still busy, and the policy
  started on the first waypoint's fields: ~1 m of walking with the rope still on. Now `stand` already solves
  "stay here" (the hold point follows the robot on the gantry), and the policy starts only on hold fields;
  otherwise it keeps the stand pose and the status shows `policy_wait`. The sim reports `hold_drift_m`.


### ROS 2 side on the laptop (Docker, Foxy amd64, 2026-10-21)

| Check | Result |
|---|---|
| Executor image (`laptop.sh validate`, Python 3.8, numpy 1.24, ONNX Runtime 1.16.3) | `test_wholebody` 8/8 incl. ONNX action parity, executor tests 30/30 (SDK-library test skipped) |
| Raw LowState decoder vs `rclpy.serialization` | identical (q, dq, tau, IMU, temperatures, remote, tick) |
| walk1 replay → restamp → FAST_LIO_G1 → floor anchor → map builder | map 226 k points, 33.3 m path, floor RMS 1.7 cm |
| End-position error (ICP of first/last scans, as in the report) | **7.2 / 10.7 / 8.3 cm** in three real-time replays (4.7 / 7.3 / 6.3 cm horizontal, 0.6–1.1°); report: 7.8 cm (4.7 cm horizontal). Real-time playback + 3-thread matching is not deterministic |
| NDT localisation in that map, same bag | vs the mapping trajectory: 1.8 cm mean, 4.2 cm p95, 4.9 cm max |
| **FAST_LIO_G1 `f194a59`** (voxel map 0.35 m, `acc_cov` 0.3, keep ratio 0.5) on walk1 | end error **0.9 / 0.6 cm**, 0.29° (two replays; `916a59c`: 7.2–10.7 cm); map 240 k points, 32.1 m, floor RMS 1.6 cm; NDT vs mapping trajectory 0.9 cm mean, 1.5 cm max |
| `ros_executor` vs `ros_fake_robot` over real topics, gantry procedure, corridor 0.48 m | reached the goal; 50 Hz loop: period 20.0 ms median / 20.7 ms max, step ≤ 8.8 ms, LowState age ≤ 12.8 ms, 0 overruns |
| Remote L2+B over ROS | DAMP at once; damping commands (kp 0, kd ≥ 2, CRC) keep coming at 50 Hz |
| Executor CPU with LowState at 500 Hz (as on the robot) | main process 17 % of a core idle, 30 % in POLICY (was ~100 %); field worker 100 % while solving |
| LowCmd CRC | SDK library `crc_<arch>.so` (checked against the Python reference at load): pack + CRC 0.07 ms (was 0.4 ms) |

CPU: `/lowstate` is no longer an rclpy callback (each costs ~0.3 ms of Python on the laptop, 500 per second on the
robot); the loop takes the newest sample itself from a KEEP_LAST-1 subscription on a node the executor never spins,
and otherwise waits to its deadline in one call (Foxy releases the GIL while waiting). Note: Foxy's raw take returns
`(None, info)` when nothing is waiting. `latency_ms` in the status is now measured from that take (the sample itself
is at most 2 ms older at 500 Hz).

Bugs this run found and fixed (all would have hit the robot): Python TF in a namespaced Foxy node uses
relative `tf`/`tf_static` (floor anchor/map builder published into `/g1_slam/tf_static`); a Foxy logger call
site may not change severity (crashed the node at the first DAMP — it still left the motors damped); assigning
`bytes` to a `uint8[]` field costs 40 ms in Foxy (field slice stalled the loop); the in-loop log compression
(~60 ms every 10 s) and a schedule-reset bug stalled the loop until the LowState watchdog fired. Also: rosbag2
(Foxy) cannot open a read-only bag (`laptop.sh` replays a working copy).

## Policies beyond the first two (2026-11-17 … 19)

These ship next to `u596` and `robust_delay_v1_u150` (nothing replaced; the default stays
`robust_delay_v1_u150`). Same runtime contract and training randomisation; select with `--policy <name>`:

| `--policy` | For |
|---|---|
| `stationary_hands_S2far_u200` | standing hand protection (needs fields that see moving objects: the lidar layer) |
| `stationary_hands_S2far2_u330` | the same with wider margins: the hand retreats farther (0.30 m target) |
| `stationary_hands_T2_u410` | walking between tables facing forward with the hands raised (gaps >= 0.54 m) |
| `stationary_hands_E2_u300` | all-round traversal, energy-priced |
| `stationary_hands_V7_u100` | slow traversal: follows `--speed` (0.1-0.6 m/s, start at 0.15) and stops at the goal (ground-projected goal) |
| `dynamic_V7r_u400` | V7 trained on (snapshot 400 of the run restarted from V7's u600): the same interface; no README yet |

Each folder's README has its simulation results and limits. V7 and V7r on the robot: run with
`--upper-filter avg4` (their contract's `avg2` passes a 12.5 Hz standing limit cycle seen only on the robot).

## Real obstacles and the pelvis pose (2026-11-17 … 19)

**Obstacle sources** (`--obstacles`, or the viewer): `virtual` = the scene's boxes; `real` = a **static layer** (the
ESDF of a saved map, `--static-map`, built once by `g1.sh static-esdf`) plus a **lidar layer** (the last 0.5 s of
`/g1_slam/obstacles`, 0.25-1.40 m above the floor, stamped into the window with a 0.52 m truncated distance);
`both` = all of them. A full solve (geodesic to the goal, ~1 Hz) sets the window; a separate process refreshes the
sdf, boundary and guidance near new lidar voxels at ~10 Hz. Without a static map the base layer is the lidar snapshot
of the last full solve (up to ~1 s old).

**Self-filter.** The robot's own lidar points are removed with its visual meshes (`body_points.npz`, 4 cm margin)
posed at each point's scan time from a 10 Hz pose history (± `--self-sweep`, 0.15 s), plus the old capsules
(`--self-filter both`), plus the gantry rope: a 15 cm ball round the head and a 20 cm column up from it (`--rope-radius`).

**Pelvis pose.** Position: the SLAM pose of the LiDAR, through the head mount (URDF: 0.43 m above `torso_link`,
2.9° pitch) and the waist joints. Roll/pitch: the pelvis IMU (it agrees with the feet's kinematics within ~1°).
Heading: SLAM, carried by the pelvis IMU from the pose's time to now. Two errors were found on the robot and are
handled in the executor:

* *The head is not always where the URDF puts it* (no joint, no encoder; measured +3°, +12°, +20° and back to 0°
  over two days: 10-16 cm of pelvis position, behind the real body). The executor calibrates the mount's roll and
  pitch whenever the robot is still (torso tilt from SLAM vs from the pelvis IMU + waist FK; first before the scene
  is anchored at the robot), reports `mount_correction_deg` in the status and warns above 3°. `floor_anchor`'s
  "tilt … deg" at a SLAM start is the same signal (~3° when the robot hangs upright).
* *The pose's age.* FAST_LIO_G1 stamps follow the vendor board's clock (~1300 s off the Jetson's). "now − stamp"
  clipped to 0.5 s made the heading run 0.5 s of turning ahead: 6-8° rms, 30-45° peak on recorded walks. The age is
  now the stamp difference minus its running minimum (`StampAge`, `--pose-latency`); `pose_age_ms` in the status
  should read 10-60.

Robot-only launch options: `--max-tilt-deg 25` (fall watchdog), `--pitch-bias-deg N` (the policy sees itself
pitched back N° more and leans forward; a workaround from before the two fixes above, re-test with 0),
`--no-mount-autocal`, `--pose-latency`, `--upper-filter avg4`.

Seen on the robot and not in simulation: a slack gantry rope stalls the policy ~0.4 m short of a goal (it pulls the
crane for metres, but pushes less near the goal); V7/V7r walk with the pelvis pitched 5-8° back; the 12.5 Hz
standing oscillation above.

## LiDAR sources (2026-12-15)

`run_slam.sh` detects where the Mid-360 data comes from and FAST_LIO_G1 reads it directly (no converter):

| Source | When | FAST_LIO input | lidar -> IMU rotation |
|---|---|---|---|
| `vendor` | `/utlidar/cloud_livox_mid360` (PointCloud2) + `/utlidar/imu_livox_mid360`: Mid-360 wired to the G1 main board (our first G1) | `fastlio_g1.yaml` as is | identity |
| `livox` | `/livox/lidar` CustomMsg from another `livox_ros_driver2` (e.g. a robot's system service) | `lidar_type 1` | diag(1, -1, -1): that driver's config on the Dex3 G1 rotates the points (not the IMU) by roll 180° |
| `livox-own` | no LiDAR topic within 5 s: our driver from the SLAM image, `config/livox_mid360.json` (lidar 192.168.123.120 → host 192.168.123.164, no extrinsic) | PointCloud2, `lidar_type 2`, field `timestamp` (ns, absolute) | identity |

`G1_LIVOX_EXTRINSIC_R` (row-major, floats) overrides the rotation; `G1_LIVOX_DRIVER=off` never starts our driver. In all
`livox*` cases `imu_restamp` is off (the driver stamps the IMU with the sensor clock) and the floor anchor takes FAST-LIO's
registered scan back to the LiDAR axes instead of parsing the raw scans in Python.

Measured on the Dex3 G1 (192.168.50.179, robot standing still, Jetson Orin NX):

| Source | Driver CPU | SLAM container CPU | Odometry | Pose std, still (x / y / z) | Floor anchor |
|---|---|---|---|---|---|
| `livox` (system service, CustomMsg) | 96-106 % | 123 % | 50.1 Hz | 1.1 / 1.7 / 2.0 mm | 1.267 m, rms 1.3 cm |
| `livox-own` (PointCloud2) | 19 % | 150 % (driver included) | 50.1 Hz | 1.1 / 1.1 / 1.6 mm | 1.265 m, rms 1.2 cm |

Where the driver's core went: rmw_cyclonedds (Foxy) serializes a CustomMsg point by point (CustomPoint is padded, so not
one memcpy), with a hash lookup per point (gdb samples); a PointCloud2 is one byte array. The system service has to be
stopped for our driver (`sudo systemctl stop livox.service`): both bind the same UDP ports.

## Open items (2026-11-19)

1. **Deploy and verify the review fixes on the robot** (`pose_age_ms` 10-60, `mount_correction_deg` near 0 with the
   head fixed, no DAMP from the new 2 s obstacle watchdog in a normal `real` run), then re-test with
   `--pitch-bias-deg 0` and decide whether the capsules in the self-filter are still needed.
2. **Head mount**: check the screws; the mount moved by up to 20° between sessions.
3. Without a static map the base ESDF layer keeps obstacles for up to ~1 s after they left.
4. `dynamic_V7r_u400` has no README; the viewer image installs unpinned `ros-humble-foxglove-bridge` (3.6.3 when
   built; its `client_topic_whitelist` is not enforced, hence the separate DDS domain).

## Open items before the first active run (all closed)

1. ~~**Robot images**~~: done 2026-10-21 — `g1.sh load` of the laptop-built arm64 archive, `g1.sh validate` on
   the Jetson: `test_wholebody` 8/8, executor tests 32/32 (incl. FK timing and the SDK CRC library).
2. ~~**Jetson timing**~~: `g1.sh wb shadow` for 15 min (robot standing, SLAM odom): loop 50.0 Hz, period 20.0 ms
   median / 21.5 ms p99 / 26.4 ms max; step 5.0 ms median / 9.7 ms p99 / 19.1 ms max (4 single steps > 18 ms, never
   consecutive; the watchdog needs 5 in a row or one > 40 ms). Not measured yet: the step while the field worker
   solves (robot walking through waypoints) — run shadow during the mapping walk.
3. ~~**LiDAR mount**~~: our G1 is a stock robot, so `unitree_urdf` (Unitree's `g1_29dof_rev_1_0.urdf`, `mid360_joint`:
   0.428 m, 2.93° pitch) is the default everywhere; `robot_xml` (0.419 m, 0°, the training model's site) remains
   selectable. If it is ever in doubt: the executor log now has the SLAM pose (`slam`, `slam_stamp`) next to the
   joints and the pelvis IMU, so a shadow run during mapping is enough to check the mount offline.
   **2026-12-16, measured on the robot (still, head checked straight):** the Mid-360's own IMU and the SLAM floor
   agree (LiDAR pitch -2.93 / -2.91 deg to gravity), the torso is at about -1.4 deg (pelvis IMU + waist FK, torso
   IMU `/secondary_imu`; they differ by ~1 deg among themselves). LiDAR to torso is thus about -1.5 deg: `robot_xml`
   (0 deg) fits, `unitree_urdf` (+2.93 deg) is off by ~4.4 deg and raised the "head off the URDF" warning. The
   executor's default is now `robot_xml` (sims and tests keep `unitree_urdf`); the start-up calibration takes the rest.
   **Fitted the same day** (`tools/mount_fit.py`: the lidar's own arms and shoulders on the model posed per scan,
   bag `02_arm_motions`, 60 still scans, 11k points, 4.6 mm median): `robot_xml` rotated by roll -1.07, pitch -2.93,
   yaw +0.96 deg about the torso axes, moved (-0.1, -0.2, -1.9) cm — mount `fit_2026_12_16`, the executor's default
   since. Both starting mounts converge to it; the IMU calibration agrees in roll/pitch (-1.0 / -2.5 deg). The pitch
   is Unitree's 2.93 deg with the opposite sign in our chain's convention; the height rests mostly on the shoulders.
4. ~~**`/lowcmd` QoS and type**~~: on the robot `unitree_hg/msg/LowCmd`, 2 vendor publishers (RELIABLE), 1 subscriber.
5. ~~**Development mode**~~: verified 2026-10-21 (remote, on the gantry): `/lowcmd` silent afterwards. Was: confirm on our G1 how the vendor controller is released (remote, or MotionSwitcher
   `ReleaseMode`); the executor deliberately never switches modes itself. Check: after the switch `/lowcmd`
   has no vendor publishers left. On the gantry only (the robot goes limp).
