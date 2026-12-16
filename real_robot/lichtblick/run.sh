#!/usr/bin/env bash
# The G1 viewer on this laptop: Lichtblick (open fork of Foxglove Studio) as a static site in a container, connected to
# the robot's foxglove_bridge through an SSH tunnel. Open http://localhost:8090 (connects and installs g1-layout.json
# with the "G1 demo" panel by itself).
#
#   run.sh [start|stop|tunnel]      start = tunnel (if missing) + viewer
#
# Image: zurba/lichtblick (zurbagan_work/zurba-ros-main/docker/lichtblick.Dockerfile: Lichtblick + its static-extension
# loader, which serves extensions/ to every user). Robot: G1_HOST (ssh alias, default humo-grigory-g1); the robot side
# is `g1.sh viz start` (foxglove_bridge on the robot's 127.0.0.1:8765).
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
host=${G1_HOST:-humo-grigory-g1}
port=${G1_LICHTBLICK_PORT:-8090}
name=g1-lichtblick
image=${G1_LICHTBLICK_IMAGE:-zurba/lichtblick:latest}

tunnel() {
  if ss -ltn | grep -q '127.0.0.1:8765 '; then echo "tunnel: 127.0.0.1:8765 already listening"; return; fi
  ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8765:127.0.0.1:8765 "$host"
  echo "tunnel: 127.0.0.1:8765 -> $host:8765"
}

link_check() {   # the laptop's side of the viewer link (16 Dec: both ends on 2.4 GHz -> ~0.4 MB/s, the viewer lagged)
  local ip dev link freq sig
  ip=$(getent hosts "$(ssh -G "$host" 2>/dev/null | awk '/^hostname /{print $2; exit}')" | awk '{print $1; exit}')
  dev=$(ip route get "$ip" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)
  [ -n "$dev" ] || { echo "link: no route to $host"; return 0; }
  link=$(iw dev "$dev" link 2>/dev/null || true)
  if ! printf '%s\n' "$link" | grep -q '^Connected'; then echo "link: $dev (wired) -> $host ($ip)"; return 0; fi
  freq=$(printf '%s\n' "$link" | sed -n 's/^[[:space:]]*freq: \([0-9]*\).*/\1/p'); sig=$(printf '%s\n' "$link" | sed -n 's/^[[:space:]]*signal: \(-\{0,1\}[0-9]*\).*/\1/p')
  echo "link: $dev $(printf '%s\n' "$link" | sed -n 's/^[[:space:]]*SSID: //p'), $freq MHz, signal $sig dBm -> $host ($ip)"
  [ "${freq:-0}" -ge 3000 ] || echo "WARNING: the laptop reaches the robot over 2.4 GHz: the viewer may lag (5 GHz or a cable)"
  local rtt; rtt=$(ping -c 3 -q -W 1 "$ip" 2>/dev/null | sed -n 's/^rtt .* = [0-9.]*\/\([0-9.]*\)\/.*/\1/p' || true)
  if [ -n "$rtt" ]; then echo "link: ping avg $rtt ms"; else echo "link: the robot does not answer ping"; fi
}

case "${1:-start}" in
  start)
    link_check
    tunnel
    python3 "$here/make_layout.py"
    [ -d "$here/g1_meshes" ] || uv run --no-project --with fast-simplification --with numpy-stl python3 "$here/make_robot_meshes.py"
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" --network host -e G1_LICHTBLICK_PORT="$port" \
      -v "$here/g1-layout.json:/lichtblick/default-layout.json:ro" -v "$here/g1-layout.json:/src/g1.json:ro" \
      -v "$here/extensions:/src/zurba-extensions:ro" -v "$here/Caddyfile:/etc/caddy/Caddyfile:ro" \
      -v "$here/g1_meshes:/src/g1_meshes:ro" \
      "$image" caddy run --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null
    python3 "$here/patch_bundle.py" "$name"     # the 3D panel: three tool buttons instead of one hold-for-menu button
    echo "viewer: http://localhost:$port"
    ;;
  stop) docker rm -f "$name" >/dev/null 2>&1 && echo "viewer stopped" || true ;;
  tunnel) tunnel ;;
  link) link_check ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
