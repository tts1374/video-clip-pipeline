#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")"
PI_USER="${PI_USER:-${SUDO_USER:-$(id -un)}}"
PI_GROUP="${PI_GROUP:-$(id -gn -- "$PI_USER")}"
WORKER_DIR="$(cd -- "${WORKER_DIR:-$SRC_DIR/..}" && pwd -P)"

if [[ "$PI_USER$PI_GROUP$WORKER_DIR" == *[[:cntrl:]]* ]]; then
    printf '%s\n' 'PI_USER, PI_GROUP, and WORKER_DIR must not contain control characters.' >&2
    exit 1
fi

escape_replacement() {
    printf '%s' "$1" | sed 's/[\\&|]/\\&/g'
}

# systemd expands specifiers in both paths and parses quotes in ExecStart.
unit_dir="${WORKER_DIR//%/%%}"
exec_dir="${unit_dir//\\/\\\\}"
exec_dir="${exec_dir//\"/\\\"}"
service_file="$(mktemp)"
trap 'rm -f -- "$service_file"' EXIT
sed -e "s|^User=__PI_USER__$|User=$(escape_replacement "$PI_USER")|" \
    -e "s|^Group=__PI_GROUP__$|Group=$(escape_replacement "$PI_GROUP")|" \
    -e "s|^WorkingDirectory=__WORKER_DIR__$|WorkingDirectory=$(escape_replacement "$unit_dir")|" \
    -e "/^ExecStart=/s|__WORKER_DIR__|$(escape_replacement "$exec_dir")|" \
    "$SRC_DIR/video-clip-worker.service" > "$service_file"

sudo install -m 0644 "$service_file" /etc/systemd/system/video-clip-worker.service
sudo install -m 0644 "$SRC_DIR/video-clip-worker.timer" /etc/systemd/system/video-clip-worker.timer
sudo systemctl daemon-reload
sudo systemctl enable --now video-clip-worker.timer
systemctl status video-clip-worker.timer --no-pager
systemctl list-timers video-clip-worker.timer --no-pager
