#!/bin/bash
set -euo pipefail

if (( $# )); then
    exec lawyer-ai "$@"
fi

# Retain the app's loopback-only bind and forward raw HTTP without rewriting headers.
lawyer-ai serve --port 7861 &
app_pid=$!
socat TCP-LISTEN:7860,bind=0.0.0.0,reuseaddr,fork TCP:127.0.0.1:7861 &
relay_pid=$!

stop() {
    kill -TERM "$app_pid" "$relay_pid" 2>/dev/null || true
    wait "$app_pid" "$relay_pid" 2>/dev/null || true
}
trap stop EXIT
trap 'exit 0' TERM INT
wait -n "$app_pid" "$relay_pid"
