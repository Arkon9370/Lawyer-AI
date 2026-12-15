#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python3.12}" "$root/scripts/build.py" "$@"
