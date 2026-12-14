#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec "${BLENDER:-blender}" -b -t 5 --python-exit-code 1 -P bird.py -- "$@"
