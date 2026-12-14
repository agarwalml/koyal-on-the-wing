#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for command_name in "${BLENDER:-blender}" ffmpeg ffprobe python; do
  if ! command -v "$command_name" >/dev/null; then
    echo "Missing executable $command_name" >&2
    exit 1
  fi
done
mkdir -p frames layers plus minus
echo "Drawing the scenery and synthesizing the soundtrack"
python grove.py 0 1 2 3
python paper.py
python song.py
echo "Projecting the flight paths"
bash coordinates.sh
for i in 0 1 2 3 4 5; do
  echo "Rendering pass $((i + 1)) of 6"
  bash pass.sh "$i"
done
echo "Compositing the film"
python film.py
python verify.py
