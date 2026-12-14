"""Validate a finished copy without loading the Blender or CuPy libraries."""

from pathlib import Path
import json
import subprocess
import sys

from canvas import W, H
from encode import FPS, FRAMES


def verify(path):
    metadata = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )
    streams = {s["codec_type"]: s for s in metadata["streams"]}
    video, audio = streams["video"], streams["audio"]
    expected = {
        "width": W,
        "height": H,
        "codec_name": "h264",
        "nb_frames": str(FRAMES),
        "avg_frame_rate": f"{FPS}/1",
        "pix_fmt": "yuv420p",
        "color_space": "bt709",
    }
    for key, value in expected.items():
        if video.get(key) != value:
            raise ValueError(f"{path} has {key}={video.get(key)!r}, expected {value!r}")
    if (audio["codec_name"], audio["sample_rate"], audio["channels"]) != (
        "aac",
        "48000",
        2,
    ):
        raise ValueError(f"Unexpected audio in {path}")
    if (
        max(abs(float(stream["duration"]) - FRAMES / FPS) for stream in [audio, video])
        > 1 / FPS
    ):
        raise ValueError(f"Audio or video duration mismatch in {path}")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        check=True,
    )
    print(
        f"{path} passed full decode, {W} × {H}, {FRAMES} frames at {FPS} fps, stereo audio"
    )


if __name__ == "__main__":
    for filename in sys.argv[1:] or ["Koyal-4K.mp4"]:
        verify(Path(filename))
