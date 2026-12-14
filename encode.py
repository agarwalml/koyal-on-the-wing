"""Stream BGR frames into an H.264 master or a smaller UHD viewing copy."""

from pathlib import Path
import subprocess
from canvas import W, H

FRAMES = 1056
FPS = 24


def write_movie(frames, destination="Koyal-4K.mp4", compact=False):
    options = (
        ["-crf", "19", "-maxrate", "8400k", "-bufsize", "16000k"]
        if compact
        else ["-crf", "15"]
    )
    temporary = Path(destination).with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        "score.wav",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads:v",
        "10",
        *options,
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-metadata",
        "title=Koyal — On the Wing",
        "-metadata",
        "artist=Mehul Agarwal",
        str(temporary),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for k in range(FRAMES):
            data = memoryview(frames(k)).cast("B")
            if len(data) != W * H * 3:
                raise ValueError(f"Unexpected frame size for frame {k}")
            ff.stdin.write(data)
            if k % 24 == 0:
                print(f"Encoded {k//24} s", flush=True)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("FFmpeg did not finish the film")
    temporary.replace(destination)
