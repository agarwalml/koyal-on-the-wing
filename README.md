# Koyal — On the Wing

**A short film by Mehul Agarwal** · 44 seconds · 3840 × 2160 · 24 fps · Stereo

[![A koyal watching a butterfly on an illustrated branch](media/cover.jpg)](media/Koyal.mp4)

**[Watch or download the 4K viewing copy](media/Koyal.mp4)** · [Full-resolution cover](media/cover.jpg)

A saffron butterfly leads an Asian koel out of a shadow theatre and into a painting. When a shower catches them in a clay garden, the bird opens a wing to shelter its companion.

The film is drawn, animated, lit and scored with code. A small red eye, an ivory bill and a long tail carry the bird through five styles. The butterfly has a musical theme of its own. Listen for it in the pixel valley.

## Five scenes

| Time | Technique | Where to look |
| --- | --- | --- |
| 00:00 | Shadow puppetry | A backlit cutout with ornamental openings and moving rods. |
| 00:08 | Ink on paper | Layers of ink strokes, paper fibres, leaves and berries frame the landing. |
| 00:16 | Pixel animation | A 320 × 180 grid. Each cell fills a 12 × 12 block in the UHD frame. |
| 00:24 | Clay animation | Held poses, sculpted feathers and a hand-shaped bill in a rain shower. |
| 00:34 | Naturalistic 3D | Extra shutter samples soften fast wingbeats as the garden brightens. |

## Try a small piece

From the repository root, use Linux, Python 3.10 or 3.11 and the Cairo shared library. The two commands after installation run the tests and draw a board of fifteen pixel poses. Neither needs a GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v tests
python handheld.py
```

Open `spriteboard.png` to see the flight and landing.

## Render the film

The full build also needs Blender 4.3.2 with Cycles, an NVIDIA GPU with CUDA 12 runtime and toolkit, Bash, FFmpeg with libx264 and AAC, and ffprobe. The production render used an H100. Allow at least 20 GB for intermediate files. The Blender binary must be on PATH or specified in the `BLENDER` environment variable.

```bash
bash build.sh
```

The build redraws the scenery, synthesizes the soundtrack, projects the flight paths, renders the bird and composites 1,056 frames. It writes `Koyal-4K.mp4` in the project root and decodes the result to check the streams. A rebuild replaces earlier outputs in that directory. The viewing copy in `media/` is separately compressed for distribution.

After a build, these commands use the existing intermediate renders.

```bash
python film.py 117 308 436 709 1029
python film.py --compact
python verify.py Koyal-viewing-copy.mp4
```

The first command writes five small stills. The second writes a lower-bitrate 4K copy. The third checks the file and decodes both streams.

## How it works

- [bird.py](bird.py) builds the Blender geometry, wing joints, plumage, materials, lights and camera. [coordinates.sh](coordinates.sh) projects the butterfly and bill positions for the compositor.
- [ink.py](ink.py) draws the illustrated bird. [paper.py](paper.py) paints the botanical layers. [pinions.py](pinions.py) holds the twelve wing poses shared with [handheld.py](handheld.py). The perched pixel bird uses the supplied [sprite](koyal.png).
- [grove.py](grove.py) paints scrolling scenery. [compose.py](compose.py) uses CuPy to composite the layers, rain, light, focus and motion blur at UHD resolution.
- [timeline.py](timeline.py) holds motion cues on a 36-second base timeline. [film.py](film.py) inserts the eight-second pixel sequence and blends the transitions. [canvas.py](canvas.py) maps the original drawing coordinates onto the 4K raster.
- [song.py](song.py) synthesizes music, calls and rain at 48 kHz. [encode.py](encode.py) streams frames to FFmpeg and [verify.py](verify.py) checks the exported film.

Created with OpenAI Codex. Rendering and playback run without model APIs or API keys.
