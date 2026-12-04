<div align="center">

# LagLess FPV

[![tests](https://github.com/Jourdelune/lagless-fpv/actions/workflows/tests.yml/badge.svg)](https://github.com/Jourdelune/lagless-fpv/actions/workflows/tests.yml)
[![model](https://img.shields.io/badge/%F0%9F%A4%97%20model-Jour%2Flagless--fpv-yellow)](https://huggingface.co/Jour/lagless-fpv)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.9%2B-informational)
![speed](https://img.shields.io/badge/RTX%204070-70%20fps%20%40%20640%C3%97480-brightgreen)

**See the present, not the past.**
Real-time AI for FPV ground stations: it cleans a noisy analog feed *and* predicts the frame your camera is seeing **now**,
hiding link latency and freezes.

![demo](docs/demo.gif)

*Left: what the pilot gets (heavy analog noise, ~130-230 ms late). Middle: LagLess. Right: the truth at that instant.
184° fisheye, held-out flight never seen in training.*

**▶ [Watch the 36 s demo video](docs/demo.mp4)** (1920×480 native resolution · suburb fisheye, desert, snow · held-out
flights through a bad simulated analog link) · [4K version](https://huggingface.co/Jour/lagless-fpv/resolve/main/docs/demo_4k.mp4)

[Model on 🤗 Hugging Face](https://huggingface.co/Jour/lagless-fpv) · [How it works](docs/how-it-works.md) · [Hardware setups](docs/hardware.md)

</div>

---

## Why

Every FPV link is late. Analog is "only" 20-40 ms glass-to-glass, but long-range, digital, relayed, networked or
recorded-then-streamed links easily reach 100-500 ms, with jitter and freezes. Your brain flies the drone where it
*was*. LagLess runs on the ground station between the receiver and your screen / goggles / OBS and:

- **denoises** analog snow, line jitter, colour bleed and dropouts, using the history of the flight;
- **extrapolates to the present**: it moves the clean history to where the camera is *now*, using the video motion and,
  if you plug your radio in, **your stick inputs** (the ground station knows them before the video shows their effect);
- **survives freezes**: when the link drops for 33 ms ... seconds, the view keeps moving with your sticks instead of
  freezing, then re-syncs smoothly;
- handles **any lens** from 90° rectilinear to ~180° fisheye, at **640×480, 60-70 fps on an RTX 4070** (0.4 GB VRAM).

## How it works (30 s version)

```mermaid
flowchart LR
    RX["📡 receiver / capture card<br/>noisy frame, L ms late"] --> T
    ST["🎮 radio sticks<br/>(known up to now)"] --> P
    subgraph LagLess ["LagLess (14 M params, ~15 ms on a 4070)"]
        T["transformer on 40×30 tokens<br/>+ recurrent memory"] --> M["motion: align history,<br/>extrapolate to now<br/>(lens-aware 3D rotation + flow)"]
        P["stick → camera-rotation MLP"] --> M
        H[("clean history canvas<br/>stored at 2× resolution")] --> M
        M --> F["fuse new frame<br/>(denoise) + refine"]
        F --> H
    end
    F --> OUT["🖥️ present frame<br/>window · virtual cam · web"]
```

Pixels are **moved**, not redrawn: a clean high-resolution history of the flight is re-projected to where the camera is
*now*, so the output stays sharp. Details in [docs/how-it-works.md](docs/how-it-works.md).

## Quick start (no drone needed)

```bash
pip install "lagless-fpv @ git+https://github.com/Jourdelune/lagless-fpv"
lagless demo                      # downloads the model + a demo flight, plays it through a simulated bad link
lagless demo --name desert_rect --seed 1   # other clip, other link "personality" (latency, congestion, freezes)
```

Keys: `q` quit · `v` side-by-side / AI only · `r` reset · `+`/`-` adjust latency by 10 ms.

## With your drone

```bash
# 1. find your capture device (USB grabber / HDMI capture card): usually 0
# 2. measure your real latency: point the FPV camera at the window that flashes
lagless calibrate --source 0
# 3. fly
lagless run --source 0 --latency 120 --lens fisheye:150 --uptilt 30
```

| option | what to put |
|---|---|
| `--source` | camera index, `/dev/video2`, a file, `rtsp://...`, `udp://@:5600` (anything OpenCV opens) |
| `--latency` | glass-to-glass delay in ms, from `lagless calibrate` (adjust live with `+`/`-`) |
| `--lens` | `rect:<hfov>` or `fisheye:<hfov>`: horizontal FOV of the 4:3 image (16:9 inputs are centre-cropped to 4:3) |
| `--uptilt` | camera tilt in degrees (helps the stick-driven prediction) |
| `--sticks` | read your radio over USB (EdgeTX/OpenTX "USB Joystick"); check axes with `lagless sticks` |
| `--virtualcam` | publish the AI view as a webcam: OBS, recording, VR / preview software |
| `--web 8080` | MJPEG stream: open `http://<pc-ip>:8080` on a phone, a headset browser, another PC |
| `--record out.mp4` | save what you see |
| `--fps 60` | render faster than the video arrives (experimental: VR headsets / high-refresh screens) |

More: [docs/hardware.md](docs/hardware.md) (analog receivers, capture cards, digital systems, goggles, radios).

### As a library

```python
from lagless import LaglessEngine, load_model

engine = LaglessEngine(load_model(device="cuda"), "cuda", latency_ms=120, lens="fisheye:150", uptilt_deg=30)
engine.push(frame_bgr)                     # whenever the receiver delivers a frame
engine.set_sticks(throttle, roll, pitch, yaw)   # optional, any rate
present = engine.render()                  # at your display rate -> 640x480 BGR
```

## How well does it work?

`lagless eval` replays held-out flights (never seen in training) through the simulated link (analog noise 0.35,
variable latency, congestion, freezes) on simulated time, and scores every displayed frame against the true present
frame (PSNR, higher is better; 40 s per run, range over 3 link seeds):

| flight | lens | **LagLess** | clean-but-late frame* | what the pilot sees (noisy + late) |
|---|---|---|---|---|
| suburb | fisheye 176° | **17.3 - 18.2 dB** | 15.7 - 16.7 dB | 15.0 - 15.7 dB |
| desert | rectilinear 139° | **31.9 - 33.9 dB** | 31.1 - 33.2 dB | 22.2 - 22.5 dB |
| snow | fisheye 184° | 21.6 - 23.1 dB | **24.0 - 26.0 dB** | 19.7 - 20.5 dB |

\* an ideal noise-free but late feed, which the pilot does not have. LagLess always beats the real pilot view; on the
184° fisheye (edge of the trained range) it does not yet beat a perfectly clean late frame.

On the research test set (9 held-out flights × 3 lenses, 10-400 ms base latency + freezes): +1.5 to +2.7 dB over the
clean-but-late frame for 133-500 ms of latency, perceptual distance (LPIPS) 55-67 % lower than the pilot view,
frame-to-frame stability equal to the delayed feed. Full numbers in the [model card](https://huggingface.co/Jour/lagless-fpv).

## Limits (read before flying)

- **Trained on synthetic data only** (photoreal Unreal Engine 5 scenes, simulated quad physics, simulated analog noise).
  It has **not been validated on real footage yet**: expect a domain gap (real sensors, real noise, motion blur, props in view).
  Feedback with real recordings is very welcome.
- **Fast motion + long latency** is the hard case: content entering the frame was never seen, it is filled smoothly,
  and fine textures (trees, tiles) can look painted.
- Freezes longer than ~1 s: the prediction drifts; the view re-syncs when frames come back.
- 640×480, 4:3. Higher resolutions are downscaled.
- This is a **visual aid**. Never rely on it for safety-critical flying; keep line of sight and follow your local rules.

## Development

```bash
git clone https://github.com/Jourdelune/lagless-fpv && cd lagless-fpv
pip install -e ".[dev,all]"
pytest                                    # 22 CPU tests, ~20 s, no download
LAGLESS_WEIGHTS=path/to/lagless_v1_fp16.safetensors pytest tests/test_real_weights.py
lagless bench                             # speed on your machine
```

Project layout: `lagless/model.py` (network), `lagless/engine.py` (real-time timing logic), `lagless/sources.py`
(capture + demo link simulator), `lagless/sticks.py`, `lagless/outputs.py` (window, virtual cam, web, recorder),
`lagless/cli.py`.

## License

Code: Apache-2.0. Weights: see the [model card](https://huggingface.co/Jour/lagless-fpv).
