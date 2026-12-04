# Contributing

The most valuable contribution right now: **real footage**. The model was trained on synthetic flights only.
If you fly with LagLess, please open an issue ("Real-flight report") with:
- your link (analog / DJI / Walksnail / HDZero / network), capture device, measured latency (`lagless calibrate`);
- lens (`--lens`) and whether you used `--sticks`;
- a short screen recording (`--record out.mp4`, side-by-side view) and what looked wrong.

Code contributions: `pip install -e ".[dev,all]"`, run `pytest`, keep the CPU tests fast (< 1 min) and offline.
