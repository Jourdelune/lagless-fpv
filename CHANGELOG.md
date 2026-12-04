# Changelog

## 0.1.0 — 2026-12-03
First public release.
- Model `lagless_v1` (14.0 M params): 2× history canvas, lens-aware rotation, stick-driven pose branch, validity masks and
  smooth hole filling, freeze-safe history. Trained on 126 synthetic UE5 flights with a realistic link simulator.
- Real-time engine (arrival-time → capture-time bookkeeping, freeze detection, stick buffer).
- CLI: `demo`, `run`, `eval`, `calibrate`, `sticks`, `bench`. Outputs: window, virtual webcam, MJPEG web view, recording.
- 22 CPU tests + real-weights test, GitHub Actions.
