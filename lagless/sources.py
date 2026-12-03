"""Video sources. Each source runs a reader thread and calls `on_frame(frame_bgr, t_arrival)` for every NEW frame.

- CaptureSource : USB video grabber / HDMI capture card (device index or /dev/videoN), RTSP / UDP / HTTP stream, video file
- DemoSource    : plays a clean recorded flight through a simulated analog link (noise + variable latency + freezes);
                  no drone needed, and the ground truth is available for side-by-side display
"""
import json
import os
import random
import threading
import time

import cv2
import numpy as np
import torch

from .simulate import LinkSim, analog_degrade


def _open(spec):
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        cap = cv2.VideoCapture(int(spec))
    else:
        cap = cv2.VideoCapture(spec)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open video source {spec!r}')
    return cap


class CaptureSource:
    """Live (or file) video. Repeated identical frames - what most grabbers output while the link is frozen or between
    interlaced fields - are NOT forwarded: the engine then knows the link is stale."""

    def __init__(self, spec, on_frame, width=None, height=None, realtime_file=True, dup_threshold=0.6):
        self.spec, self.on_frame = spec, on_frame
        self.cap = _open(spec)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.is_file = isinstance(spec, str) and os.path.exists(spec)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime_file = realtime_file
        self.dup_threshold = dup_threshold
        self.running = False
        self.n_frames = self.n_dups = 0

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        prev_small, t_next = None, time.monotonic()
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:
                    self.running = False
                    break
                time.sleep(0.005)
                continue
            if self.is_file and self.realtime_file:
                t_next += 1.0 / self.fps
                time.sleep(max(0.0, t_next - time.monotonic()))
            t = time.monotonic()
            small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev_small is not None and np.abs(small - prev_small).mean() < self.dup_threshold:
                self.n_dups += 1
                continue
            prev_small = small
            self.n_frames += 1
            self.on_frame(frame, t)

    def stop(self):
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=2)
        self.cap.release()


def load_demo(path):
    """a demo flight: <name>.mp4 (clean 640x480 frames) + <name>.json (fps, lens, uptilt, sticks per frame)."""
    meta = json.load(open(os.path.splitext(path)[0] + '.json'))
    cap = _open(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, meta


class DemoSource:
    """Plays a clean flight at 30 fps through a simulated analog link. Frames reach the engine late (variable latency,
    congestion, freezes) and degraded (analog noise). `truth(t)` gives the true present frame for comparison."""

    def __init__(self, path, on_frame, noise=0.35, seed=0, max_lat_ticks=12.0, loop=True, device='cpu'):
        self.frames, self.meta = load_demo(path)
        self.device = device
        self.on_frame, self.noise, self.loop = on_frame, noise, loop
        self.fps = float(self.meta.get('fps', 30))
        self.rng = random.Random(seed)
        self.link = LinkSim(self.rng, max_lat_ticks)
        self.running = False
        self.t0 = None
        self.newest_sent = -1
        self.freeze = 0
        self._noisy_cache = {}

    def index(self, t):
        i = int((t - self.t0) * self.fps)
        return i % len(self.frames) if self.loop else min(i, len(self.frames) - 1)

    def truth(self, t):
        return self.frames[self.index(t)]

    def sticks(self, t):
        s = self.meta.get('sticks')
        return None if not s else s[self.index(t)]

    def latency_ms(self):
        """the link's CURRENT base latency (what a pilot would calibrate) - the engine is given this, not the jitter."""
        return self.link.base * 1000.0 / self.fps

    def _degrade(self, i):
        if i not in self._noisy_cache:
            x = torch.from_numpy(np.ascontiguousarray(self.frames[i][:, :, ::-1])).permute(2, 0, 1).float()[None, None].to(self.device) / 255
            y, _ = analog_degrade(x, strength=torch.tensor([[self.noise]], device=self.device))
            self._noisy_cache = {i: (y[0, 0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)}
        return self._noisy_cache[i]

    def start(self):
        self.running = True
        self.t0 = time.monotonic()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        tick = 0
        while self.running:
            t_tick = self.t0 + tick / self.fps
            time.sleep(max(0.0, t_tick - time.monotonic()))
            L = self.link.latency(tick)
            cand = max(0, int(tick - round(L)))
            if self.freeze > 0:
                self.freeze -= 1
            else:
                self.freeze = self.link.freeze()
            if self.freeze == 0 and cand > self.newest_sent:
                self.newest_sent = cand
                # the frame captured at `cand` arrives now
                self.on_frame(self._degrade(cand % len(self.frames)), time.monotonic())
            tick += 1
            if not self.loop and tick >= len(self.frames):
                self.running = False

    def stop(self):
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=2)
