"""Real-time runtime: frames arrive whenever the link delivers them, the display asks for "the present" at its own rate.

    engine = LaglessEngine(model, latency_ms=120, lens="fisheye:150")
    engine.push(frame_bgr)            # call whenever the receiver delivers a frame (any thread, any rate)
    engine.set_sticks(t, r, p, y)     # optional: latest pilot inputs (Betaflight convention, see sticks.py)
    out = engine.render()             # call at the display rate (30 Hz nominal) -> BGR uint8 640x480

How the model inputs are derived (they match training):
  capture time of a frame  = arrival time - latency      (latency = measured glass-to-glass delay, `lagless calibrate`)
  d_align (ticks)          = capture(new frame) - capture(previous frame), only on ticks where a new frame arrived, else 0
  d_pred  (ticks)          = now + lead - capture(newest frame)       (how far ahead the model must extrapolate)
  stale   (ticks)          = time since the last new frame beyond one frame period (link freeze), else 0
"""
import collections
import math
import threading
import time

import cv2
import numpy as np
import torch

from .model import H, W

TICK_HZ = 30.0                     # the model was trained on a 30 fps tick


def parse_lens(spec):
    """'rect:120' / 'fisheye:150' / (kind, hfov_rad) -> (kind, hfov_rad). FOV is horizontal, of the 4:3 640x480 image."""
    if isinstance(spec, (tuple, list)):
        return int(spec[0]), float(spec[1])
    kind, deg = spec.split(':')
    kind = kind.strip().lower()
    if kind not in ('rect', 'rectilinear', 'fish', 'fisheye'):
        raise ValueError(f'unknown lens kind {kind!r} (use rect:<deg> or fisheye:<deg>)')
    deg = float(deg)
    if not 60 <= deg <= 190:
        raise ValueError(f'lens FOV {deg} deg out of the trained range (rectilinear 90-150, fisheye 115-185)')
    return (1 if kind.startswith('fish') else 0), math.radians(deg)


def mount_matrix(uptilt_deg):
    """body-from-camera rotation (columns fwd, left, up) for a camera tilted up by `uptilt_deg` (FPV cameras: 0-50 deg)."""
    t = math.radians(uptilt_deg)
    fwd = np.array([math.cos(t), 0.0, math.sin(t)])
    left = np.array([0.0, 1.0, 0.0])
    up = np.cross(fwd, left)
    return np.stack([fwd, left, up], 1).astype(np.float32)


def to_model_frame(frame_bgr, crop_43=True):
    """any capture resolution -> RGB float tensor (1,3,480,640). 16:9 sources are centre-cropped to 4:3 by default."""
    h, w = frame_bgr.shape[:2]
    if crop_43 and abs(w / h - 4 / 3) > 0.02:
        if w / h > 4 / 3:
            nw = int(round(h * 4 / 3)); x0 = (w - nw) // 2
            frame_bgr = frame_bgr[:, x0:x0 + nw]
        else:
            nh = int(round(w * 3 / 4)); y0 = (h - nh) // 2
            frame_bgr = frame_bgr[y0:y0 + nh]
    if frame_bgr.shape[:2] != (H, W):
        interp = cv2.INTER_AREA if frame_bgr.shape[0] > H else cv2.INTER_CUBIC
        frame_bgr = cv2.resize(frame_bgr, (W, H), interpolation=interp)
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255).unsqueeze(0)


class LaglessEngine:
    def __init__(self, model, device='cuda', latency_ms=100.0, lens='rect:120', uptilt_deg=25.0, lead_ms=0.0,
                 dtype=torch.float16, crop_43=True, max_pred_ms=3000.0):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == 'cuda' else torch.float32
        self.latency = latency_ms / 1000.0
        self.lead = lead_ms / 1000.0
        self.max_pred = max_pred_ms / 1000.0
        self.crop_43 = crop_43
        kind, hfov = parse_lens(lens)
        self.lens_t = torch.tensor([[float(kind), hfov]], device=self.device)
        self.mount_t = torch.from_numpy(mount_matrix(uptilt_deg)).reshape(1, 9).to(self.device)
        self._lock = threading.Lock()
        self._sticks = collections.deque(maxlen=16)
        self._sticks_ok = False
        self._last_sticks = np.array([0.0, 0.0, 0.0, 0.0], np.float32)
        self.reset()

    # ------------------------------------------------------------------ inputs
    def reset(self):
        with self._lock:
            self.state = self.model.init_state(1, self.device)
            self._pending = None          # (tensor, capture_time) of a frame not yet consumed by render()
            self._newest = None           # (tensor, capture_time) of the newest consumed frame
            self._prev_capture = None
            self._last_arrival = None
            self._sticks.clear()
            for _ in range(16):
                self._sticks.append(self._last_sticks.copy())
            self.frames_in = 0
            self.renders = 0

    def push(self, frame_bgr, t_arrival=None):
        """a new frame from the video link. `t_arrival`: time.monotonic() at reception (default: now)."""
        t = time.monotonic() if t_arrival is None else t_arrival
        x = to_model_frame(frame_bgr, self.crop_43)
        with self._lock:
            self._pending = (x, t - self.latency)
            self._last_arrival = t
            self.frames_in += 1

    def set_latency(self, latency_ms):
        self.latency = latency_ms / 1000.0

    def set_sticks(self, throttle, roll, pitch, yaw):
        """latest pilot inputs: throttle in [0,1]; roll/pitch/yaw in [-1,1] with the usual radio convention
        (roll right +, pitch forward / nose down +, yaw right +). Call at any rate; sampled at each render tick."""
        # the network was trained in a body frame where positive yaw rate is a LEFT turn
        self._last_sticks = np.array([np.clip(throttle, 0, 1), np.clip(roll, -1, 1), np.clip(pitch, -1, 1),
                                      -np.clip(yaw, -1, 1)], np.float32)
        self._sticks_ok = True

    # ------------------------------------------------------------------ output
    @torch.no_grad()
    def render(self, now=None, return_tensor=False):
        """the predicted present frame (BGR uint8 640x480), or None before the first frame."""
        now = time.monotonic() if now is None else now
        with self._lock:
            pending, self._pending = self._pending, None
            last_arrival = self._last_arrival
            self._sticks.append(self._last_sticks.copy())
            sticks = np.stack(self._sticks)
        if pending is None and self._newest is None:
            return None
        tick = 1.0 / TICK_HZ
        if pending is not None:
            d_align = 0.0 if self._newest is None else max(0.0, (pending[1] - self._newest[1]) / tick)
            d_align = max(d_align, 1e-3) if self._newest is not None else 0.0       # >0 marks "a new frame arrived"
            self._newest = pending
            stale = 0.0
        else:
            d_align = 0.0
            gap = now - last_arrival
            stale = gap / tick if gap > 1.5 * tick else 0.0
        recv, cap = self._newest
        d_pred = min(max(0.0, (now + self.lead - cap)), self.max_pred) / tick
        dev = self.device
        f = lambda v: torch.tensor([float(v)], device=dev)
        ctrl = torch.from_numpy(sticks)[None].to(dev)
        ok = f(1.0 if self._sticks_ok else 0.0)
        with torch.autocast(dev.type, dtype=self.dtype, enabled=dev.type == 'cuda'):
            out, _, self.state = self.model.step(recv.to(dev, non_blocking=True), self.state, f(d_align), f(d_pred), f(stale),
                                                 ctrl, ok, self.lens_t, self.mount_t)
        self.renders += 1
        self.last_info = dict(d_align=d_align, d_pred_ms=d_pred * tick * 1000, stale_ms=stale * tick * 1000)
        out = out.float().clamp(0, 1)
        if return_tensor:
            return out
        img = (out[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        return np.ascontiguousarray(img[:, :, ::-1])
