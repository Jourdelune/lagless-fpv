"""Simulators used by the demo mode (no drone needed) and by the tests: analog video degradation and a realistic
video link (latency, congestion episodes, freezes). They are the ones the model was trained with."""
import math
import random

import torch
import torch.nn.functional as F

def analog_degrade(x, strength=None, gen=None, scale=None):
    """x: float (B,F,3,H,W) in [0,1]. Per-clip link quality q in [0,1] drifting over time; returns degraded frames + quality."""
    B, Fn, C, Hh, Ww = x.shape
    dev = x.device
    sc = (Ww / 128.0) if scale is None else scale
    if strength is None:
        strength = torch.rand(B, 1, device=dev) ** 2.5 * 0.85      # mostly clean-ish links, a tail of very bad ones
    # per-frame quality: random walk around the clip strength, with occasional bursts
    walk = torch.cumsum(torch.randn(B, Fn, device=dev) * 0.08, 1)
    q = (strength + walk - walk.mean(1, keepdim=True)).clamp(0, 1)
    burst = (torch.rand(B, Fn, device=dev) < 0.03).float()
    q = torch.maximum(q, burst * (0.6 + 0.4 * torch.rand(B, Fn, device=dev)))
    qq = q[..., None, None, None]
    y = x
    # luma/chroma: desaturate + chroma bleed (horizontal blur of chroma)
    lum = (y * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 1, 3, 1, 1)).sum(2, keepdim=True)
    chroma = y - lum
    kw = int(7 * sc) | 1
    ch = chroma.reshape(B * Fn, C, Hh, Ww)
    ch = F.avg_pool2d(F.pad(ch, (kw // 2, kw // 2, 0, 0), mode='replicate'), (1, kw), 1).reshape(B, Fn, C, Hh, Ww)
    sat = 1.0 - 0.5 * qq * torch.rand(B, 1, 1, 1, 1, device=dev)
    shift = int(torch.randint(-2, 3, (1,)).item() * sc)
    ch = torch.roll(ch, shifts=shift, dims=-1)
    y = lum + ch * sat
    # line jitter (horizontal per-row shifts), strong rows on sync loss
    ss = sc ** 0.5          # line jitter / tears grow with sqrt(resolution): a few px at 640 wide, as on real analog links
    rows = torch.randn(B, Fn, Hh, device=dev) * (0.6 + 4.0 * q[..., None] ** 2) * ss
    tear = (torch.rand(B, Fn, Hh, device=dev) < 0.02 * q[..., None] / sc).float() * torch.randn(B, Fn, 1, device=dev) * 20 * ss
    rows = rows + torch.cumsum(tear, -1) * (torch.rand(B, Fn, 1, device=dev) < 0.3).float()
    gx = torch.linspace(-1, 1, Ww, device=dev).view(1, 1, Ww, 1).expand(B * Fn, Hh, Ww, 1)
    gy = torch.linspace(-1, 1, Hh, device=dev).view(1, Hh, 1, 1).expand(B * Fn, Hh, Ww, 1)
    gx = gx + (rows.reshape(B * Fn, Hh, 1, 1) * 2 / Ww)
    y = F.grid_sample(y.reshape(B * Fn, C, Hh, Ww), torch.cat([gx, gy], -1), padding_mode='border', align_corners=True).reshape(B, Fn, C, Hh, Ww)
    # noise: luma grain (horizontally correlated), chroma noise, snow speckles
    n1 = torch.randn(B * Fn, 1, Hh, Ww, device=dev)
    k1 = max(3, int(3 * sc) | 1)
    n1 = F.avg_pool2d(F.pad(n1, (k1 // 2, k1 // 2, 0, 0), mode='replicate'), (1, k1), 1).reshape(B, Fn, 1, Hh, Ww)
    n2 = torch.randn(B, Fn, 3, Hh, Ww, device=dev)
    y = y + n1 * (0.02 + 0.22 * qq) + n2 * (0.01 + 0.08 * qq)
    snow = (torch.rand(B, Fn, 1, Hh, Ww, device=dev) < 0.12 * qq ** 2).float()
    y = y * (1 - snow) + snow * torch.rand(B, Fn, 1, Hh, Ww, device=dev)
    # rolling brightness bar + exposure/contrast wobble
    yy = torch.linspace(0, 1, Hh, device=dev).view(1, 1, 1, Hh, 1)
    phase = torch.rand(B, 1, 1, 1, 1, device=dev) + torch.arange(Fn, device=dev).view(1, Fn, 1, 1, 1) * 0.07
    bar = 1 + 0.25 * qq * torch.sin(2 * math.pi * (yy + phase))
    y = y * bar
    gain = 1 + (torch.rand(B, Fn, 1, 1, 1, device=dev) - 0.5) * 0.3 * (0.3 + qq)
    y = (y - 0.5) * gain + 0.5
    # complete dropouts on the worst frames: static or black
    drop = (q > 0.93).float()[..., None, None, None] * (torch.rand(B, Fn, 1, 1, 1, device=dev) < 0.7).float()
    static = torch.rand(B, Fn, 1, Hh, Ww, device=dev).expand(-1, -1, 3, -1, -1)
    static = torch.where(torch.rand(B, Fn, 1, 1, 1, device=dev) < 0.5, static, torch.zeros_like(static))
    y = y * (1 - drop) + static * drop
    return y.clamp(0, 1), q


def _lu(rng, a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))


class LinkSim:
    def __init__(self, rng, max_lat=12.0):
        self.rng = rng
        self.base = 0.0 if rng.random() < 0.1 else _lu(rng, 0.3, max_lat)
        self.drift_amp = rng.uniform(0, 0.4 * self.base + 1.0)
        self.drift_f = rng.uniform(0.005, 0.1)
        self.phase = rng.uniform(0, 6.28)
        self.jitter = rng.uniform(0, 1.5) if rng.random() < 0.8 else 0.0
        self.cong_rate = _lu(rng, 1e-4, 6e-3)
        self.freeze_rate = _lu(rng, 3e-4, 1e-2)
        self.cong = None                                       # (start tick, duration, amplitude)

    def latency(self, t):
        rng = self.rng
        if self.cong is None and rng.random() < self.cong_rate:
            self.cong = (t, _lu(rng, 15, 300), _lu(rng, 2, 12))
        extra = 0.0
        if self.cong is not None:
            t0, dur, amp = self.cong
            s = (t - t0) / dur
            if s >= 1:
                self.cong = None
            else:
                extra = amp * min(1.0, s * 5, (1 - s) * 5)     # ramp up, hold, ramp down
        return max(0.0, self.base + self.drift_amp * math.sin(self.drift_f * t + self.phase) + rng.gauss(0, self.jitter) + extra)

    def freeze(self):
        """0, or the length (ticks) of a link drop starting now."""
        if self.rng.random() < self.freeze_rate:
            return int(round(_lu(self.rng, 1, 120)))
        return 0

    def warmup(self):
        return int(math.ceil(self.base + self.drift_amp)) + 2
