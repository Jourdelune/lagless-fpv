"""LagLess network (research name: v5 CanvasNet "move pixels, don't redraw them").

A recurrent, full-resolution pixel canvas holds a clean, sharp history of the video. A small transformer working on a
40x30 token grid (window/global attention with 2D RoPE, QK-RMSNorm, SwiGLU, adaLN conditioning, gated-delta memory)
predicts how to move those pixels: alignment of the history onto the newest received frame, and extrapolation to the
present (lens-aware 3D camera rotation + affine + local flow). The pilot's stick inputs, which the ground station knows
up to *now*, drive an extra rotation branch (like a late-stage reprojection with the latest input). Small U-Nets fuse the
noisy frame into the history and refine the extrapolated output. The history is kept at 2x resolution so that repeated
resampling does not wash out fine detail.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lens import unproject_t, rotation_flow

W, H = 640, 480


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def fourier(x, n=6):
    f = 2.0 ** torch.arange(n, device=x.device, dtype=x.dtype) * math.pi
    a = x[..., None] * f
    return torch.cat([x[..., None], a.sin(), a.cos()], -1).flatten(-2)


# ------------------------------------------------------------------------------------------ camera rays
def rope2d(x, h, w):
    """x (B,H,N,d) on an h*w grid: rotate half the channels by row, half by column."""
    B, Hh, N, d = x.shape
    q = d // 4
    dev = x.device
    fr = 1.0 / (100 ** (torch.arange(q, device=dev, dtype=torch.float32) / q))
    ys = torch.arange(h, device=dev, dtype=torch.float32).repeat_interleave(w)
    xs = torch.arange(w, device=dev, dtype=torch.float32).repeat(h)
    ang = torch.cat([ys[:, None] * fr, xs[:, None] * fr], -1)            # (N, d/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class SwiGLU(nn.Module):
    def __init__(self, D, mult=8 / 3):
        super().__init__()
        hdim = int(D * mult / 16) * 16
        self.w12 = nn.Linear(D, 2 * hdim, bias=False)
        self.w3 = nn.Linear(hdim, D, bias=False)
        nn.init.zeros_(self.w3.weight)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)



LW, LH = 160, 120
P = 4
GW, GH = LW // P, LH // P            # 40 x 30 tokens


def warp(img, flow, with_mask=False):
    """img (B,C,H,W), flow (B,2,H,W) in pixels: sample img at (x + fx, y + fy). with_mask: also return the validity
    (1 where the source pixel lies inside the image: out-of-screen disocclusions are 0, cf. GFFE / ExtraNet)."""
    B, C, Hh, Ww = img.shape
    ys, xs = torch.meshgrid(torch.arange(Hh, device=img.device, dtype=torch.float32), torch.arange(Ww, device=img.device, dtype=torch.float32), indexing='ij')
    gx = (xs[None] + flow[:, 0]) / (Ww - 1) * 2 - 1
    gy = (ys[None] + flow[:, 1]) / (Hh - 1) * 2 - 1
    out = F.grid_sample(img, torch.stack([gx, gy], -1), mode='bicubic', padding_mode='border', align_corners=True)
    if not with_mask:
        return out
    m = ((gx.abs() <= 1) & (gy.abs() <= 1)).to(out.dtype)[:, None]
    return out, m


def hole_fill(img, m, factor=32):
    """fill invalid pixels (m=0) with a mask-normalised 1/factor-resolution average (GFFE: remaining holes <- 32x-downsampled
    image) instead of border-replicated streaks."""
    H_, W_ = img.shape[-2:]
    small = F.interpolate(img * m, scale_factor=1 / factor, mode='area')
    w = F.interpolate(m, scale_factor=1 / factor, mode='area')
    for _ in range(25):                                   # spread into fully-invalid coarse cells (20x15 grid: cheap)
        ok = (w > 1e-3).float()
        nb = F.avg_pool2d(small, 3, 1, 1, count_include_pad=False)
        nw = F.avg_pool2d(w, 3, 1, 1, count_include_pad=False)
        small = ok * small + (1 - ok) * nb
        w = ok * w + (1 - ok) * nw
    fill = F.interpolate(small / w.clamp(min=1e-3), size=(H_, W_), mode='bilinear', align_corners=False)
    return m * img + (1 - m) * fill


def affine_flow(p, B, dev, Hg=None, Wg=None):
    """p (B,6): [theta, log_scale, tx, ty, kx, ky] -> displacement (B,2,Hg,Wg) in pixels of
    x' = s R(theta) x + t (+ small projective-like shear k), x centred. theta is free (+-pi: fast FPV rolls), t: 1 unit = 64 px."""
    Hg = H if Hg is None else Hg
    Wg = W if Wg is None else Wg
    ys, xs = torch.meshgrid(torch.arange(Hg, device=dev, dtype=torch.float32) - (Hg - 1) / 2,
                            torch.arange(Wg, device=dev, dtype=torch.float32) - (Wg - 1) / 2, indexing='ij')
    th = p[:, 0].view(B, 1, 1)
    sc = torch.exp(0.3 * p[:, 1]).view(B, 1, 1)
    tx, ty = (64 * p[:, 2]).view(B, 1, 1), (64 * p[:, 3]).view(B, 1, 1)
    kx, ky = (0.3 * p[:, 4]).view(B, 1, 1), (0.3 * p[:, 5]).view(B, 1, 1)
    c, s_ = torch.cos(th), torch.sin(th)
    xr = sc * (c * xs - s_ * ys) + kx * ys + tx
    yr = sc * (s_ * xs + c * ys) + ky * xs + ty
    return torch.stack([xr - xs, yr - ys], 1)


class WinAttn(nn.Module):
    def __init__(self, D, heads, window=(5, 8), shift=False, glob=False):
        super().__init__()
        self.h, self.dh = heads, D // heads
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False); nn.init.zeros_(self.o.weight)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.win, self.shift, self.glob = window, shift, glob

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).unbind(2)
        q, k = self.qn(q).transpose(1, 2), self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = rope2d(q, GH, GW), rope2d(k, GH, GW)
        if self.glob:
            return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        wh, ww = self.win

        def tw(t):
            t = t.reshape(B, self.h, GH, GW, self.dh)
            if self.shift:
                t = torch.roll(t, (-(wh // 2), -(ww // 2)), (2, 3))
            return t.view(B, self.h, GH // wh, wh, GW // ww, ww, self.dh).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, self.h, -1, wh * ww, self.dh)
        o = F.scaled_dot_product_attention(tw(q), tw(k), tw(v))
        o = o.view(B, self.h, GH // wh, GW // ww, wh, ww, self.dh).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, self.h, GH, GW, self.dh)
        if self.shift:
            o = torch.roll(o, (wh // 2, ww // 2), (2, 3))
        return self.o(o.reshape(B, self.h, N, self.dh).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, D, heads, shift, glob, mh, dk):
        super().__init__()
        self.n1, self.n2, self.n3 = RMSNorm(D), RMSNorm(D), RMSNorm(D)
        self.attn = WinAttn(D, heads, shift=shift, glob=glob)
        self.mq = nn.Linear(D, mh * dk, bias=False)
        self.mo = nn.Linear(mh * dk, D, bias=False); nn.init.zeros_(self.mo.weight)
        self.mlp = SwiGLU(D)
        self.mod = nn.Linear(D, 6 * D); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)
        self.mh, self.dk = mh, dk

    def forward(self, x, cond, S):
        B, N, _ = x.shape
        s = self.mod(cond)[:, None].chunk(6, -1)
        x = x + (1 + s[0]) * self.attn(self.n1(x) * (1 + s[1]))
        q = F.normalize(self.mq(self.n2(x) * (1 + s[3])).view(B, N, self.mh, self.dk).float(), dim=-1)
        r = torch.einsum('bhvk,bnhk->bnhv', S, q).reshape(B, N, -1).to(x.dtype)
        x = x + (1 + s[2]) * self.mo(r)
        x = x + (1 + s[4]) * self.mlp(self.n3(x) * (1 + s[5]))
        return x


class Refine(nn.Module):
    """small full-res residual U-Net."""

    def __init__(self, cin, c=32):
        super().__init__()
        def rb(ch):
            return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.inp = nn.Conv2d(cin, c, 3, padding=1)
        self.down = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1)
        self.mid = nn.ModuleList([rb(2 * c) for _ in range(3)])
        self.up = nn.Conv2d(2 * c, 4 * c, 1)
        self.fin = rb(c)
        self.out = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, base, extra):
        x0 = F.silu(self.inp(torch.cat([base, extra], 1)))
        x1 = F.silu(self.down(x0))
        for m in self.mid:
            x1 = x1 + m(x1)
        y = F.pixel_shuffle(self.up(x1), 2) + x0
        y = y + self.fin(y)
        return base + self.out(y)


class FlowRefine(nn.Module):
    """1/4-res residual flow (parallax, near objects, object edges) on top of the 1/16 token flow + global motion.
    in: canvas, received, canvas pre-aligned with the current flow, both flows, token features. out: delta flows (zero-init)."""

    def __init__(self, cin, c=48):
        super().__init__()
        def rb(ch):
            return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.inp = nn.Conv2d(cin, c, 3, padding=1)
        self.b0 = rb(c)
        self.down = nn.Conv2d(c, 2 * c, 3, stride=2, padding=1)
        self.mid = nn.ModuleList([rb(2 * c) for _ in range(3)])
        self.up = nn.Conv2d(2 * c, 4 * c, 1)
        self.b1 = rb(c)
        self.out = nn.Conv2d(c, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x0 = F.silu(self.inp(x))
        x0 = x0 + self.b0(x0)
        x1 = F.silu(self.down(x0))
        for m in self.mid:
            x1 = x1 + m(x1)
        y = F.pixel_shuffle(self.up(x1), 2) + x0
        return self.out(y + self.b1(y))


class PoseMLP(nn.Module):
    """sticks (16 ticks up to the present) + latencies + camera mount -> camera rotation (align, present) as axis-angle.
    The ground station knows the pilot's sticks up to NOW: like Reflex 2 Frame Warp's latest mouse input. Pretrained on
    simulator poses (pose_pretrain.py); output gated by ctrl_ok."""

    def __init__(self, n_in=16 * 4 + 3 + 9, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 6))

    def forward(self, f):
        return self.net(f)


class CanvasNet(nn.Module):
    def __init__(self, D=320, depth=6, heads=5, mh=4, dk=48, n_ctrl=16, feat=8, hr=False, wide=False, wide_m=0.25):
        super().__init__()
        self.wide, self.wide_m = wide, wide_m      # history canvas 1.5x the field of view (GFFE adaptive window): remembers what left the view
        assert hr or not wide
        self.hr = hr          # super-sampled (2x) history canvas carrying the detail band that 1x resampling destroys
        self.D, self.mh, self.dk, self.n_ctrl, self.feat = D, mh, dk, n_ctrl, feat
        self.inp = nn.Linear(3 * 3 * P * P, D)            # canvas, received, |diff| at 160x120, 4x4 patches
        self.pos = nn.Parameter(torch.randn(1, GH * GW, D) * 0.02)
        self.cond = nn.Sequential(nn.Linear(4 * 13 + n_ctrl * 4, D), nn.SiLU(), nn.Linear(D, D))
        self.blocks = nn.ModuleList([Block(D, heads, i % 2 == 1, (i + 1) % 3 == 0, mh, dk) for i in range(depth)])
        self.norm = RMSNorm(D)
        self.head = nn.Linear(D, 2 + 1 + 2 + feat)        # flow_a, alpha, flow_p, features (per token)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[2] = 0.0                           # alpha starts at 0.5
        # global camera motion (affine: rotation/zoom/shear + translation) for alignment and for the present; local flow refines it
        self.glob = nn.Sequential(RMSNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 12))
        nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)
        # lens-aware 3D camera rotation (axis-angle, 0.5 rad/unit) for alignment and present: exact for any lens incl. fisheye
        self.rot = nn.Sequential(RMSNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 6))
        nn.init.zeros_(self.rot[-1].weight); nn.init.zeros_(self.rot[-1].bias)
        self.pose = PoseMLP(n_ctrl * 4 + 3 + 9)
        nn.init.zeros_(self.pose.net[-1].weight); nn.init.zeros_(self.pose.net[-1].bias)    # load pose_mlp.pt to use it
        self.lens_cond = nn.Linear(4, D)                    # (is_fisheye, hfov, tan(hfov/2), 1) -> cond, zero-init (warm start safe)
        nn.init.zeros_(self.lens_cond.weight); nn.init.zeros_(self.lens_cond.bias)
        self.wk = nn.Linear(D, mh * dk, bias=False)
        self.wv = nn.Linear(D, mh * dk, bias=False)
        self.wb = nn.Linear(D, mh)
        self.wa = nn.Linear(D, mh * dk); nn.init.constant_(self.wa.bias, 4.0)
        self.ref_a = Refine(3 + 3 + feat + 1)              # + validity of the aligned canvas
        self.fref = FlowRefine(3 + 3 + 3 + 2 + 2 + feat)
        self.ref_p = Refine(3 + feat + 1)                  # + validity of the present warp

    def _fields(self, recv, canvas, state, d_align, d_pred, stale, ctrl, ctrl_ok, lens, mount, Hw=None, Ww=None):
        """transformer + heads on the 1x view: returns view flows, alpha, feats, memory, rot, and the GLOBAL flows on a
        (Hw, Ww) grid centred on the view (wide canvas) when requested."""
        B = recv.shape[0]
        lr = lambda u: F.interpolate(u, size=(LH, LW), mode='area')
        c_lr, r_lr = lr(canvas), lr(recv)
        t = torch.cat([c_lr, r_lr, (c_lr - r_lr).abs()], 1)
        tok = F.pixel_unshuffle(t, P).flatten(2).transpose(1, 2)                      # B, 1200, 144
        x = self.inp(tok) + self.pos
        c = torch.stack([d_align, d_pred, stale, (state['canvas'] is not None) * torch.ones_like(stale)], 1)
        if ctrl is None:
            ctrl = torch.zeros(B, self.n_ctrl, 4, device=recv.device); ctrl_ok = torch.zeros(B, device=recv.device)
        cond = self.cond(torch.cat([fourier(c / 8), (ctrl * ctrl_ok[:, None, None]).flatten(1)], -1))
        if lens is None:
            lens = torch.tensor([[0.0, 2.1]], device=recv.device).expand(B, 2)          # default: 120 deg rectilinear
        lens = lens.float()
        lf = torch.stack([lens[:, 0], lens[:, 1] - 2.0, torch.tan(lens[:, 1].clamp(max=2.9) / 2) / 2, torch.ones_like(lens[:, 0])], 1)
        cond = cond + self.lens_cond(lf.to(cond.dtype))
        S = state['S']
        for b in self.blocks:
            x = b(x, cond, S)
        x = self.norm(x)
        # write the memory (pooled tokens, gated delta rule)
        s = x.mean(1)
        k = F.normalize(self.wk(x).view(B, -1, self.mh, self.dk).float().mean(1), dim=-1)
        v = self.wv(x).view(B, -1, self.mh, self.dk).float().mean(1)
        beta = torch.sigmoid(self.wb(s)).float()[..., None]
        alpha_m = torch.sigmoid(self.wa(s)).float().view(B, self.mh, self.dk)
        S = S * alpha_m[:, :, None, :]
        S = S + torch.einsum('bhv,bhk->bhvk', beta * (v - torch.einsum('bhvk,bhk->bhv', S, k)), k)
        # heads -> full-res fields
        h = self.head(x).float().transpose(1, 2).reshape(B, -1, GH, GW)
        up = lambda u: F.interpolate(u, size=(H, W), mode='bilinear', align_corners=False)
        g = self.glob(x.mean(1)).float()
        r = 0.5 * self.rot(x.mean(1)).float()
        if mount is None:
            mount = torch.eye(3, device=recv.device).reshape(1, 9).expand(B, 9)
        pf = torch.cat([(ctrl * ctrl_ok[:, None, None]).flatten(1), torch.stack([d_align, d_pred, stale], 1) / 8, mount.reshape(B, 9)], 1)
        r = r + self.pose(pf.float()) * ctrl_ok[:, None].float()              # stick-driven camera rotation
        rays = unproject_t(lens[:, 0], lens[:, 1], W, H, recv.device)
        flow_a = up(h[:, 0:2]) * 16.0 + affine_flow(g[:, :6], B, recv.device) + rotation_flow(r[:, :3], lens[:, 0], lens[:, 1], W, H, rays)
        alpha = torch.sigmoid(up(h[:, 2:3]))
        flow_p = up(h[:, 3:5]) * 16.0 + affine_flow(g[:, 6:], B, recv.device) + rotation_flow(r[:, 3:], lens[:, 0], lens[:, 1], W, H, rays)
        feats = up(h[:, 5:])
        # finer residual flow at 1/4 res (flows in full-res pixels; /4 -> 1/4-res pixels)
        q = lambda u: F.interpolate(u, size=(LH, LW), mode='bilinear', align_corners=False)
        fa_q, fp_q = q(flow_a) / 4, q(flow_p) / 4
        d = self.fref(torch.cat([c_lr, r_lr, warp(c_lr, fa_q), fa_q / 16, fp_q / 16, q(feats)], 1).to(x.dtype)).float()
        flow_a = flow_a + up(d[:, 0:2]) * 8.0
        flow_p = flow_p + up(d[:, 2:4]) * 8.0
        glob_w = None
        if Hw is not None:
            rays_w = unproject_t(lens[:, 0], lens[:, 1], Ww, Hw, recv.device, W)
            ga = affine_flow(g[:, :6], B, recv.device, Hw, Ww) + rotation_flow(r[:, :3], lens[:, 0], lens[:, 1], Ww, Hw, rays_w, W)
            gp = affine_flow(g[:, 6:], B, recv.device, Hw, Ww) + rotation_flow(r[:, 3:], lens[:, 0], lens[:, 1], Ww, Hw, rays_w, W)
            glob_w = (ga, gp)
        return flow_a, flow_p, alpha, feats, S, r, glob_w

    def _step_wide(self, recv, state, d_align, d_pred, stale, ctrl, ctrl_ok, lens, mount):
        """2x history over a canvas 1.5x the view (margins MX, MY at 1x), 4 channels: RGB + validity."""
        B = recv.shape[0]
        MX, MY = int(round(W * self.wide_m / 8)) * 8, int(round(H * self.wide_m / 8)) * 8
        Wc, Hc = W + 2 * MX, H + 2 * MY
        up2 = lambda u: F.interpolate(u, scale_factor=2, mode='bilinear', align_corners=False)
        dn2 = lambda u: F.interpolate(u, size=(H, W), mode='area')
        crop2 = lambda u: u[..., 2 * MY:2 * MY + 2 * H, 2 * MX:2 * MX + 2 * W]
        cropw = lambda u: u[..., MY:MY + H, MX:MX + W]
        padc = lambda u, mode='constant': F.pad(u, (2 * MX, 2 * MX, 2 * MY, 2 * MY), mode=mode)
        canvas2 = state['canvas']
        if canvas2 is None:
            c0 = F.interpolate(recv, scale_factor=2, mode='bicubic', align_corners=False).clamp(0, 1)
            canvas2 = padc(torch.cat([c0, torch.ones_like(c0[:, :1])], 1))
        canvas = dn2(crop2(canvas2[:, :3]))
        if lens is None:
            lens = torch.tensor([[0.0, 2.1]], device=recv.device).expand(B, 2)
        flow_a, flow_p, alpha, feats, S, r, (ga_w, gp_w) = self._fields(recv, canvas, state, d_align, d_pred, stale, ctrl, ctrl_ok,
                                                                         lens.float(), mount, Hc, Wc)
        # wide flows = global motion on the wide grid + local (view) residual extended to the margins
        fa_w = ga_w + F.pad(flow_a - cropw(ga_w), (MX, MX, MY, MY), mode='replicate')
        fp_w = gp_w + F.pad(flow_p - cropw(gp_w), (MX, MX, MY, MY), mode='replicate')
        new_frame = (d_align > 0).float().view(B, 1, 1, 1)
        a2, inb = warp(canvas2, up2(fa_w) * 2, True)
        a2 = torch.cat([a2[:, :3], a2[:, 3:4] * inb], 1)
        base2 = new_frame * a2 + (1 - new_frame) * canvas2
        aligned, m_a = dn2(crop2(base2[:, :3])), dn2(crop2(base2[:, 3:4])).clamp(0, 1)
        detail2 = (crop2(base2[:, :3]) - up2(aligned)).clamp(-0.5, 0.5)
        alpha = alpha * m_a
        fused = alpha * aligned + (1 - alpha) * recv
        fused = new_frame * fused + (1 - new_frame) * aligned
        canvas_new = self.ref_a(fused, torch.cat([recv, feats, m_a], 1)).clamp(0, 1)
        canvas_new = new_frame * canvas_new + (1 - new_frame) * aligned
        keep = up2(new_frame * alpha + (1 - new_frame))
        centre = torch.cat([(up2(canvas_new) + 0.99 * keep * detail2).clamp(0, 1),
                            new_frame * torch.ones_like(keep[:, :1]) + (1 - new_frame) * crop2(base2[:, 3:4])], 1)
        cm = padc(torch.ones_like(centre[:, :1]))                                   # 1 on the view region
        store = base2 * (1 - cm) + padc(centre) * cm
        p2, inb_p = warp(store, up2(fp_w) * 2, True)
        pw, m_p = dn2(crop2(p2[:, :3])), dn2(crop2(p2[:, 3:4] * inb_p)).clamp(0, 1)
        pw = hole_fill(pw, (m_p > 0.98).to(pw.dtype))
        out = self.ref_p(pw, torch.cat([feats, m_p], 1)).clamp(0, 1)
        return out, canvas_new, dict(canvas=store, S=S, rot=r)

    def init_state(self, B, dev):
        return dict(canvas=None, S=torch.zeros(B, self.mh, self.dk, self.dk, device=dev))

    def step(self, recv, state, d_align, d_pred, stale, ctrl=None, ctrl_ok=None, lens=None, mount=None):
        """recv (B,3,480,640) in [0,1] noisy newest received frame; d_align = ticks between canvas time and recv capture time;
        d_pred = ticks between recv capture time and the present (latency + lead); stale (B,) ticks without a new frame."""
        B = recv.shape[0]
        if self.wide:
            return self._step_wide(recv, state, d_align, d_pred, stale, ctrl, ctrl_ok, lens, mount)
        canvas = state['canvas'] if state['canvas'] is not None else recv
        if self.hr and canvas.shape[-1] != 2 * W:
            canvas = F.interpolate(canvas, scale_factor=2, mode='bicubic', align_corners=False)
        canvas2 = canvas if self.hr else None
        if self.hr:
            canvas = F.interpolate(canvas2, size=(H, W), mode='area')                # 1x view of the history
        lr = lambda u: F.interpolate(u, size=(LH, LW), mode='area')
        c_lr, r_lr = lr(canvas), lr(recv)
        t = torch.cat([c_lr, r_lr, (c_lr - r_lr).abs()], 1)
        tok = F.pixel_unshuffle(t, P).flatten(2).transpose(1, 2)                      # B, 1200, 144
        x = self.inp(tok) + self.pos
        c = torch.stack([d_align, d_pred, stale, (state['canvas'] is not None) * torch.ones_like(stale)], 1)
        if ctrl is None:
            ctrl = torch.zeros(B, self.n_ctrl, 4, device=recv.device); ctrl_ok = torch.zeros(B, device=recv.device)
        cond = self.cond(torch.cat([fourier(c / 8), (ctrl * ctrl_ok[:, None, None]).flatten(1)], -1))
        if lens is None:
            lens = torch.tensor([[0.0, 2.1]], device=recv.device).expand(B, 2)          # default: 120 deg rectilinear
        lens = lens.float()
        lf = torch.stack([lens[:, 0], lens[:, 1] - 2.0, torch.tan(lens[:, 1].clamp(max=2.9) / 2) / 2, torch.ones_like(lens[:, 0])], 1)
        cond = cond + self.lens_cond(lf.to(cond.dtype))
        S = state['S']
        for b in self.blocks:
            x = b(x, cond, S)
        x = self.norm(x)
        # write the memory (pooled tokens, gated delta rule)
        s = x.mean(1)
        k = F.normalize(self.wk(x).view(B, -1, self.mh, self.dk).float().mean(1), dim=-1)
        v = self.wv(x).view(B, -1, self.mh, self.dk).float().mean(1)
        beta = torch.sigmoid(self.wb(s)).float()[..., None]
        alpha_m = torch.sigmoid(self.wa(s)).float().view(B, self.mh, self.dk)
        S = S * alpha_m[:, :, None, :]
        S = S + torch.einsum('bhv,bhk->bhvk', beta * (v - torch.einsum('bhvk,bhk->bhv', S, k)), k)
        # heads -> full-res fields
        h = self.head(x).float().transpose(1, 2).reshape(B, -1, GH, GW)
        up = lambda u: F.interpolate(u, size=(H, W), mode='bilinear', align_corners=False)
        g = self.glob(x.mean(1)).float()
        r = 0.5 * self.rot(x.mean(1)).float()
        if mount is None:
            mount = torch.eye(3, device=recv.device).reshape(1, 9).expand(B, 9)
        pf = torch.cat([(ctrl * ctrl_ok[:, None, None]).flatten(1), torch.stack([d_align, d_pred, stale], 1) / 8, mount.reshape(B, 9)], 1)
        r = r + self.pose(pf.float()) * ctrl_ok[:, None].float()              # stick-driven camera rotation
        rays = unproject_t(lens[:, 0], lens[:, 1], W, H, recv.device)
        flow_a = up(h[:, 0:2]) * 16.0 + affine_flow(g[:, :6], B, recv.device) + rotation_flow(r[:, :3], lens[:, 0], lens[:, 1], W, H, rays)
        alpha = torch.sigmoid(up(h[:, 2:3]))
        flow_p = up(h[:, 3:5]) * 16.0 + affine_flow(g[:, 6:], B, recv.device) + rotation_flow(r[:, 3:], lens[:, 0], lens[:, 1], W, H, rays)
        feats = up(h[:, 5:])
        # finer residual flow at 1/4 res (flows in full-res pixels; /4 -> 1/4-res pixels)
        q = lambda u: F.interpolate(u, size=(LH, LW), mode='bilinear', align_corners=False)
        fa_q, fp_q = q(flow_a) / 4, q(flow_p) / 4
        d = self.fref(torch.cat([c_lr, r_lr, warp(c_lr, fa_q), fa_q / 16, fp_q / 16, q(feats)], 1).to(x.dtype)).float()
        flow_a = flow_a + up(d[:, 0:2]) * 8.0
        flow_p = flow_p + up(d[:, 2:4]) * 8.0
        new_frame = (d_align > 0).float().view(B, 1, 1, 1)
        up2 = lambda u: F.interpolate(u, scale_factor=2, mode='bilinear', align_corners=False)
        dn2 = lambda u: F.interpolate(u, size=(H, W), mode='area')
        if self.hr:
            a2, m_a2 = warp(canvas2, up2(flow_a) * 2, True)
            base2 = new_frame * a2 + (1 - new_frame) * canvas2
            aligned, m_a = dn2(base2), dn2(m_a2)
            detail2 = (base2 - up2(aligned)).clamp(-0.5, 0.5)
        else:
            aligned, m_a = warp(canvas, flow_a, True)
            aligned = new_frame * aligned + (1 - new_frame) * canvas
        alpha = alpha * m_a                                # nothing to keep where the canvas has no content
        fused = alpha * aligned + (1 - alpha) * recv
        fused = new_frame * fused + (1 - new_frame) * aligned                        # stale tick: keep the canvas
        canvas_new = self.ref_a(fused, torch.cat([recv, feats, m_a], 1)).clamp(0, 1)
        # no new frame (link freeze): nothing to integrate -> keep the history untouched (re-refining the same canvas every tick
        # for 30-120 ticks accumulated hallucinated texture: sharp 2-3.5 on > 0.5 s freezes)
        canvas_new = new_frame * canvas_new + (1 - new_frame) * aligned
        if self.hr:
            keep = up2(new_frame * alpha + (1 - new_frame))                         # share of the history kept per pixel
            store = (up2(canvas_new) + 0.99 * keep * detail2).clamp(0, 1)
            pw2, m_p2 = warp(store, up2(flow_p) * 2, True)
            pw, m_p = dn2(pw2), dn2(m_p2)
            pw = hole_fill(pw, (m_p > 0.999).to(pw.dtype))
        else:
            store = canvas_new
            pw, m_p = warp(canvas_new, flow_p, True)
            pw = hole_fill(pw, m_p)
        out = self.ref_p(pw, torch.cat([feats, m_p], 1)).clamp(0, 1)
        return out, canvas_new, dict(canvas=store, S=S, rot=r)


def load_compatible(model, sd):
    """load a checkpoint into a (possibly wider) model: missing keys stay at init, input convs that gained channels keep the
    old weights in their first channels and zeros for the new ones (exact warm start)."""
    own = model.state_dict()
    fixed = {}
    for k, v in sd.items():
        if k in own and own[k].shape != v.shape and own[k].ndim == v.ndim and all(a >= b for a, b in zip(own[k].shape, v.shape)):
            w = torch.zeros_like(own[k])
            w[tuple(slice(0, n) for n in v.shape)] = v
            fixed[k] = w
        else:
            fixed[k] = v
    return model.load_state_dict(fixed, strict=False)
