"""Camera lens models used by the network: rectilinear and equidistant fisheye (kind 0 / 1, horizontal FOV in radians),
and the image flow of a 3D camera rotation for any of them. Camera frame: x right, y down, z forward."""
import math

import torch


@torch.autocast('cuda', enabled=False)
def unproject_t(kind, hfov, W, H, dev, Wf=None):
    """kind, hfov: (B,) tensors -> rays (B,H,W,3). Wf: width that defines the focal length (default W); a grid larger than
    Wf (wide canvas) extends the same camera beyond the view."""
    Wf = W if Wf is None else Wf
    B = kind.shape[0]
    kind, hfov = kind.float(), hfov.float()
    xs = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5 - W / 2).view(1, 1, W).expand(B, H, W)
    ys = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5 - H / 2).view(1, H, 1).expand(B, H, W)
    f_rect = (Wf / 2) / torch.tan(hfov / 2)
    f_fish = (Wf / 2) / (hfov / 2)
    fr, ff = f_rect.view(B, 1, 1), f_fish.view(B, 1, 1)
    d_rect = torch.stack([xs / fr, ys / fr, torch.ones_like(xs)], -1)
    r = torch.sqrt(xs ** 2 + ys ** 2).clamp(min=1e-6)
    th = (r / ff).clamp(max=math.pi * 0.98)
    s = torch.sin(th) / r
    d_fish = torch.stack([xs * s, ys * s, torch.cos(th)], -1)
    k = kind.view(B, 1, 1, 1).float()
    d = (1 - k) * d_rect + k * d_fish
    return d / d.norm(dim=-1, keepdim=True)


def project_t(kind, hfov, W, H, d, Wf=None):
    B = d.shape[0]
    Wf = W if Wf is None else Wf
    f_rect = ((Wf / 2) / torch.tan(hfov / 2)).view(B, 1, 1)
    f_fish = ((Wf / 2) / (hfov / 2)).view(B, 1, 1)
    z = d[..., 2].clamp(min=1e-4)
    u_r, v_r = f_rect * d[..., 0] / z, f_rect * d[..., 1] / z
    rxy = torch.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-12)
    th = torch.atan2(rxy, d[..., 2])                       # stable near the axis (acos is not)
    s = f_fish * th / rxy
    u_f, v_f = d[..., 0] * s, d[..., 1] * s
    k = kind.view(B, 1, 1).float()
    return (1 - k) * u_r + k * u_f + W / 2, (1 - k) * v_r + k * v_f + H / 2


def rotmat(w):
    """axis-angle (B,3) -> rotation matrices (B,3,3) (Rodrigues)."""
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k = w / th
    K = torch.zeros(w.shape[0], 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th = th.view(-1, 1, 1)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


@torch.autocast('cuda', enabled=False)
def rotation_flow(rot, kind, hfov, W, H, rays=None, Wf=None):
    """flow (B,2,H,W) such that out(p) = img(p + flow) for a camera that rotated by `rot` (axis-angle, camera frame). fp32."""
    kind, hfov = kind.float(), hfov.float()
    d = unproject_t(kind, hfov, W, H, rot.device, Wf) if rays is None else rays
    R = rotmat(rot.float())
    d2 = torch.einsum('bij,bhwj->bhwi', R.transpose(1, 2), d)
    u, v = project_t(kind, hfov, W, H, d2, Wf)
    xs = (torch.arange(W, device=rot.device, dtype=torch.float32) + 0.5).view(1, 1, W)
    ys = (torch.arange(H, device=rot.device, dtype=torch.float32) + 0.5).view(1, H, 1)
    return torch.stack([u - xs, v - ys], 1)
