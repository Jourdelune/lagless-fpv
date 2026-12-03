import math

import torch

from lagless.lens import rotation_flow, unproject_t, project_t


def test_zero_rotation_is_identity():
    for kind, hfov in ((0, 2.0), (1, 2.8)):
        f = rotation_flow(torch.zeros(1, 3), torch.tensor([float(kind)]), torch.tensor([hfov]), 64, 48)
        assert f.abs().max() < 1e-3


def test_project_unproject_roundtrip():
    for kind, hfov in ((0, 1.8), (1, 3.0)):
        k, h = torch.tensor([float(kind)]), torch.tensor([hfov])
        u, v = project_t(k, h, 64, 48, unproject_t(k, h, 64, 48, 'cpu'))
        assert (u[0] - (torch.arange(64) + 0.5)).abs().max() < 1e-3


def test_wide_grid_matches_view_in_the_centre():
    k, h, r = torch.tensor([1.0]), torch.tensor([2.6]), torch.tensor([[0.05, 0.1, 0.2]])
    view = rotation_flow(r, k, h, 64, 48)
    wide = rotation_flow(r, k, h, 96, 72, Wf=64)
    assert (wide[:, :, 12:60, 16:80] - view).abs().max() < 1e-3


def test_yaw_moves_the_centre_horizontally():
    f = rotation_flow(torch.tensor([[0.0, 0.1, 0.0]]), torch.tensor([0.0]), torch.tensor([math.radians(120)]), 64, 48)
    dx, dy = f[0, :, 24, 32]
    assert abs(dx) > 0.5 and abs(dy) < 1e-2
