"""quality checks with the released weights (skipped unless LAGLESS_WEIGHTS points to lagless_v1*.safetensors)."""
import math

import numpy as np
import pytest
import torch

from conftest import REAL_WEIGHTS
from lagless import LaglessEngine, load_model

pytestmark = pytest.mark.skipif(not REAL_WEIGHTS, reason='set LAGLESS_WEIGHTS to run')


def test_static_scene_is_reproduced():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    e = LaglessEngine(load_model(REAL_WEIGHTS, dev), dev, latency_ms=0, lens='rect:120')
    yy, xx = np.mgrid[0:480, 0:640]
    img = (np.stack([xx / 640, yy / 480, 0.5 + 0 * xx], -1) * 255).astype(np.uint8)
    for i in range(10):
        e.push(img, t_arrival=i / 30)
        out = e.render(now=i / 30)
    mse = ((out.astype(float) - img.astype(float)) ** 2).mean() / 255 ** 2
    assert 10 * math.log10(1 / mse) > 25                    # a clean, static input is passed through faithfully
