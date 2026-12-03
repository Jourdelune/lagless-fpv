import json
import os

import cv2
import numpy as np
import pytest
import torch

from lagless.model import CanvasNet

REAL_WEIGHTS = os.environ.get('LAGLESS_WEIGHTS', '')


@pytest.fixture(scope='session')
def tiny_model():
    torch.manual_seed(0)
    return CanvasNet(hr=True).eval()


@pytest.fixture(scope='session')
def weights_dir(tmp_path_factory, tiny_model):
    """a local weights folder (random init) so the CLI can run offline."""
    from safetensors.torch import save_file
    d = tmp_path_factory.mktemp('weights')
    save_file({k: v.contiguous() for k, v in tiny_model.state_dict().items()}, str(d / 'w.safetensors'))
    json.dump({'hr': True}, open(d / 'config.json', 'w'))
    return d


def write_video(path, n=40, w=640, h=480, fps=30, dup_every=0):
    """a moving gradient + square; every `dup_every`-th frame repeats the previous one (frozen link)."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
    prev = None
    for i in range(n):
        if dup_every and i % dup_every == 0 and prev is not None:
            vw.write(prev); continue
        f = np.zeros((h, w, 3), np.uint8)
        f[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
        x = 20 + 8 * i
        cv2.rectangle(f, (x % (w - 60), 100), (x % (w - 60) + 50, 150), (0, 0, 255), -1)
        vw.write(f); prev = f
    vw.release()
    return path
