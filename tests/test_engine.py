import math

import numpy as np
import pytest

from lagless.engine import LaglessEngine, mount_matrix, parse_lens, to_model_frame


def test_parse_lens():
    assert parse_lens('fisheye:150') == (1, pytest.approx(math.radians(150)))
    assert parse_lens('rect:120')[0] == 0
    with pytest.raises(ValueError):
        parse_lens('pinhole:90')
    with pytest.raises(ValueError):
        parse_lens('rect:300')


def test_mount_is_a_rotation():
    m = mount_matrix(30)
    assert np.allclose(m.T @ m, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(m), 1)
    assert m[2, 0] > 0.49                                  # forward axis tilted up


@pytest.mark.parametrize('w,h', [(720, 576), (720, 480), (1280, 720), (640, 480)])
def test_any_capture_size(w, h):
    x = to_model_frame(np.zeros((h, w, 3), np.uint8))
    assert x.shape == (1, 3, 480, 640)


def test_timing_bookkeeping(tiny_model):
    """d_align / d_pred / stale derived from arrival times and the configured latency (30 Hz ticks)."""
    e = LaglessEngine(tiny_model, 'cpu', latency_ms=100, lens='rect:120')
    f = np.zeros((480, 640, 3), np.uint8)
    assert e.render(now=0.0) is None                       # nothing received yet
    e.push(f, t_arrival=1.0)
    e.render(now=1.0)
    assert e.last_info['d_align'] == 0                     # first frame: nothing to align
    assert e.last_info['d_pred_ms'] == pytest.approx(100, abs=1)
    e.push(f, t_arrival=1.0 + 1 / 30)
    e.render(now=1.0 + 1 / 30)
    assert e.last_info['d_align'] == pytest.approx(1.0, abs=1e-3)
    e.render(now=1.0 + 1 / 30 + 0.5)                       # no new frame for 0.5 s: frozen link
    assert e.last_info['d_align'] == 0
    assert e.last_info['stale_ms'] == pytest.approx(500, abs=1)
    assert e.last_info['d_pred_ms'] == pytest.approx(600, abs=1)


def test_yaw_convention(tiny_model):
    e = LaglessEngine(tiny_model, 'cpu', latency_ms=50)
    e.set_sticks(0.5, 0.1, -0.2, 0.3)
    assert e._last_sticks[3] == pytest.approx(-0.3)        # network body frame: yaw left positive
    e.set_sticks(2.0, -3, 3, 0)
    assert e._last_sticks[0] == 1 and e._last_sticks[1] == -1 and e._last_sticks[2] == 1


def test_output_image(tiny_model):
    e = LaglessEngine(tiny_model, 'cpu', latency_ms=50)
    e.push(np.full((576, 720, 3), 128, np.uint8), t_arrival=0.0)
    out = e.render(now=0.05)
    assert out.shape == (480, 640, 3) and out.dtype == np.uint8
