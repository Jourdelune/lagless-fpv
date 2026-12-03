import numpy as np

from lagless.cli import estimate_latency


def test_latency_from_screen_flashes():
    """screen flips every second; the camera sees it 120 ms later (30 fps capture, noisy brightness)."""
    rng = np.random.default_rng(0)
    flips = [(1.0 + i, i % 2 == 0) for i in range(10)]            # white at 1, black at 2, white at 3...
    lum = []
    for k in range(int(11 * 30)):
        t = k / 30
        shown = [w for tf, w in flips if tf + 0.120 <= t]
        level = 200 if (shown and shown[-1]) else 30
        lum.append((t, level + rng.normal(0, 3)))
    ev, why = estimate_latency(flips, lum)
    assert why is None and abs(np.median(ev) - 120) < 34          # within one capture frame


def test_no_flash_visible():
    flips = [(1.0 + i, i % 2 == 0) for i in range(5)]
    lum = [(k / 30, 100.0) for k in range(200)]
    ev, why = estimate_latency(flips, lum)
    assert ev is None and 'does not see' in why
