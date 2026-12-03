import os

import cv2

from conftest import write_video
from lagless.cli import main


def test_run_headless_records_video(tmp_path, weights_dir):
    src = write_video(tmp_path / 'in.avi', n=60)
    out = tmp_path / 'out.mp4'
    main(['run', '--source', str(src), '--latency', '80', '--lens', 'fisheye:150', '--no-window', '--record', str(out),
          '--duration', '3', '--weights', str(weights_dir / 'w.safetensors'), '--device', 'cpu', '--fps', '10'])
    assert out.exists() and os.path.getsize(out) > 1000
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    assert ok and frame.shape[1] == 1280                    # side by side: raw | lagless


def test_bench_runs(weights_dir, capsys):
    main(['bench', '--weights', str(weights_dir / 'w.safetensors'), '--device', 'cpu', '--frames', '2'])
    assert 'ms per frame' in capsys.readouterr().out
