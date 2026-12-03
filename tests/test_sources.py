import json
import time

from conftest import write_video
from lagless.sources import CaptureSource, DemoSource


def test_capture_file_skips_repeated_frames(tmp_path):
    p = write_video(tmp_path / 'v.avi', n=30, dup_every=3)
    got = []
    src = CaptureSource(str(p), lambda f, t: got.append(t), realtime_file=False).start()
    src.thread.join(timeout=10)
    assert src.n_dups >= 8                                  # repeated frames = link freeze, not forwarded
    assert len(got) == src.n_frames and len(got) <= 22


def test_demo_source_delivers_late_degraded_frames(tmp_path):
    p = write_video(tmp_path / 'clip.mp4', n=60)
    json.dump({'fps': 30, 'lens': 'rect:120', 'uptilt': 20, 'sticks': [[0.5, 0, 0, 0]] * 60}, open(tmp_path / 'clip.json', 'w'))
    got = []
    src = DemoSource(str(p), lambda f, t: got.append(f.shape), noise=0.3, seed=1, loop=False).start()
    time.sleep(1.0)
    src.stop()
    assert len(got) > 5 and got[0] == (480, 640, 3)
    assert src.truth(time.monotonic()).shape == (480, 640, 3)
