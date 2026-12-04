"""lagless: command-line app.

  lagless demo                                   # no drone needed: a recorded flight through a simulated bad link
  lagless run --source 0 --latency 120 --lens fisheye:150 [--sticks] [--virtualcam] [--web 8080] [--record out.mp4]
  lagless calibrate --source 0                   # measure your glass-to-glass latency (point the FPV camera at the screen)
  lagless sticks                                 # check your radio's USB-joystick axes
  lagless bench                                  # speed on this machine
"""
import argparse
import sys
import time

import cv2
import numpy as np


def _common(p):
    p.add_argument('--weights', default=None, help='local .safetensors (default: download from the Hugging Face Hub)')
    p.add_argument('--device', default='auto', help='auto | cuda | cpu | mps')
    p.add_argument('--fps', type=float, default=30.0, help='output rate (30 = trained rate; 60/72/90 = experimental)')
    p.add_argument('--view', default='side', choices=['side', 'ai'], help='side-by-side with the raw feed, or AI only')
    p.add_argument('--fullscreen', action='store_true')
    p.add_argument('--no-window', action='store_true', help='headless (use with --virtualcam / --web / --record)')
    p.add_argument('--virtualcam', action='store_true', help='publish the AI view as a virtual webcam (pyvirtualcam)')
    p.add_argument('--web', type=int, default=0, metavar='PORT', help='MJPEG stream on http://<ip>:PORT/')
    p.add_argument('--record', default='', help='write the displayed video to this .mp4')
    p.add_argument('--duration', type=float, default=0, help='stop after N seconds (0 = until q / Ctrl-C)')
    p.add_argument('--lead', type=float, default=0.0, help='extra ms to predict beyond "now" (e.g. your display latency)')


def _make_engine(a, latency_ms, lens, uptilt):
    import torch
    from .engine import LaglessEngine
    from .hub import load_model, pick_device
    dev = pick_device(a.device)
    if dev == 'cpu':
        print('warning: running on CPU - expect a few fps only. A CUDA GPU (even a laptop one) runs it in real time.', file=sys.stderr)
    model = load_model(a.weights, dev)
    return LaglessEngine(model, dev, latency_ms=latency_ms, lens=lens, uptilt_deg=uptilt, lead_ms=a.lead,
                         dtype=torch.float16 if dev == 'cuda' else torch.float32)


class _Outputs:
    def __init__(self, a, width, height):
        from .outputs import MJPEGServer, Recorder, VirtualCam, Window
        self.window = None if a.no_window else Window(fullscreen=a.fullscreen)
        self.vcam = VirtualCam(640, 480, int(a.fps)) if a.virtualcam else None
        if self.vcam:
            print(f'virtual camera: {self.vcam.device}')
        self.web = MJPEGServer(a.web) if a.web else None
        if self.web:
            print(f'web view: http://<this-machine-ip>:{a.web}/')
        self.rec = Recorder(a.record, width, height, int(a.fps)) if a.record else None

    def send(self, composed, ai_only):
        if self.vcam:
            self.vcam.send(ai_only)
        if self.web:
            self.web.send(composed)
        if self.rec:
            self.rec.send(composed)
        return self.window.show(composed) if self.window else -1

    def close(self):
        for o in (self.window, self.vcam, self.web, self.rec):
            if o:
                o.close()


def _loop(a, engine, get_panels, on_key=None):
    """render at a.fps until quit; get_panels(ai_frame, now) -> (panels, labels)."""
    from .outputs import compose
    period = 1.0 / a.fps
    t_next, t_end = time.monotonic(), (time.monotonic() + a.duration if a.duration else None)
    outs, n, t_stat, fps_meas = None, 0, time.monotonic(), 0.0
    try:
        while True:
            t_next += period
            now = time.monotonic()
            if t_next < now - period:                      # fell behind: do not try to catch up
                t_next = now + period
            ai = engine.render(now)
            if ai is not None:
                panels, labels = get_panels(ai, now)
                labels = list(labels)
                k_ai = 1                                   # panel 1 is always the AI view
                if a.view == 'ai':
                    panels, labels, k_ai = [ai], ['LAGLESS'], 0
                info = engine.last_info
                frozen = f', FROZEN {info["stale_ms"]:.0f} ms' if info['stale_ms'] else ''
                labels[k_ai] = f'{labels[k_ai]}  [+{info["d_pred_ms"]:.0f} ms{frozen}] {fps_meas:.0f} fps'
                img = compose(panels, labels)
                if outs is None:
                    outs = _Outputs(a, img.shape[1], img.shape[0])
                key = outs.send(img, ai)
                if key in (ord('q'), 27):
                    break
                if key == ord('r'):
                    engine.reset()
                if key == ord('v'):
                    a.view = 'ai' if a.view == 'side' else 'side'
                if key in (ord('+'), ord('=')):
                    engine.set_latency(engine.latency * 1000 + 10); print(f'latency {engine.latency * 1000:.0f} ms')
                if key == ord('-'):
                    engine.set_latency(max(0, engine.latency * 1000 - 10)); print(f'latency {engine.latency * 1000:.0f} ms')
                if on_key and key not in (-1, 255):
                    on_key(key)
                n += 1
            if time.monotonic() - t_stat > 1.0:
                fps_meas, n, t_stat = n / (time.monotonic() - t_stat), 0, time.monotonic()
            if t_end and time.monotonic() > t_end:
                break
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if outs:
            outs.close()


def cmd_run(a):
    from .sources import CaptureSource
    engine = _make_engine(a, a.latency, a.lens, a.uptilt)
    raw = {'img': None}

    def on_frame(f, t):
        raw['img'] = f
        engine.push(f, t)

    src = CaptureSource(a.source if not a.source.isdigit() else int(a.source), on_frame, a.width, a.height).start()
    sticks = None
    if a.sticks:
        from .sticks import JoystickSticks, parse_axis_map
        sticks = JoystickSticks(engine, a.joystick, parse_axis_map(a.axis_map) if a.axis_map else None,
                                [s for s in a.invert.split(',') if s]).start()
        print(f'sticks: {sticks.name}')
    print(f'source {a.source}: {src.fps:.0f} fps ; latency {a.latency:.0f} ms ; lens {a.lens} ; keys: q quit, v view, r reset, +/- latency')

    def panels(ai, now):
        return [raw['img'] if raw['img'] is not None else ai, ai], ['RAW (late)', 'LAGLESS (now)']

    _loop(a, engine, panels)
    src.stop()
    if sticks:
        sticks.stop()


def cmd_demo(a):
    from .sources import DemoSource
    path = _demo_path(a)
    raw = {'img': None}
    holder = {}

    def on_frame(f, t):
        raw['img'] = f
        holder['engine'].push(f, t)

    from .hub import pick_device
    src = DemoSource(path, on_frame, noise=a.noise, seed=a.seed, device='cuda' if pick_device(a.device) == 'cuda' else 'cpu')
    meta = src.meta
    engine = _make_engine(a, src.latency_ms(), meta['lens'], meta.get('uptilt', 25))
    holder['engine'] = engine
    use_sticks = not a.no_sticks and meta.get('sticks')
    src.start()
    print(f'demo {path}: lens {meta["lens"]}, simulated link base latency {src.latency_ms():.0f} ms (+ jitter, congestion, freezes)')

    def panels(ai, now):
        if use_sticks:
            engine.set_sticks(*src.sticks(now))
        lat = (now - engine._newest[1]) * 1000 if engine._newest else 0
        return [raw['img'] if raw['img'] is not None else ai, ai, src.truth(now)], \
               [f'PILOT VIEW (noisy, {lat:.0f} ms late)', 'LAGLESS', 'TRUTH (present)']

    _loop(a, engine, panels)
    src.stop()


def estimate_latency(flips, lum):
    """flips: [(t_display, is_white)], lum: [(t_arrival, mean brightness)] -> (delays_ms array, None) or (None, reason)."""
    ts = np.array([t for t, _ in lum]); ls = np.array([l for _, l in lum])
    lo, hi = np.percentile(ls, 10), np.percentile(ls, 90)
    if hi - lo < 15:
        return None, f'the camera does not see the flashes (brightness range {hi - lo:.0f}); aim it at the window and retry'
    mid = (lo + hi) / 2
    events = []
    for t_f, w in flips[1:]:
        after = np.where((ts > t_f) & ((ls > mid) if w else (ls < mid)))[0]
        if len(after):
            events.append((ts[after[0]] - t_f) * 1000)
    events = np.array([e for e in events if 0 < e < 1000])
    return (events, None) if len(events) else (None, 'no flash detected')


def cmd_calibrate(a):
    """glass-to-glass latency: flash the screen, watch the flash come back through the FPV camera pointed at it."""
    from .sources import CaptureSource
    win = 'LagLess calibrate - point the FPV camera at this window'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if a.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    lum = []

    def on_frame(f, t):
        lum.append((t, float(cv2.cvtColor(cv2.resize(f, (64, 48)), cv2.COLOR_BGR2GRAY).mean())))

    src = CaptureSource(a.source if not a.source.isdigit() else int(a.source), on_frame, dup_threshold=-1).start()
    white = False
    flips = []
    t_end = time.monotonic() + a.seconds
    t_flip = time.monotonic() + 1.0
    while time.monotonic() < t_end:
        if time.monotonic() >= t_flip:
            white = not white
            img = np.full((480, 640, 3), 255 if white else 0, np.uint8)
            cv2.imshow(win, img)
            cv2.waitKey(1)
            flips.append((time.monotonic(), white))
            t_flip += 1.0
        if cv2.waitKey(5) & 0xFF in (ord('q'), 27):
            break
    src.stop()
    cv2.destroyWindow(win)
    if len(lum) < 20 or len(flips) < 4:
        print('not enough data: is the camera looking at the window?'); return
    events, why = estimate_latency(flips, lum)
    if events is None:
        print(why); return
    print(f'glass-to-glass latency: median {np.median(events):.0f} ms (min {events.min():.0f}, max {events.max():.0f}, n={len(events)})')
    print(f'(includes this screen\'s own display lag, typically 10-30 ms). Use: lagless run --latency {np.median(events):.0f} ...')


def cmd_sticks(a):
    from .sticks import JoystickSticks, parse_axis_map
    js = JoystickSticks(None, a.joystick, parse_axis_map(a.axis_map) if a.axis_map else None, [s for s in a.invert.split(',') if s])
    print(f'{js.name}: {js.js.get_numaxes()} axes. Move each stick; Ctrl-C to stop.')
    try:
        while True:
            js.pygame.event.pump()
            axes = ' '.join(f'a{i}:{js.js.get_axis(i):+.2f}' for i in range(js.js.get_numaxes()))
            t, r, p, y = js.read()
            print(f'\r{axes} | throttle {t:.2f} roll {r:+.2f} pitch {p:+.2f} yaw {y:+.2f}   ', end='', flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def _demo_path(a):
    if a.clip:
        return a.clip
    from huggingface_hub import hf_hub_download
    from .hub import HF_REPO
    hf_hub_download(HF_REPO, f'demo/{a.name}.json')
    return hf_hub_download(HF_REPO, f'demo/{a.name}.mp4')


def cmd_eval(a):
    """deterministic offline evaluation on a demo flight (simulated time, no real-time jitter): PSNR of the AI view,
    of the clean-but-late frame and of the noisy pilot view against the true present frame."""
    import math
    import random
    import torch
    from .engine import LaglessEngine
    from .hub import load_model, pick_device
    from .simulate import LinkSim, analog_degrade
    from .sources import load_demo
    frames, meta = load_demo(_demo_path(a))
    dev = pick_device(a.device)
    link = LinkSim(random.Random(a.seed), 12.0)
    e = LaglessEngine(load_model(a.weights, dev), dev, latency_ms=link.base * 1000 / 30, lens=meta['lens'], uptilt_deg=meta.get('uptilt', 25))
    psnr = lambda x, y: 10 * math.log10(255 ** 2 / max(((x.astype(float) - y.astype(float)) ** 2).mean(), 1e-6))
    res, newest, freeze, noisy = {'lagless': [], 'late (clean)': [], 'pilot (noisy+late)': []}, -1, 0, None
    rec = None
    if a.record:
        from .outputs import Recorder, compose
        rec = Recorder(a.record, 1920, 480, 30)
    n = min(len(frames), int(a.seconds * 30) + 10)
    for t in range(10, n):
        L = link.latency(t)
        cand = max(0, int(t - round(L)))
        freeze = freeze - 1 if freeze else link.freeze()
        if freeze == 0 and cand > newest:
            newest = cand
            x = torch.from_numpy(np.ascontiguousarray(frames[cand][:, :, ::-1])).permute(2, 0, 1).float()[None, None].to(dev) / 255
            y, _ = analog_degrade(x, strength=torch.tensor([[a.noise]], device=dev))
            noisy = (y[0, 0].permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
            e.push(noisy, t_arrival=t / 30)
        if not a.no_sticks and meta.get('sticks'):
            e.set_sticks(*meta['sticks'][t])
        out = e.render(now=t / 30)
        if out is not None:
            res['lagless'].append(psnr(out, frames[t])); res['late (clean)'].append(psnr(frames[newest], frames[t]))
            res['pilot (noisy+late)'].append(psnr(noisy, frames[t]))
            if rec:
                lat_ms = (t - newest) * 1000 / 30
                rec.send(compose([noisy, out, frames[t]], [f'PILOT VIEW (noisy, {lat_ms:.0f} ms late)', 'LAGLESS (now)', 'TRUTH (now)']))
    if rec:
        rec.close()
    print(f'{a.name if not a.clip else a.clip}: lens {meta["lens"]}, link base latency {link.base * 1000 / 30:.0f} ms, {len(res["lagless"])} frames')
    for k, v in res.items():
        print(f'  PSNR {k:20s} {np.mean(v):6.2f} dB')


def cmd_bench(a):
    import torch
    from .engine import LaglessEngine
    from .hub import load_model, pick_device
    dev = pick_device(a.device)
    engine = LaglessEngine(load_model(a.weights, dev), dev, latency_ms=100, lens='rect:120')
    frame = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    for i in range(5):
        engine.push(frame); engine.render()
    if dev == 'cuda':
        torch.cuda.synchronize()
    n, t0 = a.frames, time.perf_counter()
    for i in range(n):
        engine.push(frame); engine.render()
    if dev == 'cuda':
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    print(f'{dev}: {dt * 1000:.1f} ms per frame ({1 / dt:.0f} fps, includes upload/download){"  -> real time OK" if dt < 1 / 30 else "  -> slower than 30 fps"}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='lagless', description='LagLess FPV: real-time AI that shows the present, not the past.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('run', help='live: video receiver / capture card / stream')
    p.add_argument('--source', default='0', help='camera index, /dev/videoN, file, rtsp://..., udp://...')
    p.add_argument('--latency', type=float, required=True, help='glass-to-glass latency in ms (lagless calibrate)')
    p.add_argument('--lens', default='rect:120', help='rect:<hfov deg> or fisheye:<hfov deg> (of the 4:3 image)')
    p.add_argument('--uptilt', type=float, default=25.0, help='camera uptilt in degrees')
    p.add_argument('--width', type=int, default=0); p.add_argument('--height', type=int, default=0)
    p.add_argument('--sticks', action='store_true', help='read the radio as a USB joystick (pip install pygame)')
    p.add_argument('--joystick', type=int, default=0)
    p.add_argument('--axis-map', default='', help="e.g. 'roll=0,pitch=1,throttle=2,yaw=3' (default AETR)")
    p.add_argument('--invert', default='', help="comma list, e.g. 'pitch,yaw'")
    _common(p); p.set_defaults(fn=cmd_run)

    p = sub.add_parser('demo', help='no drone: recorded flight through a simulated noisy, laggy, freezing link')
    p.add_argument('--clip', default=None, help='local demo .mp4 (+ .json next to it)')
    p.add_argument('--name', default='suburb_fisheye', help='demo clip on the Hub: suburb_fisheye | desert_rect | snow_fisheye')
    p.add_argument('--noise', type=float, default=0.35, help='analog noise level 0-1')
    p.add_argument('--seed', type=int, default=0, help='link personality (latency / freezes)')
    p.add_argument('--no-sticks', action='store_true', help='do not feed the recorded sticks')
    _common(p); p.set_defaults(fn=cmd_demo)

    p = sub.add_parser('eval', help='offline, deterministic quality check on a demo flight (PSNR vs late / pilot views)')
    p.add_argument('--clip', default=None); p.add_argument('--name', default='suburb_fisheye')
    p.add_argument('--noise', type=float, default=0.35); p.add_argument('--seed', type=int, default=3)
    p.add_argument('--seconds', type=float, default=20); p.add_argument('--no-sticks', action='store_true')
    p.add_argument('--record', default='', help='write the side-by-side video (exact 30 fps, offline) to this .mp4')
    p.add_argument('--weights', default=None); p.add_argument('--device', default='auto')
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser('calibrate', help='measure glass-to-glass latency with the screen-flash method')
    p.add_argument('--source', default='0'); p.add_argument('--seconds', type=float, default=15)
    p.add_argument('--fullscreen', action='store_true'); p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser('sticks', help='show the radio joystick axes')
    p.add_argument('--joystick', type=int, default=0); p.add_argument('--axis-map', default=''); p.add_argument('--invert', default='')
    p.set_defaults(fn=cmd_sticks)

    p = sub.add_parser('bench', help='inference speed on this machine')
    p.add_argument('--weights', default=None); p.add_argument('--device', default='auto'); p.add_argument('--frames', type=int, default=100)
    p.set_defaults(fn=cmd_bench)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
