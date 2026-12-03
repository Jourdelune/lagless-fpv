"""Pilot stick inputs. The ground station knows what the pilot is doing *now*; feeding it to the model lets it rotate the
view before the video shows it (like NVIDIA Reflex 2 Frame Warp uses the latest mouse input).

Most radios (EdgeTX / OpenTX / ELRS handsets) can act as a USB joystick ("USB Joystick (HID)" mode).
Without sticks the model still works from the video alone, a bit less well on fast moves.
"""
import threading
import time

DEFAULT_MAP = {'roll': 0, 'pitch': 1, 'throttle': 2, 'yaw': 3}      # AETR, the EdgeTX default USB joystick channel order


class JoystickSticks:
    """Reads a USB joystick (needs `pip install pygame`) and pushes (throttle, roll, pitch, yaw) into the engine at ~100 Hz.

    axis_map : which joystick axis is which control, e.g. {'roll': 0, 'pitch': 1, 'throttle': 2, 'yaw': 3}
    invert   : set of controls to invert (e.g. {'pitch'} if forward stick reads negative on your radio)
    """

    def __init__(self, engine, index=0, axis_map=None, invert=()):
        import pygame
        self.pygame = pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() <= index:
            raise RuntimeError('no joystick found: plug the radio in USB joystick mode (or run without --sticks)')
        self.js = pygame.joystick.Joystick(index)
        self.js.init()
        self.name = self.js.get_name()
        self.engine, self.map, self.invert = engine, dict(axis_map or DEFAULT_MAP), set(invert)
        self.running = False
        self.values = (0.0, 0.0, 0.0, 0.0)

    def read(self):
        self.pygame.event.pump()
        v = {k: self.js.get_axis(i) for k, i in self.map.items()}
        for k in self.invert:
            v[k] = -v[k]
        thr = (v['throttle'] + 1) / 2                                   # [-1,1] -> [0,1]
        return thr, v['roll'], v['pitch'], v['yaw']

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while self.running:
            self.values = self.read()
            if self.engine is not None:
                self.engine.set_sticks(*self.values)
            time.sleep(0.01)

    def stop(self):
        self.running = False


def parse_axis_map(spec):
    """'roll=0,pitch=1,throttle=2,yaw=3' -> dict"""
    out = {}
    for part in spec.split(','):
        k, v = part.split('=')
        k = k.strip().lower()
        if k not in ('roll', 'pitch', 'throttle', 'yaw'):
            raise ValueError(f'unknown control {k!r}')
        out[k] = int(v)
    if set(out) != {'roll', 'pitch', 'throttle', 'yaw'}:
        raise ValueError('axis map must define roll, pitch, throttle and yaw')
    return out
