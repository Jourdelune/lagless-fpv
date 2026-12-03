"""Where the predicted video goes: a desktop window, a virtual webcam (OBS, VR / preview software, video calls),
an MJPEG web stream (phone, headset browser, another PC) and/or a recording."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def hud(img, text, x=8, y=22, scale=0.55):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def compose(panels, labels=None):
    """side-by-side panels (BGR, resized to 640x480) with optional labels."""
    out = []
    for i, p in enumerate(panels):
        p = cv2.resize(p, (640, 480)) if p.shape[:2] != (480, 640) else p.copy()
        if labels and labels[i]:
            hud(p, labels[i])
        out.append(p)
    return np.hstack(out)


class Window:
    def __init__(self, title='LagLess FPV', fullscreen=False):
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, img):
        cv2.imshow(self.title, img)
        return cv2.waitKey(1) & 0xFF

    def close(self):
        cv2.destroyWindow(self.title)


class VirtualCam:
    """virtual webcam (needs `pip install pyvirtualcam`; Linux: v4l2loopback, Windows/macOS: OBS virtual camera)."""

    def __init__(self, width=640, height=480, fps=30):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(width=width, height=height, fps=fps)
        self.device = self.cam.device

    def send(self, img_bgr):
        if img_bgr.shape[1] != self.cam.width or img_bgr.shape[0] != self.cam.height:
            img_bgr = cv2.resize(img_bgr, (self.cam.width, self.cam.height))
        self.cam.send(np.ascontiguousarray(img_bgr[:, :, ::-1]))

    def close(self):
        self.cam.close()


class MJPEGServer:
    """http://<this machine>:<port>/ -> live view in any browser (phone, VR headset browser...)."""

    def __init__(self, port=8080, quality=80):
        self.port, self.quality = port, quality
        self._jpg = None
        self._cond = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path in ('/', '/index.html'):
                    body = (b'<html><head><meta name="viewport" content="width=device-width,initial-scale=1"><title>LagLess FPV</title>'
                            b'</head><body style="margin:0;background:#000"><img src="/stream" style="width:100%;height:100vh;'
                            b'object-fit:contain"></body></html>')
                    self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers(); self.wfile.write(body)
                    return
                if self.path != '/stream':
                    self.send_error(404); return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while True:
                        with server._cond:
                            server._cond.wait(timeout=1.0)
                            jpg = server._jpg
                        if jpg is None:
                            continue
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def send(self, img_bgr):
        ok, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self._cond:
                self._jpg = buf.tobytes()
                self._cond.notify_all()

    def close(self):
        self.httpd.shutdown()


class Recorder:
    def __init__(self, path, width, height, fps=30):
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not self.vw.isOpened():
            raise RuntimeError(f'cannot write {path}')

    def send(self, img):
        self.vw.write(img)

    def close(self):
        self.vw.release()
