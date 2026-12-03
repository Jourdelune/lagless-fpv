# Hardware setups

LagLess runs on the ground station: anything that turns the drone video into frames on a computer, and anything that
shows a window / webcam / web page. A CUDA GPU is strongly recommended (RTX 2060 / laptop 3050 or better: real time).
CPU-only works but at a few fps (`lagless bench`).

## Getting the video into the computer
| link | how | `--source` |
|---|---|---|
| **Analog 5.8 GHz** | receiver (goggles AV-out, ground station, or a USB receiver like Eachine ROTG / Skydroid) → USB video grabber ("EasyCap", UVC) if needed | `0`, `1`, `/dev/video2` |
| **Digital (DJI / Walksnail / HDZero)** | goggles HDMI-out → USB HDMI capture card (UVC, ~10 €) | `0` (16:9 is centre-cropped to 4:3) |
| **Network / long range** | anything that gives an RTSP / UDP / HTTP stream (OpenIPC, ground-station software, phone) | `rtsp://…`, `udp://@:5600` |
| **Recorded DVR** | the file (latency then = what you want to simulate) | `flight.mp4` |

Then **measure the latency once**: `lagless calibrate --source 0`, point the drone camera at the flashing window. Re-run
if you change receiver, capture card or screen.

## Lens
`--lens` describes the image *after* the 4:3 crop: horizontal field of view and projection.
- Most FPV cameras (Caddx, RunCam, Foxeer, DJI O3/O4 in 4:3) are fisheye-like: `fisheye:150` … `fisheye:170`.
- Action cams with distortion correction / "linear" mode: `rect:110` … `rect:140`.
If unsure, try both and keep the one where straight lines move most naturally.

## Sticks (optional, recommended)
Plug your radio by USB and choose **USB Joystick (HID)** (EdgeTX/OpenTX). `lagless sticks` shows the axes; the default
mapping is AETR (`roll=0,pitch=1,throttle=2,yaw=3`). Use `--axis-map` / `--invert` to match. Convention: roll right,
pitch forward (nose down) and yaw right are positive; throttle 0..1.
Check that your radio keeps transmitting to the drone while in USB joystick mode (depends on the radio / firmware).

## Showing the result
- **Window** (default), `--fullscreen` on the screen of your choice.
- **Goggles with HDMI-in**: fullscreen window on that output.
- **VR headsets / preview software / OBS**: `--virtualcam` (Linux: `sudo modprobe v4l2loopback`; Windows/macOS: install OBS once).
- **Phone / any browser**: `--web 8080` and open `http://<pc-ip>:8080`.
