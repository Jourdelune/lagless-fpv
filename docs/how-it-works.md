# How LagLess works

## The problem
At time *t* the pilot sees a frame captured at *t − L* (L = link latency, 10-500 ms, jittery, with freezes), degraded
by analog noise. We want, at every display tick, the best estimate of the frame the camera sees **now**, sharp and clean.

## Move pixels, don't redraw them
Generating 640×480 images with a regression network is blurry (it averages over the uncertainty). LagLess instead keeps
a **canvas**: a clean, full-resolution picture of the scene, stored at **2× resolution** so that re-sampling it every
frame does not wash out detail (a single bicubic warp keeps ~76 % of the finest detail; ten successive warps keep 39 %,
which is why a 1× history slowly turns into mush).

Every tick a small transformer (14 M parameters in total, 40×30 tokens, window + global attention with 2D RoPE,
QK-RMSNorm, SwiGLU, adaLN conditioning on latency / freeze time / lens, gated-delta recurrent memory) looks at the canvas
and the newest received frame at low resolution and outputs:

1. **alignment** of the canvas onto the newest frame (lens-aware 3D rotation + affine + local flow + 1/4-res refinement);
2. **fusion** weights: how much of the noisy new frame to trust vs. the clean history (temporal denoising);
3. **extrapolation** to the present: the same motion model, over the latency interval.

The rotation has a second source: a small MLP reads the last 16 stick samples (which the ground station knows up to now),
the latencies and the camera mount, and predicts the camera rotation, like NVIDIA Reflex 2 *Frame Warp* re-projects a
game frame with the latest mouse input. Pixels are moved with bicubic warps, two small U-Nets fix what moving cannot
(new content, lighting), and regions that were never seen are filled smoothly from a low-resolution average instead of
stretched border pixels (as in GFFE / ExtraNet frame extrapolation). During a freeze the canvas is left untouched and only
the extrapolation keeps moving.

## Training
- Data: 126 photoreal flights (45-90 s each) rendered in Unreal Engine 5 (UnrealZoo maps: cities, villages, deserts, snow, forests,
  industrial sites, night scenes), with a simulated quadcopter flown by scripted and RL pilots. 83 of them are captured as
  a 5-face cube (90° faces) and re-projected to random lenses (rectilinear 105-150°, equidistant fisheye 115-185°) without
  any upsampling.
- Link simulation: analog noise (luma grain, chroma bleed, line jitter, tears, snow, rolling bars, dropouts) and a
  per-flight latency process (base 0-400 ms, drift, jitter, congestion episodes of 0.5-10 s, freezes of 33 ms-4 s).
- Losses: L1 + LPIPS + focal-frequency on the present frame and on the canvas, a coarse full-frame term, a patch GAN and a
  temporal (frame-pair) GAN, camera-rotation supervision from the simulator poses. Muon + AdamW, bf16, streaming
  "lanes" that carry the recurrent state across chunks of a long flight (truncated BPTT).
- The released weights are an interpolation of a distortion-oriented and a perception-oriented checkpoint (ESRGAN-style
  network interpolation), which gave the best sharpness / accuracy balance.

## References that shaped it
GFFE (Wu et al., TOG 2024), ExtraNet (Guo et al., TOG 2021), ExtraSS (SIGGRAPH Asia 2023), NVIDIA DLSS 4 frame
generation and Reflex 2 Frame Warp, Meta ASW 2.0 / positional timewarp, BasicVSR++, Seaweed-APT (approximate R1),
ESRGAN network interpolation, Muon optimizer, gated DeltaNet / Kimi linear attention.
