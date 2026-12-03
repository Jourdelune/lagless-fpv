"""LagLess FPV: see the present, not the past. Real-time AI that cleans an analog FPV feed and predicts the frame
the camera is seeing *now*, hiding the link latency (and freezes) from the pilot."""
__version__ = '0.1.0'

from .engine import LaglessEngine, parse_lens  # noqa: F401
from .hub import load_model, pick_device  # noqa: F401
