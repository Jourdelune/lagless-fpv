"""Load the pretrained network (Hugging Face Hub or a local .safetensors file)."""
import json
import os

import torch

from .model import CanvasNet

HF_REPO = os.environ.get('LAGLESS_REPO', 'Jour/lagless-fpv')
WEIGHTS = 'lagless_v1_fp16.safetensors'


def load_model(weights=None, device='cpu', repo_id=HF_REPO):
    """weights: None (download from the Hub), a local .safetensors path, or a filename inside the Hub repo."""
    from safetensors.torch import load_file
    path = weights
    if path is None or not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id, weights or WEIGHTS)
        cfg_path = hf_hub_download(repo_id, 'config.json')
    else:
        cfg_path = os.path.join(os.path.dirname(path), 'config.json')
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {'hr': True}
    model = CanvasNet(hr=cfg.get('hr', True), wide=cfg.get('wide', False))
    sd = {k: v.float() if v.is_floating_point() else v for k, v in load_file(path).items()}
    model.load_state_dict(sd)
    return model.to(device).eval()


def pick_device(pref='auto'):
    if pref != 'auto':
        return pref
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'
