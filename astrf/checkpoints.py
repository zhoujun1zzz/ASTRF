"""Load compact inference weights exported from verified formal checkpoints."""
from pathlib import Path
import hashlib

import torch

from .model import ASTRF


def load_inference_model(path, *, expected_sha256, device='cpu'):
    """Verify bytes before loading; returns an eval-mode ASTRF and provenance."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Inference checkpoint SHA256 mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('schema') != 'astrf.inference.v1':
        raise ValueError('Expected a compact astrf.inference.v1 checkpoint')
    model = ASTRF(state['variant'])
    model.load_state_dict(state['model_state'], strict=True)
    model.to(device).eval()
    return model, {k:v for k,v in state.items() if k != 'model_state'}
