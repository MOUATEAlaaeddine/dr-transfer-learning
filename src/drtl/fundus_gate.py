"""Recognize supported fundus uploads separately from the five-grade classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from drtl.config import PROJECT_ROOT
from drtl.train import load_best
from drtl.transforms import build_eval_transform

GATE_CONFIG = PROJECT_ROOT / "configs" / "fundus_gate.json"
REFERENCE_RUN = "mobilenetv4__feature_extraction__fold0"


@torch.inference_mode()
def embeddings(model, tensors):
    """Extract normalized ImageNet features before the retinal grade head."""
    features = model.forward_head(model.forward_features(tensors), pre_logits=True)
    return F.normalize(features, dim=1).cpu().numpy()


def similarity(features, prototypes):
    return np.einsum("ij,kj->ik", features, prototypes).max(axis=1)


@dataclass
class FundusGate:
    model: torch.nn.Module
    transform: Callable[[Image.Image], torch.Tensor]
    prototypes: np.ndarray
    threshold: float

    def accepts(self, image):
        feature = embeddings(self.model, self.transform(image).unsqueeze(0))
        return float(similarity(feature, self.prototypes)[0]) >= self.threshold


@lru_cache(maxsize=1)
def load_fundus_gate():
    if not GATE_CONFIG.is_file():
        return None
    config = json.loads(GATE_CONFIG.read_text(encoding="utf-8"))
    checkpoint = PROJECT_ROOT / "outputs" / REFERENCE_RUN / "best.pt"
    if not checkpoint.is_file():
        return None
    bundle = load_best(checkpoint)
    return FundusGate(bundle["model"], build_eval_transform(bundle["metadata"]["image_size"]),
                      np.asarray(config["prototypes"], dtype=np.float32), float(config["threshold"]))
