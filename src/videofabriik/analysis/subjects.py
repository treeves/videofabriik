"""Where are the people? Person boxes drive 9:16 reframing.

torchvision's Faster R-CNN MobileNetV3-FPN (BSD-3, COCO weights) reuses the PyTorch we already ship.
It finds people seen from behind, far away or lying down, which a face detector would miss.
"""

from __future__ import annotations

from functools import cache

import numpy as np

COCO_PERSON = 1


@cache
def _model():
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
        box_score_thresh=0.3,
        min_size=540,  # proxies are 540p; the default (800) would upscale them for no gain
        max_size=960,
    )
    model.eval()
    return model


def detect_people(frames: np.ndarray, min_score: float = 0.5, batch: int = 8) -> list[list[list[float]]]:
    """frames (N, H, W, 3) uint8 RGB -> per frame [[x0, y0, x1, y1, score], ...] normalized to 0..1."""
    import torch

    n, h, w, _ = frames.shape
    out: list[list[list[float]]] = []
    model = _model()
    with torch.inference_mode():
        for i in range(0, n, batch):
            chunk = torch.from_numpy(frames[i : i + batch].copy()).permute(0, 3, 1, 2).float().div(255)
            for p in model(list(chunk)):
                keep = (p["labels"] == COCO_PERSON) & (p["scores"] >= min_score)
                out.append([
                    [round(float(b[0]) / w, 4), round(float(b[1]) / h, 4),
                     round(float(b[2]) / w, 4), round(float(b[3]) / h, 4), round(float(s), 3)]
                    for b, s in zip(p["boxes"][keep], p["scores"][keep], strict=True)
                ])
    return out
