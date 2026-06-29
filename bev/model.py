"""Lift-Splat-Shoot BEV segmentation model wrapper (stub weights)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from bev.types import BEV_H, BEV_W, NUM_BEV_CLASSES, CameraBundle

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


if _HAS_TORCH:

    class _StubBEVHead(nn.Module):  # type: ignore[misc, valid-type]
        """Tiny conv head standing in for Lift-Splat-Shoot until weights are wired."""

        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((BEV_H, BEV_W)),
                nn.Conv2d(16, num_classes, kernel_size=1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)


class LiftSplatShootSeg:
    """
    Wrapper around a pretrained Lift-Splat-Shoot BEV segmentation checkpoint.

    Part A uses a stub backbone: weights load when ``checkpoint`` exists,
    otherwise deterministic numpy features (or random torch init when available).
    Inference returns per-cell class logits shaped ``(H, W, C)``.
    """

    def __init__(
        self,
        checkpoint: str | Path = "checkpoints/lss_seg_mini.pth",
        device: str = "cpu",
        num_classes: int = NUM_BEV_CLASSES,
    ) -> None:
        self.device = device
        self.num_classes = num_classes
        self.checkpoint = Path(checkpoint)
        self._weights_loaded = False
        self._torch_model = None
        if _HAS_TORCH:
            self._torch_model = _StubBEVHead(num_classes).to(torch.device(device))
            self._torch_model.eval()
            self._try_load_weights()
        else:
            logger.warning(
                "torch not installed; using numpy stub forward (Part A scaffold)."
            )

    def _try_load_weights(self) -> None:
        if not _HAS_TORCH or self._torch_model is None:
            return
        if not self.checkpoint.is_file():
            logger.warning(
                "Checkpoint %s not found; using random stub weights (Part A).",
                self.checkpoint,
            )
            return
        state = torch.load(self.checkpoint, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        try:
            self._torch_model.load_state_dict(state, strict=False)
            self._weights_loaded = True
            logger.info("Loaded checkpoint from %s (partial OK).", self.checkpoint)
        except RuntimeError as exc:
            logger.warning("Could not load checkpoint: %s", exc)

    @property
    def weights_loaded(self) -> bool:
        return self._weights_loaded

    def predict_logits(self, cameras: CameraBundle) -> np.ndarray:
        """
        Run stub LSS forward pass on the front camera crop.

        Returns:
            logits: float32 array ``(BEV_H, BEV_W, num_classes)``.
        """
        front = cameras.images["CAM_FRONT"].astype(np.float32) / 255.0
        if _HAS_TORCH and self._torch_model is not None:
            tensor = torch.from_numpy(front).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self._torch_model(tensor)[0].permute(1, 2, 0)
            return logits.cpu().numpy().astype(np.float32)
        return self._numpy_stub_logits(front)

    def _numpy_stub_logits(self, rgb: np.ndarray) -> np.ndarray:
        """Deterministic feature pooling when torch is unavailable."""
        gray = rgb.mean(axis=-1)
        pooled = _resize_nearest(gray, BEV_H, BEV_W)
        logits = np.zeros((BEV_H, BEV_W, self.num_classes), dtype=np.float32)
        for c in range(self.num_classes):
            logits[:, :, c] = pooled * (0.2 + 0.1 * c) + (c - self.num_classes / 2.0) * 0.05
        return logits

    def predict_labels(self, cameras: CameraBundle) -> np.ndarray:
        logits = self.predict_logits(cameras)
        return logits.argmax(axis=-1).astype(np.int64)


def _resize_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = arr.shape
    ys = (np.arange(out_h) * h / out_h).astype(np.int64)
    xs = (np.arange(out_w) * w / out_w).astype(np.int64)
    return arr[np.ix_(ys, xs)]
