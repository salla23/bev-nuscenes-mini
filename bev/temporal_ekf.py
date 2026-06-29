"""
Per-cell Bayesian / EKF smoothing of BEV class logits across frames.

STUB (Part A): API and smoke-test plumbing only. Part B implements ego-motion
warp of the prior grid and per-cell log-odds filtering — the link to
occupancy-ekf-fusion.

See LEARNING.md (Part B) for the mathematical connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from bev.types import BEV_H, BEV_W, NUM_BEV_CLASSES, XBOUND, YBOUND


@dataclass(frozen=True)
class EgoMotion:
    """Planar ego delta between consecutive keyframes (current w.r.t. previous)."""

    dx: float  # meters, ego x (forward)
    dy: float  # meters, ego y (left)
    dyaw: float  # radians, yaw delta

    def as_vector(self) -> np.ndarray:
        return np.array([self.dx, self.dy, self.dyaw], dtype=np.float64)


@dataclass
class TemporalEKFConfig:
    """Hyper-parameters for the temporal smoother (Part B)."""

    process_noise: float = 0.05
    measurement_noise: float = 0.2
    xbound: tuple[float, float, float] = XBOUND
    ybound: tuple[float, float, float] = YBOUND


class TemporalEKFSmoother:
    """
    Temporal smoother over BEV class logits.

    Part A stub:
      - ``predict`` logs ego motion but does not warp the grid yet.
      - ``update`` copies measurement logits into the posterior buffer.

    Part B (HARD_MODULE) will:
      1. Warp prior log-odds forward with ``EgoMotion`` (bilinear resample).
      2. Predict per-cell covariance / entropy inflation on unseen cells.
      3. Fuse warped prior with fresh LSS logits via Bayes / EKF update.
    """

    def __init__(
        self,
        num_classes: int = NUM_BEV_CLASSES,
        grid_shape: tuple[int, int] = (BEV_H, BEV_W),
        config: Optional[TemporalEKFConfig] = None,
    ) -> None:
        self.num_classes = num_classes
        self.grid_shape = grid_shape
        self.config = config or TemporalEKFConfig()
        h, w = grid_shape
        self._posterior_logits: Optional[np.ndarray] = None  # (H, W, C)
        self._frame_count = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def posterior_logits(self) -> Optional[np.ndarray]:
        if self._posterior_logits is None:
            return None
        return self._posterior_logits.copy()

    def reset(self) -> None:
        self._posterior_logits = None
        self._frame_count = 0

    def predict(self, ego_motion: EgoMotion) -> None:
        """
        Predict step: warp prior grid forward using ego motion.

        STUB: no-op until Part B wires bilinear warp + process noise.
        """
        if self._posterior_logits is None:
            return
        # Part B: self._posterior_logits = warp_logits(self._posterior_logits, ego_motion)
        _ = ego_motion  # consumed in stub to keep API stable

    def update(self, measurement_logits: np.ndarray) -> np.ndarray:
        """
        Measurement update with fresh per-frame LSS logits.

        STUB: stores measurement as posterior (no Bayes fusion yet).
        """
        if measurement_logits.shape != (*self.grid_shape, self.num_classes):
            raise ValueError(
                f"Expected logits {self.grid_shape + (self.num_classes,)}, "
                f"got {measurement_logits.shape}"
            )
        self._posterior_logits = measurement_logits.astype(np.float32, copy=True)
        self._frame_count += 1
        return self.posterior_logits  # type: ignore[return-value]

    def smoothed_labels(self) -> np.ndarray:
        """Argmax class map from the current posterior logits."""
        if self._posterior_logits is None:
            raise RuntimeError("No posterior; call update() first.")
        return self._posterior_logits.argmax(axis=-1)


def run_two_frame_smoke(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    ego_ab: EgoMotion,
) -> np.ndarray:
    """
    Minimal 2-frame pipeline used by unit tests.

    Returns posterior logits after predict+update on frame B.
    """
    smoother = TemporalEKFSmoother(
        num_classes=logits_a.shape[-1],
        grid_shape=logits_a.shape[:2],
    )
    smoother.update(logits_a)
    smoother.predict(ego_ab)
    return smoother.update(logits_b)
