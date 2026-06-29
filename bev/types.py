"""Shared types and constants for the BEV pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# Lift-Splat-Shoot style BEV bounds (meters).
XBOUND: Tuple[float, float, float] = (-50.0, 50.0, 0.5)
YBOUND: Tuple[float, float, float] = (-50.0, 50.0, 0.5)
ZBOUND: Tuple[float, float, float] = (-10.0, 10.0, 20.0)

BEV_H: int = int((XBOUND[1] - XBOUND[0]) / XBOUND[2])
BEV_W: int = int((YBOUND[1] - YBOUND[0]) / YBOUND[2])

# nuScenes map-expansion style classes used for BEV semantic eval.
BEV_SEG_CLASSES: List[str] = [
    "drivable_area",
    "ped_crossing",
    "walkway",
    "stop_line",
    "carpark_area",
    "divider",
]

NUM_BEV_CLASSES: int = len(BEV_SEG_CLASSES)

# Six surround cameras in nuScenes key-frame order.
CAMERA_NAMES: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]


@dataclass(frozen=True)
class CameraBundle:
    """Multi-camera images and calibration for one keyframe."""

    images: Dict[str, np.ndarray]  # name -> RGB uint8 (H, W, 3)
    intrinsics: Dict[str, np.ndarray]  # name -> 3x3
    extrinsics: Dict[str, np.ndarray]  # name -> 4x4 cam-from-ego


@dataclass(frozen=True)
class EgoPose:
    """Global ego pose (translation + quaternion wxyz)."""

    translation: np.ndarray  # (3,)
    rotation: np.ndarray  # (4,) w, x, y, z


@dataclass
class SampleBatch:
    """One nuScenes keyframe batch for inference / eval."""

    token: str
    scene_name: str
    timestamp_us: int
    cameras: CameraBundle
    ego_pose: EgoPose
    bev_label: np.ndarray | None = None  # (H, W) int class ids, if available
