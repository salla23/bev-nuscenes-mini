"""nuScenes-mini loader via the official devkit."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import numpy as np
from PIL import Image

from bev.types import (
    BEV_H,
    BEV_W,
    CAMERA_NAMES,
    CameraBundle,
    EgoPose,
    SampleBatch,
)

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from pyquaternion import Quaternion

    _HAS_NUSCENES = True
except ImportError:  # pragma: no cover - optional at install time
    NuScenes = None  # type: ignore[misc, assignment]
    _HAS_NUSCENES = False


MINI_VAL_SCENES: List[str] = [
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
]


class NuScenesMiniLoader:
    """
    Iterable loader over nuScenes-mini keyframes.

    Uses the official devkit when ``dataroot`` exists; otherwise yields
    deterministic synthetic samples so the scaffold runs without a download.
    """

    def __init__(
        self,
        dataroot: str | Path = "data/nuscenes",
        version: str = "v1.0-mini",
        split: str = "mini_val",
        synthetic_if_missing: bool = True,
    ) -> None:
        self.dataroot = Path(dataroot)
        self.version = version
        self.split = split
        self.synthetic_if_missing = synthetic_if_missing
        self._nusc: Optional[object] = None
        self._sample_tokens: List[str] = []
        self._use_synthetic = False
        self._init_backend()

    def _init_backend(self) -> None:
        meta = self.dataroot / self.version
        if _HAS_NUSCENES and meta.is_dir():
            self._nusc = NuScenes(
                version=self.version,
                dataroot=str(self.dataroot),
                verbose=False,
            )
            self._sample_tokens = self._collect_split_tokens()
            if not self._sample_tokens and self.synthetic_if_missing:
                self._use_synthetic = True
        elif self.synthetic_if_missing:
            self._use_synthetic = True
        else:
            raise FileNotFoundError(
                f"nuScenes metadata not found at {meta}. "
                "Download nuScenes-mini or enable synthetic_if_missing."
            )

    def _collect_split_tokens(self) -> List[str]:
        assert self._nusc is not None
        if self.split == "mini_val":
            scenes = set(MINI_VAL_SCENES)
        elif self.split == "mini_train":
            all_scenes = {s["name"] for s in self._nusc.scene}
            scenes = all_scenes - set(MINI_VAL_SCENES)
        else:
            scenes = set(create_splits_scenes()[self.split])

        tokens: List[str] = []
        for scene in self._nusc.scene:
            if scene["name"] not in scenes:
                continue
            sample_token = scene["first_sample_token"]
            while sample_token:
                tokens.append(sample_token)
                sample = self._nusc.get("sample", sample_token)
                sample_token = sample["next"]
        return tokens

    def __len__(self) -> int:
        if self._use_synthetic:
            return 8
        return len(self._sample_tokens)

    def __iter__(self) -> Iterator[SampleBatch]:
        if self._use_synthetic:
            yield from self._iter_synthetic()
            return
        for token in self._sample_tokens:
            yield self.get_sample(token)

    def get_sample(self, sample_token: str) -> SampleBatch:
        if self._use_synthetic:
            idx = abs(hash(sample_token)) % 8
            return next(iter(self._iter_synthetic(start=idx, count=1)))
        return self._load_real_sample(sample_token)

    def _load_real_sample(self, sample_token: str) -> SampleBatch:
        assert self._nusc is not None
        sample = self._nusc.get("sample", sample_token)
        scene = self._nusc.get("scene", sample["scene_token"])
        images: dict[str, np.ndarray] = {}
        intrinsics: dict[str, np.ndarray] = {}
        extrinsics: dict[str, np.ndarray] = {}

        for cam in CAMERA_NAMES:
            sd_token = sample["data"][cam]
            sd = self._nusc.get("sample_data", sd_token)
            img_path = self.dataroot / sd["filename"]
            rgb = np.array(Image.open(img_path).convert("RGB"))
            images[cam] = rgb

            calib = self._nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            K = np.eye(3, dtype=np.float64)
            K[:3, :3] = np.array(calib["camera_intrinsic"], dtype=np.float64)
            intrinsics[cam] = K

            ego_from_cam = _pose_matrix(calib["translation"], calib["rotation"])
            extrinsics[cam] = np.linalg.inv(ego_from_cam)

        sd_front = self._nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        ego_pose_rec = self._nusc.get("ego_pose", sd_front["ego_pose_token"])
        ego = EgoPose(
            translation=np.array(ego_pose_rec["translation"], dtype=np.float64),
            rotation=np.array(ego_pose_rec["rotation"], dtype=np.float64),
        )

        return SampleBatch(
            token=sample_token,
            scene_name=scene["name"],
            timestamp_us=int(sd_front["timestamp"]),
            cameras=CameraBundle(images=images, intrinsics=intrinsics, extrinsics=extrinsics),
            ego_pose=ego,
            bev_label=None,  # map masks wired in Part B / optional expansion
        )

    def _iter_synthetic(
        self,
        start: int = 0,
        count: Optional[int] = None,
    ) -> Iterator[SampleBatch]:
        n = count if count is not None else len(self)
        for i in range(start, start + n):
            scene = MINI_VAL_SCENES[i % len(MINI_VAL_SCENES)]
            images = {}
            intrinsics = {}
            extrinsics = {}
            for j, cam in enumerate(CAMERA_NAMES):
                hue = (i * 37 + j * 53) % 255
                rgb = np.full((224, 400, 3), hue, dtype=np.uint8)
                rgb[:, :, 1] = (hue + 40) % 255
                images[cam] = rgb
                intrinsics[cam] = np.array(
                    [[400.0, 0.0, 200.0], [0.0, 400.0, 112.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                extrinsics[cam] = np.eye(4, dtype=np.float64)

            label = np.zeros((BEV_H, BEV_W), dtype=np.int64)
            cx, cy = BEV_W // 2 + i, BEV_H // 2
            label[cy - 4 : cy + 4, cx - 6 : cx + 6] = 1

            yield SampleBatch(
                token=f"synthetic-{i:03d}",
                scene_name=scene,
                timestamp_us=1_000_000 + i * 500_000,
                cameras=CameraBundle(
                    images=images,
                    intrinsics=intrinsics,
                    extrinsics=extrinsics,
                ),
                ego_pose=EgoPose(
                    translation=np.array([float(i), 0.0, 0.0], dtype=np.float64),
                    rotation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                ),
                bev_label=label,
            )


def _pose_matrix(translation: Sequence[float], rotation: Sequence[float]) -> np.ndarray:
    if _HAS_NUSCENES:
        q = Quaternion(rotation)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = q.rotation_matrix
        mat[:3, 3] = np.array(translation, dtype=np.float64)
        return mat
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = np.array(translation, dtype=np.float64)
    return mat


def dataset_available(dataroot: str | Path = "data/nuscenes") -> bool:
    """Return True when official nuScenes-mini metadata is on disk."""
    root = Path(dataroot)
    return (root / "v1.0-mini").is_dir() and _HAS_NUSCENES
