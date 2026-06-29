"""Per-class IoU evaluation and latency timing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

from bev.data import NuScenesMiniLoader
from bev.model import LiftSplatShootSeg
from bev.types import BEV_SEG_CLASSES


@dataclass
class LatencyTimer:
    """Wall-clock timer for single-batch inference."""

    samples_ms: List[float] = field(default_factory=list)

    def time_call(self, fn, *args, **kwargs) -> object:
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.samples_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    def summary(self) -> Dict[str, float]:
        if not self.samples_ms:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        arr = np.array(self.samples_ms, dtype=np.float64)
        return {
            "count": float(len(arr)),
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
        }


def per_class_iou(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    ignore_index: int = -1,
) -> Dict[str, float]:
    """
    Compute per-class IoU for integer label maps ``(H, W)``.

    Returns:
        Mapping class name (or ``class_{id}``) -> IoU in [0, 1].
    """
    pred = pred.reshape(-1)
    gt = gt.reshape(-1)
    valid = gt != ignore_index
    pred = pred[valid]
    gt = gt[valid]

    ious: Dict[str, float] = {}
    for cls_id in range(num_classes):
        pred_mask = pred == cls_id
        gt_mask = gt == cls_id
        inter = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        name = BEV_SEG_CLASSES[cls_id] if cls_id < len(BEV_SEG_CLASSES) else f"class_{cls_id}"
        ious[name] = float(inter / union) if union > 0 else float("nan")
    return ious


def mean_iou(iou_table: Dict[str, float]) -> float:
    vals = [v for v in iou_table.values() if not np.isnan(v)]
    return float(np.mean(vals)) if vals else 0.0


def _accumulate_confusion(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    ignore_index: int = -1,
) -> np.ndarray:
    pred_flat = pred.reshape(-1)
    gt_flat = gt.reshape(-1)
    valid = gt_flat != ignore_index
    pred_flat = pred_flat[valid]
    gt_flat = gt_flat[valid]
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, g in zip(pred_flat, gt_flat):
        if 0 <= g < num_classes and 0 <= p < num_classes:
            conf[g, p] += 1
    return conf


def confusion_to_iou(conf: np.ndarray) -> Dict[str, float]:
    ious: Dict[str, float] = {}
    for cls_id in range(conf.shape[0]):
        tp = conf[cls_id, cls_id]
        fn = conf[cls_id, :].sum() - tp
        fp = conf[:, cls_id].sum() - tp
        denom = tp + fn + fp
        name = BEV_SEG_CLASSES[cls_id] if cls_id < len(BEV_SEG_CLASSES) else f"class_{cls_id}"
        ious[name] = float(tp / denom) if denom > 0 else float("nan")
    return ious


@dataclass
class EvalReport:
    per_class_iou: Dict[str, float]
    mean_iou: float
    latency: Dict[str, float]
    num_samples: int
    backend: str


def run_mini_val_eval(
    dataroot: str = "data/nuscenes",
    checkpoint: str = "checkpoints/lss_seg_mini.pth",
    max_samples: Optional[int] = 16,
    device: str = "cpu",
) -> EvalReport:
    """
    Evaluate stub LSS on mini-val (or synthetic fallback).

    Samples without ``bev_label`` are skipped for IoU but still timed.
    """
    loader = NuScenesMiniLoader(dataroot=dataroot, split="mini_val")
    model = LiftSplatShootSeg(checkpoint=checkpoint, device=device)
    timer = LatencyTimer()
    conf = np.zeros((len(BEV_SEG_CLASSES), len(BEV_SEG_CLASSES)), dtype=np.int64)
    evaluated = 0

    for i, sample in enumerate(loader):
        if max_samples is not None and i >= max_samples:
            break
        pred = timer.time_call(model.predict_labels, sample.cameras)
        if sample.bev_label is None:
            continue
        conf += _accumulate_confusion(pred, sample.bev_label, len(BEV_SEG_CLASSES))
        evaluated += 1

    iou = confusion_to_iou(conf) if evaluated else {c: float("nan") for c in BEV_SEG_CLASSES}
    backend = "synthetic" if loader._use_synthetic else "nuscenes-mini"
    return EvalReport(
        per_class_iou=iou,
        mean_iou=mean_iou(iou),
        latency=timer.summary(),
        num_samples=evaluated,
        backend=backend,
    )


def format_iou_table(iou: Dict[str, float]) -> str:
    lines = ["Class                IoU", "--------------------  --------"]
    for name, val in iou.items():
        cell = f"{val:.3f}" if not np.isnan(val) else "n/a"
        lines.append(f"{name:20s}  {cell:>8s}")
    return "\n".join(lines)
