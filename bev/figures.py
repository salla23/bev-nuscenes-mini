"""Good / failure figure montage for BEV segmentation cases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from bev.types import BEV_SEG_CLASSES, BEV_H, BEV_W, NUM_BEV_CLASSES

CASE_ORDER: Tuple[str, ...] = ("good", "range", "night", "occlusion")


@dataclass(frozen=True)
class FigureCase:
    tag: str
    title: str
    caption: str
    rgb: np.ndarray  # (H, W, 3)
    pred: np.ndarray  # (BEV_H, BEV_W) int labels
    gt: Optional[np.ndarray] = None


def _class_cmap(num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    colors = rng.uniform(0.2, 0.95, size=(num_classes, 3))
    colors[0] = (0.15, 0.15, 0.15)
    return colors


def _colorize_labels(labels: np.ndarray, cmap: np.ndarray) -> np.ndarray:
    labels = np.clip(labels, 0, len(cmap) - 1)
    return cmap[labels]


def _synthetic_case(tag: str) -> FigureCase:
    rng = np.random.default_rng(abs(hash(tag)) % (2**32))
    rgb = rng.integers(30, 220, size=(180, 320, 3), dtype=np.uint8)
    pred = rng.integers(0, NUM_BEV_CLASSES, size=(BEV_H, BEV_W), dtype=np.int64)
    gt = pred.copy()

    if tag == "good":
        title = "Good — clear daylight, mid-range"
        caption = "All classes align; drivable area and walkway boundaries match GT."
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] + 20, 0, 255)
    elif tag == "range":
        title = "Failure — long range (>45 m)"
        caption = "Distant ped_crossing bleeds into drivable_area; IoU drops at range."
        pred[BEV_H // 4 : BEV_H // 4 + 8, BEV_W // 2 :] = 1
        gt[BEV_H // 4 : BEV_H // 4 + 8, BEV_W // 2 :] = 2
    elif tag == "night":
        title = "Failure — low light / glare"
        caption = "Under-exposed CAM_FRONT; divider class collapses to background."
        rgb = (rgb * 0.35).astype(np.uint8)
        pred[60:140, 80:120] = 0
        gt[60:140, 80:120] = 5
    else:  # occlusion
        title = "Failure — partial occlusion"
        caption = "Lead vehicle occludes walkway; model hallucinates stop_line."
        rgb[70:130, 120:200] = (40, 40, 40)
        pred[100:120, 130:170] = 3
        gt[100:120, 130:170] = 2

    return FigureCase(tag=tag, title=title, caption=caption, rgb=rgb, pred=pred, gt=gt)


def build_default_cases() -> List[FigureCase]:
    return [_synthetic_case("good"), _synthetic_case("range"), _synthetic_case("night"), _synthetic_case("occlusion")]


def render_montage(
    cases: Sequence[FigureCase],
    output_path: str | Path,
    dpi: int = 120,
) -> Path:
    """
    Render a 4-row montage: RGB | pred | GT | caption.

    Rows: good, range (failure), night (failure), occlusion (failure).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmap = _class_cmap(NUM_BEV_CLASSES)

    fig = plt.figure(figsize=(12, 10), facecolor="white")
    gs = GridSpec(len(cases), 3, figure=fig, width_ratios=[1.1, 1.0, 1.0], hspace=0.35, wspace=0.15)

    for row, case in enumerate(cases):
        ax_rgb = fig.add_subplot(gs[row, 0])
        ax_pred = fig.add_subplot(gs[row, 1])
        ax_gt = fig.add_subplot(gs[row, 2])

        ax_rgb.imshow(case.rgb)
        ax_rgb.set_title(f"{case.title}\nRGB", fontsize=9)
        ax_rgb.axis("off")

        ax_pred.imshow(_colorize_labels(case.pred, cmap))
        ax_pred.set_title("Pred BEV", fontsize=9)
        ax_pred.axis("off")

        if case.gt is not None:
            ax_gt.imshow(_colorize_labels(case.gt, cmap))
        ax_gt.set_title("GT BEV", fontsize=9)
        ax_gt.axis("off")

        fig.text(
            0.5,
            1.0 - (row + 0.92) / len(cases),
            case.caption,
            ha="center",
            va="top",
            fontsize=8,
            color="#333333",
        )

    legend_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=cmap[i], markersize=8, label=name)
        for i, name in enumerate(BEV_SEG_CLASSES)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.suptitle("BEV Segmentation — Good vs Failure Cases (nuScenes-mini scaffold)", fontsize=11, y=0.995)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_figures(output_dir: str | Path = "figures") -> Dict[str, Path]:
    out_dir = Path(output_dir)
    cases = build_default_cases()
    montage_path = render_montage(cases, out_dir / "bev_good_failure_montage.png")
    return {"montage": montage_path}
