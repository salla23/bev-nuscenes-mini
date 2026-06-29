#!/usr/bin/env python3
"""Entry point for the BEV nuScenes-mini scaffold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bev.data import NuScenesMiniLoader, dataset_available
from bev.eval import format_iou_table, run_mini_val_eval
from bev.figures import generate_figures
from bev.model import LiftSplatShootSeg
from bev.temporal_ekf import EgoMotion, run_two_frame_smoke


def cmd_smoke_ekf() -> int:
    """Synthetic 2-frame temporal EKF smoke test."""
    h, w, c = 32, 32, 6
    rng = __import__("numpy").random.default_rng(0)
    logits_a = rng.normal(size=(h, w, c)).astype("float32")
    logits_b = rng.normal(size=(h, w, c)).astype("float32")
    ego = EgoMotion(dx=1.2, dy=0.1, dyaw=0.05)
    out = run_two_frame_smoke(logits_a, logits_b, ego)
    assert out.shape == (h, w, c)
    print("temporal_ekf smoke: OK", out.shape)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    report = run_mini_val_eval(
        dataroot=args.dataroot,
        checkpoint=args.checkpoint,
        max_samples=args.max_samples,
        device=args.device,
    )
    print(f"Backend: {report.backend}  samples_with_gt: {report.num_samples}")
    print(format_iou_table(report.per_class_iou))
    print(f"mIoU: {report.mean_iou:.3f}")
    print(
        "Latency (ms): "
        f"mean={report.latency['mean_ms']:.1f}  "
        f"p50={report.latency['p50_ms']:.1f}  "
        f"p95={report.latency['p95_ms']:.1f}"
    )
    if args.metrics_json:
        Path(args.metrics_json).write_text(
            json.dumps(
                {
                    "backend": report.backend,
                    "num_samples": report.num_samples,
                    "per_class_iou": report.per_class_iou,
                    "mean_iou": report.mean_iou,
                    "latency_ms": report.latency,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    paths = generate_figures(args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    avail = dataset_available(args.dataroot)
    loader = NuScenesMiniLoader(dataroot=args.dataroot)
    print(f"nuScenes-mini on disk: {avail}")
    print(f"loader backend: {'synthetic' if loader._use_synthetic else 'nuscenes-mini'}")
    print(f"split samples: {len(loader)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BEV nuScenes-mini scaffold")
    p.add_argument("--dataroot", default="data/nuscenes", help="nuScenes dataroot")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("smoke-ekf", help="Run synthetic 2-frame temporal EKF smoke test")

    pe = sub.add_parser("eval", help="mini-val IoU + latency")
    pe.add_argument("--checkpoint", default="checkpoints/lss_seg_mini.pth")
    pe.add_argument("--max-samples", type=int, default=8)
    pe.add_argument("--device", default="cpu")
    pe.add_argument("--metrics-json", default="")

    pf = sub.add_parser("figures", help="Render good/failure montage")
    pf.add_argument("--output-dir", default="figures")

    pi = sub.add_parser("info", help="Print dataset / loader status")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "smoke-ekf":
        return cmd_smoke_ekf()
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "figures":
        return cmd_figures(args)
    if args.cmd == "info":
        return cmd_info(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
