# BEV nuScenes-mini — Project Scope

## Goal

Camera-to-BEV semantic segmentation on **nuScenes-mini** using a pretrained
Lift-Splat-Shoot family model. Engineering judgment and honest failure analysis,
not leaderboard chasing.

## Dataset

- **nuScenes-mini** via the [official devkit](https://github.com/nutonomy/nuscenes-devkit)
- Eval split: 8-scene mini-val (`scene-0061`, …, `scene-1100`)
- Synthetic fallback when `data/nuscenes/v1.0-mini` is absent (scaffold only)

## Model

- Pretrained Lift-Splat-Shoot BEV segmentation wrapper (`bev/model.py`)
- Checkpoint path: `checkpoints/lss_seg_mini.pth` (not bundled; stub weights if missing)

## Evaluation (in scope)

| Metric | Detail |
|--------|--------|
| Per-class IoU | Table on mini-val (or synthetic GT for smoke) |
| Latency | Single-batch wall-clock on stated hardware (CPU default) |
| Figures | 1 good + 3 failure cases: long range, night, occlusion |

## Hard module (Part B — not Part A)

`bev/temporal_ekf.py` — per-cell Bayesian/EKF smoothing of BEV class logits
across consecutive frames, warping the prior grid forward with ego motion.
Links to [occupancy-ekf-fusion](../occupancy-ekf-fusion) log-odds filtering.

## Time budget

**15 hours total** (hard cap)

| Block | Hours |
|-------|-------|
| Data loader + devkit wiring | 2 |
| LSS wrapper + checkpoint smoke | 3 |
| Eval harness (IoU + latency) | 2 |
| Figures + writeup | 3 |
| Temporal EKF (Part B) | 4 |
| Buffer / integration | 1 |

## Non-goals

- Training or fine-tuning
- Custom BEV architectures
- Full nuScenes (non-mini) eval
- Leaderboard-grade numbers
- ROS / deployment

## Timeline

- Kickoff: week of 2026-06-22
- Publish: **2026-07-12**

## Repository layout

```
bev/
  data.py          # nuScenes-mini loader (official devkit)
  model.py         # Lift-Splat-Shoot wrapper (stub weights)
  eval.py          # per-class IoU + latency
  temporal_ekf.py  # Part B: ego-motion BEV logit smoothing
  figures.py       # good/failure montage
  types.py         # shared constants
run_pipeline.py    # CLI: eval | figures | smoke-ekf | info
scripts/sanitize.py
tests/
SCOPE.md
```

## Part A status

Scaffold runnable with synthetic data; `temporal_ekf` API stubbed with 2-frame
smoke test. Real EKF math deferred to Part B.
