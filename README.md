# BEV Perception on nuScenes-mini
> **Status: work in progress.** The architecture and approach are described below;
> the core implementation is in active development.
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Scoped **15-hour** project: pretrained Lift-Splat-Shoot BEV semantic segmentation
on [nuScenes-mini](https://www.nuscenes.org/nuscenes), with temporal logit
smoothing (Part B) linking to the sibling
[occupancy-ekf-fusion](../occupancy-ekf-fusion) repo.

See [SCOPE.md](SCOPE.md) for time budget and non-goals (**no training**).

---

## Quick start

```bash
pip install -r requirements.txt

# Loader status (synthetic fallback if mini not downloaded)
python run_pipeline.py info

# Synthetic 2-frame temporal EKF smoke test
python run_pipeline.py smoke-ekf

# mini-val IoU table + latency (stub LSS weights)
python run_pipeline.py eval --max-samples 8

# Good / failure montage (range, night, occlusion)
python run_pipeline.py figures

# Sanitization gate
python scripts/sanitize.py

# Unit tests
pytest tests/ -q
```

### nuScenes-mini (optional)

Download [nuScenes-mini](https://www.nuscenes.org/download) into `data/nuscenes/`
so that `data/nuscenes/v1.0-mini/` exists. The loader then uses real keyframes;
otherwise deterministic synthetic samples keep the scaffold runnable.

---

## Layout

| Module | Role | Part A |
|--------|------|--------|
| `bev/data.py` | Official devkit loader | Implemented |
| `bev/model.py` | LSS seg wrapper | Stub weights |
| `bev/eval.py` | Per-class IoU + latency | Implemented |
| `bev/temporal_ekf.py` | Ego-motion logit smoother | **Stub** (Part B) |
| `bev/figures.py` | Good/failure montage | Synthetic demo |

---

## Part A / Part B

- **Part A (this commit):** Runnable scaffold, honest stubs, smoke tests.
- **Part B:** Real per-cell Bayesian/EKF smoothing in `temporal_ekf.py` —
  the differentiator connecting BEV logits to occupancy-grid filtering.
