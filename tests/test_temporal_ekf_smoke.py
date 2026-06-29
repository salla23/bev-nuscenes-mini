"""Synthetic 2-frame smoke test for temporal_ekf (Part A)."""

from __future__ import annotations

import numpy as np

from bev.temporal_ekf import EgoMotion, TemporalEKFSmoother, run_two_frame_smoke


def test_two_frame_smoke_shape():
    h, w, c = 16, 16, 6
    rng = np.random.default_rng(42)
    logits_a = rng.normal(size=(h, w, c)).astype(np.float32)
    logits_b = rng.normal(size=(h, w, c)).astype(np.float32)
    ego = EgoMotion(dx=0.8, dy=-0.2, dyaw=0.02)
    out = run_two_frame_smoke(logits_a, logits_b, ego)
    assert out.shape == (h, w, c)
    np.testing.assert_array_equal(out, logits_b)


def test_smoother_frame_count():
    h, w, c = 8, 8, 4
    smoother = TemporalEKFSmoother(num_classes=c, grid_shape=(h, w))
    logits = np.zeros((h, w, c), dtype=np.float32)
    logits[..., 1] = 1.0
    smoother.update(logits)
    smoother.predict(EgoMotion(dx=1.0, dy=0.0, dyaw=0.0))
    smoother.update(logits + 0.1)
    assert smoother.frame_count == 2
    labels = smoother.smoothed_labels()
    assert labels.shape == (h, w)


def test_predict_noop_when_empty():
    smoother = TemporalEKFSmoother(num_classes=6, grid_shape=(4, 4))
    smoother.predict(EgoMotion(dx=1.0, dy=0.0, dyaw=0.0))  # should not raise
    assert smoother.posterior_logits is None
