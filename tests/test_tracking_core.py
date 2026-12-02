"""Unit tests for KalmanBoxFilter, MOSSETracker, and CLEAR MOT / IDF1 metrics."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kalman import CHI2_INV_95_DOF4, KalmanBoxFilter
from fft_tracker import MOSSETracker
from metrics import evaluate_sequence


def test_kalman_constant_velocity_and_mahalanobis_gate() -> None:
    kf = KalmanBoxFilter(np.array([100.0, 200.0, 140.0, 230.0]))
    vx, vy = 4.0, -2.5
    for step in range(1, 15):
        kf.predict(velocity_decay=1.0)
        gt = np.array([100 + vx * step, 200 + vy * step, 140 + vx * step, 230 + vy * step])
        kf.update(gt)

    pred = kf.predict(velocity_decay=1.0)
    expected = np.array([100 + vx * 15, 200 + vy * 15, 140 + vx * 15, 230 + vy * 15])
    assert np.max(np.abs(pred - expected)) < 1.5

    # Mahalanobis distance should accept expected box and strongly reject a distant box
    d2 = kf.mahalanobis_sq(np.stack([expected, expected + 120.0], axis=0))
    assert d2[0] < CHI2_INV_95_DOF4
    assert d2[1] > CHI2_INV_95_DOF4 * 10.0


def test_mosse_fft_shift_recovery_and_occlusion_psr_rejection() -> None:
    rng = np.random.default_rng(7)
    H, W = 240, 320
    bg = rng.normal(120.0, 18.0, size=(H, W)).clip(0, 255).astype(np.uint8)
    # Place a textured synthetic vehicle patch
    tx, ty, tw, th = 140, 100, 32, 24
    template = np.zeros((th, tw), dtype=np.uint8)
    template[3:-3, 3:-3] = 220
    template[6:-6, 8:14] = 40
    template[6:-6, 18:24] = 40
    frame1 = bg.copy()
    frame1[ty:ty + th, tx:tx + tw] = template

    mosse = MOSSETracker(patch_size=64, search_scale=2.2)
    box1 = np.array([tx, ty, tx + tw, ty + th], dtype=np.float64)
    mosse.init_or_update(frame1, box1)

    # Shift target by (+7, -5) pixels in frame 2
    dx, dy = 7, -5
    frame2 = bg.copy()
    frame2[ty + dy:ty + dy + th, tx + dx:tx + dx + tw] = template

    locked, est_box, psr = mosse.locate(frame2, box1, psr_threshold=6.5)
    assert locked, f"Expected MOSSE lock, got PSR={psr:.2f}"
    assert psr > 8.0
    est_dx = est_box[0] - box1[0]
    est_dy = est_box[1] - box1[1]
    assert abs(est_dx - dx) < 2.0 and abs(est_dy - dy) < 2.0

    # Replace target region with flat occluder -> PSR must drop and reject lock
    frame_occ = bg.copy()
    frame_occ[ty - 15:ty + th + 15, tx - 15:tx + tw + 15] = 80
    locked_occ, _, psr_occ = mosse.locate(frame_occ, box1, psr_threshold=6.5)
    assert not locked_occ, f"Expected occlusion rejection, got PSR={psr_occ:.2f}"


def test_mot_metrics_exactness() -> None:
    box = np.array([50.0, 50.0, 90.0, 90.0])
    gt = {f: [(1, box, 3)] for f in range(1, 11)}

    # Perfect tracking
    preds_perfect = {f: [(10, box, 0.9)] for f in range(1, 11)}
    m = evaluate_sequence(gt, preds_perfect, list(range(1, 11)))
    assert abs(m.mota - 1.0) < 1e-6
    assert abs(m.idf1 - 1.0) < 1e-6
    assert m.idsw == 0

    # One ID switch halfway through (frames 1..5 -> id 10, frames 6..10 -> id 11)
    preds_sw = {f: [(10 if f <= 5 else 11, box, 0.9)] for f in range(1, 11)}
    m_sw = evaluate_sequence(gt, preds_sw, list(range(1, 11)))
    assert m_sw.idsw == 1
    assert abs(m_sw.mota - 0.9) < 1e-6
    assert abs(m_sw.idf1 - 0.5) < 1e-6


if __name__ == "__main__":
    test_kalman_constant_velocity_and_mahalanobis_gate()
    test_mosse_fft_shift_recovery_and_occlusion_psr_rejection()
    test_mot_metrics_exactness()
    print("ALL UNIT TESTS PASSED!")
