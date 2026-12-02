"""8-state Constant-Velocity Linear Kalman Filter in bounding-box space.

State vector:
    x = [cx, cy, a, h, vx, vy, va, vh]^T
where:
    (cx, cy) = box center in pixels
    a        = aspect ratio (w / h)
    h        = box height in pixels
    (vx, vy, va, vh) = per-frame velocities

Follows the scale-adaptive noise model (SORT / DeepSORT / ByteTrack) and adds
exact Cholesky-based Mahalanobis gating + configurable measurement noise scaling
for heterogeneous sensors (neural detector vs. FFT correlation fallback).
"""
from __future__ import annotations

import numpy as np

# 95% and 99% chi-square quantiles for 4 degrees of freedom (cx, cy, a, h)
CHI2_INV_95_DOF4 = 9.4877
CHI2_INV_99_DOF4 = 13.2767


def xyxy_to_xyah_batch(boxes: np.ndarray) -> np.ndarray:
    """Vectorized [N, 4] xyxy -> [N, 4] [cx, cy, a, h]."""
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    cx = boxes[:, 0] + 0.5 * w
    cy = boxes[:, 1] + 0.5 * h
    return np.stack([cx, cy, w / h, h], axis=1)


def xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] -> [cx, cy, aspect_ratio, h]."""
    w = max(float(box[2] - box[0]), 1.0)
    h = max(float(box[3] - box[1]), 1.0)
    cx = float(box[0]) + 0.5 * w
    cy = float(box[1]) + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def xyah_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, a, h, ...] -> [x1, y1, x2, y2]."""
    cx, cy, a, h = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    h = max(h, 2.0)
    a = np.clip(a, 0.1, 10.0)
    w = max(a * h, 2.0)
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


class KalmanBoxFilter:
    """Constant-velocity linear Kalman filter for a single 2D bounding box."""

    # Precomputed constant-velocity transition F (8x8) and observation H (4x8)
    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(
        self,
        init_xyxy: np.ndarray,
        std_weight_pos: float = 1.0 / 20.0,
        std_weight_vel: float = 1.0 / 160.0,
    ) -> None:
        self.std_weight_pos = std_weight_pos
        self.std_weight_vel = std_weight_vel

        z0 = xyxy_to_xyah(init_xyxy)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = z0

        h = max(z0[3], 4.0)
        std = np.array([
            2.0 * std_weight_pos * h,
            2.0 * std_weight_pos * h,
            1e-2,
            2.0 * std_weight_pos * h,
            10.0 * std_weight_vel * h,
            10.0 * std_weight_vel * h,
            1e-5,
            10.0 * std_weight_vel * h,
        ], dtype=np.float64)
        self.cov = np.diag(std ** 2)

    def predict(self, velocity_decay: float = 0.96) -> np.ndarray:
        """Advance state by 1 frame; returns predicted [x1, y1, x2, y2]."""
        # Prevent negative height/aspect extrapolation during long coasts
        if self.mean[3] + self.mean[7] <= 2.0:
            self.mean[7] = 0.0
        # Mild velocity damping improves stability during multi-frame UAV maneuvers
        self.mean[4:] *= velocity_decay

        h = max(self.mean[3], 4.0)
        std_q = np.array([
            self.std_weight_pos * h,
            self.std_weight_pos * h,
            1e-2,
            self.std_weight_pos * h,
            self.std_weight_vel * h,
            self.std_weight_vel * h,
            1e-5,
            self.std_weight_vel * h,
        ], dtype=np.float64)
        Q = np.diag(std_q ** 2)

        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + Q
        return self.xyxy

    def _project(self, r_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Project state to measurement space (mean_z, innovation_cov S)."""
        h = max(self.mean[3], 4.0)
        std_r = np.array([
            self.std_weight_pos * h * r_scale,
            self.std_weight_pos * h * r_scale,
            1e-1 * r_scale,
            self.std_weight_pos * h * r_scale,
        ], dtype=np.float64)
        R = np.diag(std_r ** 2)
        mean_z = self._H @ self.mean
        S = self._H @ self.cov @ self._H.T + R
        return mean_z, S

    def update(self, meas_xyxy: np.ndarray, r_scale: float = 1.0) -> np.ndarray:
        """Joseph-stabilized Kalman measurement update; returns updated [x1, y1, x2, y2]."""
        z = xyxy_to_xyah(meas_xyxy)
        mean_z, S = self._project(r_scale=r_scale)

        # Solve K = P H^T S^{-1} via Cholesky factorization
        L = np.linalg.cholesky(S + 1e-9 * np.eye(4))
        # Solve S * K^T = H * P
        HP = self._H @ self.cov
        y_tmp = np.linalg.solve(L, HP)
        K = np.linalg.solve(L.T, y_tmp).T  # (8, 4)

        innovation = z - mean_z
        self.mean = self.mean + K @ innovation
        # Ensure positive height & aspect ratio
        self.mean[2] = float(np.clip(self.mean[2], 0.1, 10.0))
        self.mean[3] = max(float(self.mean[3]), 2.0)

        I_KH = np.eye(8) - K @ self._H
        self.cov = I_KH @ self.cov @ I_KH.T + K @ (S - self._H @ self.cov @ self._H.T) @ K.T
        return self.xyxy

    def mahalanobis_sq(self, boxes_xyxy: np.ndarray, r_scale: float = 1.0, zs_xyah: np.ndarray | None = None) -> np.ndarray:
        """Compute squared Mahalanobis distance d_M^2 for N candidate boxes [N, 4]."""
        if len(boxes_xyxy) == 0:
            return np.empty((0,), dtype=np.float64)
        mean_z, S = self._project(r_scale=r_scale)
        L = np.linalg.cholesky(S + 1e-9 * np.eye(4))

        zs = zs_xyah if zs_xyah is not None else xyxy_to_xyah_batch(boxes_xyxy)
        diff = (zs - mean_z[None, :]).T  # (4, N)
        whitened = np.linalg.solve(L, diff)  # (4, N)
        return np.sum(whitened * whitened, axis=0)

    @property
    def xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.mean[4]), float(self.mean[5])
