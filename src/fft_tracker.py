"""Fourier-domain Discriminative Correlation Filter (MOSSE) with PSR lock gating.

Implemented from scratch in NumPy/OpenCV (no opencv-contrib dependency) for
sub-millisecond CPU visual fallback during neural detector blackouts or heavy
UAV motion blur.

Frequency-domain ridge regression objective:
    H* = A / (B + lambda)
where:
    A_t = (1 - eta) * A_{t-1} + eta * (G * conj(F_t))
    B_t = (1 - eta) * B_{t-1} + eta * (F_t * conj(F_t))

Peak-to-Sidelobe Ratio (PSR) provides an explicit lock-confidence metric:
    PSR = (peak - mean(sidelobe)) / (std(sidelobe) + eps)
Low PSR indicates occlusion, target exit, or severe texture loss, preventing
the visual fallback from drifting onto background clutter.
"""
from __future__ import annotations

import cv2
import numpy as np


class MOSSETracker:
    """Single-target Fourier correlation filter with PSR confidence gating."""

    def __init__(
        self,
        patch_size: int = 64,
        search_scale: float = 2.2,
        sigma: float = 2.0,
        lr: float = 0.125,
        reg_lambda: float = 1e-3,
        sidelobe_excl_radius: int = 5,
    ) -> None:
        self.patch_size = patch_size
        self.search_scale = search_scale
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.sidelobe_excl_radius = sidelobe_excl_radius

        # Precompute 2D Hann window and target Gaussian response in FFT space
        hann_1d = np.hanning(patch_size).astype(np.float32)
        self._window = np.outer(hann_1d, hann_1d)

        yy, xx = np.mgrid[0:patch_size, 0:patch_size].astype(np.float32)
        center = (patch_size - 1) / 2.0
        g = np.exp(-0.5 * ((xx - center) ** 2 + (yy - center) ** 2) / (sigma ** 2))
        g = g / (np.max(g) + 1e-8)
        self._G = np.fft.rfft2(g)

        self._A: np.ndarray | None = None
        self._B: np.ndarray | None = None
        self.initialized = False
        self.last_psr: float = 0.0

    def _extract_patch(
        self, gray: np.ndarray, box_xyxy: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """Crop a search window around box_xyxy and return (preprocessed_patch, sx, sy).

        sx, sy map pixel shifts in patch_size space back to full-image pixel shifts.
        """
        H, W = gray.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        bw = max(x2 - x1, 6.0)
        bh = max(y2 - y1, 6.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Keep square-ish context so small UAV targets (12-24px) retain surrounding cue
        side = max(bw, bh) * self.search_scale
        side = max(side, 28.0)
        sw = max(bw * self.search_scale, side * 0.85)
        sh = max(bh * self.search_scale, side * 0.85)

        rx1 = int(np.floor(cx - 0.5 * sw))
        ry1 = int(np.floor(cy - 0.5 * sh))
        rx2 = int(np.ceil(cx + 0.5 * sw))
        ry2 = int(np.ceil(cy + 0.5 * sh))

        # Clamp with replicate border padding if near frame boundary
        pad_l = max(0, -rx1)
        pad_t = max(0, -ry1)
        pad_r = max(0, rx2 - W)
        pad_b = max(0, ry2 - H)

        cx1 = max(0, rx1)
        cy1 = max(0, ry1)
        cx2 = min(W, rx2)
        cy2 = min(H, ry2)

        if cx2 <= cx1 or cy2 <= cy1:
            patch = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
            return patch, sw / self.patch_size, sh / self.patch_size

        crop = gray[cy1:cy2, cx1:cx2]
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(
                crop, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE
            )

        actual_h, actual_w = crop.shape[:2]
        resized = cv2.resize(
            crop, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)

        # Log-intensity normalization (robust to UAV dusk / shadow shifts) + Hann window
        resized = np.log1p(resized)
        resized = (resized - float(np.mean(resized))) / (float(np.std(resized)) + 1e-5)
        patch = resized * self._window

        sx = actual_w / float(self.patch_size)
        sy = actual_h / float(self.patch_size)
        return patch, sx, sy

    def init_or_update(self, gray: np.ndarray, box_xyxy: np.ndarray) -> None:
        """Initialize or EMA-update the correlation filter from a trusted detection."""
        patch, _, _ = self._extract_patch(gray, box_xyxy)
        F = np.fft.rfft2(patch)
        A_new = self._G * np.conj(F)
        B_new = F * np.conj(F)

        if not self.initialized or self._A is None or self._B is None:
            self._A = A_new
            self._B = B_new
            self.initialized = True
        else:
            eta = self.lr
            self._A = (1.0 - eta) * self._A + eta * A_new
            self._B = (1.0 - eta) * self._B + eta * B_new

    def locate(
        self,
        gray: np.ndarray,
        pred_xyxy: np.ndarray,
        psr_threshold: float = 6.5,
        max_shift_frac: float = 0.35,
    ) -> tuple[bool, np.ndarray, float]:
        """Search around Kalman-predicted box and return (locked, refined_xyxy, psr)."""
        if not self.initialized or self._A is None or self._B is None:
            return False, pred_xyxy.copy(), 0.0

        patch, sx, sy = self._extract_patch(gray, pred_xyxy)
        F = np.fft.rfft2(patch)
        H_conj = self._A / (self._B + self.reg_lambda)
        response = np.fft.irfft2(H_conj * F, s=(self.patch_size, self.patch_size))

        # Locate integer peak
        peak_flat = int(np.argmax(response))
        py, px = divmod(peak_flat, self.patch_size)
        peak_val = float(response[py, px])

        # Compute Peak-to-Sidelobe Ratio excluding an (2r+1)x(2r+1) window around peak
        r = self.sidelobe_excl_radius
        mask = np.ones((self.patch_size, self.patch_size), dtype=bool)
        y0, y1 = max(0, py - r), min(self.patch_size, py + r + 1)
        x0, x1 = max(0, px - r), min(self.patch_size, px + r + 1)
        mask[y0:y1, x0:x1] = False
        sidelobe = response[mask]
        mean_sl = float(np.mean(sidelobe))
        std_sl = float(np.std(sidelobe))
        psr = (peak_val - mean_sl) / (std_sl + 1e-6)
        self.last_psr = psr

        if psr < psr_threshold:
            return False, pred_xyxy.copy(), psr

        # Sub-pixel parabolic refinement along x and y
        sub_dx = 0.0
        sub_dy = 0.0
        if 0 < px < self.patch_size - 1:
            denom = 2.0 * (response[py, px - 1] - 2.0 * peak_val + response[py, px + 1])
            if abs(denom) > 1e-8:
                sub_dx = float(np.clip((response[py, px - 1] - response[py, px + 1]) / denom, -0.5, 0.5))
        if 0 < py < self.patch_size - 1:
            denom = 2.0 * (response[py - 1, px] - 2.0 * peak_val + response[py + 1, px])
            if abs(denom) > 1e-8:
                sub_dy = float(np.clip((response[py - 1, px] - response[py + 1, px]) / denom, -0.5, 0.5))

        center = (self.patch_size - 1) / 2.0
        dx_patch = (px + sub_dx) - center
        dy_patch = (py + sub_dy) - center

        # Reject implausibly large shifts near patch border (wrap-around / distraction lock)
        max_patch_shift = self.patch_size * max_shift_frac
        if abs(dx_patch) > max_patch_shift or abs(dy_patch) > max_patch_shift:
            return False, pred_xyxy.copy(), psr

        dx_img = dx_patch * sx
        dy_img = dy_patch * sy

        H_img, W_img = gray.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in pred_xyxy]
        bw = x2 - x1
        bh = y2 - y1
        nx1 = float(np.clip(x1 + dx_img, 0.0, max(0.0, W_img - bw)))
        ny1 = float(np.clip(y1 + dy_img, 0.0, max(0.0, H_img - bh)))
        refined = np.array([nx1, ny1, nx1 + bw, ny1 + bh], dtype=np.float64)

        # Conservative online adaptation during high-PSR fallback (half normal lr)
        if psr >= psr_threshold + 2.5:
            old_lr = self.lr
            self.lr = old_lr * 0.35
            self.init_or_update(gray, refined)
            self.lr = old_lr

        return True, refined, psr
