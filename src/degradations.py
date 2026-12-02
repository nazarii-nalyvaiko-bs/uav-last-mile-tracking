"""Deterministic UAV camera & detector stress degradations.

Simulates realistic edge-UAV failure regimes on real VisDrone-MOT sequences:
  1. clean:             unmodified frames, full detector cadence
  2. motion_blur:       periodic directional gimbal-shake PSF blur bursts
  3. detector_blackout: periodic 5-frame detector dropouts (33% edge duty-cycle
                        throttling / EW or occlusion blackout while video stays live)
  4. combined_stress:   simultaneous gimbal motion blur + detector blackout bursts
                        + mild sensor readout noise
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class FrameStressSpec:
    frame_idx: int          # 1-based frame index
    blur_kernel: int        # 0 = no blur, odd int >= 9 = directional blur length
    blur_angle_deg: float
    noise_sigma: float
    detector_blackout: bool


def directional_motion_blur(img: np.ndarray, kernel_len: int, angle_deg: float) -> np.ndarray:
    """Convolve image with a linear directional motion-blur PSF kernel."""
    if kernel_len < 3:
        return img
    k = int(kernel_len) | 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def apply_frame_stress(img: np.ndarray, spec: FrameStressSpec, rng: np.random.Generator) -> np.ndarray:
    """Apply optical blur and sensor noise to a BGR frame (returns copy if modified)."""
    out = img
    if spec.blur_kernel >= 3:
        out = directional_motion_blur(out, spec.blur_kernel, spec.blur_angle_deg)
    if spec.noise_sigma > 0.0:
        noise = rng.normal(0.0, spec.noise_sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return out


def build_regime_schedule(num_frames: int, regime: str, seed: int = 42) -> list[FrameStressSpec]:
    """Generate a reproducible per-frame degradation schedule for a sequence."""
    rng = np.random.default_rng(seed)
    specs: list[FrameStressSpec] = []

    for f in range(1, num_frames + 1):
        # Leave warm-up frames (1..12) clean so tracks establish before first stress burst
        cycle = (f - 1) % 18
        in_burst = f > 12 and (10 <= cycle <= 14)  # 5-frame burst every 18 frames (~28%)

        if regime == "clean":
            specs.append(FrameStressSpec(f, 0, 0.0, 0.0, False))
        elif regime == "motion_blur":
            if in_burst:
                klen = int(rng.choice([13, 15, 17]))
                angle = float(rng.uniform(-35.0, 35.0))
                specs.append(FrameStressSpec(f, klen, angle, 3.0, False))
            else:
                specs.append(FrameStressSpec(f, 0, 0.0, 0.0, False))
        elif regime == "detector_blackout":
            specs.append(FrameStressSpec(f, 0, 0.0, 0.0, in_burst))
        elif regime == "combined_stress":
            # Mild gimbal shake during blackout + heavy blur right around recovery frames
            in_blur = f > 12 and (9 <= cycle <= 15)
            klen = int(rng.choice([11, 13, 15])) if in_blur else 0
            angle = float(rng.uniform(-35.0, 35.0)) if in_blur else 0.0
            noise = 4.0 if in_blur else 0.0
            specs.append(FrameStressSpec(f, klen, angle, noise, in_burst))
        else:
            raise ValueError(f"Unknown regime: {regime}")

    return specs
