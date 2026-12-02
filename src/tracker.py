"""Four comparable UAV multi-object trackers sharing the same detector input.

1. GreedyIoUTracker:
   Naive frame-to-frame greedy IoU matcher on high-confidence detections only.
   No motion model, no low-confidence recovery, no dropout bridging.

2. ByteTrackKF:
   8-state Constant-Velocity Kalman Filter + Cholesky Mahalanobis gating +
   Two-Stage Hungarian association (Stage 1: high-conf vs active/lost;
   Stage 2: low-conf recovery vs unmatched active tracks). Holds track IDs
   through short occlusions/blackouts via Kalman coasting in `lost` state,
   emitting tracks only when visually matched to a detection.

3. ByteTrackKFCoast:
   Same 2-stage ByteTrack + emits pure Kalman dead-reckoning boxes during short
   detector dropouts (up to `max_bridge_frames`). Demonstrates the failure mode
   of unverified dead-reckoning: drifts on UAV yaw/turns and creates false
   positives when targets exit or become occluded.

4. HybridLastMileTracker:
   ByteTrackKF + per-track Fourier-domain MOSSE Correlation Filter fallback
   during missed detections / detector blackouts (up to `max_bridge_frames`).
   Searches a Kalman-centered ROI in <1 ms/track; updates Kalman with higher
   measurement noise (r_scale=1.6) and emits the locked box ONLY when Peak-to-
   Sidelobe Ratio (PSR >= psr_thresh) confirms true visual target lock.
   Otherwise drops gracefully to `lost` state without hallucinating clutter.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

from kalman import CHI2_INV_95_DOF4, KalmanBoxFilter, xyxy_to_xyah_batch
from fft_tracker import MOSSETracker
from metrics import iou_matrix


@dataclass
class Detection:
    xyxy: np.ndarray
    score: float
    cls_id: int


@dataclass
class TrackState:
    track_id: int
    xyxy: np.ndarray
    score: float
    cls_id: int
    source: str     # "DET", "DET-LOW", "FFT-LOCK", "KF-COAST"
    psr: float = 0.0


class GreedyIoUTracker:
    """Baseline: greedy frame-to-frame IoU matching on high-conf detections."""

    def __init__(self, high_thresh: float = 0.30, iou_thresh: float = 0.30) -> None:
        self.high_thresh = high_thresh
        self.iou_thresh = iou_thresh
        self._next_id = 1
        self._active: list[tuple[int, np.ndarray, float, int]] = []

    def update(self, gray: np.ndarray, detections: list[Detection]) -> list[TrackState]:
        dets = [d for d in detections if d.score >= self.high_thresh]
        if not dets:
            self._active = []
            return []

        det_boxes = np.stack([d.xyxy for d in dets], axis=0)
        new_active: list[tuple[int, np.ndarray, float, int]] = []
        used_dets: set[int] = set()

        if self._active:
            trk_boxes = np.stack([t[1] for t in self._active], axis=0)
            ious = iou_matrix(trk_boxes, det_boxes)
            # Greedy match by highest IoU first
            pairs = []
            for ti in range(len(self._active)):
                for di in range(len(dets)):
                    if ious[ti, di] >= self.iou_thresh:
                        pairs.append((float(ious[ti, di]), ti, di))
            pairs.sort(reverse=True)
            used_trks: set[int] = set()
            for _, ti, di in pairs:
                if ti in used_trks or di in used_dets:
                    continue
                used_trks.add(ti)
                used_dets.add(di)
                tid = self._active[ti][0]
                d = dets[di]
                new_active.append((tid, d.xyxy.copy(), d.score, d.cls_id))

        for di, d in enumerate(dets):
            if di not in used_dets:
                tid = self._next_id
                self._next_id += 1
                new_active.append((tid, d.xyxy.copy(), d.score, d.cls_id))

        self._active = new_active
        return [
            TrackState(tid, box.copy(), score, cls_id, source="DET")
            for tid, box, score, cls_id in self._active
        ]


class _KFTrack:
    """Internal track object shared by ByteTrackKF, ByteTrackKFCoast, and HybridLastMile."""

    def __init__(
        self,
        track_id: int,
        det: Detection,
        use_fft: bool = False,
        gray: np.ndarray | None = None,
    ) -> None:
        self.track_id = track_id
        self.kf = KalmanBoxFilter(det.xyxy)
        self.score = float(det.score)
        self.cls_id = int(det.cls_id)
        self.hits = 1
        self.age = 1
        self.time_since_det = 0
        self.time_since_update = 0
        self.state = "tentative"  # "tentative" | "active" | "lost"
        self.last_source = "DET"
        self.last_psr = 0.0

        self.mosse: MOSSETracker | None = MOSSETracker() if use_fft else None
        if self.mosse is not None and gray is not None:
            self.mosse.init_or_update(gray, det.xyxy)

    @property
    def xyxy(self) -> np.ndarray:
        return self.kf.xyxy

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_det += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update_from_det(
        self,
        det: Detection,
        source: str,
        gray: np.ndarray | None = None,
        min_hits: int = 2,
    ) -> None:
        self.kf.update(det.xyxy, r_scale=1.0)
        self.score = float(det.score)
        self.cls_id = int(det.cls_id)
        self.hits += 1
        self.time_since_det = 0
        self.time_since_update = 0
        self.last_source = source
        if self.hits >= min_hits or det.score >= 0.45:
            self.state = "active"
        # Only update correlation template on reliable high-confidence detections
        if self.mosse is not None and gray is not None and source == "DET":
            self.mosse.init_or_update(gray, det.xyxy)

    def try_fft_fallback(
        self, gray: np.ndarray, psr_thresh: float = 6.5, r_scale: float = 1.6
    ) -> tuple[bool, float]:
        if self.mosse is None or not self.mosse.initialized:
            return False, 0.0
        locked, refined_box, psr = self.mosse.locate(
            gray, self.kf.xyxy, psr_threshold=psr_thresh
        )
        self.last_psr = psr
        if locked:
            self.kf.update(refined_box, r_scale=r_scale)
            self.time_since_update = 0
            self.last_source = "FFT-LOCK"
            return True, psr
        return False, psr


class ByteTrackKF:
    """Two-Stage Hungarian ByteTrack with 8-state Kalman + Mahalanobis gating.

    Configurable modes:
      - bridge_mode="none": standard ByteTrack (holds lost IDs internally, no unverified emission)
      - bridge_mode="coast": emits pure Kalman dead-reckoning during short dropouts
      - bridge_mode="fft": emits PSR-gated MOSSE FFT visual fallback during short dropouts
    """

    def __init__(
        self,
        high_thresh: float = 0.30,
        low_thresh: float = 0.10,
        new_track_thresh: float = 0.35,
        stage1_iou_thresh: float = 0.25,
        stage2_iou_thresh: float = 0.20,
        max_lost_frames: int = 18,
        min_hits: int = 2,
        maha_gate: float = CHI2_INV_95_DOF4 * 2.5,
        bridge_mode: str = "none",
        max_bridge_frames: int = 6,
        psr_thresh: float = 6.5,
        fft_r_scale: float = 1.6,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.stage1_iou_thresh = stage1_iou_thresh
        self.stage2_iou_thresh = stage2_iou_thresh
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits
        self.maha_gate = maha_gate
        self.bridge_mode = bridge_mode
        self.max_bridge_frames = max_bridge_frames
        self.psr_thresh = psr_thresh
        self.fft_r_scale = fft_r_scale

        self._next_id = 1
        self._tracks: list[_KFTrack] = []

    def _associate(
        self,
        tracks: list[_KFTrack],
        dets: list[Detection],
        iou_thresh: float,
        use_maha_gate: bool,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        trk_boxes = np.stack([t.xyxy for t in tracks], axis=0)
        det_boxes = np.stack([d.xyxy for d in dets], axis=0)
        ious = iou_matrix(trk_boxes, det_boxes)
        cost = 1.0 - ious

        if use_maha_gate:
            det_xyah = xyxy_to_xyah_batch(det_boxes)
            for ti, trk in enumerate(tracks):
                d2 = trk.kf.mahalanobis_sq(det_boxes, zs_xyah=det_xyah)
                # Allow relaxed gating for recently lost tracks (higher uncertainty)
                gate = self.maha_gate * (1.8 if trk.time_since_det > 1 else 1.0)
                # Gate only when BOTH IoU is weak AND Mahalanobis rejects
                gated_out = (d2 > gate) & (ious[ti] < 0.35)
                cost[ti, gated_out] = 1e5
                # Mild motion-consistency tie-breaker when IoUs are close
                cost[ti] += 0.02 * np.minimum(d2 / gate, 1.0)

        # Invalidate assignments below IoU threshold
        cost = np.where(ious >= iou_thresh, cost, 1e6)
        row_ind, col_ind = linear_sum_assignment(cost)

        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if ious[r, c] >= iou_thresh and cost[r, c] < 1e4:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, gray: np.ndarray, detections: list[Detection]) -> list[TrackState]:
        # Step 1: Kalman predict all existing tracks
        for trk in self._tracks:
            trk.predict()

        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        confirmed_pool = [t for t in self._tracks if t.state in ("active", "lost")]
        tentative_pool = [t for t in self._tracks if t.state == "tentative"]

        # Step 2: ByteTrack Stage 1 - high-conf detections vs confirmed (active + lost) tracks
        matches1, unm_conf_idx, unm_high_idx = self._associate(
            confirmed_pool, high_dets, self.stage1_iou_thresh, use_maha_gate=True
        )
        for ti, di in matches1:
            confirmed_pool[ti].update_from_det(
                high_dets[di], source="DET", gray=gray, min_hits=self.min_hits
            )

        # Step 3: ByteTrack Stage 2 - low-conf detections recover recently active tracks
        stage2_candidates = [
            confirmed_pool[i]
            for i in unm_conf_idx
            if confirmed_pool[i].state == "active" and confirmed_pool[i].time_since_update <= 2
        ]
        stage2_matched_ids: set[int] = set()
        matches2, _, _ = self._associate(
            stage2_candidates, low_dets, self.stage2_iou_thresh, use_maha_gate=False
        )
        for ti, di in matches2:
            trk = stage2_candidates[ti]
            trk.update_from_det(
                low_dets[di], source="DET-LOW", gray=gray, min_hits=self.min_hits
            )
            stage2_matched_ids.add(trk.track_id)

        # Step 4: Match remaining high-conf detections to tentative tracks
        rem_high_dets = [high_dets[i] for i in unm_high_idx]
        matches_tent, unm_tent_idx, unm_rem_high_idx = self._associate(
            tentative_pool, rem_high_dets, self.stage1_iou_thresh, use_maha_gate=False
        )
        for ti, di in matches_tent:
            tentative_pool[ti].update_from_det(
                rem_high_dets[di], source="DET", gray=gray, min_hits=self.min_hits
            )

        # Step 5: Handle unmatched confirmed tracks (Dropout Bridging / Lost state)
        outputs: list[TrackState] = []
        matched_stage1_ids = {confirmed_pool[ti].track_id for ti, _ in matches1}
        matched_tent_ids = {tentative_pool[ti].track_id for ti, _ in matches_tent}
        H_img, W_img = gray.shape[:2]

        for idx in unm_conf_idx:
            trk = confirmed_pool[idx]
            if trk.track_id in stage2_matched_ids:
                continue

            # Check if predicted box left the frame (do not bridge off-screen tracks)
            bx = trk.xyxy
            bw = bx[2] - bx[0]
            bh = bx[3] - bx[1]
            in_bounds = (bx[2] > 6 and bx[0] < W_img - 6 and bx[3] > 6 and bx[1] < H_img - 6)
            established = (trk.hits >= 4 and trk.score >= self.high_thresh)

            if (
                self.bridge_mode == "fft"
                and in_bounds
                and established
                and max(bw, bh) >= 12.0
                and trk.time_since_det <= self.max_bridge_frames
            ):
                locked, psr = trk.try_fft_fallback(
                    gray, psr_thresh=self.psr_thresh, r_scale=self.fft_r_scale
                )
                if locked:
                    trk.state = "active"
                    bridged_score = max(0.20, trk.score * (0.94 ** trk.time_since_det))
                    outputs.append(
                        TrackState(
                            trk.track_id, trk.xyxy.copy(), bridged_score,
                            trk.cls_id, source="FFT-LOCK", psr=psr
                        )
                    )
                    continue
                else:
                    trk.state = "lost"
            elif (
                self.bridge_mode == "coast"
                and in_bounds
                and established
                and trk.time_since_det <= self.max_bridge_frames
            ):
                trk.last_source = "KF-COAST"
                bridged_score = max(0.20, trk.score * (0.90 ** trk.time_since_det))
                outputs.append(
                    TrackState(
                        trk.track_id, trk.xyxy.copy(), bridged_score,
                        trk.cls_id, source="KF-COAST", psr=0.0
                    )
                )
                continue
            else:
                trk.state = "lost"

        # Collect outputs for tracks matched by detector this frame
        for trk in confirmed_pool:
            if trk.track_id in matched_stage1_ids or trk.track_id in stage2_matched_ids:
                outputs.append(
                    TrackState(
                        trk.track_id, trk.xyxy.copy(), trk.score,
                        trk.cls_id, source=trk.last_source, psr=trk.last_psr
                    )
                )
        for trk in tentative_pool:
            if trk.track_id in matched_tent_ids and trk.state == "active":
                outputs.append(
                    TrackState(
                        trk.track_id, trk.xyxy.copy(), trk.score,
                        trk.cls_id, source=trk.last_source, psr=trk.last_psr
                    )
                )

        # Step 6: Spawn new tracks from remaining high-confidence detections
        use_fft = self.bridge_mode == "fft"
        for i in unm_rem_high_idx:
            d = rem_high_dets[i]
            if d.score >= self.new_track_thresh:
                trk = _KFTrack(self._next_id, d, use_fft=use_fft, gray=gray)
                self._next_id += 1
                if d.score >= 0.45:
                    trk.state = "active"
                    outputs.append(
                        TrackState(trk.track_id, trk.xyxy.copy(), d.score, d.cls_id, source="DET")
                    )
                self._tracks.append(trk)

        # Step 7: Prune stale tentative & expired lost tracks
        alive: list[_KFTrack] = []
        for trk in self._tracks:
            if trk.state == "tentative" and trk.time_since_det > 1:
                continue
            if trk.time_since_det > self.max_lost_frames:
                continue
            alive.append(trk)
        self._tracks = alive

        return outputs


def make_tracker(name: str) -> GreedyIoUTracker | ByteTrackKF:
    """Factory for the 4 benchmarked tracker variants (identical detection thresholds)."""
    if name == "greedy_iou":
        return GreedyIoUTracker(high_thresh=0.40, iou_thresh=0.30)
    if name == "bytetrack_kf":
        return ByteTrackKF(
            high_thresh=0.40, low_thresh=0.12, new_track_thresh=0.48,
            bridge_mode="none",
        )
    if name == "bytetrack_coast":
        return ByteTrackKF(
            high_thresh=0.40, low_thresh=0.12, new_track_thresh=0.48,
            bridge_mode="coast", max_bridge_frames=5,
        )
    if name == "hybrid_last_mile":
        return ByteTrackKF(
            high_thresh=0.40, low_thresh=0.12, new_track_thresh=0.48,
            bridge_mode="fft", max_bridge_frames=5, psr_thresh=8.5, fft_r_scale=1.6,
        )
    raise ValueError(f"Unknown tracker: {name}")
