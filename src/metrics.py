"""CLEAR MOT, IDF1, Blackout Re-Acquisition, and Recall @ Fixed FAR evaluation.

Pure NumPy + SciPy implementation using exact Hungarian matching:
  - Per-frame IoU >= 0.50 Hungarian assignment -> MOTA, Precision, Recall, IDSW, Frag
  - Global track-level Hungarian assignment on co-occurrence matrix -> exact IDF1
  - Blackout-window analytics -> Continuity Recall inside blackout frames &
    Post-Blackout Same-ID Re-Acquisition Rate
  - Operating-point sweep -> Recall @ Fixed FAR (0.5 and 1.0 FP/frame)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes_a [N, 4] and boxes_b [M, 4] (xyxy)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 1e-9, inter / union, 0.0)


@dataclass
class MOTMetrics:
    mota: float
    idf1: float
    precision: float
    recall: float
    idsw: int
    frag: int
    tp: int
    fp: int
    fn: int
    num_gt: int
    num_frames: int
    blackout_recall: float | None
    reacq_rate: float | None
    reacq_opportunities: int
    recall_at_far_05: float
    recall_at_far_10: float


def load_mot_gt(gt_path: str) -> dict[int, list[tuple[int, np.ndarray, int]]]:
    """Load MOT gt.txt -> {frame_idx: [(gt_id, xyxy_box, cls_id), ...]}."""
    by_frame: dict[int, list[tuple[int, np.ndarray, int]]] = defaultdict(list)
    with open(gt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            fnum = int(parts[0])
            tid = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            cls_id = int(parts[7])
            box = np.array([x, y, x + w, y + h], dtype=np.float64)
            by_frame[fnum].append((tid, box, cls_id))
    return dict(by_frame)


def _match_frame(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Hungarian frame matching maximizing IoU above iou_thresh."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return [], set(range(len(gt_boxes))), set(range(len(pred_boxes)))
    ious = iou_matrix(gt_boxes, pred_boxes)
    cost = np.where(ious >= iou_thresh, 1.0 - ious, 1e6)
    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    for r, c in zip(row_ind, col_ind):
        if ious[r, c] >= iou_thresh:
            matches.append((int(r), int(c)))
            matched_g.add(int(r))
            matched_p.add(int(c))
    unmatched_g = set(range(len(gt_boxes))) - matched_g
    unmatched_p = set(range(len(pred_boxes))) - matched_p
    return matches, unmatched_g, unmatched_p


def load_ignored_regions(ignored_path: str | None) -> dict[int, np.ndarray]:
    """Load per-frame VisDrone ignored regions -> {frame_idx: [M, 4] xyxy}."""
    if not ignored_path:
        return {}
    import json
    from pathlib import Path
    p = Path(ignored_path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    out: dict[int, np.ndarray] = {}
    for k, boxes in raw.items():
        if boxes:
            out[int(k)] = np.array(boxes, dtype=np.float64)
    return out


def _filter_ignored_fps(
    pred_boxes: np.ndarray,
    unmatched_p: set[int],
    ignored_boxes: np.ndarray | None,
    ioa_thresh: float = 0.5,
) -> int:
    """Count unmatched predictions that do NOT fall inside VisDrone ignored regions."""
    if not unmatched_p:
        return 0
    if ignored_boxes is None or len(ignored_boxes) == 0:
        return len(unmatched_p)
    idxs = sorted(unmatched_p)
    pb = pred_boxes[idxs]
    ax1, ay1, ax2, ay2 = pb[:, 0:1], pb[:, 1:2], pb[:, 2:3], pb[:, 3:4]
    bx1, by1, bx2, by2 = ignored_boxes[:, 0:1].T, ignored_boxes[:, 1:2].T, ignored_boxes[:, 2:3].T, ignored_boxes[:, 3:4].T
    inter = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1)) * np.maximum(
        0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1)
    )
    area_p = np.maximum(1e-6, (ax2 - ax1) * (ay2 - ay1))
    max_ioa = np.max(inter / area_p, axis=1)
    return int(np.sum(max_ioa < ioa_thresh))


def compute_recall_at_fixed_far(
    gt_by_frame: dict[int, list[tuple[int, np.ndarray, int]]],
    preds_by_frame: dict[int, list[tuple[int, np.ndarray, float]]],
    frames: list[int],
    far_targets: tuple[float, ...] = (0.5, 1.0),
    iou_thresh: float = 0.5,
    ignored_by_frame: dict[int, np.ndarray] | None = None,
) -> dict[float, float]:
    """Sweep track score threshold to measure Recall at fixed False Alarms per frame."""
    ignored_by_frame = ignored_by_frame or {}
    all_scores = sorted({
        round(float(score), 4)
        for f in frames
        for (_, _, score) in preds_by_frame.get(f, [])
    })
    if not all_scores:
        return {t: 0.0 for t in far_targets}

    # Evaluate up to 25 evenly spaced thresholds from high to low
    if len(all_scores) > 25:
        idxs = np.linspace(0, len(all_scores) - 1, 25).astype(int)
        thresholds = sorted({all_scores[i] for i in idxs}, reverse=True)
    else:
        thresholds = sorted(all_scores, reverse=True)
    thresholds.append(0.0)

    total_gt = sum(len(gt_by_frame.get(f, [])) for f in frames)
    n_frames = max(len(frames), 1)

    curve: list[tuple[float, float]] = []  # (far_per_frame, recall)
    for thr in thresholds:
        tp = 0
        fp = 0
        for f in frames:
            gts = gt_by_frame.get(f, [])
            preds = [p for p in preds_by_frame.get(f, []) if p[2] >= thr]
            ign = ignored_by_frame.get(f)
            if not preds:
                continue
            p_boxes = np.stack([p[1] for p in preds], axis=0)
            if not gts:
                fp += _filter_ignored_fps(p_boxes, set(range(len(preds))), ign)
                continue
            g_boxes = np.stack([g[1] for g in gts], axis=0)
            matches, _, unmatched_p = _match_frame(g_boxes, p_boxes, iou_thresh)
            tp += len(matches)
            fp += _filter_ignored_fps(p_boxes, unmatched_p, ign)
        far = fp / n_frames
        rec = tp / max(total_gt, 1)
        curve.append((far, rec))

    curve.sort(key=lambda x: x[0])
    out: dict[float, float] = {}
    for target in far_targets:
        best_rec = 0.0
        for far, rec in curve:
            if far <= target:
                best_rec = max(best_rec, rec)
        out[target] = best_rec
    return out


def evaluate_sequence(
    gt_by_frame: dict[int, list[tuple[int, np.ndarray, int]]],
    preds_by_frame: dict[int, list[tuple[int, np.ndarray, float]]],
    frames: list[int],
    blackout_frames: set[int] | None = None,
    iou_thresh: float = 0.5,
    ignored_by_frame: dict[int, np.ndarray] | None = None,
) -> MOTMetrics:
    """Evaluate a tracker output on one sequence (official VisDrone ignored-region FP filtering)."""
    blackout_frames = blackout_frames or set()
    ignored_by_frame = ignored_by_frame or {}

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    idsw = 0
    frag = 0

    last_matched_pred_for_gt: dict[int, int] = {}
    was_tracked_prev_frame: dict[int, bool] = {}

    # For IDF1: count co-occurrences between each gt_id and pred_id across matched frames
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)

    # For blackout analytics
    blackout_gt = 0
    blackout_tp = 0
    frame_gt_to_pred: dict[int, dict[int, int]] = {}

    for f in frames:
        gts = gt_by_frame.get(f, [])
        preds = preds_by_frame.get(f, [])
        total_gt += len(gts)
        for gid, _, _ in gts:
            gt_counts[gid] += 1
        for pid, _, _ in preds:
            pred_counts[pid] += 1

        ign = ignored_by_frame.get(f)
        if len(gts) == 0:
            if preds:
                p_boxes = np.stack([p[1] for p in preds], axis=0)
                total_fp += _filter_ignored_fps(p_boxes, set(range(len(preds))), ign)
            frame_gt_to_pred[f] = {}
            continue
        if len(preds) == 0:
            total_fn += len(gts)
            if f in blackout_frames:
                blackout_gt += len(gts)
            for gid, _, _ in gts:
                was_tracked_prev_frame[gid] = False
            frame_gt_to_pred[f] = {}
            continue

        g_boxes = np.stack([g[1] for g in gts], axis=0)
        p_boxes = np.stack([p[1] for p in preds], axis=0)
        matches, unmatched_g, unmatched_p = _match_frame(g_boxes, p_boxes, iou_thresh)

        total_tp += len(matches)
        total_fp += _filter_ignored_fps(p_boxes, unmatched_p, ign)
        total_fn += len(unmatched_g)

        if f in blackout_frames:
            blackout_gt += len(gts)
            blackout_tp += len(matches)

        f_map: dict[int, int] = {}
        matched_gids = set()
        for gi, pi in matches:
            gid = gts[gi][0]
            pid = preds[pi][0]
            matched_gids.add(gid)
            f_map[gid] = pid
            pair_counts[(gid, pid)] += 1

            if gid in last_matched_pred_for_gt:
                if last_matched_pred_for_gt[gid] != pid:
                    idsw += 1
                if not was_tracked_prev_frame.get(gid, False):
                    frag += 1
            last_matched_pred_for_gt[gid] = pid
            was_tracked_prev_frame[gid] = True

        for gi in unmatched_g:
            gid = gts[gi][0]
            was_tracked_prev_frame[gid] = False

        frame_gt_to_pred[f] = f_map

    # Exact global IDF1 via Hungarian assignment on co-occurrence matrix
    gt_ids = sorted(gt_counts.keys())
    pred_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pred_ids:
        g_idx = {g: i for i, g in enumerate(gt_ids)}
        p_idx = {p: i for i, p in enumerate(pred_ids)}
        mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        for (gid, pid), cnt in pair_counts.items():
            mat[g_idx[gid], p_idx[pid]] = cnt
        r_ind, c_ind = linear_sum_assignment(-mat)
        idtp = int(mat[r_ind, c_ind].sum())

    total_pred_boxes = sum(pred_counts.values())
    idf1 = (2.0 * idtp) / max(total_gt + total_pred_boxes, 1)
    mota = 1.0 - (total_fn + total_fp + idsw) / max(total_gt, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)

    # Compute blackout Re-Acquisition Rate across contiguous blackout windows
    reacq_opps = 0
    reacq_hits = 0
    if blackout_frames:
        sorted_f = sorted(frames)
        i = 0
        while i < len(sorted_f):
            if sorted_f[i] in blackout_frames:
                start_i = i
                while i < len(sorted_f) and sorted_f[i] in blackout_frames:
                    i += 1
                end_i = i - 1
                if start_i > 0 and end_i + 1 < len(sorted_f):
                    pre_f = sorted_f[start_i - 1]
                    post_f = sorted_f[end_i + 1]
                    pre_map = frame_gt_to_pred.get(pre_f, {})
                    post_map = frame_gt_to_pred.get(post_f, {})
                    post_gt_ids = {g[0] for g in gt_by_frame.get(post_f, [])}
                    for gid, pre_pid in pre_map.items():
                        if gid in post_gt_ids:
                            reacq_opps += 1
                            if post_map.get(gid) == pre_pid:
                                reacq_hits += 1
            else:
                i += 1

    blackout_recall = (blackout_tp / blackout_gt) if blackout_gt > 0 else None
    reacq_rate = (reacq_hits / reacq_opps) if reacq_opps > 0 else None

    far_recalls = compute_recall_at_fixed_far(
        gt_by_frame, preds_by_frame, frames, far_targets=(0.5, 1.0),
        iou_thresh=iou_thresh, ignored_by_frame=ignored_by_frame,
    )

    return MOTMetrics(
        mota=mota,
        idf1=idf1,
        precision=precision,
        recall=recall,
        idsw=idsw,
        frag=frag,
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        num_gt=total_gt,
        num_frames=len(frames),
        blackout_recall=blackout_recall,
        reacq_rate=reacq_rate,
        reacq_opportunities=reacq_opps,
        recall_at_far_05=far_recalls[0.5],
        recall_at_far_10=far_recalls[1.0],
    )
