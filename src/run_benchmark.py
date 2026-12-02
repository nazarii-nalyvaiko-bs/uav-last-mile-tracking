#!/usr/bin/env python3
"""Run 4-tracker x 4-stress-regime benchmark on real VisDrone2019-MOT-val sequences.

Caches raw YOLO11n detections per (scene, stress_image_mode) so all 4 trackers
are evaluated on identical detector inputs (100% deterministic, zero variance).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degradations import apply_frame_stress, build_regime_schedule
from metrics import MOTMetrics, evaluate_sequence, load_ignored_regions, load_mot_gt
from tracker import Detection, make_tracker

SCENES = [
    "uav0000305_00000_v",
    "uav0000339_00001_v",
    "uav0000268_05773_v",
]
REGIMES = ["clean", "motion_blur", "detector_blackout", "combined_stress"]
TRACKERS = ["greedy_iou", "bytetrack_kf", "bytetrack_coast", "hybrid_last_mile"]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_or_load_detections(
    scene_dir: Path,
    regime: str,
    model: YOLO,
    device: str,
    cache_dir: Path,
    imgsz: int = 1024,
    conf: float = 0.08,
) -> dict[int, list[dict]]:
    """Run YOLO detector once per (scene, image_stress_key) and cache JSON."""
    # detector_blackout uses clean images (blackout drops detections downstream)
    img_stress_key = "clean" if regime in ("clean", "detector_blackout") else regime
    cache_path = cache_dir / f"{scene_dir.name}__{img_stress_key}__imgsz{imgsz}.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
        return {int(k): v for k, v in raw.items()}

    img_paths = sorted((scene_dir / "img1").glob("*.jpg"))
    schedule = build_regime_schedule(len(img_paths), img_stress_key, seed=42)
    rng = np.random.default_rng(100 + abs(hash(scene_dir.name)) % 1000)

    dets_by_frame: dict[int, list[dict]] = {}
    t0 = time.perf_counter()
    for p, spec in zip(img_paths, schedule):
        img = cv2.imread(str(p))
        if spec.blur_kernel > 0 or spec.noise_sigma > 0:
            img = apply_frame_stress(img, spec, rng)
        res = model.predict(img, imgsz=imgsz, conf=conf, iou=0.60, device=device, verbose=False)[0]
        frame_dets: list[dict] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, sc, cid in zip(xyxy, confs, clss):
                frame_dets.append({
                    "xyxy": [round(float(v), 2) for v in box],
                    "score": round(float(sc), 4),
                    "cls_id": int(cid),
                })
        dets_by_frame[spec.frame_idx] = frame_dets

    dt = time.perf_counter() - t0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(dets_by_frame))
    print(f"  [det-cache] {scene_dir.name} ({img_stress_key}): {len(img_paths)} frames in {dt:.1f}s ({len(img_paths)/dt:.1f} FPS on {device})", flush=True)
    return dets_by_frame


def evaluate_tracker_on_scene(
    scene_dir: Path,
    regime: str,
    tracker_name: str,
    dets_by_frame: dict[int, list[dict]],
    gt_by_frame: dict[int, list[tuple[int, np.ndarray, int]]],
    ignored_by_frame: dict[int, np.ndarray],
) -> tuple[MOTMetrics, dict[str, float]]:
    img_paths = sorted((scene_dir / "img1").glob("*.jpg"))
    schedule = build_regime_schedule(len(img_paths), regime, seed=42)
    rng = np.random.default_rng(100 + abs(hash(scene_dir.name)) % 1000)

    tracker = make_tracker(tracker_name)
    preds_by_frame: dict[int, list[tuple[int, np.ndarray, float]]] = {}
    blackout_frames = {s.frame_idx for s in schedule if s.detector_blackout}

    frame_times_ms: list[float] = []
    fft_lock_count = 0
    kf_coast_count = 0

    for p, spec in zip(img_paths, schedule):
        img = cv2.imread(str(p))
        if spec.blur_kernel > 0 or spec.noise_sigma > 0:
            img = apply_frame_stress(img, spec, rng)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if spec.detector_blackout:
            dets: list[Detection] = []
        else:
            dets = [
                Detection(np.array(d["xyxy"], dtype=np.float64), float(d["score"]), int(d["cls_id"]))
                for d in dets_by_frame.get(spec.frame_idx, [])
            ]

        t0 = time.perf_counter()
        tracks = tracker.update(gray, dets)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        frame_times_ms.append(dt_ms)

        for t in tracks:
            if t.source == "FFT-LOCK":
                fft_lock_count += 1
            elif t.source == "KF-COAST":
                kf_coast_count += 1

        preds_by_frame[spec.frame_idx] = [
            (t.track_id, t.xyxy, t.score) for t in tracks
        ]

    frames = [s.frame_idx for s in schedule]
    metrics = evaluate_sequence(
        gt_by_frame, preds_by_frame, frames, blackout_frames=blackout_frames,
        iou_thresh=0.50, ignored_by_frame=ignored_by_frame,
    )
    perf = {
        "mean_track_ms": float(np.mean(frame_times_ms)),
        "p95_track_ms": float(np.percentile(frame_times_ms, 95)),
        "fft_lock_boxes": fft_lock_count,
        "kf_coast_boxes": kf_coast_count,
    }
    return metrics, perf


def aggregate_scene_metrics(per_scene: list[tuple[MOTMetrics, dict[str, float]]]) -> dict:
    """Aggregate exact counts across scenes (micro-averaged MOTA/Recall/Precision + macro IDF1)."""
    total_gt = sum(m.num_gt for m, _ in per_scene)
    total_tp = sum(m.tp for m, _ in per_scene)
    total_fp = sum(m.fp for m, _ in per_scene)
    total_fn = sum(m.fn for m, _ in per_scene)
    total_idsw = sum(m.idsw for m, _ in per_scene)
    total_frag = sum(m.frag for m, _ in per_scene)
    total_frames = sum(m.num_frames for m, _ in per_scene)

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(total_gt, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)
    # Weight IDF1 by scene GT count
    idf1 = sum(m.idf1 * m.num_gt for m, _ in per_scene) / max(total_gt, 1)
    rec_far05 = sum(m.recall_at_far_05 * m.num_gt for m, _ in per_scene) / max(total_gt, 1)
    rec_far10 = sum(m.recall_at_far_10 * m.num_gt for m, _ in per_scene) / max(total_gt, 1)

    bo_vals = [m.blackout_recall for m, _ in per_scene if m.blackout_recall is not None]
    blackout_recall = float(np.mean(bo_vals)) if bo_vals else None

    reacq_opps = sum(m.reacq_opportunities for m, _ in per_scene)
    reacq_hits = sum(
        (m.reacq_rate or 0.0) * m.reacq_opportunities for m, _ in per_scene
    )
    reacq_rate = (reacq_hits / reacq_opps) if reacq_opps > 0 else None

    return {
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "idsw": int(total_idsw),
        "frag": int(total_frag),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "num_gt": int(total_gt),
        "num_frames": int(total_frames),
        "blackout_recall": round(blackout_recall, 4) if blackout_recall is not None else None,
        "reacq_rate": round(reacq_rate, 4) if reacq_rate is not None else None,
        "reacq_opportunities": int(reacq_opps),
        "recall_at_far_05": round(rec_far05, 4),
        "recall_at_far_10": round(rec_far10, 4),
        "mean_track_ms": round(float(np.mean([p["mean_track_ms"] for _, p in per_scene])), 3),
        "p95_track_ms": round(float(np.mean([p["p95_track_ms"] for _, p in per_scene])), 3),
        "fft_lock_boxes": int(sum(p["fft_lock_boxes"] for _, p in per_scene)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("/Users/nalyvaiko/Src/personal/_lastLight/uav-small-object-pipeline/runs/detect/v2_synth/weights/best.pt"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/mot_val"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/benchmark_summary.json"))
    parser.add_argument("--imgsz", type=int, default=1024)
    args = parser.parse_args()

    device = get_device()
    print(f"Loading detector: {args.weights} (device={device}, imgsz={args.imgsz})", flush=True)
    model = YOLO(str(args.weights))
    cache_dir = Path("runs/det_cache")

    # Precompute/load GT, ignored regions, and detections
    gts = {sid: load_mot_gt(str(args.data_root / sid / "gt" / "gt.txt")) for sid in SCENES}
    ignoreds = {sid: load_ignored_regions(str(args.data_root / sid / "gt" / "ignored.json")) for sid in SCENES}
    det_caches: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for sid in SCENES:
        for reg in ("clean", "motion_blur", "combined_stress"):
            det_caches[(sid, reg)] = run_or_load_detections(
                args.data_root / sid, reg, model, device, cache_dir, imgsz=args.imgsz
            )

    results: dict = {
        "detector_weights": str(args.weights.name),
        "imgsz": args.imgsz,
        "scenes": SCENES,
        "regimes": {},
    }

    print("\n" + "=" * 108)
    print(f"{'Regime':<19} {'Tracker':<18} {'IDF1':>7} {'MOTA':>7} {'Rec':>7} {'Prec':>7} {'IDSW':>6} {'BO-Rec':>7} {'ReAcq':>7} {'R@1FP':>7} {'ms/fr':>7}")
    print("=" * 108)

    for reg in REGIMES:
        results["regimes"][reg] = {}
        img_key = "clean" if reg in ("clean", "detector_blackout") else reg
        for trk_name in TRACKERS:
            per_scene_out = []
            per_scene_dict = {}
            for sid in SCENES:
                m, perf = evaluate_tracker_on_scene(
                    args.data_root / sid, reg, trk_name, det_caches[(sid, img_key)], gts[sid], ignoreds[sid]
                )
                per_scene_out.append((m, perf))
                per_scene_dict[sid] = {
                    "mota": round(m.mota, 4),
                    "idf1": round(m.idf1, 4),
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "idsw": m.idsw,
                    "frag": m.frag,
                    "blackout_recall": round(m.blackout_recall, 4) if m.blackout_recall is not None else None,
                    "reacq_rate": round(m.reacq_rate, 4) if m.reacq_rate is not None else None,
                    "recall_at_far_05": round(m.recall_at_far_05, 4),
                    "recall_at_far_10": round(m.recall_at_far_10, 4),
                    "mean_track_ms": round(perf["mean_track_ms"], 3),
                }
            agg = aggregate_scene_metrics(per_scene_out)
            results["regimes"][reg][trk_name] = {
                "aggregate": agg,
                "per_scene": per_scene_dict,
            }
            bo_s = f"{agg['blackout_recall']:.3f}" if agg["blackout_recall"] is not None else "   - "
            ra_s = f"{agg['reacq_rate']:.3f}" if agg["reacq_rate"] is not None else "   - "
            print(
                f"{reg:<19} {trk_name:<18} {agg['idf1']:>7.3f} {agg['mota']:>7.3f} "
                f"{agg['recall']:>7.3f} {agg['precision']:>7.3f} {agg['idsw']:>6d} "
                f"{bo_s:>7} {ra_s:>7} {agg['recall_at_far_10']:>7.3f} {agg['mean_track_ms']:>7.2f}",
                flush=True,
            )
        print("-" * 108, flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark results to {args.out_json}")


if __name__ == "__main__":
    main()
