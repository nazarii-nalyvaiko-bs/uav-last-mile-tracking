#!/usr/bin/env python3
"""Generate publication-quality benchmark plots, blackout filmstrip, and live demo GIF."""
from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degradations import apply_frame_stress, build_regime_schedule
from metrics import iou_matrix, load_mot_gt
from tracker import Detection, make_tracker

TRACKER_LABELS = {
    "greedy_iou": "Greedy IoU",
    "bytetrack_kf": "ByteTrack + KF",
    "bytetrack_coast": "ByteTrack + KF Coast",
    "hybrid_last_mile": "Hybrid (KF + FFT-PSR)",
}
TRACKER_COLORS = {
    "greedy_iou": "#94a3b8",
    "bytetrack_kf": "#38bdf8",
    "bytetrack_coast": "#f59e0b",
    "hybrid_last_mile": "#10b981",
}
REGIME_LABELS = {
    "clean": "Clean\n(30 FPS)",
    "motion_blur": "Gimbal Motion\nBlur Bursts",
    "detector_blackout": "5-Frame Detector\nBlackouts",
    "combined_stress": "Combined Blur +\nBlackouts",
}


def plot_benchmark_summary(summary_path: Path, out_path: Path) -> None:
    data = json.loads(summary_path.read_text())
    regimes = ["clean", "motion_blur", "detector_blackout", "combined_stress"]
    trackers = ["greedy_iou", "bytetrack_kf", "bytetrack_coast", "hybrid_last_mile"]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    fig.patch.set_facecolor("#0b1120")

    x = np.arange(len(regimes))
    width = 0.19

    panels = [
        ("idf1", "IDF1 (Identity Preservation, Higher = Better)", axes[0, 0], (0.0, 0.85), False),
        ("mota", "MOTA (Overall Tracking Accuracy, Higher = Better)", axes[0, 1], (0.0, 0.70), False),
        ("idsw", "Total Identity Switches (Lower = Better)", axes[1, 0], None, True),
        ("blackout_recall", "Recall During 5-Frame Detector Blackouts (Higher = Better)", axes[1, 1], (0.0, 0.75), False),
    ]

    for key, title, ax, ylim, is_int in panels:
        ax.set_facecolor("#111827")
        ax.grid(axis="y", color="#1f2937", linestyle="--", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)

        if key == "blackout_recall":
            sub_regs = ["detector_blackout", "combined_stress"]
            sx = np.arange(len(sub_regs))
            for ti, trk in enumerate(trackers):
                vals = [data["regimes"][r][trk]["aggregate"].get(key) or 0.0 for r in sub_regs]
                offset = (ti - 1.5) * width
                bars = ax.bar(
                    sx + offset, vals, width, label=TRACKER_LABELS[trk],
                    color=TRACKER_COLORS[trk], edgecolor="#0b1120", linewidth=0.7, zorder=3
                )
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 0.015,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color="#e5e7eb", fontweight="bold"
                    )
            ax.set_xticks(sx)
            ax.set_xticklabels([REGIME_LABELS[r] for r in sub_regs], fontsize=9.5, color="#e5e7eb")
        else:
            for ti, trk in enumerate(trackers):
                vals = [data["regimes"][r][trk]["aggregate"][key] for r in regimes]
                offset = (ti - 1.5) * width
                bars = ax.bar(
                    x + offset, vals, width, label=TRACKER_LABELS[trk],
                    color=TRACKER_COLORS[trk], edgecolor="#0b1120", linewidth=0.7, zorder=3
                )
                for b, v in zip(bars, vals):
                    lbl = f"{int(v)}" if is_int else f"{v:.2f}"
                    dy = max(vals) * 0.025 if is_int else 0.012
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, max(v, 0) + dy,
                        lbl, ha="center", va="bottom", fontsize=7.8, color="#e5e7eb", fontweight="bold"
                    )
            ax.set_xticks(x)
            ax.set_xticklabels([REGIME_LABELS[r] for r in regimes], fontsize=9.5, color="#e5e7eb")

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#334155")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        fontsize=10.5, bbox_to_anchor=(0.5, 0.965)
    )
    fig.suptitle(
        "UAV Last-Mile Tracking Stress Benchmark — VisDrone2019-MOT-val (3 Sequences, 624 Frames, 18,869 GT Boxes)",
        fontsize=13.5, fontweight="bold", color="#ffffff", y=0.992
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved chart: {out_path}")


def generate_blackout_strip_and_gif(
    scene_dir: Path,
    det_cache_path: Path,
    strip_out: Path,
    gif_out: Path,
    regime: str = "combined_stress",
) -> None:
    """Render side-by-side blackout comparison strip & annotated real UAV GIF."""
    img_paths = sorted((scene_dir / "img1").glob("*.jpg"))
    dets_raw = {int(k): v for k, v in json.loads(det_cache_path.read_text()).items()}
    gt_by_frame = load_mot_gt(str(scene_dir / "gt" / "gt.txt"))
    schedule = build_regime_schedule(len(img_paths), regime, seed=42)

    # Run ByteTrackKF and HybridLastMile in lockstep on the exact same stressed frames
    rng_b = np.random.default_rng(100 + abs(hash(scene_dir.name)) % 1000)
    trk_bt = make_tracker("bytetrack_kf")
    trk_hyb = make_tracker("hybrid_last_mile")

    history_hyb: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=18))
    gif_frames: list[Image.Image] = []

    # Capture frames around first blackout window (frames 28..35 in 18-frame cycle:
    # cycle = (f-1)%18 -> f=29..33 are blackout (cycle 10..14), f=28 pre, f=34 post!)
    strip_indices = [28, 30, 32, 33, 34]
    captured_strip: dict[int, tuple[np.ndarray, list, list, list]] = {}

    for idx, (p, spec) in enumerate(zip(img_paths, schedule)):
        if spec.frame_idx > 95:
            break
        img = cv2.imread(str(p))
        if spec.blur_kernel > 0 or spec.noise_sigma > 0:
            img = apply_frame_stress(img, spec, rng_b)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if spec.detector_blackout:
            dets: list[Detection] = []
        else:
            dets = [
                Detection(np.array(d["xyxy"], dtype=np.float64), float(d["score"]), int(d["cls_id"]))
                for d in dets_raw.get(spec.frame_idx, [])
            ]

        out_bt = trk_bt.update(gray, dets)
        out_hyb = trk_hyb.update(gray, dets)

        for t in out_hyb:
            cx = int(0.5 * (t.xyxy[0] + t.xyxy[2]))
            cy = int(0.5 * (t.xyxy[1] + t.xyxy[3]))
            history_hyb[t.track_id].append((cx, cy))

        if spec.frame_idx in strip_indices:
            captured_strip[spec.frame_idx] = (
                img.copy(),
                out_bt,
                out_hyb,
                gt_by_frame.get(spec.frame_idx, []),
            )

        # Render GIF frames (frames 22..72 -> 51 frames covering 2 full blackout+blur bursts, <6 MB)
        if 22 <= spec.frame_idx <= 72:
            vis = img.copy()
            # Draw trails and boxes for HybridLastMile
            fft_cnt = 0
            det_cnt = 0
            for t in out_hyb:
                x1, y1, x2, y2 = [int(round(v)) for v in t.xyxy]
                if t.source == "FFT-LOCK":
                    color = (16, 185, 129)  # emerald (BGR -> (129, 185, 16))
                    bgr = (129, 185, 16)
                    fft_cnt += 1
                    tag = f"ID {t.track_id} FFT({t.psr:.1f})"
                elif t.source == "DET-LOW":
                    bgr = (11, 158, 245)  # amber
                    det_cnt += 1
                    tag = f"ID {t.track_id} LOW"
                else:
                    bgr = (248, 189, 56)  # sky blue
                    det_cnt += 1
                    tag = f"ID {t.track_id}"

                pts = list(history_hyb[t.track_id])
                for j in range(1, len(pts)):
                    cv2.line(vis, pts[j - 1], pts[j], bgr, 2, cv2.LINE_AA)
                cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2)
                cv2.putText(
                    vis, tag, (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, bgr, 1, cv2.LINE_AA
                )

            # Top HUD bar
            H, W = vis.shape[:2]
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (W, 48), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

            if spec.detector_blackout:
                status = f"FRAME {spec.frame_idx:03d} | DETECTOR BLACKOUT + BLUR (k={spec.blur_kernel}) | FFT-PSR FALLBACK LOCKED: {fft_cnt} TARGETS"
                scol = (80, 220, 120)
            elif spec.blur_kernel > 0:
                status = f"FRAME {spec.frame_idx:03d} | GIMBAL MOTION BLUR (k={spec.blur_kernel}) | ACTIVE: {det_cnt} DET + {fft_cnt} FFT"
                scol = (80, 200, 255)
            else:
                status = f"FRAME {spec.frame_idx:03d} | NOMINAL DETECTOR | ACTIVE TRACKS: {det_cnt + fft_cnt}"
                scol = (240, 240, 240)

            cv2.putText(vis, status, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.68, scol, 2, cv2.LINE_AA)
            # Resize to 640px wide + 96-color palette for fast inline GitHub GIF (<6 MB)
            new_w = 640
            new_h = int(H * (new_w / W))
            small = cv2.resize(vis, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            gif_frames.append(Image.fromarray(rgb).quantize(colors=96, method=Image.Quantize.FASTOCTREE))

    if gif_frames:
        gif_out.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(
            gif_out,
            save_all=True,
            append_images=gif_frames[1:],
            duration=110,  # ~9 FPS playback so blackout recovery is clearly visible to human eye
            loop=0,
            optimize=True,
        )
        print(f"Saved demo GIF ({len(gif_frames)} frames, {gif_out.stat().st_size/1e6:.2f} MB): {gif_out}")

    # Build 2-row x 5-col blackout comparison strip (Row 1: ByteTrackKF, Row 2: HybridLastMile)
    # Pick a clear crop region where HybridLastMile holds >=3 FFT-LOCK targets at frame 32
    f_mid = 32
    if f_mid in captured_strip:
        mid_img, _, mid_hyb, _ = captured_strip[f_mid]
        H, W = mid_img.shape[:2]
        fft_boxes = [t.xyxy for t in mid_hyb if t.source == "FFT-LOCK"]
        if fft_boxes:
            arr = np.stack(fft_boxes, axis=0)
            cx = int(np.median(0.5 * (arr[:, 0] + arr[:, 2])))
            cy = int(np.median(0.5 * (arr[:, 1] + arr[:, 3])))
        else:
            cx, cy = W // 2, H // 2
        cw, ch = 560, 340
        x0 = max(0, min(W - cw, cx - cw // 2))
        y0 = max(0, min(H - ch, cy - ch // 2))

        plt.style.use("dark_background")
        fig, axes = plt.subplots(2, len(strip_indices), figsize=(16, 6.4), dpi=150)
        fig.patch.set_facecolor("#0b1120")

        col_titles = [
            "t = 28\nPre-Blackout (DET)",
            "t = 30\nBlackout Frame 2/5",
            "t = 32\nBlackout Frame 4/5",
            "t = 33\nBlackout Frame 5/5",
            "t = 34\nDetector Recovery",
        ]

        for col, fnum in enumerate(strip_indices):
            img, out_bt, out_hyb, _ = captured_strip[fnum]
            for row, (tracks, row_name) in enumerate([(out_bt, "ByteTrack + KF\n(Standard)"), (out_hyb, "Hybrid Last-Mile\n(KF + MOSSE FFT)")]):
                canvas = img.copy()
                for t in tracks:
                    x1, y1, x2, y2 = [int(round(v)) for v in t.xyxy]
                    if t.source == "FFT-LOCK":
                        bgr = (129, 185, 16)
                        lbl = f"#{t.track_id} FFT"
                    else:
                        bgr = (248, 189, 56)
                        lbl = f"#{t.track_id}"
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
                    cv2.putText(canvas, lbl, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2, cv2.LINE_AA)

                crop = cv2.cvtColor(canvas[y0:y0 + ch, x0:x0 + cw], cv2.COLOR_BGR2RGB)
                ax = axes[row, col]
                ax.imshow(crop)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#ef4444" if (row == 0 and fnum in (30, 32, 33)) else "#10b981" if (row == 1 and fnum in (30, 32, 33)) else "#334155")
                    sp.set_linewidth(2.0 if fnum in (30, 32, 33) else 1.0)
                if row == 0:
                    ax.set_title(col_titles[col], fontsize=10, fontweight="bold", color="#f8fafc", pad=6)
                if col == 0:
                    ax.set_ylabel(row_name, fontsize=10.5, fontweight="bold", color="#f8fafc")

        fig.suptitle(
            "Real VisDrone-MOT Blackout + Motion Blur Window (uav0000305_00000_v): Standard ByteTrack vs. Hybrid KF + MOSSE FFT",
            fontsize=12.5, fontweight="bold", color="#ffffff", y=0.98
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
        strip_out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(strip_out, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved blackout comparison strip: {strip_out}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    plot_benchmark_summary(
        root / "runs" / "benchmark_summary.json",
        root / "assets" / "01_stress_benchmark.png",
    )
    generate_blackout_strip_and_gif(
        root / "data" / "mot_val" / "uav0000305_00000_v",
        root / "runs" / "det_cache" / "uav0000305_00000_v__combined_stress__imgsz1024.json",
        root / "assets" / "02_blackout_recovery_strip.png",
        root / "assets" / "03_tracking_demo.gif",
        regime="combined_stress",
    )


if __name__ == "__main__":
    main()
