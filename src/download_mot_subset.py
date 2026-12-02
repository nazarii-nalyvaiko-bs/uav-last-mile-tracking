#!/usr/bin/env python3
"""Download selected VisDrone2019-MOT-val sequences from Hugging Face (Voxel51/visdrone-mot).

Saves continuous RGB frames and standard MOT-format ground-truth files:
  data/mot_val/<scene_id>/img1/000001.jpg ...
  data/mot_val/<scene_id>/gt/gt.txt  (frame, id, x, y, w, h, conf, class_id, visibility)

Excludes VisDrone class 0 (ignored_region) and class 11 (others), keeping the exact
10 VisDrone target classes matching our YOLO11n VisDrone detector.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2

HF_BASE = "https://huggingface.co/datasets/Voxel51/visdrone-mot/resolve/main"

LABEL_TO_YOLO_CLS = {
    "pedestrian": 0,
    "people": 1,
    "bicycle": 2,
    "car": 3,
    "van": 4,
    "truck": 5,
    "tricycle": 6,
    "awning-tricycle": 7,
    "bus": 8,
    "motor": 9,
}

DEFAULT_SCENES = {
    "uav0000305_00000_v": 184,   # daytime urban road, vehicles + motorcycles
    "uav0000339_00001_v": 220,   # dusk low-contrast aerial intersection
    "uav0000268_05773_v": 220,   # daytime highway long-horizon pursuit
}


def download_one(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "uav-last-mile-tracking/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-json", type=Path, default=Path("data/raw/samples.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/mot_val"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if not args.samples_json.exists():
        args.samples_json.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading samples.json from {HF_BASE}/samples.json ...")
        download_one(f"{HF_BASE}/samples.json", args.samples_json)

    raw = json.loads(args.samples_json.read_text())["samples"]
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for s in raw:
        sid = s["scene_id"]
        if sid in DEFAULT_SCENES:
            by_scene[sid].append(s)

    tasks: list[tuple[str, Path]] = []
    selected: dict[str, list[dict]] = {}
    for sid, max_frames in DEFAULT_SCENES.items():
        items = sorted(by_scene[sid], key=lambda x: x["frame_number"])[:max_frames]
        selected[sid] = items
        img_dir = args.out_dir / sid / "img1"
        img_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            fnum = int(item["frame_number"])
            url = f"{HF_BASE}/{item['filepath']}"
            dst = img_dir / f"{fnum:06d}.jpg"
            tasks.append((url, dst))

    print(f"Downloading {len(tasks)} frames across {len(DEFAULT_SCENES)} VisDrone-MOT sequences...")
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_one, u, p) for u, p in tasks]
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except Exception as e:
                failed += 1
                print(f"[warn] download failed: {e}")
            if done % 100 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} (failed={failed})", flush=True)

    # Write MOT GT files using actual image dimensions
    for sid, items in selected.items():
        first_img = args.out_dir / sid / "img1" / f"{int(items[0]['frame_number']):06d}.jpg"
        im = cv2.imread(str(first_img))
        if im is None:
            raise RuntimeError(f"Failed to read {first_img}")
        H, W = im.shape[:2]
        gt_dir = args.out_dir / sid / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        ignored_by_frame: dict[str, list[list[float]]] = defaultdict(list)
        valid_tracks = set()
        for item in items:
            fnum = int(item["frame_number"])
            for det in item.get("detections", []):
                lbl = det.get("label", "")
                bx, by, bw, bh = det["bounding_box"]
                x = bx * W
                y = by * H
                w = bw * W
                h = bh * H
                if lbl == "ignored_region":
                    ignored_by_frame[str(fnum)].append([round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)])
                    continue
                if lbl not in LABEL_TO_YOLO_CLS:
                    continue
                cls_id = LABEL_TO_YOLO_CLS[lbl]
                tid = int(det.get("index", -1))
                if tid < 0:
                    continue
                if w < 2.0 or h < 2.0:
                    continue
                vis = float(det.get("visibility", 1.0))
                occ = int(det.get("occlusion", 0))
                valid_tracks.add(tid)
                lines.append(f"{fnum},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{cls_id},{vis:.2f},{occ}")
        (gt_dir / "gt.txt").write_text("\n".join(lines) + "\n")
        (gt_dir / "ignored.json").write_text(json.dumps(ignored_by_frame))
        meta = {
            "scene_id": sid,
            "width": W,
            "height": H,
            "num_frames": len(items),
            "num_gt_boxes": len(lines),
            "num_unique_tracks": len(valid_tracks),
        }
        (args.out_dir / sid / "seqinfo.json").write_text(json.dumps(meta, indent=2))
        print(f"[ready] {sid}: {W}x{H}, {len(items)} frames, {len(lines)} GT boxes, {len(valid_tracks)} unique tracks")


if __name__ == "__main__":
    main()
