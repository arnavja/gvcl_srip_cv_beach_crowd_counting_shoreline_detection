"""
Pseudo-GT generator using the original HuggingFace DETR
(facebook/detr-resnet-50, COCO-pretrained).

Why use HF-DETR alongside RT-DETR?
  • Different architecture (bipartite matching vs greedy NMS) → different FP/FN
  • Combining both detectors' consensus eliminates more false positives than
    either alone — a box agreed on by two orthogonal models is almost always real

Output format matches generate_gt_detr.py (RT-DETR), so the existing
combine_gt.py / analysis scripts can consume both without modification:
  <out>/<folder>/annotations/<stem>.json
  <out>/<folder>/overlay/<stem>.jpg
  <out>/<folder>/ground_truth_counts.csv

Usage:
    python generate_gt_hfdetr.py --input "input/03-03-2023-17-00 to 17-20"
    python generate_gt_hfdetr.py --input "input/..." --out ground_truth_hfdetr \\
        --score 0.60 --tile 640 --upscale 2 --device cpu
"""

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor

MODEL_ID   = "facebook/detr-resnet-50"
PERSON_CLS = 1        # COCO class 1 = person in HF-DETR's label map


# ── NMS ───────────────────────────────────────────────────────────────────────

def nms_boxes(dets, iou_thr=0.30):
    if not dets:
        return []
    boxes  = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in dets])
    scores = np.array([d["conf"] for d in dets])
    order  = scores.argsort()[::-1]
    keep   = []
    while order.size:
        i = order[0]; keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.clip(xx2 - xx1, 0, None); h = np.clip(yy2 - yy1, 0, None)
        inter = w * h
        ai = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
        ar = (boxes[rest,2]-boxes[rest,0])*(boxes[rest,3]-boxes[rest,1])
        iou = inter / (ai + ar - inter + 1e-9)
        order = rest[iou < iou_thr]
    return [dets[i] for i in keep]


# ── single-tile inference ─────────────────────────────────────────────────────

def infer_patch(model, processor, patch_bgr, tx, ty, scale, device, score_thr,
                max_w=200, max_h=300):
    rgb  = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    inp  = processor(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inp)
    ph, pw = patch_bgr.shape[:2]
    res = processor.post_process_object_detection(
        out, threshold=score_thr,
        target_sizes=torch.tensor([[ph, pw]], device=device)
    )[0]
    dets = []
    for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
        if label.item() != PERSON_CLS:
            continue
        x1, y1, x2, y2 = [v.item() / scale for v in box]
        if (x2 - x1) > max_w or (y2 - y1) > max_h:
            continue
        dets.append({
            "x1": (x1 + tx), "y1": (y1 + ty),
            "x2": (x2 + tx), "y2": (y2 + ty),
            "conf": score.item(),
            "head_x": (x1 + x2) / 2 + tx,
            "head_y": y1 + ty,
        })
    return dets


# ── multi-pass tiled detection ────────────────────────────────────────────────

def detect_frame(model, processor, img_path, score_thr, tile_w, tile_h,
                 overlap, upscale, device):
    img = cv2.imread(str(img_path))
    if img is None:
        return [], None
    H, W = img.shape[:2]
    all_dets = []

    def tile_and_run(src, scale):
        sh, sw = src.shape[:2]
        sx = int(tile_w * (1 - overlap)); sy = int(tile_h * (1 - overlap))
        for ty in range(0, sh, sy):
            for tx in range(0, sw, sx):
                x2 = min(tx + tile_w, sw); y2 = min(ty + tile_h, sh)
                x1 = max(0, x2 - tile_w);  y1 = max(0, y2 - tile_h)
                patch = src[y1:y2, x1:x2]
                if patch.shape[0] < 60 or patch.shape[1] < 60:
                    continue
                all_dets.extend(
                    infer_patch(model, processor, patch, x1 / scale, y1 / scale,
                                scale, device, score_thr))

    # Pass 1: full image at native resolution
    tile_and_run(img, 1.0)

    # Pass 2: 640×480 tiles
    tile_and_run(img, 1.0)

    # Pass 3: 2x upscale of full image (small-person boost)
    if upscale >= 2:
        up2 = cv2.resize(img, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)
        tile_and_run(up2, 2.0)

    # Pass 4: 3x upscale of top 30% (farthest-away people at horizon)
    top_h = int(H * 0.30)
    up3   = cv2.resize(img[:top_h], (W * 3, top_h * 3),
                       interpolation=cv2.INTER_CUBIC)
    tile_and_run(up3, 3.0)

    # shift all coords back to full-image space (passes already in correct space)
    final = nms_boxes(all_dets, iou_thr=0.30)
    return final, img


# ── draw overlay ──────────────────────────────────────────────────────────────

def draw_overlay(img, dets, out_path, count):
    vis = img.copy()
    for d in dets:
        x1, y1, x2, y2 = int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 80, 0), 1)
        cv2.circle(vis, (int(d["head_x"]), int(d["head_y"])), 4, (0, 100, 255), -1)
    cv2.putText(vis, f"HF-DETR: {count}", (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 80, 0), 2)
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ── main ──────────────────────────────────────────────────────────────────────

def run(input_dir, out_root, score_thr, tile_w, tile_h, overlap, upscale, device):
    input_dir = Path(input_dir)
    out_dir   = Path(out_root) / input_dir.name
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlay").mkdir(parents=True, exist_ok=True)

    frames = sorted(input_dir.glob("*.jpg"))
    print(f"HF-DETR  |  {len(frames)} frames  |  device={device}  "
          f"score≥{score_thr}  upscale={upscale}")

    print(f"Loading {MODEL_ID} …")
    processor = DetrImageProcessor.from_pretrained(MODEL_ID)
    model     = DetrForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    summary = []
    for i, fp in enumerate(frames):
        ann_p = out_dir / "annotations" / (fp.stem + ".json")
        if ann_p.exists():
            with open(ann_p) as f:
                d = json.load(f)
            summary.append({"frame": fp.name, "count": d["count"]})
            print(f"  [{i+1}/{len(frames)}] {fp.name} skip ({d['count']})")
            continue

        dets, img = detect_frame(model, processor, fp,
                                  score_thr, tile_w, tile_h,
                                  overlap, upscale, device)
        count = len(dets)
        ann = {
            "image":  fp.name,
            "width":  img.shape[1],
            "height": img.shape[0],
            "count":  count,
            "source": "facebook/detr-resnet-50",
            "points": [
                {"x": d["head_x"], "y": d["head_y"],
                 "conf": d["conf"],
                 "bbox": [d["x1"], d["y1"], d["x2"], d["y2"]]}
                for d in dets
            ],
        }
        with open(ann_p, "w") as f:
            json.dump(ann, f, indent=2)
        draw_overlay(img, dets, out_dir / "overlay" / fp.name, count)
        summary.append({"frame": fp.name, "count": count})
        print(f"  [{i+1}/{len(frames)}] {fp.name}: {count} persons")

    csv_path = out_dir / "ground_truth_counts.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "count"])
        w.writeheader()
        w.writerows(summary)

    if summary:
        counts = [r["count"] for r in summary]
        print(f"\nDone. mean={sum(counts)/len(counts):.1f}  "
              f"max={max(counts)}")
    print(f"Output → {out_dir}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",   required=True)
    ap.add_argument("--out",     default="ground_truth_hfdetr")
    ap.add_argument("--score",   type=float, default=0.60,
                    help="DETR confidence threshold (0.60 is DETR's recommended default)")
    ap.add_argument("--tile-w",  type=int,   default=640)
    ap.add_argument("--tile-h",  type=int,   default=480)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--upscale", type=int,   default=2)
    ap.add_argument("--device",  default="cuda" if torch.cuda.is_available()
                                         else ("mps" if hasattr(torch.backends, "mps")
                                               and torch.backends.mps.is_available()
                                               else "cpu"))
    a = ap.parse_args()
    run(a.input, a.out, a.score, a.tile_w, a.tile_h, a.overlap, a.upscale, a.device)
