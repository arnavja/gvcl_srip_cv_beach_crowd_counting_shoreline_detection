"""
SAM-based pseudo-labeling for the Rushikonda beach frames.

Approach (option (d) from the deck):
  1. Run SAM's Automatic Mask Generator on each frame — finds every distinct blob
  2. Filter blobs by size and aspect ratio to retain person-like ones
  3. Take the centroid (shifted toward the top of the blob ≈ head position)
  4. Write per-frame label files in two formats:
       - labelme JSON  (for editing in `labelme` GUI)
       - simple CSV    (x, y per head, easy for downstream training)

These are PSEUDO-labels — meant as a starting point for manual review,
not final ground truth.  After SAM marks the blobs, a human passes through
the frames in labelme and removes / adds points where needed.  Typical
speedup vs labeling from scratch: 4-8×.

Usage:
    python run_sam_pseudolabels.py --input "input/<folder>" [--input ...] \
                                   --out pseudolabels --sample-every 10
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

SAM_CKPT = Path(__file__).parent / "ckpts" / "sam_vit_b_01ec64.pth"
JPEG_QUALITY = 92


# ---------------------------------------------------------------------------
# Mask filtering — heuristics for "person-shaped" blobs in 1280x960 oblique view
# ---------------------------------------------------------------------------
def is_person_like(mask, img_h):
    """
    Heuristics tuned for the Rushikonda oblique geometry:
      - Heads near horizon ~ 8 px tall, near-camera ~ 80 px tall
      - Person aspect ratio = vertical (taller than wide), ratio 1.2 – 4.0
      - Area between roughly 20 and 3000 px depending on row in image
    """
    area = mask["area"]
    x, y, w, h = mask["bbox"]
    # Aspect — heads are roughly square, full bodies are vertical
    aspect = h / max(w, 1)

    # Reject absurd shapes
    if not (0.6 < aspect < 5.0):
        return False
    # Distance-aware area band: closer to camera (higher y) → larger blob expected
    y_frac = (y + h / 2) / img_h           # 0 (sky) → 1 (foreground)
    area_min = 8 + 60 * y_frac             # 8 px in sky, 68 px near camera
    area_max = 100 + 5000 * y_frac         # 100 in sky, 5100 near camera
    if not (area_min < area < area_max):
        return False
    return True


def head_centroid(mask):
    """Take the top-center of the blob as the head proxy (heads are above bodies)."""
    x, y, w, h = mask["bbox"]
    cx = int(x + w / 2)
    cy = int(y + max(2, h * 0.15))   # 15 % from top of blob
    return cx, cy


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------
def write_labelme_json(out_path: Path, image_path: Path, points, img_h, img_w):
    """labelme-compatible JSON.  Each head = a 'point' shape."""
    shapes = []
    for cx, cy in points:
        shapes.append({
            "label": "head",
            "points": [[float(cx), float(cy)]],
            "group_id": None,
            "shape_type": "point",
            "flags": {},
        })
    data = {
        "version": "5.3.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": str(image_path.name),
        "imageData": None,
        "imageHeight": img_h,
        "imageWidth": img_w,
    }
    out_path.write_text(json.dumps(data, indent=2))


def overlay_points(bgr, points):
    """Visual overlay so a human can review quality at a glance."""
    out = bgr.copy()
    for cx, cy in points:
        cv2.circle(out, (cx, cy), 4, (0, 255, 255), 1)
        cv2.circle(out, (cx, cy), 1, (0, 0, 255), -1)
    cv2.rectangle(out, (0, 0), (260, 38), (0, 0, 0), -1)
    cv2.putText(out, f"SAM heads: {len(points)}", (6, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def build_sam(device: torch.device):
    print(f"  Loading SAM ViT-B from {SAM_CKPT.name} on {device} ...")
    sam = sam_model_registry["vit_b"](checkpoint=str(SAM_CKPT))
    sam.to(device)
    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=48,            # finer grid → catches tiny figures
        pred_iou_thresh=0.84,
        stability_score_thresh=0.90,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=10,
    )


def process_folder(folder: Path, out_root: Path, mask_gen, sample_every: int):
    jpgs = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if sample_every > 1:
        jpgs = jpgs[::sample_every]
    if not jpgs:
        print(f"  (no jpgs in {folder})")
        return

    out_folder = out_root / folder.name
    json_dir = out_folder / "labelme_json"
    overlay_dir = out_folder / "sam_overlay"
    csv_path = out_folder / "pseudolabels.csv"
    for d in (json_dir, overlay_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*64}")
    print(f"Folder: {folder.name}  ·  processing {len(jpgs)} frames (every {sample_every})")
    print(f"{'='*64}")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_number", "head_x", "head_y"])

        for i, src in enumerate(jpgs):
            bgr = cv2.imread(str(src))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h_img, w_img = bgr.shape[:2]

            masks = mask_gen.generate(rgb)
            kept = [m for m in masks if is_person_like(m, h_img)]
            points = [head_centroid(m) for m in kept]

            # Write outputs
            write_labelme_json(json_dir / f"{src.stem}.json", src, points, h_img, w_img)
            overlay = overlay_points(bgr, points)
            cv2.imwrite(str(overlay_dir / src.name), overlay,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            for cx, cy in points:
                w.writerow([int(src.stem), cx, cy])

            print(f"  [{i:4d}/{len(jpgs)}]  {src.name}  "
                  f"masks={len(masks):4d}  kept={len(points):3d}")

    print(f"  CSV: {csv_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", action="append", required=True,
                   help="Path to a frame subfolder (can be given multiple times)")
    p.add_argument("--out", default="pseudolabels", help="Output root directory")
    p.add_argument("--sample-every", type=int, default=1,
                   help="Process every N-th frame (default 1 = all frames)")
    args = p.parse_args()

    # SAM uses float64 internally; MPS doesn't support float64, so we fall back to CPU.
    device = torch.device("cpu")
    print(f"Device: {device}  (SAM uses float64 which MPS doesn't support)")
    mask_gen = build_sam(device)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for inp in args.input:
        process_folder(Path(inp), out_root, mask_gen, args.sample_every)


if __name__ == "__main__":
    main()
