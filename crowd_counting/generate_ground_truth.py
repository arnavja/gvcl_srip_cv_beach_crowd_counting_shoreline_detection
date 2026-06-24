"""
Semi-automatic ground-truth annotation generator for Rushikonda beach frames.

Strategy:
  1. Tile each 1280x960 frame into overlapping 640x480 patches
  2. Run YOLO11x on each tile at low confidence (0.05) to catch tiny distant people
  3. Map tile detections back to full-frame coordinates
  4. NMS to remove duplicates from overlapping tiles
  5. Save head-point annotations (center-top of bbox) as JSON + overlay image

Usage:
    source .venv_yolov12/bin/activate
    python generate_ground_truth.py --input "input/03-03-2023-17-00 to 17-20" \
        --sample 20 --conf 0.05
"""

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def tile_image(img, tile_w=640, tile_h=480, overlap=0.3):
    """Generate overlapping tiles covering the full image."""
    h, w = img.shape[:2]
    step_x = int(tile_w * (1 - overlap))
    step_y = int(tile_h * (1 - overlap))
    tiles = []
    for y in range(0, h, step_y):
        for x in range(0, w, step_x):
            x2 = min(x + tile_w, w)
            y2 = min(y + tile_h, h)
            x1 = max(0, x2 - tile_w)
            y1 = max(0, y2 - tile_h)
            tile = img[y1:y2, x1:x2]
            tiles.append((x1, y1, tile))
    return tiles


def nms_points(detections, iou_thresh=0.3):
    """NMS on detection boxes to remove duplicates from overlapping tiles."""
    if len(detections) == 0:
        return []
    boxes = np.array([[d['x1'], d['y1'], d['x2'], d['y2']] for d in detections])
    scores = np.array([d['conf'] for d in detections])

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return [detections[i] for i in keep]


def detect_frame(model, img_path, conf=0.05):
    """Run tiled YOLO detection on a single frame."""
    img = cv2.imread(str(img_path))
    if img is None:
        return [], img

    all_dets = []
    # Multi-scale tiling: large tiles for foreground, small for distant people
    for tw, th in [(640, 480), (320, 240)]:
        tiles = tile_image(img, tile_w=tw, tile_h=th, overlap=0.3)
        for (ox, oy, tile) in tiles:
            results = model(tile, conf=conf, classes=[0], verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    c = float(box.conf[0])
                    all_dets.append({
                        'x1': float(x1 + ox),
                        'y1': float(y1 + oy),
                        'x2': float(x2 + ox),
                        'y2': float(y2 + oy),
                        'conf': c,
                    })

    # Also run on full image to catch large foreground people
    results = model(img, conf=conf, classes=[0], verbose=False)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            c = float(box.conf[0])
            all_dets.append({
                'x1': float(x1), 'y1': float(y1),
                'x2': float(x2), 'y2': float(y2),
                'conf': c,
            })

    filtered = nms_points(all_dets, iou_thresh=0.3)

    # Convert to head points (center-top of bbox)
    for d in filtered:
        d['head_x'] = (d['x1'] + d['x2']) / 2
        d['head_y'] = d['y1']  # top of bbox ≈ head

    return filtered, img


def draw_overlay(img, detections, out_path):
    """Draw detections on image for visual verification."""
    overlay = img.copy()
    for d in detections:
        hx, hy = int(d['head_x']), int(d['head_y'])
        x1, y1, x2, y2 = int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2'])
        # Green dot at head
        cv2.circle(overlay, (hx, hy), 4, (0, 255, 0), -1)
        # Thin bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 1)
        # Confidence
        cv2.putText(overlay, f"{d['conf']:.2f}", (x1, y1 - 2),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

    cv2.putText(overlay, f"Count: {len(detections)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input folder with frames')
    parser.add_argument('--out', default='ground_truth', help='Output directory')
    parser.add_argument('--model', default='yolo11x.pt', help='YOLO weights')
    parser.add_argument('--conf', type=float, default=0.05)
    parser.add_argument('--sample', type=int, default=0,
                        help='Random sample N frames (0=all)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input)
    frames = sorted(input_dir.glob('*.jpg'))
    if args.sample > 0:
        random.seed(args.seed)
        frames = sorted(random.sample(frames, min(args.sample, len(frames))))

    print(f"Processing {len(frames)} frames from {input_dir.name}")

    out_dir = Path(args.out) / input_dir.name
    (out_dir / 'annotations').mkdir(parents=True, exist_ok=True)
    (out_dir / 'overlay').mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    summary = []
    for i, fp in enumerate(frames):
        print(f"  [{i+1}/{len(frames)}] {fp.name} ...", end=' ', flush=True)
        dets, img = detect_frame(model, fp, conf=args.conf)
        count = len(dets)
        print(f"{count} people")

        # Save annotation JSON
        ann = {
            'image': fp.name,
            'width': 1280,
            'height': 960,
            'count': count,
            'points': [{'x': d['head_x'], 'y': d['head_y'],
                         'conf': d['conf'],
                         'bbox': [d['x1'], d['y1'], d['x2'], d['y2']]}
                        for d in dets],
        }
        with open(out_dir / 'annotations' / (fp.stem + '.json'), 'w') as f:
            json.dump(ann, f, indent=2)

        # Save overlay
        draw_overlay(img, dets, out_dir / 'overlay' / fp.name)

        summary.append({'frame': fp.name, 'count': count})

    # Save summary CSV
    import csv
    with open(out_dir / 'ground_truth_counts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['frame', 'count'])
        w.writeheader()
        w.writerows(summary)

    avg = sum(s['count'] for s in summary) / max(len(summary), 1)
    print(f"\nDone. Avg count: {avg:.1f}")
    print(f"Annotations: {out_dir / 'annotations'}")
    print(f"Overlays: {out_dir / 'overlay'}")


if __name__ == '__main__':
    main()
