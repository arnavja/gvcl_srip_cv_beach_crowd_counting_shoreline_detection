"""
Multi-scale tiled RT-DETR ground-truth generator.
Same 5-pass tile + upscale strategy as generate_gt_fast.py, but with RT-DETR
(Real-Time DETR by Baidu) instead of YOLO11x.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import RTDETR


def tile_image(img, tile_w=640, tile_h=480, overlap=0.25):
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
            tiles.append((x1, y1, img[y1:y2, x1:x2]))
    return tiles


def nms_points(dets, iou_thresh=0.3):
    if not dets:
        return []
    boxes = np.array([[d['x1'], d['y1'], d['x2'], d['y2']] for d in dets])
    confs = np.array([d['conf'] for d in dets])
    order = confs.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        ar = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (ai + ar - inter + 1e-9)
        order = rest[iou < iou_thresh]
    return [dets[i] for i in keep]


def add_dets(results, tx, ty, scale, all_dets, max_w=200, max_h=300):
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            if int(box.cls[0]) != 0:  # COCO class 0 = person
                continue
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
            # Discard oversized boxes — likely tile-as-person false positives
            if (bx2 - bx1) / scale > max_w or (by2 - by1) / scale > max_h:
                continue
            all_dets.append({
                'x1': float((bx1 + tx) / scale),
                'y1': float((by1 + ty) / scale),
                'x2': float((bx2 + tx) / scale),
                'y2': float((by2 + ty) / scale),
                'conf': float(box.conf[0]),
            })


def detect_frame(model, img_path, conf):
    img = cv2.imread(str(img_path))
    if img is None:
        return [], None
    h, w = img.shape[:2]
    all_dets = []

    # Pass 1: full image
    add_dets(model(img, conf=conf, verbose=False), 0, 0, 1.0, all_dets)

    # Pass 2: 640x480 tiles
    for tx, ty, tile in tile_image(img, 640, 480, 0.25):
        add_dets(model(tile, conf=conf, verbose=False), tx, ty, 1.0, all_dets)

    # Pass 3: 320x240 tiles
    for tx, ty, tile in tile_image(img, 320, 240, 0.25):
        add_dets(model(tile, conf=conf, verbose=False), tx, ty, 1.0, all_dets)

    # Pass 4: 2x upscale top 40%
    top_h = int(h * 0.4)
    upscaled = cv2.resize(img[0:top_h, :], (w * 2, top_h * 2), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled, 640, 480, 0.3):
        add_dets(model(tile, conf=conf, verbose=False), tx, ty, 2.0, all_dets)

    # Pass 5: 3x upscale top 20%
    vtop_h = int(h * 0.2)
    upscaled3 = cv2.resize(img[0:vtop_h, :], (w * 3, vtop_h * 3), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled3, 640, 480, 0.3):
        add_dets(model(tile, conf=conf, verbose=False), tx, ty, 3.0, all_dets)

    filtered = nms_points(all_dets, iou_thresh=0.3)
    for d in filtered:
        d['head_x'] = (d['x1'] + d['x2']) / 2
        d['head_y'] = d['y1']
    return filtered, img


def draw_overlay(img, detections, out_path):
    overlay = img.copy()
    for d in detections:
        hx, hy = int(d['head_x']), int(d['head_y'])
        cv2.circle(overlay, (hx, hy), 4, (0, 200, 255), -1)
        x1, y1, x2, y2 = int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2'])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 255), 1)
    cv2.putText(overlay, f"RT-DETR: {len(detections)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', default='ground_truth_detr')
    parser.add_argument('--model', default='rtdetr-l.pt')
    parser.add_argument('--conf', type=float, default=0.10)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()

    input_dir = Path(args.input)
    frames = sorted(input_dir.glob('*.jpg'))
    if args.sample > 0:
        random.seed(args.seed)
        frames = sorted(random.sample(frames, min(args.sample, len(frames))))

    print(f"Processing {len(frames)} frames from {input_dir.name} on {args.device}")

    out_dir = Path(args.out) / input_dir.name
    (out_dir / 'annotations').mkdir(parents=True, exist_ok=True)
    (out_dir / 'overlay').mkdir(parents=True, exist_ok=True)

    model = RTDETR(args.model)
    model.to(args.device)

    summary = []
    for i, fp in enumerate(frames):
        ann_path = out_dir / 'annotations' / (fp.stem + '.json')
        if ann_path.exists():
            print(f"  [{i+1}/{len(frames)}] {fp.name} ... skip (done)")
            continue
        print(f"  [{i+1}/{len(frames)}] {fp.name} ...", end=' ', flush=True)
        dets, img = detect_frame(model, fp, conf=args.conf)
        count = len(dets)
        print(f"{count} people")

        ann = {
            'image': fp.name, 'width': 1280, 'height': 960,
            'count': count,
            'points': [{'x': d['head_x'], 'y': d['head_y'],
                         'conf': d['conf'],
                         'bbox': [d['x1'], d['y1'], d['x2'], d['y2']]}
                        for d in dets],
        }
        with open(ann_path, 'w') as f:
            json.dump(ann, f, indent=2)
        draw_overlay(img, dets, out_dir / 'overlay' / fp.name)
        summary.append({'frame': fp.name, 'count': count})

    if summary:
        with open(out_dir / 'ground_truth_counts.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['frame', 'count'])
            w.writeheader()
            w.writerows(summary)
        avg = sum(s['count'] for s in summary) / len(summary)
        print(f"\nDone. Avg count: {avg:.1f}, Output: {out_dir}")


if __name__ == '__main__':
    main()
