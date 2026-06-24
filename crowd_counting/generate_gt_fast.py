"""
Fast ground-truth generator — optimized for speed.
Uses multi-scale tiling + 2x upscale only. ~1-2 min per frame on CPU.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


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


def nms_points(detections, iou_thresh=0.3):
    if not detections:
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


def detect_frame(model, img_path, conf=0.03):
    img = cv2.imread(str(img_path))
    if img is None:
        return [], img

    h, w = img.shape[:2]
    all_dets = []

    def add_dets(results, ox, oy, scale):
        for r in results:
            for box in r.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                c = float(box.conf[0])
                all_dets.append({
                    'x1': float(bx1 / scale + ox),
                    'y1': float(by1 / scale + oy),
                    'x2': float(bx2 / scale + ox),
                    'y2': float(by2 / scale + oy),
                    'conf': c,
                })

    # Pass 1: Full image
    add_dets(model(img, conf=conf, classes=[0], verbose=False), 0, 0, 1.0)

    # Pass 2: 640x480 tiles on full image
    for tx, ty, tile in tile_image(img, 640, 480, 0.25):
        add_dets(model(tile, conf=conf, classes=[0], verbose=False), tx, ty, 1.0)

    # Pass 3: 320x240 tiles on full image (catches smaller people)
    for tx, ty, tile in tile_image(img, 320, 240, 0.25):
        add_dets(model(tile, conf=conf, classes=[0], verbose=False), tx, ty, 1.0)

    # Pass 4: 2x upscale top 40% for distant people
    top_h = int(h * 0.4)
    upscaled = cv2.resize(img[0:top_h, :], (w * 2, top_h * 2), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled, 640, 480, 0.3):
        results = model(tile, conf=conf, classes=[0], verbose=False)
        for r in results:
            for box in r.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                all_dets.append({
                    'x1': float((bx1 + tx) / 2.0),
                    'y1': float((by1 + ty) / 2.0),
                    'x2': float((bx2 + tx) / 2.0),
                    'y2': float((by2 + ty) / 2.0),
                    'conf': float(box.conf[0]),
                })

    # Pass 5: 3x upscale top 20% for very distant
    vtop_h = int(h * 0.2)
    upscaled3 = cv2.resize(img[0:vtop_h, :], (w * 3, vtop_h * 3), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled3, 640, 480, 0.3):
        results = model(tile, conf=conf, classes=[0], verbose=False)
        for r in results:
            for box in r.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                all_dets.append({
                    'x1': float((bx1 + tx) / 3.0),
                    'y1': float((by1 + ty) / 3.0),
                    'x2': float((bx2 + tx) / 3.0),
                    'y2': float((by2 + ty) / 3.0),
                    'conf': float(box.conf[0]),
                })

    filtered = nms_points(all_dets, iou_thresh=0.3)
    for d in filtered:
        d['head_x'] = (d['x1'] + d['x2']) / 2
        d['head_y'] = d['y1']
    return filtered, img


def draw_overlay(img, detections, out_path):
    overlay = img.copy()
    for d in detections:
        hx, hy = int(d['head_x']), int(d['head_y'])
        cv2.circle(overlay, (hx, hy), 4, (0, 255, 0), -1)
        x1, y1, x2, y2 = int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2'])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 1)
    cv2.putText(overlay, f"Count: {len(detections)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', default='ground_truth_v3')
    parser.add_argument('--model', default='yolo11x.pt')
    parser.add_argument('--conf', type=float, default=0.03)
    parser.add_argument('--sample', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='mps', help='cpu, mps, or cuda')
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

    model = YOLO(args.model)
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
            'image': fp.name,
            'width': 1280, 'height': 960,
            'count': count,
            'points': [{'x': d['head_x'], 'y': d['head_y'],
                         'conf': d['conf'],
                         'bbox': [d['x1'], d['y1'], d['x2'], d['y2']]}
                        for d in dets],
        }
        with open(out_dir / 'annotations' / (fp.stem + '.json'), 'w') as f:
            json.dump(ann, f, indent=2)
        draw_overlay(img, dets, out_dir / 'overlay' / fp.name)
        summary.append({'frame': fp.name, 'count': count})

    with open(out_dir / 'ground_truth_counts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['frame', 'count'])
        w.writeheader()
        w.writerows(summary)

    avg = sum(s['count'] for s in summary) / max(len(summary), 1)
    print(f"\nDone. Avg count: {avg:.1f}, Output: {out_dir}")


if __name__ == '__main__':
    main()
