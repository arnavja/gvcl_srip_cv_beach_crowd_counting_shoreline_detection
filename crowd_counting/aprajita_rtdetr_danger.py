"""
aprajita_rtdetr_danger.py
-------------------------
Same pipeline as aprajita_reid_danger.py but with RT-DETR-L as the detector
for the IPC fisheye camera dataset
(CLT 2024-02-02 videos). Differences from the Rushikonda pipeline:

  - Detection: local YOLOv8 (people are larger on this camera, so the
    multi-detector consensus is not required for a first pass).
  - Shoreline: sand-based extraction (shoreline_from_sand) — robust to the
    sunset glare that breaks the water-index method on this camera.
  - Everything else identical: OSNet features, greedy cosine tracker,
    DANGER / CAUTION / SAFE zones, temporal analysis.

Usage:
    python aprajita_reid_danger.py \
        --frames_dir "../aprajita_dataset/02-02-2024-17-00 to 17-20" \
        --output_dir "output_aprajita/17-00" \
        --refined_weights models/osnet_refined.pth --sample 8
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from shoreline_filter import median_frame, shoreline_from_sand
from reid_from_consensus import build_osnet, extract_features, PersonTracker

RED, YELLOW, GREEN, MAGENTA = (0, 0, 255), (0, 215, 255), (0, 200, 0), (255, 0, 255)


def classify(shore, valid, cx, foot_y, caution_band, w):
    xi = int(np.clip(cx, 0, w - 1))
    depth = shore[xi] - foot_y
    if not valid[xi]:
        return 'SAFE', depth
    if depth > 0:
        return 'DANGER', depth
    if depth >= -caution_band:
        return 'CAUTION', depth
    return 'SAFE', depth


def run(frames_dir, output_dir, refined_weights=None, sample=8,
        conf=0.25, caution_band=40, dist_thresh=0.35, max_lost=30, fps=2.0):
    from ultralytics import RTDETR

    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)
    (output_dir / 'overlay').mkdir(parents=True, exist_ok=True)

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Device: {device}')

    print('Extracting sand-based shoreline from temporal median...')
    med = median_frame(str(frames_dir), 40)
    shore, valid = shoreline_from_sand(med)
    if shore is None:
        raise RuntimeError('shoreline extraction failed')
    h, w = med.shape[:2]
    vis = med.copy()
    xs_v = np.arange(w)[valid]
    pts = np.stack([xs_v, shore[valid].astype(int)], axis=1)
    cv2.polylines(vis, [pts], False, MAGENTA, 3)
    cv2.imwrite(str(output_dir / 'shoreline.png'), vis)
    print(f'Shoreline: {valid.sum()}/{w} columns valid')

    yolo = RTDETR('output_kaggle/smoke_test/rtdetr-l.pt')
    osnet = build_osnet(refined_weights, device)
    tracker = PersonTracker(dist_thresh=dist_thresh, max_lost=max_lost)

    frames = sorted(frames_dir.glob('*.jpg'))[::sample]
    print(f'Processing {len(frames)} frames (every {sample}th)')

    csv_path = output_dir / 'reid_tracks_danger.csv'
    zone_totals = {'DANGER': 0, 'CAUTION': 0, 'SAFE': 0}
    danger_ids, all_ids = set(), set()
    track_water = {}
    total_dets = 0

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'zone', 'depth_px'])
        for i, fp in enumerate(frames):
            img = cv2.imread(str(fp))
            if img is None:
                continue
            # Tiled inference: full frame + 2x3 overlapping tiles, so small
            # far-field people are seen at higher effective resolution.
            raw = []
            H, W = img.shape[:2]
            tiles = [(0, 0, W, H)]
            tw, th = W // 3, H // 2
            ov = 0.25
            for ty in range(2):
                for tx in range(3):
                    x0 = max(0, int(tx * tw - ov * tw))
                    y0 = max(0, int(ty * th - ov * th))
                    x1t = min(W, int((tx + 1) * tw + ov * tw))
                    y1t = min(H, int((ty + 1) * th + ov * th))
                    tiles.append((x0, y0, x1t, y1t))
            for (x0, y0, x1t, y1t) in tiles:
                sub = img[y0:y1t, x0:x1t]
                res = yolo.predict(sub, classes=[0], conf=conf, imgsz=1280,
                                   device=device, verbose=False)
                for bx in res[0].boxes:
                    a, b_, c, d = bx.xyxy[0].cpu().numpy()
                    raw.append([float(a + x0), float(b_ + y0),
                                float(c + x0), float(d + y0), float(bx.conf[0])])
            # NMS across tiles
            boxes, confs, crops = [], [], []
            if raw:
                arr = np.array(raw)
                order = arr[:, 4].argsort()[::-1]
                keep = []
                for idx in order:
                    a = arr[idx]
                    dup = False
                    for j in keep:
                        b2 = arr[j]
                        ix1, iy1 = max(a[0], b2[0]), max(a[1], b2[1])
                        ix2, iy2 = min(a[2], b2[2]), min(a[3], b2[3])
                        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                        area_a = (a[2] - a[0]) * (a[3] - a[1])
                        if area_a > 0 and inter / area_a > 0.5:
                            dup = True
                            break
                    if not dup:
                        keep.append(idx)
                for idx in keep:
                    x1, y1, x2, y2, cf = arr[idx]
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 4 or bh < 8 or bw > 120 or bh > 200:
                        continue
                    # people are taller than wide; cars/umbrellas are wide
                    if bh <= bw * 1.15:
                        continue
                    crop = img[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
                    if crop.size == 0:
                        continue
                    boxes.append([float(x1), float(y1), float(x2), float(y2)])
                    confs.append(float(cf))
                    crops.append(crop)

            feats = extract_features(osnet, crops, device)
            assignments = tracker.update(feats, boxes, i)

            counts = {'DANGER': 0, 'CAUTION': 0, 'SAFE': 0}
            vis = img.copy()
            cv2.polylines(vis, [pts], False, MAGENTA, 2)
            for tid, bbox in assignments:
                idx = boxes.index(bbox)
                x1, y1, x2, y2 = bbox
                cx, foot = (x1 + x2) / 2, y2
                zone, depth = classify(shore, valid, cx, foot, caution_band, w)
                counts[zone] += 1
                zone_totals[zone] += 1
                all_ids.add(tid)
                if zone == 'DANGER':
                    danger_ids.add(tid)
                    track_water[tid] = track_water.get(tid, 0) + 1
                writer.writerow([fp.stem, tid, f'{x1:.1f}', f'{y1:.1f}', f'{x2:.1f}',
                                 f'{y2:.1f}', f'{confs[idx]:.3f}', zone, f'{depth:.1f}'])
                color = RED if zone == 'DANGER' else YELLOW if zone == 'CAUTION' else GREEN
                thick = 2 if zone != 'SAFE' else 1
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
                if zone != 'SAFE':
                    cv2.putText(vis, str(tid), (int(x1), max(int(y1) - 3, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            label = f'DANGER {counts["DANGER"]}  CAUTION {counts["CAUTION"]}  SAFE {counts["SAFE"]}'
            cv2.rectangle(vis, (0, 0), (500, 34), (0, 0, 0), -1)
            cv2.putText(vis, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            cv2.imwrite(str(output_dir / 'overlay' / f'{fp.stem}.jpg'), vis)

            total_dets += len(assignments)
            if (i + 1) % 25 == 0:
                print(f'  [{i+1}/{len(frames)}] ids={tracker.next_id-1} '
                      f'avg/frame={total_dets/(i+1):.1f}')

    eff_fps = fps / sample
    summary = {
        'session': frames_dir.name,
        'frames_processed': len(frames),
        'sample_every': sample,
        'avg_detections_per_frame': round(total_dets / max(len(frames), 1), 1),
        'total_unique_tracks': tracker.next_id - 1,
        'detections_danger': zone_totals['DANGER'],
        'detections_caution': zone_totals['CAUTION'],
        'detections_safe': zone_totals['SAFE'],
        'unique_people_in_water_danger': len(danger_ids),
        'top_water_tracks_seconds': {
            str(t): round(n / eff_fps, 1)
            for t, n in sorted(track_water.items(), key=lambda kv: -kv[1])[:6]},
    }
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('\n=== Results ===')
    for k, v in summary.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames_dir', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--refined_weights', default=None)
    ap.add_argument('--sample', type=int, default=8)
    ap.add_argument('--conf', type=float, default=0.25)
    args = ap.parse_args()
    run(args.frames_dir, args.output_dir,
        refined_weights=args.refined_weights, sample=args.sample, conf=args.conf)
