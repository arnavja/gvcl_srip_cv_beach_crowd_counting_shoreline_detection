"""
reid_from_consensus.py
----------------------
Run OSNet + tracker on the REFINED crowd-counting consensus boxes, not on raw YOLO.

Why this exists:
    Stock YOLOv8s at conf 0.30 misses ~95% of far-field beach people (only ~3 of
    ~60 visible per frame). The crowd-counting pipeline uses YOLO + RT-DETR +
    HF-DETR with multi-scale tiling and finds ~60 per frame accurately. This
    script reuses THOSE boxes as the input to ReID, giving realistic unique-
    visitor counts.

Pipeline:
    1. Load raw per-detector boxes from output_kaggle/<day>/annotations/*.json
    2. Apply refine_counts.py rules to get confirmed consensus boxes
    3. For each confirmed box, crop and run OSNet → 512-d feature
    4. Feed features into a tracker (persistent IDs across frames)
    5. Output: reid_tracks.csv + track summary + temporal analysis

Usage:
    python reid_from_consensus.py \\
        --frames_dir "kaggle_upload/03-03-2023-17-00 to 17-20" \\
        --anno_dir "crowd_counting/output_kaggle/03-03-2023-17-00 to 17-20/annotations" \\
        --output_dir "crowd_counting/output_reid_v2/03-03-2023-17-00 to 17-20"
"""

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchreid

# ── refine_counts.py rules (copied so no import gymnastics) ──────────────────
CONF_YOLO = 0.20
CONF_RTDETR = 0.55
CONF_HFDETR = 0.40


def in_beach_zone(b):
    cx = (b['x1'] + b['x2']) / 2
    cy = (b['y1'] + b['y2']) / 2
    if cx < 250 and cy < 100: return False
    if cy > 750: return False
    return True


def center_dist(a, b):
    cx1 = (a['x1']+a['x2'])/2; cy1 = (a['y1']+a['y2'])/2
    cx2 = (b['x1']+b['x2'])/2; cy2 = (b['y1']+b['y2'])/2
    return math.hypot(cx1-cx2, cy1-cy2)


def dist_nms(dets, thr=15.0):
    if not dets: return []
    scores = np.array([d['conf'] for d in dets])
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(dets[i])
        rest = order[1:]
        if rest.size == 0: break
        dists = [center_dist(dets[i], dets[idx]) for idx in rest]
        order = rest[np.array(dists) > thr]
    return keep


def in_pathway(cx, cy):
    return cy <= 160 and cx < 300


def refined_boxes(yolo, rtdetr, hfdetr):
    y = [d for d in yolo if in_beach_zone(d) and d['conf'] >= CONF_YOLO]
    r = [d for d in rtdetr if in_beach_zone(d) and d['conf'] >= CONF_RTDETR]
    h = [d for d in hfdetr if in_beach_zone(d) and d['conf'] >= CONF_HFDETR]
    h_clean = dist_nms(h, 15.0)
    extras = []
    for yb in y:
        cx = (yb['x1']+yb['x2'])/2; cy = (yb['y1']+yb['y2'])/2
        if in_pathway(cx, cy):
            for rb in r:
                if center_dist(yb, rb) <= 15.0:
                    covered = any(center_dist(yb, hb) <= 15.0 for hb in h_clean)
                    if not covered:
                        extras.append({
                            'x1':(yb['x1']+rb['x1'])/2,'y1':(yb['y1']+rb['y1'])/2,
                            'x2':(yb['x2']+rb['x2'])/2,'y2':(yb['y2']+rb['y2'])/2,
                            'conf': float(max(yb['conf'], rb['conf']))
                        })
                        break
    return h_clean + dist_nms(extras, 8.0)


# ── OSNet ────────────────────────────────────────────────────────────────────
MEAN = np.array([0.485, 0.456, 0.406])
STD  = np.array([0.229, 0.224, 0.225])


def build_osnet(refined_weights=None, device='cpu'):
    if refined_weights:
        m = torchreid.models.build_model('osnet_x1_0', num_classes=751, pretrained=False)
        st = torch.load(str(refined_weights), map_location=device, weights_only=True)
        m.load_state_dict(st, strict=False)
        print(f'Loaded REFINED OSNet from {refined_weights}')
    else:
        m = torchreid.models.build_model('osnet_x1_0', num_classes=1000, pretrained=True)
        print('Loaded STOCK OSNet')
    return m.to(device).eval()


def prepare_crop(bgr):
    img = cv2.resize(bgr, (128, 256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def extract_features(model, crops, device='cpu', batch=32):
    if not crops:
        return torch.zeros(0, 512, device=device)
    tensors = torch.stack([prepare_crop(c) for c in crops]).to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch):
            out.append(model(tensors[i:i+batch]))
    return F.normalize(torch.cat(out, 0), p=2, dim=1)


# ── Tracker (same as person_reid.py, tuned for larger active pool) ─────────
class PersonTracker:
    def __init__(self, dist_thresh=0.35, max_lost=30):
        self.dist_thresh = dist_thresh
        self.max_lost = max_lost
        self.tracks = {}
        self.next_id = 1

    def update(self, features, boxes, frame_idx):
        if len(features) == 0:
            self._age(frame_idx); return []
        assignments = []
        used_det, used_trk = set(), set()
        if self.tracks:
            tids = list(self.tracks.keys())
            tfeats = torch.stack([self.tracks[t]['feature'] for t in tids])
            dists = 1.0 - torch.mm(tfeats, features.t())
            flat = dists.flatten()
            order = torch.argsort(flat)
            D = len(features)
            for idx in order:
                t = idx.item() // D
                d = idx.item() % D
                if t in used_trk or d in used_det: continue
                if dists[t, d].item() > self.dist_thresh: break
                tid = tids[t]
                alpha = 0.7
                self.tracks[tid]['feature'] = F.normalize(
                    alpha * features[d] + (1 - alpha) * self.tracks[tid]['feature'],
                    p=2, dim=0
                )
                self.tracks[tid]['bbox'] = boxes[d]
                self.tracks[tid]['last_seen'] = frame_idx
                assignments.append((tid, boxes[d]))
                used_trk.add(t); used_det.add(d)
        for d in range(len(features)):
            if d not in used_det:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'feature': features[d], 'bbox': boxes[d], 'last_seen': frame_idx}
                assignments.append((tid, boxes[d]))
        self._age(frame_idx)
        return assignments

    def _age(self, frame_idx):
        dead = [t for t, v in self.tracks.items()
                if frame_idx - v['last_seen'] > self.max_lost]
        for t in dead:
            del self.tracks[t]


# ── Main run ─────────────────────────────────────────────────────────────────
def draw_tracks(frame, assignments):
    for tid, bbox in assignments:
        np.random.seed(tid * 7 + 13)
        color = tuple(int(c) for c in np.random.randint(60, 255, 3))
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'{tid}', (x1, max(y1-4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame


def run(frames_dir, anno_dir, output_dir, refined_weights=None,
        dist_thresh=0.35, max_lost=30, save_overlay_every=10):
    frames_dir = Path(frames_dir); anno_dir = Path(anno_dir)
    output_dir = Path(output_dir)
    (output_dir / 'overlay').mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    osnet = build_osnet(refined_weights, device)

    anno_files = sorted(anno_dir.glob('*.json'))
    print(f'Processing {len(anno_files)} annotated frames from {anno_dir.parent.name}')

    csv_path = output_dir / 'reid_tracks.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'confidence'])

    tracker = PersonTracker(dist_thresh=dist_thresh, max_lost=max_lost)
    total_dets, total_frames = 0, 0

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        for i, jp in enumerate(anno_files):
            try:
                raw = jp.read_text().strip()
                if not raw: continue
                data = json.loads(raw)
                stem = jp.stem
                img = cv2.imread(str(frames_dir / f'{stem}.jpg'))
                if img is None: continue

                # Get refined consensus boxes
                boxes = refined_boxes(
                    data.get('yolo', []),
                    data.get('rtdetr', []),
                    data.get('hfdetr', [])
                )
                # Convert to standard bbox list + extract crops
                bbox_list, crops, confs = [], [], []
                for b in boxes:
                    x1, y1, x2, y2 = b['x1'], b['y1'], b['x2'], b['y2']
                    xi1, yi1 = max(0, int(x1)), max(0, int(y1))
                    xi2, yi2 = int(x2), int(y2)
                    if xi2 - xi1 < 6 or yi2 - yi1 < 10: continue
                    if xi2 - xi1 > 80 or yi2 - yi1 > 80: continue  # far-field people are ~15-40 px; larger = spurious
                    crop = img[yi1:yi2, xi1:xi2]
                    if crop.size == 0: continue
                    crops.append(crop)
                    bbox_list.append([x1, y1, x2, y2])
                    confs.append(b['conf'])

                features = extract_features(osnet, crops, device)
                assignments = tracker.update(features, bbox_list, i)

                for tid, bbox in assignments:
                    idx = bbox_list.index(bbox)
                    writer.writerow([stem, tid,
                                     f'{bbox[0]:.1f}', f'{bbox[1]:.1f}',
                                     f'{bbox[2]:.1f}', f'{bbox[3]:.1f}',
                                     f'{confs[idx]:.3f}'])

                total_dets += len(assignments)
                total_frames += 1

                if i % save_overlay_every == 0:
                    vis = draw_tracks(img.copy(), assignments)
                    cv2.imwrite(str(output_dir / 'overlay' / f'{stem}.jpg'), vis)

                if (i + 1) % 50 == 0:
                    f.flush()
                    print(f'  [{i+1}/{len(anno_files)}] active={len(tracker.tracks)} '
                          f'total_ids={tracker.next_id-1} avg_per_frame={total_dets/total_frames:.1f}')

                if (i + 1) % 200 == 0:
                    if device == 'cuda': torch.cuda.empty_cache()
                    gc.collect()
            except Exception as e:
                print(f'  [warn] {jp.name}: {e}')

    summary = {
        'day': anno_dir.parent.name,
        'frames_processed': total_frames,
        'total_detections': total_dets,
        'avg_detections_per_frame': round(total_dets / max(total_frames, 1), 1),
        'total_unique_tracks': tracker.next_id - 1,
        'config': {
            'dist_thresh': dist_thresh,
            'max_lost': max_lost,
            'refined_weights': str(refined_weights) if refined_weights else None,
        }
    }
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'\n=== Results ===')
    print(f'Frames processed         : {total_frames}')
    print(f'Total detections         : {total_dets}')
    print(f'Avg detections per frame : {summary["avg_detections_per_frame"]}')
    print(f'Total unique tracks      : {summary["total_unique_tracks"]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames_dir', required=True)
    ap.add_argument('--anno_dir', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--refined_weights', default=None)
    ap.add_argument('--dist_thresh', type=float, default=0.35)
    ap.add_argument('--max_lost', type=int, default=30)
    args = ap.parse_args()
    run(args.frames_dir, args.anno_dir, args.output_dir,
        refined_weights=args.refined_weights,
        dist_thresh=args.dist_thresh, max_lost=args.max_lost)
