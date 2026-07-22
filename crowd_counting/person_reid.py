"""
Person Re-Identification on Rushikonda Beach video frames.

Architecture (following CS231n paper by Li & Wang):
  1. YOLOv8s detects all people in each frame
  2. OSNet (pretrained Market1501 + DukeMTMC-reID) extracts 512-d embeddings
  3. Cosine-distance matching tracks individuals across frames

Usage:
  python person_reid.py --input_dir <day_folder> --output_dir <output_folder>

Dependencies: ultralytics, torchreid, torch, opencv-python, numpy
"""

import argparse
import json
import csv
import gc
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# torchreid for OSNet feature extraction
import torchreid


def build_reid_model(weights='osnet_x1_0', device='cuda'):
    """Load pretrained OSNet from torchreid."""
    model = torchreid.models.build_model(
        name=weights,
        num_classes=1000,  # dummy — we only use feature extractor
        pretrained=True,
    )
    model = model.to(device).eval()
    return model


def extract_features(model, crops, device='cuda'):
    """Extract normalized 512-d feature vectors from person crops.

    Args:
        crops: list of BGR numpy arrays (person bounding-box crops)
    Returns:
        (N, 512) tensor of L2-normalized feature vectors
    """
    if not crops:
        return torch.zeros(0, 512, device=device)

    tensors = []
    for crop in crops:
        img = cv2.resize(crop, (128, 256))  # OSNet expects 256×128
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensors.append(torch.from_numpy(img.transpose(2, 0, 1)).float())

    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        features = model(batch)
    features = torch.nn.functional.normalize(features, p=2, dim=1)
    return features


def cosine_distance(a, b):
    """Pairwise cosine distance: (Na, Nb) matrix. Range [0, 2]."""
    return 1.0 - torch.mm(a, b.t())


class PersonTracker:
    """Simple ReID-based tracker using cosine distance on OSNet features."""

    def __init__(self, dist_threshold=0.35, max_lost=15):
        self.dist_threshold = dist_threshold
        self.max_lost = max_lost  # frames before dropping a track
        self.tracks = {}  # track_id -> {feature, bbox, last_seen, frames}
        self.next_id = 1

    def update(self, features, boxes, frame_idx):
        """Match detections to existing tracks, create new ones for unmatched.

        Args:
            features: (N, 512) normalized feature tensor
            boxes: list of [x1, y1, x2, y2] bounding boxes
            frame_idx: current frame number
        Returns:
            list of (track_id, bbox) for this frame
        """
        if len(features) == 0:
            self._age_tracks(frame_idx)
            return []

        assignments = []
        used_det = set()
        used_track = set()

        if self.tracks:
            track_ids = list(self.tracks.keys())
            track_feats = torch.stack([self.tracks[tid]['feature'] for tid in track_ids])
            dist_matrix = cosine_distance(track_feats, features)  # (T, D)

            # Greedy assignment: smallest distance first
            T, D = dist_matrix.shape
            flat = dist_matrix.flatten()
            sorted_idx = torch.argsort(flat)

            for idx in sorted_idx:
                t = idx.item() // D
                d = idx.item() % D
                if t in used_track or d in used_det:
                    continue
                if dist_matrix[t, d].item() > self.dist_threshold:
                    break  # all remaining are above threshold
                tid = track_ids[t]
                # Update track with exponential moving average
                alpha = 0.7
                self.tracks[tid]['feature'] = (
                    alpha * features[d] + (1 - alpha) * self.tracks[tid]['feature']
                )
                self.tracks[tid]['feature'] = torch.nn.functional.normalize(
                    self.tracks[tid]['feature'], p=2, dim=0
                )
                self.tracks[tid]['bbox'] = boxes[d]
                self.tracks[tid]['last_seen'] = frame_idx
                self.tracks[tid]['frames'].append(frame_idx)
                assignments.append((tid, boxes[d]))
                used_track.add(t)
                used_det.add(d)

        # Create new tracks for unmatched detections
        for d in range(len(features)):
            if d not in used_det:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'feature': features[d],
                    'bbox': boxes[d],
                    'last_seen': frame_idx,
                    'frames': [frame_idx],
                }
                assignments.append((tid, boxes[d]))

        self._age_tracks(frame_idx)
        return assignments

    def _age_tracks(self, frame_idx):
        dead = [tid for tid, t in self.tracks.items()
                if frame_idx - t['last_seen'] > self.max_lost]
        for tid in dead:
            del self.tracks[tid]

    def get_summary(self):
        """Return summary of all tracks."""
        return {
            tid: {
                'num_frames': len(t['frames']),
                'first_frame': t['frames'][0],
                'last_frame': t['frames'][-1],
            }
            for tid, t in self.tracks.items()
        }


def draw_tracks(frame, assignments, colors=None):
    """Draw bounding boxes with track IDs on a frame."""
    if colors is None:
        colors = {}
    for tid, bbox in assignments:
        if tid not in colors:
            # Deterministic color per track
            np.random.seed(tid * 7 + 13)
            colors[tid] = tuple(int(c) for c in np.random.randint(60, 255, 3))
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = colors[tid]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f'ID:{tid}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return frame, colors


def run_reid(input_dir, output_dir, yolo_model='yolov8s.pt',
             osnet_model='osnet_x1_0', conf=0.3, dist_threshold=0.35,
             max_lost=15, device=None, sample=0):
    """Run the full ReID pipeline on a folder of frames."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    (output_dir / 'overlay').mkdir(parents=True, exist_ok=True)
    (output_dir / 'tracks').mkdir(parents=True, exist_ok=True)

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'Device: {device}')
    print(f'Loading YOLOv8: {yolo_model}')
    yolo = YOLO(yolo_model)

    print(f'Loading OSNet: {osnet_model}')
    reid_model = build_reid_model(osnet_model, device)

    frames = sorted(input_dir.glob('*.jpg')) + sorted(input_dir.glob('*.png'))
    if sample > 0:
        frames = frames[:sample]
    print(f'Processing {len(frames)} frames from {input_dir.name}')

    tracker = PersonTracker(dist_threshold=dist_threshold, max_lost=max_lost)
    colors = {}

    csv_path = output_dir / 'reid_tracks.csv'
    csv_f = open(csv_path, 'w', newline='')
    writer = csv.writer(csv_f)
    writer.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'confidence'])

    for i, fpath in enumerate(frames):
        frame = cv2.imread(str(fpath))
        if frame is None:
            continue

        # Step 1: YOLOv8 person detection
        results = yolo.predict(frame, classes=[0], conf=conf, verbose=False)
        boxes_raw = results[0].boxes

        boxes = []
        confs = []
        crops = []
        for b in boxes_raw:
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
            c = float(b.conf[0])
            w, h = x2 - x1, y2 - y1
            if w < 10 or h < 15:
                continue
            boxes.append([x1, y1, x2, y2])
            confs.append(c)
            crop = frame[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if crop.size == 0:
                crop = np.zeros((256, 128, 3), dtype=np.uint8)
            crops.append(crop)

        # Step 2: OSNet feature extraction
        features = extract_features(reid_model, crops, device)

        # Step 3: Track matching
        assignments = tracker.update(features, boxes, i)

        # Write CSV rows
        for tid, bbox in assignments:
            conf_val = confs[boxes.index(bbox)] if bbox in boxes else 0.0
            writer.writerow([fpath.stem, tid,
                             f'{bbox[0]:.1f}', f'{bbox[1]:.1f}',
                             f'{bbox[2]:.1f}', f'{bbox[3]:.1f}',
                             f'{conf_val:.3f}'])

        # Draw overlay every 10th frame (save disk)
        if i % 10 == 0:
            vis, colors = draw_tracks(frame.copy(), assignments, colors)
            cv2.imwrite(str(output_dir / 'overlay' / fpath.name), vis)

        if (i + 1) % 50 == 0:
            csv_f.flush()
            active = len(tracker.tracks)
            total_ids = tracker.next_id - 1
            print(f'  [{i+1}/{len(frames)}] active={active} total_ids={total_ids}')

        if device == 'cuda' and (i + 1) % 200 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    csv_f.close()

    # Save track summary
    summary = tracker.get_summary()
    # Add tracks that were dropped during processing
    summary_path = output_dir / 'tracks' / 'track_summary.json'
    with open(summary_path, 'w') as f:
        json.dump({
            'total_unique_persons': tracker.next_id - 1,
            'active_at_end': len(tracker.tracks),
            'frames_processed': len(frames),
            'tracks': {str(k): v for k, v in summary.items()},
        }, f, indent=2)

    print(f'\nDone! {tracker.next_id - 1} unique person IDs assigned')
    print(f'  CSV: {csv_path}')
    print(f'  Overlays: {output_dir / "overlay"}/  (every 10th frame)')
    print(f'  Summary: {summary_path}')

    return tracker.next_id - 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Person ReID on beach frames')
    parser.add_argument('--input_dir', required=True, help='Folder of JPG frames')
    parser.add_argument('--output_dir', required=True, help='Output folder')
    parser.add_argument('--yolo_model', default='yolov8s.pt')
    parser.add_argument('--osnet_model', default='osnet_x1_0')
    parser.add_argument('--conf', type=float, default=0.3, help='YOLO confidence')
    parser.add_argument('--dist_threshold', type=float, default=0.35,
                        help='Cosine distance threshold for ReID matching')
    parser.add_argument('--max_lost', type=int, default=15,
                        help='Frames before dropping a lost track')
    parser.add_argument('--sample', type=int, default=0,
                        help='Process only first N frames (0=all)')
    args = parser.parse_args()
    run_reid(**vars(args))
