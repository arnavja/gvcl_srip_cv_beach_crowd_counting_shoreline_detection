"""
patch_midright.py
-----------------
Runs YOLO + RT-DETR on a 2× mid-right beach crop (x∈[45%,100%], y∈[10%,55%])
for every frame in an annotation day folder and merges the new detections back
into the existing per-frame JSON files.

This plugs the gap where HF-DETR was detecting real people in the mid-right
zone but YOLO/RT-DETR had no scale pass covering it — causing those detections
to fail the ≥2 architecture agreement requirement.

Usage:
    python patch_midright.py                    # all days
    python patch_midright.py --day "03-03-2023" # single day
"""

import os, json, glob, argparse, cv2
import numpy as np
from ultralytics import YOLO

# ── config ────────────────────────────────────────────────────────────────────
YOLO_PT    = '/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/crowd_counting/output_kaggle/day0_partial/yolov8s.pt'
RTDETR_PT  = '/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/crowd_counting/output_kaggle/day0_partial/rtdetr-l.pt'
FRAMES_ROOT = '/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/kaggle_upload'
ANN_ROOT    = '/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/crowd_counting/output_kaggle'

# Mid-right crop: x ∈ [45%, 100%], y ∈ [10%, 55%]  (covers the main crowd zone)
CROP_X0_PCT = 0.45
CROP_Y0_PCT = 0.10
CROP_X1_PCT = 1.00
CROP_Y1_PCT = 0.55
SCALE       = 2.0          # upscale factor for the crop
YOLO_CONF   = 0.08         # match Kaggle kernel raw conf (refine_counts will threshold later)
RTDETR_CONF = 0.12
MAX_BOX_W   = 220
MAX_BOX_H   = 320
TILE        = 640
TILE_OVERLAP = 0.40


# ── helpers ───────────────────────────────────────────────────────────────────
def tile_grid(h, w, tile, overlap):
    stride = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(1, h - tile + stride), stride))
    xs = list(range(0, max(1, w - tile + stride), stride))
    if ys[-1] + tile < h: ys.append(max(0, h - tile))
    if xs[-1] + tile < w: xs.append(max(0, w - tile))
    for y in ys:
        for x in xs:
            yield x, y


def run_pass(model, patch_2x, tx0, ty0, conf_thr, dets_out):
    """Run model on 2× patch; map boxes back to original coords."""
    sh, sw = patch_2x.shape[:2]
    for px, py in tile_grid(sh, sw, TILE, TILE_OVERLAP):
        px2, py2 = min(px + TILE, sw), min(py + TILE, sh)
        tile_img = patch_2x[py:py2, px:px2]
        if tile_img.shape[0] < 60 or tile_img.shape[1] < 60:
            continue
        res = model.predict(tile_img, classes=[0], conf=conf_thr,
                            imgsz=max(tile_img.shape[:2]), verbose=False)[0]
        for b in res.boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            # map back: tile offset in 2× space → divide by SCALE → original px + crop origin
            ox1 = (bx1 + px) / SCALE + tx0
            oy1 = (by1 + py) / SCALE + ty0
            ox2 = (bx2 + px) / SCALE + tx0
            oy2 = (by2 + py) / SCALE + ty0
            bw, bh = ox2 - ox1, oy2 - oy1
            if bw > MAX_BOX_W or bh > MAX_BOX_H:
                continue
            dets_out.append({'x1': ox1, 'y1': oy1, 'x2': ox2, 'y2': oy2,
                             'conf': float(b.conf)})


def patch_day(day_name, yolo_model, rtdetr_model):
    ann_dir    = os.path.join(ANN_ROOT, day_name, 'annotations')
    frames_dir = os.path.join(FRAMES_ROOT, day_name)

    json_files = sorted(glob.glob(os.path.join(ann_dir, '*.json')))
    if not json_files:
        print(f'  [SKIP] no annotations: {ann_dir}'); return

    if not os.path.isdir(frames_dir):
        print(f'  [SKIP] frames not found: {frames_dir}'); return

    print(f'Patching {day_name} — {len(json_files)} frames')
    added_total = 0

    for jf in json_files:
        try:
            with open(jf) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        fname = data.get('image', os.path.basename(jf).replace('.json', '.jpg'))
        frame_path = os.path.join(frames_dir, fname)
        if not os.path.exists(frame_path):
            continue

        img = cv2.imread(frame_path)
        if img is None:
            continue
        H, W = img.shape[:2]

        # Crop coordinates (original scale)
        cx0 = int(CROP_X0_PCT * W)
        cy0 = int(CROP_Y0_PCT * H)
        cx1 = W
        cy1 = int(CROP_Y1_PCT * H)

        crop = img[cy0:cy1, cx0:cx1]
        if crop.shape[0] < 60 or crop.shape[1] < 60:
            continue

        # 2× upscale
        crop_2x = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2),
                             interpolation=cv2.INTER_CUBIC)

        new_yolo, new_rtdetr = [], []
        run_pass(yolo_model,   crop_2x, cx0, cy0, YOLO_CONF,   new_yolo)
        run_pass(rtdetr_model, crop_2x, cx0, cy0, RTDETR_CONF, new_rtdetr)

        data['yolo']   = data.get('yolo',   []) + new_yolo
        data['rtdetr'] = data.get('rtdetr', []) + new_rtdetr
        data.setdefault('patch_passes', []).append('midright_2x')

        with open(jf, 'w') as f:
            json.dump(data, f)

        added_total += len(new_yolo) + len(new_rtdetr)

    print(f'  → added {added_total} raw detections across {len(json_files)} frames')


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--day', default=None, help='Substring to match a single day folder')
    args = parser.parse_args()

    print('Loading models …')
    yolo_model   = YOLO(YOLO_PT)
    rtdetr_model = YOLO(RTDETR_PT)   # RT-DETR via ultralytics API
    print('  YOLOv8s   OK')
    print('  RT-DETR-L OK')

    all_days = [d for d in os.listdir(ANN_ROOT)
                if os.path.isdir(os.path.join(ANN_ROOT, d))
                and 'day0_partial' not in d
                and 'smoke_test'   not in d
                and '_pull_day'    not in d]

    if args.day:
        all_days = [d for d in all_days if args.day in d]

    if not all_days:
        print('No matching day folders found.'); exit(1)

    for day in sorted(all_days):
        patch_day(day, yolo_model, rtdetr_model)

    print('\nDone. Run refine_counts.py next to recompute refined counts.')
