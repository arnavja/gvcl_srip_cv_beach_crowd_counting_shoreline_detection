"""
Kaggle Notebook: Annotate + Train CC-DETR from Scratch — Rushikonda Beach

Setup:
  1. Upload input/ folder (all 4 date subfolders with JPGs) as Kaggle dataset "rushikonda-frames"
  2. Upload external/CC-DETR/ repo as Kaggle dataset "cc-detr-repo"
  3. Run with GPU T4 accelerator
  4. Total time: ~2.5 hours (annotation ~20 min + training ~2 hrs)
"""

# ============================================================
# Cell 1: Install dependencies
# ============================================================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "scipy"], check=True)

# ============================================================
# Cell 2: Configuration
# ============================================================
import os

# Kaggle dataset mount points — adjust these to match your dataset names
FRAMES_DIR = next((os.path.join(r,d) for r,ds,_ in os.walk("/kaggle/input") for d in ds if d=="input" and any("2023" in x for x in os.listdir(os.path.join(r,d)) if os.path.isdir(os.path.join(r,d,x)))), None)
CCDETR_REPO = next((os.path.join(r,d) for r,ds,_ in os.walk("/kaggle/input") for d in ds if d=="CC-DETR"), None)
WORK_DIR = "/kaggle/working"

ANNOTATION_DIR = os.path.join(WORK_DIR, "annotations")
DATASET_DIR = os.path.join(WORK_DIR, "ccdetr_dataset")
OUTPUT_DIR = os.path.join(WORK_DIR, "ckpts")

SAMPLE_PER_FOLDER = 25  # 25 frames per date = 100 total
CONF_THRESHOLD = 0.03
SEED = 42

os.makedirs(ANNOTATION_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "labels"), exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Cell 3: Annotation — Multi-scale tiled YOLO on T4 GPU
# ============================================================
import cv2
import json
import random
import numpy as np
import time
from pathlib import Path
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
    add_dets(model(img, conf=conf, classes=[0], verbose=False, device="cpu"), 0, 0, 1.0)

    # Pass 2: 640x480 tiles
    for tx, ty, tile in tile_image(img, 640, 480, 0.25):
        add_dets(model(tile, conf=conf, classes=[0], verbose=False, device="cpu"), tx, ty, 1.0)

    # Pass 3: 320x240 tiles
    for tx, ty, tile in tile_image(img, 320, 240, 0.25):
        add_dets(model(tile, conf=conf, classes=[0], verbose=False, device="cpu"), tx, ty, 1.0)

    # Pass 4: 2x upscale top 40%
    top_h = int(h * 0.4)
    upscaled = cv2.resize(img[0:top_h, :], (w * 2, top_h * 2), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled, 640, 480, 0.3):
        results = model(tile, conf=conf, classes=[0], verbose=False, device="cpu")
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

    # Pass 5: 3x upscale top 20%
    vtop_h = int(h * 0.2)
    upscaled3 = cv2.resize(img[0:vtop_h, :], (w * 3, vtop_h * 3), interpolation=cv2.INTER_CUBIC)
    for tx, ty, tile in tile_image(upscaled3, 640, 480, 0.3):
        results = model(tile, conf=conf, classes=[0], verbose=False, device="cpu")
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

# Run annotation
print("=" * 60)
print("PHASE 1: Generating ground-truth annotations on GPU")
print("=" * 60)

model = YOLO("yolo11x.pt")

date_folders = sorted([d for d in os.listdir(FRAMES_DIR)
                       if os.path.isdir(os.path.join(FRAMES_DIR, d))])
print(f"Found {len(date_folders)} date folders: {date_folders}")

all_annotations = {}
total_start = time.time()

for folder_name in date_folders:
    folder_path = os.path.join(FRAMES_DIR, folder_name)
    frames = sorted([f for f in os.listdir(folder_path) if f.endswith('.jpg')])

    random.seed(SEED)
    if SAMPLE_PER_FOLDER > 0 and len(frames) > SAMPLE_PER_FOLDER:
        frames = sorted(random.sample(frames, SAMPLE_PER_FOLDER))

    print(f"\n--- {folder_name}: {len(frames)} frames ---")

    ann_dir = os.path.join(ANNOTATION_DIR, folder_name)
    os.makedirs(ann_dir, exist_ok=True)

    for i, fname in enumerate(frames):
        img_path = os.path.join(folder_path, fname)
        dets, img = detect_frame(model, img_path, conf=CONF_THRESHOLD)
        count = len(dets)

        stem = os.path.splitext(fname)[0]
        ann = {
            'image': fname,
            'folder': folder_name,
            'width': 1280, 'height': 960,
            'count': count,
            'points': [{'x': d['head_x'], 'y': d['head_y'],
                        'conf': d['conf'],
                        'bbox': [d['x1'], d['y1'], d['x2'], d['y2']]}
                       for d in dets],
        }
        with open(os.path.join(ann_dir, stem + '.json'), 'w') as f:
            json.dump(ann, f)

        # Save overlay image for visual verification
        overlay = img.copy()
        for d in dets:
            hx, hy = int(d['head_x']), int(d['head_y'])
            cv2.circle(overlay, (hx, hy), 4, (0, 255, 0), -1)
            cv2.rectangle(overlay, (int(d['x1']), int(d['y1'])), (int(d['x2']), int(d['y2'])), (0, 255, 0), 1)
        cv2.putText(overlay, f"Count: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        overlay_dir = os.path.join(ANNOTATION_DIR, folder_name, "overlay")
        os.makedirs(overlay_dir, exist_ok=True)
        cv2.imwrite(os.path.join(overlay_dir, fname), overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])

        all_annotations[f"{folder_name}/{fname}"] = ann

        if (i + 1) % 10 == 0 or i == 0 or i == len(frames) - 1:
            elapsed = time.time() - total_start
            print(f"  [{i+1}/{len(frames)}] {fname}: {count} people  ({elapsed:.0f}s elapsed)")

ann_time = time.time() - total_start
total_frames = len(all_annotations)
counts = [a['count'] for a in all_annotations.values()]
print(f"\nAnnotation complete: {total_frames} frames in {ann_time:.0f}s")
print(f"Avg count: {np.mean(counts):.1f}, Min: {min(counts)}, Max: {max(counts)}")

# Zip all annotations + overlays for download
import zipfile
zip_path = os.path.join(WORK_DIR, "ground_truth_annotations.zip")
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(ANNOTATION_DIR):
        for fname_z in files:
            full = os.path.join(root, fname_z)
            arcname = os.path.relpath(full, WORK_DIR)
            zf.write(full, arcname)
zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
print(f"\nGround truth saved: {zip_path} ({zip_size_mb:.1f} MB)")
print("Download this ZIP from Kaggle Output to get all annotations + overlay images!")

# Per-folder summary
for fn in date_folders:
    fc = [a['count'] for k, a in all_annotations.items() if a['folder'] == fn]
    if fc:
        print(f"  {fn}: {len(fc)} frames, avg {np.mean(fc):.1f} people (range {min(fc)}-{max(fc)})")

# ============================================================
# Cell 4: Convert annotations to CC-DETR format
# ============================================================
import shutil

print("\n" + "=" * 60)
print("PHASE 2: Converting to CC-DETR dataset format")
print("=" * 60)

all_entries = []
for key, ann in sorted(all_annotations.items()):
    folder_name = ann['folder']
    fname = ann['image']
    stem = os.path.splitext(fname)[0]

    src_img = os.path.join(FRAMES_DIR, folder_name, fname)
    dst_img = os.path.join(DATASET_DIR, "images", f"{folder_name}_{fname}")
    shutil.copy2(src_img, dst_img)

    label_name = f"{folder_name}_{stem}.txt"
    label_path = os.path.join(DATASET_DIR, "labels", label_name)
    with open(label_path, 'w') as f:
        for pt in ann['points']:
            f.write(f"{pt['x']:.1f} {pt['y']:.1f}\n")

    all_entries.append((
        os.path.join("images", f"{folder_name}_{fname}"),
        os.path.join("labels", label_name)
    ))

random.seed(SEED)
random.shuffle(all_entries)
split = int(0.8 * len(all_entries))
train_entries = all_entries[:split]
valid_entries = all_entries[split:]

with open(os.path.join(DATASET_DIR, "train.list"), 'w') as f:
    for img, lbl in train_entries:
        f.write(f"{img} {lbl}\n")

with open(os.path.join(DATASET_DIR, "valid.list"), 'w') as f:
    for img, lbl in valid_entries:
        f.write(f"{img} {lbl}\n")

print(f"Train: {len(train_entries)} images, Valid: {len(valid_entries)} images")
print(f"Dataset at: {DATASET_DIR}")

# ============================================================
# Cell 5: Setup CC-DETR for training
# ============================================================
import torch

WORK_REPO = os.path.join(WORK_DIR, "CC-DETR")
if not os.path.exists(WORK_REPO):
    shutil.copytree(CCDETR_REPO, WORK_REPO)

sys.path.insert(0, WORK_REPO)

_orig_load = torch.load
def _patched_load(p, *a, **kw):
    if isinstance(p, str) and p.endswith("alt_gvt_large.pth"):
        if not os.path.exists(p):
            return {}
    return _orig_load(p, *a, **kw)
torch.load = _patched_load

from Networks import ALTGVT1
torch.load = _orig_load

# Patch train_net.py to use ALTGVT1 instead of ALTGVT
_tn_path = os.path.join(WORK_REPO, "train_net.py")
with open(_tn_path) as _f:
    _tn_src = _f.read()
_tn_src = _tn_src.replace("from Networks import ALTGVT\n", "from Networks import ALTGVT1 as ALTGVT\n")
_tn_src = _tn_src.replace("from Networks import ALTGVT,", "from Networks import ALTGVT1 as ALTGVT,")
with open(_tn_path, "w") as _f:
    _f.write(_tn_src)

# Patch any other files importing ALTGVT
for _root, _, _files in os.walk(WORK_REPO):
    for _fn in _files:
        if _fn.endswith(".py"):
            _fp = os.path.join(_root, _fn)
            try:
                with open(_fp) as _f:
                    _s = _f.read()
                _s2 = _s.replace("from Networks import ALTGVT\n", "from Networks import ALTGVT1 as ALTGVT\n")
                _s2 = _s2.replace("from Networks import ALTGVT,", "from Networks import ALTGVT1 as ALTGVT,")
                _s2 = _s2.replace("from .ALTGVT import", "from .ALTGVT1 import")
                if _s2 != _s:
                    with open(_fp, "w") as _f:
                        _f.write(_s2)
                    print(f"Patched: {_fp}")
            except Exception:
                pass

from train_net import Trainer

print(f"\nCUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")

# ============================================================
# Cell 6: Train CC-DETR from scratch
# ============================================================
print("\n" + "=" * 60)
print("PHASE 3: Training CC-DETR from scratch")
print("=" * 60)

class Args:
    pass

args = Args()
args.data_dir = DATASET_DIR
args.dataset = "custom"
args.lr = 1e-5
args.weight_decay = 1e-4
args.resume = ""  # NO pretrained — training from scratch
args.max_epoch = 300
args.val_epoch = 5
args.val_start = 0
args.batch_size = 4
args.device = "0"
args.num_workers = 2
args.crop_size = 256
args.wot = 0.1
args.wtv = 0.01
args.reg = 10.0
args.num_of_iter_in_ot = 100
args.norm_cood = 0
args.run_name = "rushikonda_scratch"
args.wandb = 0

print(f"Training from scratch (no pretrained checkpoint)")
print(f"LR: {args.lr}, Epochs: {args.max_epoch}, Batch: {args.batch_size}")
print(f"Train: {len(train_entries)}, Valid: {len(valid_entries)}")

trainer = Trainer(args)
trainer.setup()
trainer.train()

# ============================================================
# Cell 7: Save best checkpoint
# ============================================================
import glob

ckpt_files = glob.glob(os.path.join(OUTPUT_DIR, "**", "best_model_*.pth"), recursive=True)
if not ckpt_files:
    ckpt_files = glob.glob(os.path.join(WORK_DIR, "**", "best_model_*.pth"), recursive=True)

if ckpt_files:
    best = max(ckpt_files, key=os.path.getmtime)
    shutil.copy2(best, os.path.join(WORK_DIR, "cc_detr_rushikonda_best.pth"))
    print(f"\nBest checkpoint: {best}")
    print(f"Copied to: {os.path.join(WORK_DIR, 'cc_detr_rushikonda_best.pth')}")
    print("Download this file from Kaggle Output!")
else:
    print("No checkpoint found — check training logs above")

total_time = time.time() - total_start
print(f"\nTotal time: {total_time/3600:.1f} hours")
