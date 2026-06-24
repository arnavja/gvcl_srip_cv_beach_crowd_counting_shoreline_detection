"""
Local CC-DETR inference using the Kaggle-trained checkpoint (epoch 45, MAE 108.72).

Mirrors the sliding-window inference pattern in CC-DETR's train_net.val_epoch:
each frame is broken into 256x256 patches, the model predicts a density map per
patch, patches are stitched back together, density is summed = person count.

Usage:
    source .venv_yolov12/bin/activate
    python run_ccdetr_local.py --input "input/<folder>" [...] --out output_ccdetr
"""

import argparse
import csv
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Patch the hardcoded backbone path before importing CC-DETR Networks
HERE = Path(__file__).parent
REPO = HERE / "external" / "CC-DETR"
# Override the hardcoded path in ALTGVT1.py at import time
import torch as _t
_orig_load = _t.load
def _patched_load(p, *a, **kw):
    if isinstance(p, str) and p.endswith("alt_gvt_large.pth"):
        # If the file doesn't exist we don't care for inference — load checkpoint covers it
        if not os.path.exists(p):
            class _Empty(dict):
                def items(self): return []
            return _Empty()
    return _orig_load(p, *a, **kw)
_t.load = _patched_load

sys.path.insert(0, str(REPO))
from Networks import ALTGVT1
_t.load = _orig_load     # restore

# Re-apply the pos_embed=64 patch in memory if model was trained with it
# (we modify the class definition after import to match the checkpoint)
import torch.nn as nn

EXTRACT_FPS = 2.0
CROP = 256
JPEG_QUALITY = 92
FOLDER_RE = re.compile(
    r"(?P<dd>\d{2})-(?P<mm>\d{2})-(?P<yyyy>\d{4})-"
    r"(?P<h1>\d{2})-(?P<m1>\d{2})\s*to\s*\d{2}-\d{2}"
)


def folder_start(name: str) -> datetime:
    m = FOLDER_RE.match(name)
    return datetime(
        int(m["yyyy"]), int(m["mm"]), int(m["dd"]),
        int(m["h1"]), int(m["m1"]), 0,
    )


def overlay_heatmap(bgr: np.ndarray, density: np.ndarray) -> np.ndarray:
    d = density - density.min()
    d = (d / (d.max() + 1e-8) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(d, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)


def build_model(device: torch.device, ckpt_path: Path):
    model = ALTGVT1.alt_gvt_large(pretrained=False)
    # Patch pos_embed to size 64 to match the trained checkpoint (crop 256)
    model.pos_embed = nn.Parameter(torch.zeros(1, 1, 64))
    model = model.to(device).eval()
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  loaded checkpoint  ·  missing keys: {len(missing)}  ·  unexpected: {len(unexpected)}")
    return model


NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def predict_count(model, device, pil_img):
    img = NORM(pil_img.convert("RGB")).unsqueeze(0).to(device)
    b, c, h, w = img.size()
    # Collect patches first, then run as a single batch through the model
    patches, coords = [], []
    for i in range(0, h, CROP):
        for j in range(0, w, CROP):
            gis, gie = max(min(h - CROP, i), 0), min(h, i + CROP)
            gjs, gje = max(min(w - CROP, j), 0), min(w, j + CROP)
            patch = img[:, :, gis:gie, gjs:gje]
            # Each patch is exactly CROP×CROP (the corners ensure this)
            patches.append(patch)
            coords.append((gis, gie, gjs, gje))
    batch = torch.cat(patches, dim=0)              # (Npatch, 3, CROP, CROP)
    mu_all, _ = model(batch)                       # (Npatch, 1, mu_h, mu_w)
    pred_map = torch.zeros((b, 1, h, w), device=device)
    weight = torch.zeros((b, 1, h, w), device=device)
    for k, (gis, gie, gjs, gje) in enumerate(coords):
        mu = F.interpolate(mu_all[k:k+1], size=(gie - gis, gje - gjs),
                           mode="bilinear", align_corners=True) / 64
        pred_map[:, :, gis:gie, gjs:gje] += mu
        weight[:, :, gis:gie, gjs:gje] += 1
    density = pred_map / weight.clamp(min=1)
    return float(density.sum().item()), density[0, 0].cpu().numpy()


def process_folder(folder: Path, out_root: Path, model, device):
    start_dt = folder_start(folder.name)
    jpgs = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if not jpgs:
        print(f"  (no jpgs in {folder})")
        return
    first = int(jpgs[0].stem)

    out_folder = out_root / folder.name
    ann_dir = out_folder / "density_overlay"
    ann_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_folder / "counts.csv"

    print(f"\n{'='*64}")
    print(f"Folder: {folder.name}  ·  {len(jpgs)} frames")
    print(f"{'='*64}")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_number", "wall_clock", "cc_detr_count"])
        for i, src in enumerate(jpgs):
            num = int(src.stem)
            wc = start_dt + timedelta(seconds=(num - first) / EXTRACT_FPS)
            count, density = predict_count(model, device, Image.open(src))
            bgr = cv2.imread(str(src))
            ovr = overlay_heatmap(bgr, density)
            cv2.rectangle(ovr, (0, 0), (300, 38), (0, 0, 0), -1)
            cv2.putText(ovr, f"CC-DETR: {count:.1f}", (6, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
            cv2.imwrite(str(ann_dir / src.name), ovr,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            w.writerow([num, wc.strftime("%Y-%m-%d %H:%M:%S"), f"{count:.2f}"])
            if i % 50 == 0:
                print(f"  [{i:4d}/{len(jpgs)}]  {src.name}  count={count:.1f}")
    print(f"  CSV: {csv_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", action="append", required=True)
    p.add_argument("--out", default="output_ccdetr")
    p.add_argument("--ckpt", default="cc_detr_sha_best.pth")
    args = p.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt}")
    model = build_model(device, Path(args.ckpt))

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for inp in args.input:
        process_folder(Path(inp), out_root, model, device)


if __name__ == "__main__":
    main()
