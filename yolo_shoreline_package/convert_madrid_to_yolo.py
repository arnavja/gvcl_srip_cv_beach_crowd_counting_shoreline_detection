"""Convert MADRID coastline-line masks to YOLOv8-seg polygon labels.
Strategy: dilate the 1px coastline into a ~15px band, extract that band as
polygon(s) -> one class 'shoreline'. Uses a subset for a fast CPU proof-run.
"""
import os, cv2, numpy as np
from pathlib import Path
import random

SRC = Path('/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/datasets/MADRID')
OUT = Path('/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/yolo_madrid/data')
N_TRAIN, N_VAL = 80, 20          # small subset for CPU proof
DILATE = 15                       # band thickness in px
random.seed(0)

def mask_to_polys(mask_path, dilate=DILATE):
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    h, w = m.shape
    band = cv2.dilate((m > 127).astype(np.uint8)*255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    cnts, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 50:
            continue
        c = c.reshape(-1, 2).astype(float)
        c[:, 0] /= w; c[:, 1] /= h               # normalize 0-1
        polys.append(c.flatten().tolist())
    return polys

def build(split, names):
    (OUT/split/'images').mkdir(parents=True, exist_ok=True)
    (OUT/split/'labels').mkdir(parents=True, exist_ok=True)
    kept = 0
    for name in names:
        img = SRC/'Train'/'images'/name
        msk = SRC/'Train'/'masks'/(name+'_mask.png')
        if not msk.exists():
            continue
        polys = mask_to_polys(msk)
        if not polys:
            continue
        # symlink image, write label
        dst_img = OUT/split/'images'/name
        if not dst_img.exists():
            os.symlink(img, dst_img)
        with open(OUT/split/'labels'/(Path(name).stem+'.txt'), 'w') as f:
            for p in polys:
                f.write('0 ' + ' '.join(f'{x:.6f}' for x in p) + '\n')
        kept += 1
    return kept

all_imgs = sorted(os.listdir(SRC/'Train'/'images'))
random.shuffle(all_imgs)
tr = all_imgs[:N_TRAIN]; va = all_imgs[N_TRAIN:N_TRAIN+N_VAL]
kt = build('train', tr); kv = build('val', va)
print(f'train labels: {kt}, val labels: {kv}')

with open(OUT/'madrid.yaml','w') as f:
    f.write(f"path: {OUT}\ntrain: train/images\nval: val/images\nnames:\n  0: shoreline\n")
print('wrote', OUT/'madrid.yaml')
