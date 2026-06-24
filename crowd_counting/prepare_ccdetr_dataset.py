"""
Convert ground_truth_v3 JSON annotations into CC-DETR custom dataset format.

Output structure:
    ccdetr_dataset/
        images/
            600013.jpg -> symlink or copy
        labels/
            600013.txt     (x y per line)
        train.list
        valid.list
"""

import json
import os
import random
import shutil
from pathlib import Path

SRC_IMG_BASE = Path("input")
ANN_BASE = Path("ground_truth_v3")
OUT = Path("ccdetr_dataset")
TRAIN_RATIO = 0.8
SEED = 42


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    all_pairs = []

    for date_dir in sorted(ANN_BASE.iterdir()):
        if not date_dir.is_dir():
            continue
        ann_dir = date_dir / "annotations"
        if not ann_dir.exists():
            continue

        img_dir = SRC_IMG_BASE / date_dir.name

        for ann_file in sorted(ann_dir.glob("*.json")):
            with open(ann_file) as f:
                ann = json.load(f)

            img_name = ann["image"]
            src_img = img_dir / img_name
            if not src_img.exists():
                print(f"  SKIP (no image): {src_img}")
                continue

            # Unique name with date prefix
            prefix = date_dir.name.replace(" ", "_")[:10]
            unique_name = f"{prefix}_{ann_file.stem}"

            # Copy image
            dst_img = OUT / "images" / f"{unique_name}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            # Write label (x y per line)
            dst_label = OUT / "labels" / f"{unique_name}.txt"
            with open(dst_label, "w") as f:
                for p in ann["points"]:
                    f.write(f"{p['x']:.1f} {p['y']:.1f}\n")

            all_pairs.append((f"images/{unique_name}.jpg", f"labels/{unique_name}.txt"))

    print(f"Total annotated frames: {len(all_pairs)}")

    # Split train/valid
    random.seed(SEED)
    random.shuffle(all_pairs)
    n_train = int(len(all_pairs) * TRAIN_RATIO)
    train_pairs = all_pairs[:n_train]
    valid_pairs = all_pairs[n_train:]

    with open(OUT / "train.list", "w") as f:
        for img, lbl in train_pairs:
            f.write(f"{img} {lbl}\n")

    with open(OUT / "valid.list", "w") as f:
        for img, lbl in valid_pairs:
            f.write(f"{img} {lbl}\n")

    print(f"Train: {len(train_pairs)}, Valid: {len(valid_pairs)}")
    print(f"Dataset ready at: {OUT}")


if __name__ == "__main__":
    main()
