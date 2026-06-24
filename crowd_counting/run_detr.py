"""
DETR person detection on the provided frame subfolders.

Model: facebook/detr-resnet-50 (COCO-pretrained, class 1 = "person" in DETR's mapping).
Output mirrors the YOLO run:
    output_detr/<folder>/annotated/<frame>.jpg
    output_detr/<folder>/counts.csv  (frame_number, wall_clock, person_count)

EXIF copying is skipped here — the YOLO run already populated frames_with_exif/.

Usage:
    python run_detr.py --input "input/03-03-2023-17-00 to 17-20" --out output_detr
"""

import argparse
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor

MODEL_ID = "facebook/detr-resnet-50"
EXTRACT_FPS = 2.0
SCORE_THRESHOLD = 0.7   # DETR default; raise for fewer false positives
PERSON_LABEL = "person"
JPEG_QUALITY = 95

FOLDER_RE = re.compile(
    r"(?P<dd>\d{2})-(?P<mm>\d{2})-(?P<yyyy>\d{4})-"
    r"(?P<h1>\d{2})-(?P<m1>\d{2})\s*to\s*\d{2}-\d{2}"
)


def parse_folder_start(name: str) -> datetime:
    m = FOLDER_RE.match(name)
    if not m:
        raise ValueError(f"Cannot parse folder name: {name!r}")
    return datetime(
        int(m["yyyy"]), int(m["mm"]), int(m["dd"]),
        int(m["h1"]), int(m["m1"]), 0,
    )


def annotate(frame, boxes, scores, count):
    for (x1, y1, x2, y2), sc in zip(boxes, scores):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 128, 0), 2)
        cv2.putText(frame, f"{sc:.2f}", (int(x1), max(int(y1) - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 128, 0), 1)
    cv2.rectangle(frame, (0, 0), (240, 38), (0, 0, 0), -1)
    cv2.putText(frame, f"Persons: {count}", (6, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 128, 0), 2)
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", action="append", required=True)
    p.add_argument("--out", default="output_detr")
    p.add_argument("--threshold", type=float, default=SCORE_THRESHOLD)
    p.add_argument("--device", default=None, help="cpu / mps / cuda (auto if blank)")
    args = p.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Loading DETR ({MODEL_ID}) on {device} ...")
    processor = DetrImageProcessor.from_pretrained(MODEL_ID)
    model = DetrForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    person_id = {v: k for k, v in model.config.id2label.items()}[PERSON_LABEL]
    print(f"  person class id = {person_id}")
    print(f"  score threshold = {args.threshold}")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for folder_path in args.input:
        folder = Path(folder_path)
        start_dt = parse_folder_start(folder.name)
        jpgs = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
        if not jpgs:
            print(f"  (no jpgs in {folder})")
            continue
        first_num = int(jpgs[0].stem)

        out_folder = out_root / folder.name
        ann_dir = out_folder / "annotated"
        ann_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_folder / "counts.csv"

        print(f"\n{'='*64}")
        print(f"Folder      : {folder.name}")
        print(f"Frames      : {len(jpgs)}")
        print(f"{'='*64}")

        with open(csv_path, "w", newline="") as csvf:
            writer = csv.writer(csvf)
            writer.writerow(["frame_number", "wall_clock", "person_count"])

            for i, src in enumerate(jpgs):
                num = int(src.stem)
                wall_clock = start_dt + timedelta(seconds=(num - first_num) / EXTRACT_FPS)
                wc_str = wall_clock.strftime("%Y-%m-%d %H:%M:%S")

                img = Image.open(src).convert("RGB")
                inputs = processor(images=img, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)

                target_sizes = torch.tensor([img.size[::-1]]).to(device)
                results = processor.post_process_object_detection(
                    outputs, target_sizes=target_sizes, threshold=args.threshold,
                )[0]
                mask = results["labels"] == person_id
                boxes = results["boxes"][mask].cpu().numpy()
                scores = results["scores"][mask].cpu().numpy()
                count = len(boxes)

                frame_bgr = cv2.imread(str(src))
                ann = annotate(frame_bgr, boxes, scores, count)
                cv2.imwrite(str(ann_dir / src.name), ann,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

                writer.writerow([num, wc_str, count])

                if i % 100 == 0:
                    print(f"  [{i:4d}]  {src.name}  {wc_str}  persons={count}")

        print(f"  CSV: {csv_path}")


if __name__ == "__main__":
    main()
