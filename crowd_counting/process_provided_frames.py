"""
YOLO person detection on Dr. Ramesh's pre-extracted frame subfolders.

Folder layout:
    <root>/<DD-MM-YYYY-HH-MM to HH-MM>/<frame_number>.jpg
    e.g.  03-03-2023-17-00 to 17-20/600001.jpg

Pipeline:
  1. Use images as-is (no extraction; no EXIF write — folder name already
     encodes the start time, filename index gives the offset at 2 fps).
  2. YOLO person detection (class 0); draw bounding boxes + "Persons: N".
  3. Write CSV: frame_number, wall_clock, person_count.

Usage:
    python process_provided_frames.py --input "<subfolder>" [...] \
                                      --out output [--model yolov8x.pt]
"""

import argparse
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from ultralytics import YOLO

EXTRACT_FPS = 2.0          # 2 Hz, per Ramesh et al. 2026
JPEG_QUALITY = 95

FOLDER_RE = re.compile(
    r"(?P<dd>\d{2})-(?P<mm>\d{2})-(?P<yyyy>\d{4})-"
    r"(?P<h1>\d{2})-(?P<m1>\d{2})\s*to\s*(?P<h2>\d{2})-(?P<m2>\d{2})"
)


def parse_folder_start(folder_name: str) -> datetime:
    m = FOLDER_RE.match(folder_name)
    if not m:
        raise ValueError(f"Cannot parse start time from folder name: {folder_name!r}")
    return datetime(
        int(m["yyyy"]), int(m["mm"]), int(m["dd"]),
        int(m["h1"]), int(m["m1"]), 0,
    )


def annotate(frame, boxes, count: int):
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.rectangle(frame, (0, 0), (240, 38), (0, 0, 0), -1)
    cv2.putText(frame, f"Persons: {count}", (6, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
    return frame


def process_folder(folder: Path, out_root: Path, model: YOLO):
    start_dt = parse_folder_start(folder.name)
    jpgs = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if not jpgs:
        print(f"  (no jpgs in {folder})")
        return

    first_num = int(jpgs[0].stem)
    out_folder = out_root / folder.name
    ann_out = out_folder / "annotated"
    ann_out.mkdir(parents=True, exist_ok=True)
    csv_path = out_folder / "counts.csv"

    print(f"\n{'='*64}")
    print(f"Folder      : {folder.name}")
    print(f"Start time  : {start_dt}")
    print(f"Frames      : {len(jpgs)}  (number range {first_num} … {int(jpgs[-1].stem)})")
    print(f"Output      : {out_folder}")
    print(f"{'='*64}")

    with open(csv_path, "w", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["frame_number", "wall_clock", "person_count"])

        for i, src in enumerate(jpgs):
            num = int(src.stem)
            wall_clock = start_dt + timedelta(seconds=(num - first_num) / EXTRACT_FPS)
            wc_str = wall_clock.strftime("%Y-%m-%d %H:%M:%S")

            img = cv2.imread(str(src))
            det = model(img, classes=[0], verbose=False)[0]
            count = len(det.boxes)

            ann = annotate(img.copy(), det.boxes, count)
            cv2.imwrite(str(ann_out / src.name), ann,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

            writer.writerow([num, wc_str, count])

            if i % 100 == 0:
                print(f"  [{i:4d}]  {src.name}  {wc_str}  persons={count}")

    print(f"\n  Done. CSV: {csv_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", action="append", required=True,
                   help="Path to a frame subfolder (can be given multiple times)")
    p.add_argument("--out", default="output", help="Output root directory")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO weights (yolov8n/s/m/l/x.pt or yolo11n/s/m/l/x.pt)")
    args = p.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)

    for inp in args.input:
        folder = Path(inp)
        if not folder.is_dir():
            print(f"SKIP (not a directory): {folder}")
            continue
        process_folder(folder, out_root, model)


if __name__ == "__main__":
    main()
