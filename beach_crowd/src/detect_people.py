"""
Task 3+4: Person detection on extracted frames -> per-frame count +
bounding-box annotated images.

- Runs YOLOv8 (pretrained COCO, class 0 = person) on every frame JPEG.
- People on a tower-view beach are small, so we run at high inference
  resolution (imgsz=1920) and a lowered confidence threshold.
- Outputs:
    annotated/<frame>.jpg      frame with green person boxes + count banner
    people_counts.csv          frame_no, timestamp, person_count
    counts_over_time.png       crowd count vs time plot

Usage:
    python src/detect_people.py --frames frames/CLT202402020800_Camara3_0001
    python src/detect_people.py --frames ... --model yolov8s.pt --conf 0.2
"""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

BASE = Path(__file__).parent.parent


def run(frames_dir, model_name="yolov8s.pt", conf=0.2, imgsz=1920):
    frames_dir = Path(frames_dir)
    out_dir = BASE / "annotated" / frames_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # read timestamp index written by extract_frames.py
    ts_by_file = {}
    idx = frames_dir / "frames_index.csv"
    if idx.exists():
        with open(idx) as f:
            for row in csv.DictReader(f):
                ts_by_file[row["file"]] = (row["frame_no"], row["timestamp"])

    model = YOLO(model_name)
    jpgs = sorted(frames_dir.glob("*.jpg"))
    print(f"{len(jpgs)} frames | model={model_name} imgsz={imgsz} conf={conf}")

    rows = []
    for i, jpg in enumerate(jpgs):
        res = model.predict(str(jpg), classes=[0], conf=conf, imgsz=imgsz,
                            verbose=False)[0]
        boxes = res.boxes
        n = len(boxes)
        img = cv2.imread(str(jpg))
        for b in boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        frame_no, ts = ts_by_file.get(jpg.name, (i, ""))
        banner = f"{ts}  |  persons: {n}"
        cv2.rectangle(img, (0, 0), (560, 36), (0, 0, 0), -1)
        cv2.putText(img, banner, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / jpg.name), img)
        rows.append({"frame_no": frame_no, "timestamp": ts, "person_count": n})
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(jpgs)} frames done")

    csv_path = out_dir / "people_counts.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_no", "timestamp", "person_count"])
        w.writeheader()
        w.writerows(rows)

    # count-over-time plot
    counts = [r["person_count"] for r in rows]
    times = [r["timestamp"][-8:] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(range(len(counts)), counts, color="seagreen", linewidth=1.2)
    tick = max(1, len(times) // 10)
    ax.set_xticks(range(0, len(times), tick))
    ax.set_xticklabels(times[::tick], rotation=45, fontsize=8)
    ax.set_ylabel("person count")
    ax.set_title(f"Beach crowd over time — {frames_dir.name}")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "counts_over_time.png", dpi=140)

    print(f"annotated -> {out_dir}")
    print(f"counts    -> {csv_path}")
    print(f"mean count: {sum(counts)/max(1,len(counts)):.1f}, "
          f"max: {max(counts) if counts else 0}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=1920)
    a = ap.parse_args()
    run(a.frames, a.model, a.conf, a.imgsz)
