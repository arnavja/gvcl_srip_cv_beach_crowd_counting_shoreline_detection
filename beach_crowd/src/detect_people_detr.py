"""
RT-DETR tiled person detection — used as a stronger detector for
pseudo-ground-truth generation.

RT-DETR (Real-Time DEtection TRansformer) is end-to-end (no NMS needed),
handles scale variation better than anchor-based YOLO, and gives higher
recall on small/far-away people — making it a better GT proxy.

Model is downloaded automatically by ultralytics on first run (~160 MB).

Usage:
    python src/detect_people_detr.py --frames frames/CLT202402020800_Camara3_0001
    python src/detect_people_detr.py --frames ... --band 0.30 0.85 --conf 0.25
    python src/detect_people_detr.py --frames ... --model rtdetr-x.pt  # larger
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import RTDETR

BASE = Path(__file__).parent.parent


def nms(boxes, scores, iou_thr=0.45):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def detect_tiled_detr(model, img, band=(0.30, 0.85), tile=640, overlap=0.25,
                      conf=0.25, upscale=2):
    """Tiled RT-DETR inference over the beach band.

    RT-DETR is resolution-sensitive — use tile=640 (its native training res).
    No built-in NMS is needed by RT-DETR itself, but cross-tile duplicates
    still need suppression after we merge all tiles.
    """
    H, W = img.shape[:2]
    y_top, y_bot = int(band[0] * H), int(band[1] * H)
    crop = img[y_top:y_bot]
    ch, cw = crop.shape[:2]

    stride = int(tile * (1 - overlap))
    all_boxes, all_scores = [], []

    for ty in range(0, max(1, ch - tile + stride), stride):
        for tx in range(0, max(1, cw - tile + stride), stride):
            y2t, x2t = min(ty + tile, ch), min(tx + tile, cw)
            patch = crop[ty:y2t, tx:x2t]
            if patch.shape[0] < 80 or patch.shape[1] < 80:
                continue
            if upscale > 1:
                patch = cv2.resize(patch, None, fx=upscale, fy=upscale,
                                   interpolation=cv2.INTER_CUBIC)
            res = model.predict(patch, classes=[0], conf=conf,
                                imgsz=tile * upscale, verbose=False)[0]
            for b in res.boxes:
                x1, y1, x2, y2 = [v / upscale for v in b.xyxy[0].tolist()]
                all_boxes.append([x1 + tx, y1 + ty + y_top,
                                  x2 + tx, y2 + ty + y_top])
                all_scores.append(float(b.conf))

    keep = nms(all_boxes, all_scores, 0.4)
    return [all_boxes[i] for i in keep], [all_scores[i] for i in keep], \
        (y_top, y_bot)


def run(frames_dir, model_name="rtdetr-l.pt", conf=0.25, band=(0.30, 0.85),
        tile=640, overlap=0.25, upscale=2):
    frames_dir = Path(frames_dir)
    out_dir = BASE / "annotated_detr" / frames_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_by_file = {}
    idx = frames_dir / "frames_index.csv"
    if idx.exists():
        with open(idx) as f:
            for row in csv.DictReader(f):
                ts_by_file[row["file"]] = (row["frame_no"], row["timestamp"])

    model = RTDETR(model_name)
    jpgs = sorted(frames_dir.glob("*.jpg"))
    print(f"{len(jpgs)} frames | RT-DETR tiled {tile}px overlap {overlap} "
          f"band {band} conf {conf}")

    rows = []
    for i, jpg in enumerate(jpgs):
        img = cv2.imread(str(jpg))
        boxes, scores, (yt, yb) = detect_tiled_detr(model, img, band, tile,
                                                     overlap, conf, upscale)
        n = len(boxes)
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)),
                          (255, 80, 0), 2)
        cv2.line(img, (0, yt), (img.shape[1], yt), (0, 200, 255), 1)
        cv2.line(img, (0, yb), (img.shape[1], yb), (0, 200, 255), 1)
        frame_no, ts = ts_by_file.get(jpg.name, (i, ""))
        banner = f"RT-DETR  {ts}  |  persons: {n}"
        cv2.rectangle(img, (0, 0), (660, 36), (0, 0, 0), -1)
        cv2.putText(img, banner, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / jpg.name), img)
        rows.append({"frame_no": frame_no, "timestamp": ts,
                     "person_count": n})
        print(f"  {jpg.name}: {n} persons")

    csv_path = out_dir / "people_counts.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_no", "timestamp",
                                          "person_count"])
        w.writeheader()
        w.writerows(rows)

    counts = [r["person_count"] for r in rows]
    times = [r["timestamp"][-8:] if r["timestamp"] else str(r["frame_no"])
             for r in rows]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(range(len(counts)), counts, "o-", color="darkorange", linewidth=1.2)
    tick = max(1, len(times) // 10)
    ax.set_xticks(range(0, len(times), tick))
    ax.set_xticklabels(times[::tick], rotation=45, fontsize=8)
    ax.set_ylabel("person count")
    ax.set_title(f"Beach crowd over time — {frames_dir.name} (RT-DETR)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "counts_over_time.png", dpi=140)

    print(f"annotated -> {out_dir}")
    print(f"mean: {sum(counts)/max(1,len(counts)):.1f}  "
          f"max: {max(counts) if counts else 0}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", default="rtdetr-l.pt",
                    help="rtdetr-l.pt (default) or rtdetr-x.pt (larger/slower)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--band", type=float, nargs=2, default=[0.30, 0.85])
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--upscale", type=int, default=2)
    ap.add_argument("--overlap", type=float, default=0.25)
    a = ap.parse_args()
    run(a.frames, a.model, a.conf, tuple(a.band), a.tile, a.overlap, a.upscale)
