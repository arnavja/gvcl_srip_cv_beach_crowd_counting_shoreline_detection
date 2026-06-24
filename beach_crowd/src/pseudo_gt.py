"""
Pseudo-ground-truth generator for beach crowd counting.

True manual GT (every person hand-dotted) is the gold standard but
infeasible at scale. This script builds the best automated proxy by:

  1. Running YOLOv8s (tiled, low-conf) — high recall, some FP
  2. Running RT-DETR-L (tiled, moderate conf) — transformer, fewer FP
  3. Merging detections with soft-NMS weighted by score
  4. GT count = number of surviving merged boxes (union of both detectors)

Why this is a reasonable GT proxy:
  - Two architecturally different detectors that disagree are likely FPs
  - Two detectors that agree on a box (IoU > threshold) are almost certainly TP
  - The consensus set is therefore closer to true positive people than
    either single detector alone

Output:
  gt/<video_name>/pseudo_gt.csv   — frame_no, timestamp, yolo_count,
                                    detr_count, consensus_count
  gt/<video_name>/<frame>.jpg     — annotated: green=YOLO-only,
                                    orange=DETR-only, blue=consensus

Usage:
    python src/pseudo_gt.py --frames frames/CLT202402020800_Camara3_0001
    python src/pseudo_gt.py --frames ... --iou-agree 0.35 --conf-yolo 0.10
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, RTDETR

BASE = Path(__file__).parent.parent


# ── NMS ───────────────────────────────────────────────────────────────────────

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
        inter = (np.clip(xx2 - xx1, 0, None) *
                 np.clip(yy2 - yy1, 0, None))
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


# ── tiled inference (shared logic) ───────────────────────────────────────────

def _tiled(model, img, band, tile, overlap, conf, upscale):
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
            if patch.shape[0] < 60 or patch.shape[1] < 60:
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
    return ([all_boxes[i] for i in keep],
            [all_scores[i] for i in keep],
            (y_top, y_bot))


# ── consensus matching ────────────────────────────────────────────────────────

def _iou_matrix(a, b):
    """Return IoU matrix [len(a) x len(b)]."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a); b = np.asarray(b)
    ax1, ay1, ax2, ay2 = a.T
    bx1, by1, bx2, by2 = b.T
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter + 1e-9
    return inter / union


def merge_detections(yolo_boxes, detr_boxes, iou_agree=0.30):
    """Split detections into consensus, yolo-only, detr-only.

    A consensus box = a YOLO box that has at least one DETR box
    overlapping it above iou_agree. Its final box is the average of the pair.
    """
    iou = _iou_matrix(yolo_boxes, detr_boxes)
    consensus_boxes, yolo_only, detr_only = [], [], []
    matched_detr = set()
    for yi, yb in enumerate(yolo_boxes):
        if iou.shape[1] == 0:
            yolo_only.append(yb)
            continue
        best_di = int(np.argmax(iou[yi]))
        if iou[yi, best_di] >= iou_agree:
            db = detr_boxes[best_di]
            avg = [(yb[k] + db[k]) / 2 for k in range(4)]
            consensus_boxes.append(avg)
            matched_detr.add(best_di)
        else:
            yolo_only.append(yb)
    for di, db in enumerate(detr_boxes):
        if di not in matched_detr:
            detr_only.append(db)
    return consensus_boxes, yolo_only, detr_only


# ── main ──────────────────────────────────────────────────────────────────────

def run(frames_dir, yolo_model="yolov8s.pt", detr_model="rtdetr-l.pt",
        conf_yolo=0.10, conf_detr=0.25, band=(0.30, 0.85),
        tile_yolo=320, tile_detr=640, overlap=0.25,
        upscale=2, iou_agree=0.30):

    frames_dir = Path(frames_dir)
    out_dir = BASE / "gt" / frames_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_by_file = {}
    idx = frames_dir / "frames_index.csv"
    if idx.exists():
        with open(idx) as f:
            for row in csv.DictReader(f):
                ts_by_file[row["file"]] = (row["frame_no"], row["timestamp"])

    print("Loading YOLOv8s …")
    yolo = YOLO(yolo_model)
    print("Loading RT-DETR-L …")
    detr = RTDETR(detr_model)

    jpgs = sorted(frames_dir.glob("*.jpg"))
    print(f"{len(jpgs)} frames | iou_agree={iou_agree}")

    rows = []
    for i, jpg in enumerate(jpgs):
        img = cv2.imread(str(jpg))

        yb, ys, (yt, ybot) = _tiled(yolo, img, band, tile_yolo,
                                     overlap, conf_yolo, upscale)
        db, ds, _ = _tiled(detr, img, band, tile_detr,
                            overlap, conf_detr, upscale)

        consensus, yolo_only, detr_only = merge_detections(yb, db, iou_agree)
        gt_count = len(consensus) + len(yolo_only) + len(detr_only)

        vis = img.copy()
        # consensus → blue
        for (x1, y1, x2, y2) in consensus:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                          (200, 0, 0), 2)
        # yolo-only → green
        for (x1, y1, x2, y2) in yolo_only:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 200, 0), 1)
        # detr-only → orange
        for (x1, y1, x2, y2) in detr_only:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 120, 255), 1)

        cv2.line(vis, (0, yt), (vis.shape[1], yt), (0, 200, 255), 1)
        cv2.line(vis, (0, ybot), (vis.shape[1], ybot), (0, 200, 255), 1)
        frame_no, ts = ts_by_file.get(jpg.name, (i, ""))
        banner = (f"GT  {ts}  |  "
                  f"consensus={len(consensus)}  "
                  f"yolo-only={len(yolo_only)}  "
                  f"detr-only={len(detr_only)}  "
                  f"total={gt_count}")
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(vis, banner, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / jpg.name), vis)

        rows.append({
            "frame_no": frame_no,
            "timestamp": ts,
            "yolo_count": len(yb),
            "detr_count": len(db),
            "consensus_count": len(consensus),
            "yolo_only": len(yolo_only),
            "detr_only": len(detr_only),
            "pseudo_gt_count": gt_count,
        })
        print(f"  {jpg.name}: YOLO={len(yb)} DETR={len(db)} "
              f"consensus={len(consensus)} GT={gt_count}")

    csv_path = out_dir / "pseudo_gt.csv"
    fields = ["frame_no", "timestamp", "yolo_count", "detr_count",
              "consensus_count", "yolo_only", "detr_only", "pseudo_gt_count"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # comparison plot
    counts_y = [r["yolo_count"] for r in rows]
    counts_d = [r["detr_count"] for r in rows]
    counts_gt = [r["pseudo_gt_count"] for r in rows]
    times = [r["timestamp"][-8:] if r["timestamp"] else str(r["frame_no"])
             for r in rows]
    fig, ax = plt.subplots(figsize=(13, 4))
    xs = range(len(rows))
    ax.plot(xs, counts_y, "o-", color="seagreen", linewidth=1, label="YOLOv8s")
    ax.plot(xs, counts_d, "s-", color="darkorange", linewidth=1, label="RT-DETR")
    ax.plot(xs, counts_gt, "^-", color="royalblue", linewidth=1.4,
            label="Pseudo-GT (union)")
    tick = max(1, len(times) // 10)
    ax.set_xticks(range(0, len(times), tick))
    ax.set_xticklabels(times[::tick], rotation=45, fontsize=8)
    ax.set_ylabel("person count")
    ax.set_title(f"YOLO vs RT-DETR vs Pseudo-GT — {frames_dir.name}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=140)
    print(f"GT frames -> {out_dir}")
    print(f"CSV  -> {csv_path}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--yolo-model", default="yolov8s.pt")
    ap.add_argument("--detr-model", default="rtdetr-l.pt")
    ap.add_argument("--conf-yolo", type=float, default=0.10)
    ap.add_argument("--conf-detr", type=float, default=0.25)
    ap.add_argument("--band", type=float, nargs=2, default=[0.30, 0.85])
    ap.add_argument("--tile-yolo", type=int, default=320)
    ap.add_argument("--tile-detr", type=int, default=640)
    ap.add_argument("--upscale", type=int, default=2)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--iou-agree", type=float, default=0.30,
                    help="IoU threshold for YOLO+DETR box to be called consensus")
    a = ap.parse_args()
    run(a.frames, a.yolo_model, a.detr_model, a.conf_yolo, a.conf_detr,
        tuple(a.band), a.tile_yolo, a.tile_detr, a.overlap,
        a.upscale, a.iou_agree)
