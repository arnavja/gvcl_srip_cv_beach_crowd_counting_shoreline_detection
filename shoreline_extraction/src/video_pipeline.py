"""
Process a beach monitoring video frame-by-frame to track shoreline over time.

Pipeline per frame:
  1. Approximate NDWI from RGB (Modified NDWI: Green-Red / Green+Red)
  2. Otsu threshold + morphological cleanup
  3. Shoreline contour extraction
  4. Beach width at transects
  5. Annotated output video + per-frame width CSV

Usage:
    python src/video_pipeline.py --video data/beach.mp4
    python src/video_pipeline.py --video data/beach.mp4 --every 10  # every 10th frame
"""

import argparse
import csv
import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from shoreline_extract import (
    ndwi_from_rgb, otsu_threshold, clean_mask,
    extract_shoreline_contour, estimate_beach_width,
)

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"


def annotate_frame(frame_bgr, mask, contour, widths, frame_no, mean_width):
    """Draw shoreline contour and width info onto a BGR frame."""
    out = frame_bgr.copy()
    if contour is not None:
        cv2.drawContours(out, [contour], -1, (0, 50, 255), 2)
    # Draw transect lines
    for x, _ in widths:
        cv2.line(out, (x, 0), (x, out.shape[0]), (0, 220, 220), 1)
    cv2.putText(out, f"Frame {frame_no}  Beach width: {mean_width:.0f}px",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def process_video(video_path, every_n=5, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {total} frames @ {fps:.1f} fps  ({w}x{h})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem    = Path(video_path).stem
    out_vid = str(OUTPUT_DIR / f"{stem}_annotated.mp4")
    writer  = cv2.VideoWriter(out_vid, cv2.VideoWriter_fourcc(*"mp4v"),
                               fps / every_n, (w, h))

    csv_path  = OUTPUT_DIR / f"{stem}_widths.csv"
    frame_no  = 0
    processed = 0
    records   = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames and processed >= max_frames:
            break

        if frame_no % every_n == 0:
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ndwi   = ndwi_from_rgb(rgb)
            mask   = clean_mask(otsu_threshold(ndwi))
            contour = extract_shoreline_contour(mask)
            widths  = estimate_beach_width(mask)
            mean_w  = float(np.mean([w_ for _, w_ in widths])) if widths else 0.0

            annotated = annotate_frame(frame, mask, contour, widths, frame_no, mean_w)
            writer.write(annotated)

            timestamp = frame_no / fps
            records.append({"frame": frame_no, "time_s": round(timestamp, 2),
                             "mean_beach_width_px": round(mean_w, 1)})
            processed += 1

            if processed % 20 == 0:
                print(f"  Processed {processed} frames (frame {frame_no}/{total})")

        frame_no += 1

    cap.release()
    writer.release()

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=["frame", "time_s", "mean_beach_width_px"])
        writer_csv.writeheader()
        writer_csv.writerows(records)

    print(f"  Annotated video → {out_vid}")
    print(f"  Width CSV       → {csv_path}")
    return records


def plot_width_over_time(records, stem):
    times  = [r["time_s"] for r in records]
    widths = [r["mean_beach_width_px"] for r in records]
    slope  = float(np.polyfit(times, widths, 1)[0]) if len(records) > 1 else 0.0

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(times, widths, linewidth=1, color="steelblue", alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean beach width (px)")
    ax.set_title(f"Beach width over video — {stem}\nSlope: {slope:+.3f} px/s")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = OUTPUT_DIR / f"{stem}_width_timeseries.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Width timeseries → {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to beach monitoring video")
    parser.add_argument("--every", type=int, default=5, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    records = process_video(args.video, every_n=args.every, max_frames=args.max_frames)
    stem    = Path(args.video).stem
    plot_width_over_time(records, stem)
    print("Done.")


if __name__ == "__main__":
    main()
