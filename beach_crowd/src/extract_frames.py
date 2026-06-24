"""
Task 1+2: Separate frames from beach monitoring video and attach timestamps.

- Samples frames from the video at a chosen interval (default: every 2 s).
- Timestamp logic: the camera burns a clock into the frame (top-right) and the
  filename encodes the nominal start (CLT202402020800 = 2024-02-02 08:00).
  Frame 0's burned-in clock reads 2024-02-02 07:58:46, and the stream is a
  constant 50 fps, so:  t(frame N) = t0 + N / fps.
- Each saved JPEG gets the timestamp embedded in EXIF (DateTimeOriginal) and a
  row in frames_index.csv (frame_no, time, filename).

Usage:
    python src/extract_frames.py --video videos/CLT202402020800_Camara3_0001.avi
    python src/extract_frames.py --video ... --every-sec 1 --max-frames 100
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from PIL import Image
import piexif

BASE = Path(__file__).parent.parent

# Burned-in clock at frame 0 (verified visually / via OCR spot-check)
DEFAULT_T0 = "2024-02-02 07:58:46"

# Wall-clock capture rate. The AVI container plays at 50 fps, but the camera
# only captures 4 frames per real second (verified against the burned-in
# clock at frames 0 / 2500 / 4500: 2500 frames == 625 s elapsed).
CAPTURE_FPS = 4.0


def extract(video_path, t0_str=DEFAULT_T0, every_sec=2.0, max_frames=None,
            out_dir=None):
    video_path = Path(video_path)
    out_dir = Path(out_dir) if out_dir else BASE / "frames" / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = CAPTURE_FPS  # wall-clock rate, NOT the container's 50 fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(every_sec * fps)))
    t0 = datetime.strptime(t0_str, "%Y-%m-%d %H:%M:%S")
    print(f"{video_path.name}: {fps:.0f} fps, {total} frames; sampling every "
          f"{step} frames ({every_sec}s)")

    index_path = out_dir / "frames_index.csv"
    rows, saved, frame_no = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break  # stop at first unreadable frame (truncated file)
        if frame_no % step == 0:
            ts = t0 + timedelta(seconds=frame_no / fps)
            ts_exif = ts.strftime("%Y:%m:%d %H:%M:%S")
            name = f"{video_path.stem}_f{frame_no:06d}.jpg"
            fpath = out_dir / name

            # save via PIL with EXIF timestamp embedded
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            exif = piexif.dump({"Exif": {
                piexif.ExifIFD.DateTimeOriginal: ts_exif,
                piexif.ExifIFD.DateTimeDigitized: ts_exif,
            }})
            Image.fromarray(rgb).save(fpath, quality=92, exif=exif)

            rows.append({"frame_no": frame_no,
                         "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                         "file": name})
            saved += 1
            if max_frames and saved >= max_frames:
                break
        frame_no += 1
    cap.release()

    with open(index_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame_no", "timestamp", "file"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {saved} frames -> {out_dir}")
    print(f"index -> {index_path}")
    return out_dir, index_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t0", default=DEFAULT_T0, help="burned-in clock at frame 0")
    ap.add_argument("--every-sec", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    extract(a.video, a.t0, a.every_sec, a.max_frames, a.out)
