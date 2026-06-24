"""
Convert an annotated-frames folder back into an MP4 video.

Reads all JPEGs from a folder (sorted alphabetically), writes them as a
video at a chosen playback fps. The source frames were sampled every ~2 s of
real time; the default 4 fps gives a 2x time-lapse feel (adjustable).

Usage:
    python src/frames_to_video.py --frames annotated_tiled/CLT202402020800_Camara3_0001
    python src/frames_to_video.py --frames annotated_detr/...  --fps 8 --out my.mp4
    python src/frames_to_video.py --frames frames/...          --fps 2
"""

import argparse
from pathlib import Path

import cv2

BASE = Path(__file__).parent.parent


def frames_to_video(frames_dir, out_path=None, fps=4):
    frames_dir = Path(frames_dir)
    jpgs = sorted(frames_dir.glob("*.jpg"))
    if not jpgs:
        raise FileNotFoundError(f"no .jpg files in {frames_dir}")

    if out_path is None:
        out_path = BASE / "videos_out" / (frames_dir.name + ".mp4")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    probe = cv2.imread(str(jpgs[0]))
    H, W = probe.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open — check codec/path")

    for jpg in jpgs:
        frame = cv2.imread(str(jpg))
        if frame is None:
            print(f"  warning: could not read {jpg.name}, skipping")
            continue
        if frame.shape[:2] != (H, W):
            frame = cv2.resize(frame, (W, H))
        writer.write(frame)

    writer.release()
    duration = len(jpgs) / fps
    print(f"wrote {len(jpgs)} frames @ {fps} fps  ->  {out_path}")
    print(f"video duration: {duration:.1f}s  ({duration/60:.1f} min)")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True,
                    help="folder containing sorted .jpg frames")
    ap.add_argument("--out", default=None,
                    help="output .mp4 path (default: videos_out/<folder>.mp4)")
    ap.add_argument("--fps", type=float, default=4,
                    help="playback fps (default 4 → 2x timelapse of 2s-sampled frames)")
    a = ap.parse_args()
    frames_to_video(a.frames, a.out, a.fps)
