"""
Manual dot-annotation tool for beach crowd counting ground truth.

Controls
--------
  Left-click          — place a head-dot on a person
  Right-click / Z     — undo last dot
  S / Space / Enter   — save current frame and advance to next
  B                   — go back one frame (re-edit previous)
  Q / Esc             — save current frame and quit
  R                   — reset all dots on current frame
  H                   — toggle dot visibility (just preview)
  +/-                 — zoom in / out (pan with middle-click or arrow keys)

Output
------
  annotations/<stem>.json   — {"image", "width", "height", "count", "points":[{x,y}]}
  ground_truth_counts.csv   — frame, count
  overlay/<stem>.jpg        — red-dot overlay for review

Usage
-----
  python annotate_manual.py --input "input/03-03-2023-17-00 to 17-20"
  python annotate_manual.py --input "input/03-03-2023-17-00 to 17-20" \\
        --out ground_truth_manual --sample 30
  # Resume: already-annotated frames are shown with their dots pre-loaded.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

WINDOW = "Beach Crowd — Manual Annotation"
DOT_RADIUS = 5
DOT_COLOR  = (0, 0, 255)   # red in BGR
LOAD_COLOR = (0, 140, 255)  # orange — pre-loaded dots from existing annotation


# ── state ─────────────────────────────────────────────────────────────────────

class State:
    def __init__(self):
        self.dots   = []   # list of (x, y) in original-image coords
        self.zoom   = 1.0
        self.pan_x  = 0    # top-left corner in image coords
        self.pan_y  = 0
        self.show   = True
        self.orig   = None  # original BGR image
        self.H = self.W = 0
        self._drag  = False
        self._drag_start = (0, 0)

    def load_image(self, path):
        self.orig = cv2.imread(str(path))
        if self.orig is None:
            raise FileNotFoundError(f"Cannot read {path}")
        self.H, self.W = self.orig.shape[:2]
        self.zoom = 1.0
        self.pan_x = self.pan_y = 0
        self.dots = []

    def load_existing(self, ann_path):
        """Pre-load dots from a previously-saved annotation."""
        if not ann_path.exists():
            return
        with open(ann_path) as f:
            ann = json.load(f)
        self.dots = [(int(p["x"]), int(p["y"])) for p in ann.get("points", [])]

    # img_to_screen: map original-image (x,y) → display pixel
    def i2s(self, ix, iy):
        sx = int((ix - self.pan_x) * self.zoom)
        sy = int((iy - self.pan_y) * self.zoom)
        return sx, sy

    # screen_to_img: map display pixel → original-image (x,y)
    def s2i(self, sx, sy):
        ix = sx / self.zoom + self.pan_x
        iy = sy / self.zoom + self.pan_y
        return int(round(ix)), int(round(iy))

    def render(self):
        h = int(self.H * self.zoom)
        w = int(self.W * self.zoom)
        disp = cv2.resize(self.orig, (w, h), interpolation=cv2.INTER_LINEAR)
        # overlay dots
        if self.show:
            for ix, iy in self.dots:
                sx, sy = self.i2s(ix, iy)
                if 0 <= sx < w and 0 <= sy < h:
                    cv2.circle(disp, (sx, sy),
                               max(3, int(DOT_RADIUS * self.zoom)),
                               DOT_COLOR, -1)
        # HUD
        n = len(self.dots)
        banner = f"  Count: {n}   zoom: {self.zoom:.1f}x"
        cv2.rectangle(disp, (0, 0), (len(banner) * 12, 36), (0, 0, 0), -1)
        cv2.putText(disp, banner, (6, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        help_txt = "LClick=add  RClick/Z=undo  S=save/next  B=back  R=reset  H=hide  Q=quit"
        cv2.rectangle(disp, (0, h - 28), (w, h), (0, 0, 0), -1)
        cv2.putText(disp, help_txt, (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return disp


# ── callbacks ─────────────────────────────────────────────────────────────────

def make_mouse_cb(state: State):
    def cb(event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            ix, iy = state.s2i(x, y)
            if 0 <= ix < state.W and 0 <= iy < state.H:
                state.dots.append((ix, iy))
                cv2.imshow(WINDOW, state.render())
        elif event == cv2.EVENT_RBUTTONDOWN:
            if state.dots:
                state.dots.pop()
                cv2.imshow(WINDOW, state.render())
        elif event == cv2.EVENT_MBUTTONDOWN:
            state._drag = True
            state._drag_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state._drag:
            dx = (x - state._drag_start[0]) / state.zoom
            dy = (y - state._drag_start[1]) / state.zoom
            state.pan_x = max(0, state.pan_x - dx)
            state.pan_y = max(0, state.pan_y - dy)
            state._drag_start = (x, y)
            cv2.imshow(WINDOW, state.render())
        elif event in (cv2.EVENT_MBUTTONUP,):
            state._drag = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            # scroll wheel zoom (positive = up = zoom in)
            factor = 1.15 if flags > 0 else (1 / 1.15)
            # zoom around mouse position
            ix, iy = state.s2i(x, y)
            state.zoom = max(0.2, min(8.0, state.zoom * factor))
            # adjust pan so the point under cursor stays fixed
            state.pan_x = ix - x / state.zoom
            state.pan_y = iy - y / state.zoom
            cv2.imshow(WINDOW, state.render())
    return cb


# ── save ──────────────────────────────────────────────────────────────────────

def save_annotation(img_path, state, ann_dir, overlay_dir):
    ann = {
        "image":  img_path.name,
        "width":  state.W,
        "height": state.H,
        "count":  len(state.dots),
        "points": [{"x": float(x), "y": float(y)} for x, y in state.dots],
    }
    with open(ann_dir / (img_path.stem + ".json"), "w") as f:
        json.dump(ann, f, indent=2)

    # overlay: draw red dots on original
    vis = state.orig.copy()
    for (ix, iy) in state.dots:
        cv2.circle(vis, (ix, iy), DOT_RADIUS + 1, (0, 0, 220), -1)
    cv2.putText(vis, f"Count: {len(state.dots)}", (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
    cv2.imwrite(str(overlay_dir / img_path.name), vis,
                [cv2.IMWRITE_JPEG_QUALITY, 92])


# ── main loop ─────────────────────────────────────────────────────────────────

def run(input_dir, out_dir, sample=0, seed=42):
    input_dir = Path(input_dir)
    out_dir   = Path(out_dir) / input_dir.name
    ann_dir     = out_dir / "annotations"
    overlay_dir = out_dir / "overlay"
    ann_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(input_dir.glob("*.jpg"))
    if sample > 0:
        random.seed(seed)
        frames = sorted(random.sample(frames, min(sample, len(frames))))

    if not frames:
        print("No .jpg files found in", input_dir)
        return

    print(f"{len(frames)} frames to annotate in {input_dir.name}")
    print("  Already annotated frames will be pre-loaded for review/correction.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 800)

    state = State()
    cv2.setMouseCallback(WINDOW, make_mouse_cb(state))

    summary = {}   # frame_name → count  (for final CSV)
    # pre-load already-existing annotations into summary
    for jp in frames:
        ap = ann_dir / (jp.stem + ".json")
        if ap.exists():
            with open(ap) as f:
                d = json.load(f)
            summary[jp.name] = d["count"]

    i = 0
    while 0 <= i < len(frames):
        fp = frames[i]
        print(f"\n[{i+1}/{len(frames)}] {fp.name}")
        state.load_image(fp)
        state.load_existing(ann_dir / (fp.stem + ".json"))
        cv2.setWindowTitle(WINDOW,
            f"[{i+1}/{len(frames)}] {fp.name}  —  Beach Crowd Annotation")
        cv2.imshow(WINDOW, state.render())

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key in (ord("q"), 27):   # Q / Esc → save + quit
                save_annotation(fp, state, ann_dir, overlay_dir)
                summary[fp.name] = len(state.dots)
                print(f"  saved {len(state.dots)} dots. Quitting.")
                i = len(frames)         # exit outer loop
                break

            elif key in (ord("s"), ord(" "), 13):   # S / Space / Enter → next
                save_annotation(fp, state, ann_dir, overlay_dir)
                summary[fp.name] = len(state.dots)
                print(f"  saved {len(state.dots)} dots")
                i += 1
                break

            elif key == ord("b"):       # B → back
                save_annotation(fp, state, ann_dir, overlay_dir)
                summary[fp.name] = len(state.dots)
                i = max(0, i - 1)
                break

            elif key == ord("z"):       # Z → undo
                if state.dots:
                    state.dots.pop()
                cv2.imshow(WINDOW, state.render())

            elif key == ord("r"):       # R → reset
                state.dots.clear()
                cv2.imshow(WINDOW, state.render())

            elif key == ord("h"):       # H → toggle visibility
                state.show = not state.show
                cv2.imshow(WINDOW, state.render())

            elif key == ord("+") or key == ord("="):
                state.zoom = min(8.0, state.zoom * 1.2)
                cv2.imshow(WINDOW, state.render())

            elif key == ord("-"):
                state.zoom = max(0.2, state.zoom / 1.2)
                cv2.imshow(WINDOW, state.render())

            elif key == 81:   # left arrow → scroll left
                state.pan_x = max(0, state.pan_x - 50 / state.zoom)
                cv2.imshow(WINDOW, state.render())
            elif key == 83:   # right arrow
                state.pan_x = min(state.W, state.pan_x + 50 / state.zoom)
                cv2.imshow(WINDOW, state.render())
            elif key == 82:   # up arrow
                state.pan_y = max(0, state.pan_y - 50 / state.zoom)
                cv2.imshow(WINDOW, state.render())
            elif key == 84:   # down arrow
                state.pan_y = min(state.H, state.pan_y + 50 / state.zoom)
                cv2.imshow(WINDOW, state.render())

    cv2.destroyAllWindows()

    # write CSV (all frames seen so far)
    csv_path = out_dir / "ground_truth_counts.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "count"])
        w.writeheader()
        for name in sorted(summary):
            w.writerow({"frame": name, "count": summary[name]})

    counts = list(summary.values())
    print(f"\nDone. {len(counts)} frames annotated.")
    if counts:
        print(f"  mean: {sum(counts)/len(counts):.1f}  "
              f"min: {min(counts)}  max: {max(counts)}")
    print(f"  CSV  → {csv_path}")
    print(f"  JSON → {ann_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="folder of JPEGs to annotate")
    ap.add_argument("--out", default="ground_truth_manual",
                    help="output root (default: ground_truth_manual/<folder>)")
    ap.add_argument("--sample", type=int, default=0,
                    help="annotate a random subset of N frames (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    run(a.input, a.out, a.sample, a.seed)
