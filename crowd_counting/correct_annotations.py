"""
Interactive annotation correction GUI.

Usage:
    source .venv_yolov12/bin/activate
    python correct_annotations.py --dir ground_truth_v2/<date_folder>

Controls:
    Left-click:  Add a person (green dot)
    Right-click: Remove nearest person (within 20px)
    'n':         Next frame
    'p':         Previous frame
    's':         Save current annotations
    'q':         Save and quit
    'z':         Undo last action
    '+'/'-':     Zoom in/out
    Arrow keys:  Pan when zoomed
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


class AnnotationCorrector:
    def __init__(self, ann_dir, img_dir):
        self.ann_dir = Path(ann_dir) / 'annotations'
        self.overlay_dir = Path(ann_dir) / 'overlay'
        self.img_dir = Path(img_dir)

        self.ann_files = sorted(self.ann_dir.glob('*.json'))
        if not self.ann_files:
            print(f"No annotation files in {self.ann_dir}")
            sys.exit(1)

        self.idx = 0
        self.zoom = 1.0
        self.pan_x, self.pan_y = 0, 0
        self.undo_stack = []
        self.load_frame()

    def load_frame(self):
        with open(self.ann_files[self.idx]) as f:
            self.ann = json.load(f)
        img_name = self.ann['image']
        # Find the image in any subfolder of img_dir
        img_path = None
        for p in self.img_dir.rglob(img_name):
            img_path = p
            break
        if img_path is None:
            print(f"Image not found: {img_name}")
            self.img = np.zeros((960, 1280, 3), dtype=np.uint8)
        else:
            self.img = cv2.imread(str(img_path))
        self.undo_stack = []
        self.redraw()

    def redraw(self):
        display = self.img.copy()
        for i, p in enumerate(self.ann['points']):
            x, y = int(p['x']), int(p['y'])
            is_manual = p['conf'] == 0.0
            color = (0, 0, 255) if is_manual else (0, 255, 0)
            cv2.circle(display, (x, y), 5, color, -1)
            cv2.circle(display, (x, y), 5, (255, 255, 255), 1)

        count = len(self.ann['points'])
        fname = self.ann['image']
        cv2.putText(display, f"[{self.idx+1}/{len(self.ann_files)}] {fname}  Count: {count}",
                     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(display, "L-click:add  R-click:remove  n/p:next/prev  s:save  q:quit  z:undo",
                     (10, 950), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if self.zoom > 1.0:
            h, w = display.shape[:2]
            zh, zw = int(h / self.zoom), int(w / self.zoom)
            x1 = max(0, min(self.pan_x, w - zw))
            y1 = max(0, min(self.pan_y, h - zh))
            crop = display[y1:y1+zh, x1:x1+zw]
            display = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

        self.display = display
        cv2.imshow('Annotation Corrector', display)

    def screen_to_img(self, sx, sy):
        if self.zoom > 1.0:
            h, w = self.img.shape[:2]
            zh, zw = int(h / self.zoom), int(w / self.zoom)
            x1 = max(0, min(self.pan_x, w - zw))
            y1 = max(0, min(self.pan_y, h - zh))
            ix = int(sx / self.zoom + x1) if self.zoom > 1 else sx
            iy = int(sy / self.zoom + y1) if self.zoom > 1 else sy
            # Correct mapping: screen coords map to the zoomed region
            ix = int(x1 + sx * zw / w)
            iy = int(y1 + sy * zh / h)
            return ix, iy
        return sx, sy

    def mouse_callback(self, event, x, y, flags, param):
        ix, iy = self.screen_to_img(x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self.undo_stack.append(('add', len(self.ann['points'])))
            self.ann['points'].append({
                'x': float(ix), 'y': float(iy),
                'conf': 0.0,
                'bbox': [ix-5, iy-5, ix+5, iy+5],
            })
            self.ann['count'] = len(self.ann['points'])
            self.redraw()

        elif event == cv2.EVENT_RBUTTONDOWN:
            if not self.ann['points']:
                return
            dists = [(abs(p['x'] - ix) + abs(p['y'] - iy), i)
                     for i, p in enumerate(self.ann['points'])]
            min_dist, min_idx = min(dists)
            if min_dist < 20:
                removed = self.ann['points'].pop(min_idx)
                self.undo_stack.append(('remove', min_idx, removed))
                self.ann['count'] = len(self.ann['points'])
                self.redraw()

    def save(self):
        with open(self.ann_files[self.idx], 'w') as f:
            json.dump(self.ann, f, indent=2)
        # Also regenerate overlay
        self.save_overlay()
        print(f"  Saved {self.ann['image']}: {self.ann['count']} people")

    def save_overlay(self):
        overlay = self.img.copy()
        for p in self.ann['points']:
            x, y = int(p['x']), int(p['y'])
            color = (0, 0, 255) if p['conf'] == 0.0 else (0, 255, 0)
            cv2.circle(overlay, (x, y), 4, color, -1)
            if p['conf'] > 0:
                bx = [int(v) for v in p['bbox']]
                cv2.rectangle(overlay, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 0), 1)
        cv2.putText(overlay, f"Count: {self.ann['count']}", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imwrite(str(self.overlay_dir / self.ann['image']),
                     overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def undo(self):
        if not self.undo_stack:
            return
        action = self.undo_stack.pop()
        if action[0] == 'add':
            self.ann['points'].pop(action[1])
        elif action[0] == 'remove':
            self.ann['points'].insert(action[1], action[2])
        self.ann['count'] = len(self.ann['points'])
        self.redraw()

    def run(self):
        cv2.namedWindow('Annotation Corrector', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Annotation Corrector', 1280, 960)
        cv2.setMouseCallback('Annotation Corrector', self.mouse_callback)
        self.redraw()

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key == ord('q'):
                self.save()
                break
            elif key == ord('s'):
                self.save()
            elif key == ord('n'):
                self.save()
                self.idx = min(self.idx + 1, len(self.ann_files) - 1)
                self.load_frame()
            elif key == ord('p'):
                self.save()
                self.idx = max(self.idx - 1, 0)
                self.load_frame()
            elif key == ord('z'):
                self.undo()
            elif key == ord('+') or key == ord('='):
                self.zoom = min(self.zoom * 1.5, 5.0)
                self.redraw()
            elif key == ord('-'):
                self.zoom = max(self.zoom / 1.5, 1.0)
                self.pan_x, self.pan_y = 0, 0
                self.redraw()
            elif key == 81:  # left arrow
                self.pan_x = max(0, self.pan_x - 50)
                self.redraw()
            elif key == 83:  # right arrow
                self.pan_x += 50
                self.redraw()
            elif key == 82:  # up arrow
                self.pan_y = max(0, self.pan_y - 50)
                self.redraw()
            elif key == 84:  # down arrow
                self.pan_y += 50
                self.redraw()

        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', required=True, help='ground_truth_v2/<date_folder>')
    parser.add_argument('--images', required=True, help='input/<date_folder>')
    args = parser.parse_args()
    corrector = AnnotationCorrector(args.dir, args.images)
    corrector.run()


if __name__ == '__main__':
    main()
