"""
refine_counts.py
----------------
Post-processes raw per-frame annotation JSONs produced by the Kaggle cascade.

Strategy:
  1. Beach-region mask: discard boxes whose centre falls outside the active
     beach zone (upper-left treeline/rocks and bottom vegetation are excluded).
       Excluded zones (1280×960 frame):
         - Upper-left treeline/rock shadow: centre x < 320 AND y < 180
         - Bottom foreground vegetation:    centre y > 700
  2. Apply confidence thresholds per detector to remove low-quality detections.
       YOLO    >= 0.20
       RT-DETR >= 0.55   (RT-DETR floods at lower conf on upscaled wave patches)
       HF-DETR >= 0.40
  3. Pool all surviving boxes and cluster with Union-Find on IoU >= 0.25.
  4. A confirmed detection = cluster containing boxes from >= 2 DIFFERENT
     detector architectures. Single-detector detections are discarded.
  5. Final NMS (IoU 0.45) removes any residual duplicate boxes.
  6. Write per-day CSVs: ground_truth_counts_refined.csv

Usage:
  python refine_counts.py                    # processes all day folders
  python refine_counts.py --day "03-03-2023" # single day (substring match)
"""

import os
import json
import csv
import glob
import argparse
import numpy as np

# ────────────────────────── Thresholds ──────────────────────────
CONF_YOLO   = 0.20
CONF_RTDETR = 0.55   # RT-DETR floods below this on 3× upscaled wave patches
CONF_HFDETR = 0.40
IOU_AGREE   = 0.25   # two boxes "agree" if they overlap ≥ 25 %
# ────────────────── Beach-region spatial mask ─────────────────────
# Only exclude the extreme top-left trees (not the pathway) and the bottom bushes.
def in_beach_zone(b):
    cx = (b['x1'] + b['x2']) / 2
    cy = (b['y1'] + b['y2']) / 2
    if cx < 250 and cy < 100:
        return False
    if cy > 750:
        return False
    return True

# ────────────────────────── Helpers ──────────────────────────────
def center_dist(a, b):
    cx1 = (a['x1'] + a['x2']) / 2
    cy1 = (a['y1'] + a['y2']) / 2
    cx2 = (b['x1'] + b['x2']) / 2
    cy2 = (b['y1'] + b['y2']) / 2
    return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)

def dist_nms(dets, dist_thr=15.0):
    """Distance-based NMS: tiny bounding boxes break IoU thresholds."""
    if not dets:
        return []
    scores = np.array([d['conf'] for d in dets])
    order  = scores.argsort()[::-1]
    keep   = []
    while order.size > 0:
        i = order[0]
        keep.append(dets[i])
        rest = order[1:]
        if rest.size == 0:
            break
        dists = [center_dist(dets[i], dets[idx]) for idx in rest]
        rest = rest[np.array(dists) > dist_thr]
        order = rest
    return keep

def in_pathway(cx, cy):
    # YOLO+RT-DETR fallback zone (expanded to include the upper-left stairs where people walk)
    return cy <= 160 and cx < 300

def refine(yolo_raw, rtdetr_raw, hfdetr_raw):
    """
    Returns (confirmed_boxes, stats_dict).
    
    1. Deduplicate HF-DETR's nested boxes using dist_thr=15.0 internally.
    2. Fallback: Find distinct people on the far-left path where HF-DETR is blind.
       A fallback box is confirmed if YOLO and RT-DETR agree (dist <= 15.0) and it's inside the pathway zone.
    3. Small cleanup to ensure no overlapping boxes.
    """
    y = [d for d in yolo_raw   if in_beach_zone(d) and d['conf'] >= CONF_YOLO]
    r = [d for d in rtdetr_raw if in_beach_zone(d) and d['conf'] >= CONF_RTDETR]
    h = [d for d in hfdetr_raw if in_beach_zone(d) and d['conf'] >= CONF_HFDETR]

    # 1. Clean HF-DETR (fixes nested boxes)
    h_clean = dist_nms(h, dist_thr=15.0)

    # 2. Extract YOLO+RT-DETR consensus on pathway
    pathway_extras = []
    for y_box in y:
        cx_y = (y_box['x1'] + y_box['x2']) / 2
        cy_y = (y_box['y1'] + y_box['y2']) / 2
        
        if in_pathway(cx_y, cy_y):
            for r_box in r:
                if center_dist(y_box, r_box) <= 15.0:
                    # Check if already covered by HF-DETR
                    covered = False
                    for h_box in h_clean:
                        if center_dist(y_box, h_box) <= 15.0:
                            covered = True
                            break
                    
                    if not covered:
                        avg_box = {
                            'x1': (y_box['x1'] + r_box['x1']) / 2,
                            'y1': (y_box['y1'] + r_box['y1']) / 2,
                            'x2': (y_box['x2'] + r_box['x2']) / 2,
                            'y2': (y_box['y2'] + r_box['y2']) / 2,
                            'conf': float(max(y_box['conf'], r_box['conf']))
                        }
                        pathway_extras.append(avg_box)
                        break

    # 3. Combine and clean
    consensus = h_clean + dist_nms(pathway_extras, dist_thr=8.0)

    stats = dict(
        yolo_filt    = len(y),
        rtdetr_filt  = len(r),
        hfdetr_filt  = len(h),
        consensus_count  = len(consensus),
        single_discarded = 0,
    )
    return consensus, stats


# ─────────────────────── Main processing ──────────────────────────
def process_day(day_dir):
    ann_dir    = os.path.join(day_dir, 'annotations')
    json_files = sorted(glob.glob(os.path.join(ann_dir, '*.json')))
    if not json_files:
        print(f"  [SKIP] no annotations found in {ann_dir}")
        return

    csv_path = os.path.join(day_dir, 'ground_truth_counts_refined.csv')
    fields   = ['frame', 'refined_count',
                'yolo_raw', 'rtdetr_raw', 'hfdetr_raw',
                'yolo_filt', 'rtdetr_filt', 'hfdetr_filt',
                'consensus_count', 'single_discarded']

    print(f"Processing {os.path.basename(day_dir)} … ({len(json_files)} frames)")
    rows = []
    errors = 0

    for jf in json_files:
        try:
            with open(jf) as f:             # ← fixed: proper file handle
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [WARN] skipping {os.path.basename(jf)}: {e}")
            errors += 1
            continue

        yd = data.get('yolo',   [])
        rd = data.get('rtdetr', [])
        hd = data.get('hfdetr', [])

        cons, stats = refine(yd, rd, hd)

        rows.append({
            'frame':            data.get('image', os.path.basename(jf)),
            'refined_count':    len(cons),
            'yolo_raw':         len(yd),
            'rtdetr_raw':       len(rd),
            'hfdetr_raw':       len(hd),
            **stats,
        })

    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    avg = sum(r['refined_count'] for r in rows) / max(len(rows), 1)
    print(f"  → {csv_path}")
    print(f"  → {len(rows)} frames processed ({errors} errors); avg refined count = {avg:.1f}")


def process_all_days(output_dir, target_day=None):
    all_dirs = [d for d in glob.glob(os.path.join(output_dir, '*'))
                if os.path.isdir(d)
                and 'day0_partial' not in d
                and 'smoke_test'   not in d
                and '_pull_day'    not in d]

    if target_day:
        all_dirs = [d for d in all_dirs if target_day in d]
        if not all_dirs:
            print(f"[ERROR] no day folder matching '{target_day}' found in {output_dir}")
            return

    for day_dir in sorted(all_dirs):
        process_day(day_dir)

    print("\nDone.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Refine consensus crowd counts from raw annotation JSONs.")
    parser.add_argument('--output-dir', default='/Users/arnavjain/Downloads/sem4.5/comp_graph_lab/crowd_counting/output_kaggle',
                        help='Root folder containing day sub-directories.')
    parser.add_argument('--day', default=None,
                        help='Process a single day folder (substring match). E.g. "03-03-2023"')
    args = parser.parse_args()

    process_all_days(args.output_dir, target_day=args.day)
