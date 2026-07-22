"""
danger_zone.py
--------------
Classify each tracked person as DANGER / CAUTION / SAFE relative to the water.

    DANGER  : foot point is ABOVE the shoreline polyline → person is IN the
              water (surf/swimming zone).
    CAUTION : foot point within `caution_band` px BELOW the shoreline → at the
              water's edge, likely to enter.
    SAFE    : further down the beach (dry sand).

Shoreline extraction is identical to shoreline_filter.py (temporal-median
frame → MNDWI → Otsu → per-column polyline).

Outputs:
    - reid_tracks_danger.csv   : every detection + zone label
    - overlay_danger/*.jpg     : red = DANGER, yellow = CAUTION, green = SAFE
    - danger_events.csv        : per-track summary (frames in water, max depth)
    - summary_danger.json      : aggregate stats

Usage:
    python danger_zone.py \
        --frames_dir "kaggle_upload/03-03-2023-17-00 to 17-20" \
        --tracks_csv "crowd_counting/output_reid_v2/03-03-2023-17-00 to 17-20/reid_tracks.csv" \
        --output_dir "crowd_counting/output_danger/03-03-2023-17-00 to 17-20"
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from shoreline_filter import median_frame, water_mask, shoreline_with_validity, load_tracks

RED = (0, 0, 255)
YELLOW = (0, 215, 255)
GREEN = (0, 200, 0)
AMBER = (255, 0, 255)  # magenta — most visible on sand/water


def classify(shore, valid, cx, foot_y, caution_band, w):
    """Return (zone, depth_px). depth_px > 0 means px above the shoreline (in water).

    Columns with no real water (e.g. the cliff/path at the left edge) are
    marked invalid — people there are never in the water, so always SAFE.
    """
    xi = int(np.clip(cx, 0, w - 1))
    depth = shore[xi] - foot_y          # positive → above the line → in water
    if not valid[xi]:
        return 'SAFE', depth
    if depth > 0:
        return 'DANGER', depth
    if -caution_band <= depth <= 0:
        return 'CAUTION', depth
    return 'SAFE', depth


def draw(frame, shore, valid, rows):
    h, w = frame.shape[:2]
    xs = np.arange(w)[valid]
    pts = np.stack([xs, shore[valid].astype(int)], axis=1)
    cv2.polylines(frame, [pts], False, AMBER, 2)
    counts = {'DANGER': 0, 'CAUTION': 0, 'SAFE': 0}
    for tid, x1, y1, x2, y2, zone, _ in rows:
        counts[zone] += 1
        color = RED if zone == 'DANGER' else YELLOW if zone == 'CAUTION' else GREEN
        thick = 2 if zone != 'SAFE' else 1
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        if zone != 'SAFE':
            cv2.putText(frame, f'{tid}', (int(x1), max(int(y1) - 3, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    label = f'DANGER {counts["DANGER"]}  CAUTION {counts["CAUTION"]}  SAFE {counts["SAFE"]}'
    cv2.rectangle(frame, (0, 0), (430, 30), (0, 0, 0), -1)
    cv2.putText(frame, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def run(frames_dir, tracks_csv, output_dir, caution_band=40,
        median_n=40, overlay_every=10, fps=2.0):
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)
    (output_dir / 'overlay_danger').mkdir(parents=True, exist_ok=True)

    print('Building temporal-median frame...')
    med = median_frame(frames_dir, median_n)
    mask = water_mask(med)
    shore, valid = shoreline_with_validity(mask)
    if shore is None:
        raise RuntimeError('Could not extract shoreline')
    h, w = mask.shape

    vis = med.copy()
    xs_v = np.arange(w)[valid]
    pts = np.stack([xs_v, shore[valid].astype(int)], axis=1)
    cv2.polylines(vis, [pts], False, AMBER, 2)
    cv2.imwrite(str(output_dir / 'shoreline.png'), vis)

    per_frame = load_tracks(tracks_csv)

    # per-track accumulators
    track_stats = defaultdict(lambda: {'danger_frames': 0, 'caution_frames': 0,
                                       'total_frames': 0, 'max_depth_px': 0.0,
                                       'first_danger_frame': None})
    zone_totals = {'DANGER': 0, 'CAUTION': 0, 'SAFE': 0}
    danger_ids = set()

    out_csv = output_dir / 'reid_tracks_danger.csv'
    with open(out_csv, 'w', newline='') as fo:
        wtr = csv.writer(fo)
        wtr.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'zone', 'depth_px'])
        for i, (stem, dets) in enumerate(sorted(per_frame.items())):
            rows = []
            for tid, x1, y1, x2, y2 in dets:
                cx, foot = (x1 + x2) / 2, y2
                zone, depth = classify(shore, valid, cx, foot, caution_band, w)
                rows.append((tid, x1, y1, x2, y2, zone, depth))
                zone_totals[zone] += 1
                st = track_stats[tid]
                st['total_frames'] += 1
                if zone == 'DANGER':
                    st['danger_frames'] += 1
                    st['max_depth_px'] = max(st['max_depth_px'], depth)
                    if st['first_danger_frame'] is None:
                        st['first_danger_frame'] = stem
                    danger_ids.add(tid)
                elif zone == 'CAUTION':
                    st['caution_frames'] += 1
                wtr.writerow([stem, tid, f'{x1:.1f}', f'{y1:.1f}', f'{x2:.1f}',
                              f'{y2:.1f}', zone, f'{depth:.1f}'])
            if i % overlay_every == 0:
                img = cv2.imread(str(frames_dir / f'{stem}.jpg'))
                if img is not None:
                    cv2.imwrite(str(output_dir / 'overlay_danger' / f'{stem}.jpg'),
                                draw(img, shore, valid, rows))

    # per-track danger events (only tracks that ever entered the water)
    with open(output_dir / 'danger_events.csv', 'w', newline='') as fo:
        wtr = csv.writer(fo)
        wtr.writerow(['track_id', 'danger_frames', 'danger_seconds',
                      'max_depth_px', 'first_danger_frame', 'total_frames'])
        for tid in sorted(danger_ids):
            st = track_stats[tid]
            wtr.writerow([tid, st['danger_frames'],
                          f'{st["danger_frames"] / fps:.1f}',
                          f'{st["max_depth_px"]:.1f}',
                          st['first_danger_frame'], st['total_frames']])

    summary = {
        'day': Path(tracks_csv).parent.name,
        'caution_band_px': caution_band,
        'detections_danger': zone_totals['DANGER'],
        'detections_caution': zone_totals['CAUTION'],
        'detections_safe': zone_totals['SAFE'],
        'unique_people_entered_water': len(danger_ids),
        'unique_people_total': len(track_stats),
        'max_depth_px_any': round(max((track_stats[t]['max_depth_px']
                                       for t in danger_ids), default=0.0), 1),
    }
    with open(output_dir / 'summary_danger.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n=== Danger zone ===')
    for k, v in summary.items():
        print(f'  {k:30s}: {v}')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames_dir', required=True)
    ap.add_argument('--tracks_csv', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--caution_band', type=int, default=40,
                    help='px below shoreline treated as CAUTION')
    ap.add_argument('--median_n', type=int, default=40)
    ap.add_argument('--fps', type=float, default=2.0)
    args = ap.parse_args()
    run(args.frames_dir, args.tracks_csv, args.output_dir,
        caution_band=args.caution_band, median_n=args.median_n, fps=args.fps)
