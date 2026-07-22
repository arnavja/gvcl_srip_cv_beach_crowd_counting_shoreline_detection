"""
shoreline_filter.py
-------------------
Keep only the ReID people who are NEAR THE SHORELINE.

Motivation:
    For beach-safety monitoring, the people who matter are those close to the
    water's edge (wading, swimming zone) — not sunbathers far up the sand or
    people on the promenade. This script extracts the shoreline and filters the
    ReID tracks to the ones whose feet fall within a band around it.

How the shoreline is found (reuses shoreline_extraction/src logic):
    1. Build a TEMPORAL-MEDIAN frame from N sampled frames. The median removes
       moving people and wave foam, leaving the stable water/sand boundary.
    2. MNDWI = (Green - Red) / (Green + Red)  → water is bright.
    3. Otsu threshold + morphological cleanup → binary water mask.
    4. For each column x, the shoreline row is the LOWEST row of the top water
       region (scanning down until water ends) → per-column polyline y_shore(x).

How people are filtered:
    - A person's foot point = bottom-centre of their box: (cx, y2).
    - Keep the person if  y_shore(cx) - above_band <= y2 <= y_shore(cx) + below_band.
      (More tolerance BELOW the line — that's the wet-sand / wading zone toward
      the camera; less tolerance ABOVE — that's open water.)

Outputs:
    - shoreline.png            : median frame + fitted shoreline polyline
    - reid_tracks_shore.csv    : filtered detections (near-shore only)
    - overlay_shore/*.jpg      : frames with shoreline + near/far people
    - summary_shore.json       : near-shore unique visitors, counts

Usage:
    python shoreline_filter.py \
        --frames_dir "kaggle_upload/03-03-2023-17-00 to 17-20" \
        --tracks_csv "crowd_counting/output_reid_v2/03-03-2023-17-00 to 17-20/reid_tracks.csv" \
        --output_dir "crowd_counting/output_shore/03-03-2023-17-00 to 17-20"
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


# ── shoreline extraction (reused from shoreline_extraction/src) ───────────────
def mndwi_from_bgr(bgr):
    """Modified NDWI from a BGR frame: (Green - Red)/(Green + Red). Water > 0."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(float)
    g, r = rgb[:, :, 1], rgb[:, :, 0]
    denom = g + r
    denom[denom == 0] = 1e-6
    return (g - r) / denom


def water_mask(bgr):
    """MNDWI → Otsu → blue-dominance check → morphological cleanup.

    MNDWI alone marks green VEGETATION as water (both are green-dominant over
    red). Real seawater is also blue-dominant, so additionally require B > R —
    this removes the treeline/garden at the frame edges.
    """
    ndwi = mndwi_from_bgr(bgr)
    norm = cv2.normalize(ndwi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = bgr[:, :, 0].astype(int)
    r = bgr[:, :, 2].astype(int)
    mask[b <= r + 5] = 0          # not blue-dominant → vegetation, not water
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    return mask


def median_frame(frames_dir, n=40):
    """Temporal median of N evenly-sampled frames — removes people and waves."""
    paths = sorted(Path(frames_dir).glob('*.jpg'))
    if not paths:
        raise FileNotFoundError(f'No frames in {frames_dir}')
    idxs = np.linspace(0, len(paths) - 1, min(n, len(paths))).astype(int)
    stack = []
    shape = None
    for i in idxs:
        img = cv2.imread(str(paths[i]))
        if img is None:
            continue
        if shape is None:
            shape = img.shape[:2]
        elif img.shape[:2] != shape:
            # some days mix resolutions — resize to the first frame's size
            img = cv2.resize(img, (shape[1], shape[0]))
        stack.append(img)
    return np.median(np.stack(stack), axis=0).astype(np.uint8)


def shoreline_from_mask(mask, smooth=51):
    """
    Per-column shoreline row = lowest row of the connected top water region.

    Scan each column top→down; the shoreline is where the leading run of water
    ends. Columns with no water fall back to the neighbourhood. The resulting
    polyline is smoothed to suppress wave jitter.
    """
    h, w = mask.shape
    shore = np.full(w, -1, dtype=float)
    for x in range(w):
        col = mask[:, x] == 255
        if not col.any():
            continue
        # walk down from the top through the leading water band, allowing small
        # gaps (foam) up to 8 px, and record where the top water region ends
        y = 0
        last_water = -1
        gap = 0
        while y < h:
            if col[y]:
                last_water = y
                gap = 0
            else:
                gap += 1
                if gap > 8 and last_water >= 0:
                    break
            y += 1
        shore[x] = last_water
    # fill columns that never saw water by interpolation
    valid = shore >= 0
    if valid.sum() < 2:
        return None
    xs = np.arange(w)
    shore = np.interp(xs, xs[valid], shore[valid])
    # smooth with a moving average
    k = np.ones(smooth) / smooth
    shore = np.convolve(np.pad(shore, smooth // 2, mode='edge'), k, mode='valid')[:w]
    return shore


def shoreline_with_validity(mask, smooth=51):
    """Like shoreline_from_mask, but also returns a per-column validity array.

    A column is valid only if it actually contained water (not interpolated) —
    e.g. the cliff/path region at the left edge of the Rushikonda frames has no
    water, so its interpolated shoreline is meaningless for danger judgments.
    """
    h, w = mask.shape
    raw = np.full(w, -1, dtype=float)
    for x in range(w):
        col = mask[:, x] == 255
        if not col.any():
            continue
        # Require the water to be CONNECTED to the top edge (rows 0..4 must be
        # water), not just "first True pixel occurs early." A tidal pool that
        # starts a few rows down, with no sea visible above it in this column,
        # previously slipped through if its start row happened to fall before
        # the old 40%-of-height cutoff. Checking the top margin directly fixes
        # that: only a column whose sea genuinely reaches the frame's top edge
        # is accepted.
        if not col[:5].any():
            continue
        y, last_water, gap = 0, -1, 0
        while y < h:
            if col[y]:
                last_water, gap = y, 0
            else:
                gap += 1
                if gap > 8 and last_water >= 0:
                    break
            y += 1
        raw[x] = last_water
    valid = raw >= 0
    if valid.sum() < 2:
        return None, None
    xs = np.arange(w)

    # Outlier rejection: the true shoreline is a smooth diagonal; haze/shadow
    # artifacts (e.g. the left cliff edge) produce columns that jump hundreds
    # of px away from the local trend. Median-filter the raw line and reject
    # columns deviating > 100 px, then re-interpolate.
    filled = np.interp(xs, xs[valid], raw[valid])
    kmed = 101
    padded = np.pad(filled, kmed // 2, mode='edge')
    rolling_med = np.array([np.median(padded[i:i + kmed]) for i in range(w)])
    outlier = np.abs(filled - rolling_med) > 100
    valid = valid & ~outlier
    if valid.sum() < 2:
        return None, None

    shore = np.interp(xs, xs[valid], raw[valid])
    k = np.ones(smooth) / smooth
    shore = np.convolve(np.pad(shore, smooth // 2, mode='edge'), k, mode='valid')[:w]
    return shore, valid


# ── filtering ────────────────────────────────────────────────────────────────
def load_tracks(csv_path):
    """dict[frame_stem] -> list[(track_id, x1, y1, x2, y2)]."""
    per_frame = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            per_frame[row['frame']].append((
                int(row['track_id']),
                float(row['x1']), float(row['y1']),
                float(row['x2']), float(row['y2']),
            ))
    return per_frame


def near_shore(shore, x2_center, foot_y, above_band, below_band, w):
    """True if the foot point falls within the shoreline band."""
    xi = int(np.clip(x2_center, 0, w - 1))
    ys = shore[xi]
    return (ys - above_band) <= foot_y <= (ys + below_band)


def draw(frame, shore, kept, dropped):
    """Draw shoreline polyline + near-shore (colour) vs far (dim grey) people."""
    h, w = frame.shape[:2]
    pts = np.stack([np.arange(w), shore.astype(int)], axis=1)
    cv2.polylines(frame, [pts], False, (255, 0, 255), 2)  # magenta shoreline
    for tid, x1, y1, x2, y2 in dropped:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (110, 110, 110), 1)
    for tid, x1, y1, x2, y2 in kept:
        np.random.seed(tid * 7 + 13)
        color = tuple(int(c) for c in np.random.randint(60, 255, 3))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f'{tid}', (int(x1), max(int(y1) - 3, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame


def run(frames_dir, tracks_csv, output_dir, above_band=60, below_band=180,
        median_n=40, overlay_every=10):
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)
    (output_dir / 'overlay_shore').mkdir(parents=True, exist_ok=True)

    print('Building temporal-median frame...')
    med = median_frame(frames_dir, median_n)
    mask = water_mask(med)
    shore = shoreline_from_mask(mask)
    if shore is None:
        raise RuntimeError('Could not extract shoreline (no water detected)')
    h, w = mask.shape

    # save shoreline visual
    vis = med.copy()
    pts = np.stack([np.arange(w), shore.astype(int)], axis=1)
    cv2.polylines(vis, [pts], False, (255, 0, 255), 2)
    cv2.imwrite(str(output_dir / 'shoreline.png'), vis)
    cv2.imwrite(str(output_dir / 'water_mask.png'), mask)
    print(f'Shoreline mean row: {shore.mean():.0f}  (image height {h})')

    per_frame = load_tracks(tracks_csv)
    near_ids, all_ids = set(), set()
    kept_rows = []
    n_kept = n_total = 0

    out_csv = output_dir / 'reid_tracks_shore.csv'
    with open(out_csv, 'w', newline='') as fo:
        wtr = csv.writer(fo)
        wtr.writerow(['frame', 'track_id', 'x1', 'y1', 'x2', 'y2'])
        for i, (stem, dets) in enumerate(sorted(per_frame.items())):
            kept, dropped = [], []
            for tid, x1, y1, x2, y2 in dets:
                all_ids.add(tid)
                n_total += 1
                cx, foot = (x1 + x2) / 2, y2
                if near_shore(shore, cx, foot, above_band, below_band, w):
                    kept.append((tid, x1, y1, x2, y2))
                    near_ids.add(tid)
                    n_kept += 1
                    wtr.writerow([stem, tid, f'{x1:.1f}', f'{y1:.1f}',
                                  f'{x2:.1f}', f'{y2:.1f}'])
                else:
                    dropped.append((tid, x1, y1, x2, y2))
            if i % overlay_every == 0:
                img = cv2.imread(str(frames_dir / f'{stem}.jpg'))
                if img is not None:
                    cv2.imwrite(str(output_dir / 'overlay_shore' / f'{stem}.jpg'),
                                draw(img, shore, kept, dropped))

    summary = {
        'day': Path(tracks_csv).parent.name,
        'shoreline_mean_row': round(float(shore.mean()), 1),
        'band_above_px': above_band,
        'band_below_px': below_band,
        'total_detections': n_total,
        'near_shore_detections': n_kept,
        'near_shore_fraction': round(n_kept / max(n_total, 1), 3),
        'unique_visitors_all': len(all_ids),
        'unique_visitors_near_shore': len(near_ids),
    }
    with open(output_dir / 'summary_shore.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n=== Shoreline filter ===')
    for k, v in summary.items():
        print(f'  {k:28s}: {v}')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames_dir', required=True)
    ap.add_argument('--tracks_csv', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--above_band', type=int, default=60,
                    help='px tolerance above shoreline (open water side)')
    ap.add_argument('--below_band', type=int, default=180,
                    help='px tolerance below shoreline (wet-sand/wading side)')
    ap.add_argument('--median_n', type=int, default=40)
    args = ap.parse_args()
    run(args.frames_dir, args.tracks_csv, args.output_dir,
        above_band=args.above_band, below_band=args.below_band,
        median_n=args.median_n)


def shoreline_from_sand(bgr, min_run=25, smooth=51):
    """Sand-based shoreline for glare-prone cameras (e.g. the IPC fisheye cam).

    Sunset glare washes out both sky and sea, so water-index methods fail.
    Sand, however, stays warm (Red clearly above Blue) in all lighting, so we
    trace the TOP edge of the sand region instead of the bottom edge of water.

    Per column: the first sustained run (>= min_run px) of sand pixels marks
    the beach; its top row is the waterline. A global bound (no column may sit
    far above the global median) kills glare spikes, then the usual rolling-
    median outlier rejection + moving-average smoothing apply.

    Returns (shore, valid) like shoreline_with_validity.
    """
    b = bgr[:, :, 0].astype(int)
    r = bgr[:, :, 2].astype(int)
    sand = ((r - b > 12) & (r > 110)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sand = cv2.morphologyEx(sand, cv2.MORPH_CLOSE, kernel, iterations=2)
    sand = cv2.morphologyEx(sand, cv2.MORPH_OPEN, kernel, iterations=2)

    h, w = sand.shape
    raw = np.full(w, -1.0)
    for x in range(w):
        col = sand[:, x] == 255
        y = 0
        while y < h:
            if col[y]:
                y2 = y
                while y2 < h and col[y2]:
                    y2 += 1
                if y2 - y >= min_run:
                    raw[x] = y
                    break
                y = y2
            else:
                y += 1

    valid = raw >= 0
    if valid.sum() < 2:
        return None, None
    gmed = np.median(raw[valid])
    valid = valid & (raw > gmed - 120)   # glare spikes sit far above the median
    if valid.sum() < 2:
        return None, None

    xs = np.arange(w)
    filled = np.interp(xs, xs[valid], raw[valid])
    kmed = 101
    padded = np.pad(filled, kmed // 2, mode='edge')
    rolling = np.array([np.median(padded[i:i + kmed]) for i in range(w)])
    valid = valid & (np.abs(filled - rolling) <= 100)
    if valid.sum() < 2:
        return None, None

    shore = np.interp(xs, xs[valid], raw[valid])
    k = np.ones(smooth) / smooth
    shore = np.convolve(np.pad(shore, smooth // 2, mode='edge'), k, mode='valid')[:w]
    return shore, valid
