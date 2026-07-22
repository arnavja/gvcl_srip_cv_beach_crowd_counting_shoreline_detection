"""
Temporal analysis on ReID tracking output.

Takes reid_tracks.csv (per-frame per-person bounding boxes with track IDs)
and computes time-based metrics:

  - Per-track: dwell time, entry/exit frames, total distance, mean velocity
  - Per-frame: occupancy (number of simultaneous people)
  - Aggregate: unique-visitor count, peak occupancy, crowd churn rate
  - Distributions: dwell-time histogram, arrival-time histogram

Assumes 2 fps capture rate (configurable via --fps).

Usage:
  python temporal_analysis.py --csv reid_tracks.csv --output_dir analysis/
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def load_tracks(csv_path):
    """Returns dict[track_id] -> list[(frame_int, cx, cy, conf)]."""
    tracks = defaultdict(list)
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = int(row['track_id'])
            # frame stem like "600001" -> int
            try:
                frame_num = int(row['frame'])
            except ValueError:
                # fall back to ordering by string
                frame_num = hash(row['frame'])
            x1, y1, x2, y2 = (float(row[k]) for k in ('x1', 'y1', 'x2', 'y2'))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            conf = float(row.get('confidence', 0))
            tracks[tid].append((frame_num, cx, cy, conf))
    # Sort each track by frame number
    for tid in tracks:
        tracks[tid].sort(key=lambda r: r[0])
    return dict(tracks)


def per_track_metrics(tracks, fps=2.0):
    """Compute temporal metrics for each track."""
    metrics = {}
    for tid, points in tracks.items():
        frames = [p[0] for p in points]
        coords = [(p[1], p[2]) for p in points]

        first_frame = frames[0]
        last_frame = frames[-1]
        num_frames_seen = len(frames)
        # Dwell = duration from entry to exit, even if a few frames were missed
        dwell_frames = last_frame - first_frame + 1
        dwell_seconds = dwell_frames / fps

        # Total distance walked (sum of consecutive-point displacements in pixels)
        dist_px = 0.0
        for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
            dist_px += math.hypot(x2 - x1, y2 - y1)

        mean_velocity = dist_px / max(dwell_seconds, 0.1)  # px/sec
        displacement_px = math.hypot(coords[-1][0] - coords[0][0],
                                     coords[-1][1] - coords[0][1])
        # straightness ratio: 1.0 = straight line, 0 = wanders in place
        straightness = displacement_px / max(dist_px, 1e-6)

        # Stationary vs mobile heuristic: if mean velocity < 5 px/sec, call it stationary
        is_stationary = mean_velocity < 5.0

        metrics[tid] = {
            'first_frame': first_frame,
            'last_frame': last_frame,
            'num_frames_seen': num_frames_seen,
            'dwell_frames': dwell_frames,
            'dwell_seconds': round(dwell_seconds, 2),
            'total_distance_px': round(dist_px, 1),
            'displacement_px': round(displacement_px, 1),
            'mean_velocity_px_per_sec': round(mean_velocity, 2),
            'straightness': round(straightness, 3),
            'is_stationary': is_stationary,
            'entry_xy': [round(coords[0][0], 1), round(coords[0][1], 1)],
            'exit_xy': [round(coords[-1][0], 1), round(coords[-1][1], 1)],
        }
    return metrics


def per_frame_occupancy(tracks):
    """For each frame, count how many unique tracks are present."""
    occupancy = defaultdict(int)
    for tid, points in tracks.items():
        seen_frames = set(p[0] for p in points)
        for f in seen_frames:
            occupancy[f] += 1
    return dict(sorted(occupancy.items()))


def aggregate_metrics(track_metrics, occupancy, fps=2.0):
    """Beach-wide summary statistics."""
    dwells = [m['dwell_seconds'] for m in track_metrics.values()]
    velocities = [m['mean_velocity_px_per_sec'] for m in track_metrics.values()]
    distances = [m['total_distance_px'] for m in track_metrics.values()]

    occ_values = list(occupancy.values())
    peak_frame = max(occupancy.items(), key=lambda x: x[1])

    stationary_count = sum(1 for m in track_metrics.values() if m['is_stationary'])
    mobile_count = len(track_metrics) - stationary_count

    # Crowd churn: how many tracks ENTER per minute (new IDs over time)
    if track_metrics:
        all_entry_frames = sorted(m['first_frame'] for m in track_metrics.values())
        time_span_min = (all_entry_frames[-1] - all_entry_frames[0] + 1) / fps / 60
        churn_per_min = len(track_metrics) / max(time_span_min, 0.1)
    else:
        churn_per_min = 0

    return {
        'unique_visitors': len(track_metrics),
        'total_detections': sum(occ_values),
        'frames_with_people': len(occupancy),
        'peak_occupancy': {
            'frame': peak_frame[0],
            'count': peak_frame[1],
        },
        'mean_occupancy': round(sum(occ_values) / max(len(occ_values), 1), 1),
        'dwell_time_seconds': {
            'mean': round(sum(dwells) / max(len(dwells), 1), 2),
            'median': round(sorted(dwells)[len(dwells)//2], 2) if dwells else 0,
            'min': round(min(dwells), 2) if dwells else 0,
            'max': round(max(dwells), 2) if dwells else 0,
        },
        'velocity_px_per_sec': {
            'mean': round(sum(velocities) / max(len(velocities), 1), 2),
            'median': round(sorted(velocities)[len(velocities)//2], 2) if velocities else 0,
        },
        'distance_px': {
            'mean': round(sum(distances) / max(len(distances), 1), 1),
            'max': round(max(distances), 1) if distances else 0,
        },
        'stationary_count': stationary_count,
        'mobile_count': mobile_count,
        'mobile_fraction': round(mobile_count / max(len(track_metrics), 1), 3),
        'churn_per_min': round(churn_per_min, 2),
        'fps_assumed': fps,
    }


def dwell_histogram(track_metrics, bin_seconds=30):
    """Distribution of dwell times in bin_seconds buckets."""
    bins = defaultdict(int)
    for m in track_metrics.values():
        bucket = int(m['dwell_seconds'] // bin_seconds) * bin_seconds
        bins[bucket] += 1
    return dict(sorted(bins.items()))


def arrival_histogram(track_metrics, fps=2.0, bin_seconds=60):
    """Distribution of arrival (first-seen) times in bin_seconds buckets."""
    if not track_metrics:
        return {}
    first_frame = min(m['first_frame'] for m in track_metrics.values())
    bins = defaultdict(int)
    for m in track_metrics.values():
        rel_sec = (m['first_frame'] - first_frame) / fps
        bucket = int(rel_sec // bin_seconds) * bin_seconds
        bins[bucket] += 1
    return dict(sorted(bins.items()))


def main():
    parser = argparse.ArgumentParser(description='Temporal analysis on ReID tracks')
    parser.add_argument('--csv', required=True, help='reid_tracks.csv from ReID pipeline')
    parser.add_argument('--output_dir', required=True, help='Where to write JSON outputs')
    parser.add_argument('--fps', type=float, default=2.0, help='Frames per second (default 2)')
    parser.add_argument('--min_dwell', type=float, default=2.0,
                        help='Drop tracks with dwell < min_dwell seconds (likely FPs)')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading {args.csv}')
    tracks = load_tracks(args.csv)
    print(f'  Loaded {len(tracks)} raw tracks')

    track_metrics = per_track_metrics(tracks, fps=args.fps)

    # Filter out very short tracks (likely false positives)
    n_before = len(track_metrics)
    track_metrics = {tid: m for tid, m in track_metrics.items()
                     if m['dwell_seconds'] >= args.min_dwell}
    print(f'  Dropped {n_before - len(track_metrics)} tracks with dwell < {args.min_dwell}s')

    occupancy = per_frame_occupancy(
        {tid: tracks[tid] for tid in track_metrics}
    )

    agg = aggregate_metrics(track_metrics, occupancy, fps=args.fps)
    dwell_hist = dwell_histogram(track_metrics)
    arrival_hist = arrival_histogram(track_metrics, fps=args.fps)

    # Write outputs
    with open(output_dir / 'aggregate_metrics.json', 'w') as f:
        json.dump(agg, f, indent=2)
    with open(output_dir / 'per_track_metrics.json', 'w') as f:
        json.dump({str(k): v for k, v in track_metrics.items()}, f, indent=2)
    with open(output_dir / 'occupancy_timeline.json', 'w') as f:
        json.dump({str(k): v for k, v in occupancy.items()}, f, indent=2)
    with open(output_dir / 'dwell_histogram.json', 'w') as f:
        json.dump({str(k): v for k, v in dwell_hist.items()}, f, indent=2)
    with open(output_dir / 'arrival_histogram.json', 'w') as f:
        json.dump({str(k): v for k, v in arrival_hist.items()}, f, indent=2)

    # Human-readable summary
    print(f'\n{"="*60}')
    print(f'Temporal Analysis Summary')
    print(f'{"="*60}')
    print(f'Unique visitors           : {agg["unique_visitors"]}')
    print(f'Total detections          : {agg["total_detections"]}')
    print(f'Peak occupancy            : {agg["peak_occupancy"]["count"]} '
          f'@ frame {agg["peak_occupancy"]["frame"]}')
    print(f'Mean occupancy            : {agg["mean_occupancy"]}')
    print(f'Mean dwell time           : {agg["dwell_time_seconds"]["mean"]} s')
    print(f'Median dwell time         : {agg["dwell_time_seconds"]["median"]} s')
    print(f'Max dwell time            : {agg["dwell_time_seconds"]["max"]} s')
    print(f'Mean walking velocity     : {agg["velocity_px_per_sec"]["mean"]} px/s')
    print(f'Stationary / Mobile       : {agg["stationary_count"]} / {agg["mobile_count"]}'
          f' ({agg["mobile_fraction"]*100:.1f}% mobile)')
    print(f'Crowd churn               : {agg["churn_per_min"]} new persons/min')
    print(f'\nOutputs written to {output_dir}/')


if __name__ == '__main__':
    main()
