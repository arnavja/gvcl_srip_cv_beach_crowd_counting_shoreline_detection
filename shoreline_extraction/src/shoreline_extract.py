"""
Extract shoreline from a GeoTIFF (Sentinel-2) or video frame using NDWI.

Pipeline:
  1. Compute NDWI = (Green - NIR) / (Green + NIR)
  2. Otsu threshold to separate water from land
  3. Morphological cleanup
  4. Contour extraction → shoreline polyline
  5. Estimate beach width at transects

Usage:
    python src/shoreline_extract.py --image data/gee_exports/s2_2023.tif
    python src/shoreline_extract.py --video data/beach_video.mp4
"""

import argparse
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"


# ── NDWI from GeoTIFF ───────────────────────────────────────────────────────

def load_geotiff_bands(path):
    """Load a 4-band GeoTIFF (R, G, B, NIR) as numpy arrays."""
    import rasterio
    with rasterio.open(path) as src:
        r   = src.read(1).astype(float)
        g   = src.read(2).astype(float)
        b   = src.read(3).astype(float)
        nir = src.read(4).astype(float)
    return r, g, b, nir


def compute_ndwi(green, nir):
    """NDWI = (Green - NIR) / (Green + NIR). Water > 0."""
    denom = green + nir
    denom[denom == 0] = 1e-6
    return (green - nir) / denom


# ── NDWI from video frame (RGB only, approx) ────────────────────────────────

def load_video_frame(path, frame_idx=0):
    """Load a single frame from a video file."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_idx} from {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def ndwi_from_rgb(rgb):
    """
    Approximate NDWI from RGB (no NIR available).
    Uses Modified NDWI: (Green - Red) / (Green + Red).
    Works reasonably for visual-range beach videos.
    """
    g = rgb[:, :, 1].astype(float)
    r = rgb[:, :, 0].astype(float)
    denom = g + r
    denom[denom == 0] = 1e-6
    return (g - r) / denom


# ── Shoreline extraction ─────────────────────────────────────────────────────

def otsu_threshold(ndwi):
    """Otsu threshold on NDWI to get water mask."""
    norm = cv2.normalize(ndwi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def clean_mask(mask):
    """Remove noise with morphological ops."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    return mask


def extract_shoreline_contour(mask):
    """Extract the longest contour (the shoreline)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def estimate_beach_width(mask, n_transects=20):
    """
    Estimate beach width at evenly-spaced column transects.
    Width = number of land pixels between water boundary and image edge.
    Returns list of (column_x, width_px) tuples.
    """
    h, w = mask.shape
    xs = np.linspace(10, w - 10, n_transects, dtype=int)
    widths = []
    for x in xs:
        col = mask[:, x]
        water_rows = np.where(col == 255)[0]
        if len(water_rows) == 0:
            continue
        # Bottom edge of water = top of beach
        shoreline_row = water_rows.max()
        beach_width = h - shoreline_row
        widths.append((x, beach_width))
    return widths


# ── Visualisation ────────────────────────────────────────────────────────────

def visualise_and_save(image_rgb, mask, contour, widths, label, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay = image_rgb.copy()
    if contour is not None:
        cv2.drawContours(overlay, [contour], -1, (255, 50, 50), 3)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="Blues")
    axes[1].set_title("Water Mask (NDWI + Otsu)")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    if widths:
        xs, ws = zip(*widths)
        for x, w_px in widths:
            axes[2].axvline(x, color="yellow", alpha=0.3, linewidth=0.8)
    axes[2].set_title("Shoreline Overlay")
    axes[2].axis("off")

    fig.suptitle(f"Shoreline Extraction — {label}", fontsize=13)
    plt.tight_layout()
    path = out_dir / f"shoreline_{label}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


def plot_beach_width_trend(year_widths, out_dir):
    """Plot mean beach width trend across years."""
    out_dir = Path(out_dir)
    years = sorted(year_widths.keys())
    means = [np.mean([w for _, w in year_widths[y]]) for y in years]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = cm.plasma(np.linspace(0.2, 0.8, len(years)))
    ax.scatter(years, means, c=colors, s=80, zorder=5)
    ax.plot(years, means, "--", color="gray", linewidth=1)

    slope = np.polyfit(range(len(years)), means, 1)[0]
    ax.set_title(f"Beach width trend\n{slope:+.2f} pixels/year", fontsize=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean beach width (px)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "beach_width_trend.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return slope


# ── Entry point ──────────────────────────────────────────────────────────────

def process_geotiff(path):
    r, g, b, nir = load_geotiff_bands(path)
    ndwi = compute_ndwi(g, nir)
    rgb = np.stack([
        cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
    ], axis=-1)
    return rgb, ndwi


def process_video(path, frame_idx=0):
    rgb = load_video_frame(path, frame_idx)
    ndwi = ndwi_from_rgb(rgb)
    return rgb, ndwi


def run(source_path, label):
    ext = Path(source_path).suffix.lower()
    if ext in (".tif", ".tiff"):
        rgb, ndwi = process_geotiff(source_path)
    elif ext in (".mp4", ".avi", ".mov", ".mkv"):
        rgb, ndwi = process_video(source_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    mask    = clean_mask(otsu_threshold(ndwi))
    contour = extract_shoreline_contour(mask)
    widths  = estimate_beach_width(mask)
    visualise_and_save(rgb, mask, contour, widths, label, OUTPUT_DIR)
    return widths


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to GeoTIFF (.tif)")
    group.add_argument("--video", help="Path to beach video (.mp4 etc)")
    group.add_argument("--batch", help="Directory of GeoTIFFs for trend analysis")
    parser.add_argument("--frame", type=int, default=0, help="Frame index for video")
    args = parser.parse_args()

    if args.batch:
        tifs = sorted(Path(args.batch).glob("*.tif"))
        year_widths = {}
        for tif in tifs:
            label = tif.stem.split("_")[-1]
            print(f"Processing {label}...")
            widths = run(str(tif), label)
            if widths:
                year_widths[label] = widths
        if year_widths:
            slope = plot_beach_width_trend(year_widths, OUTPUT_DIR)
            print(f"\nBeach width trend: {slope:+.2f} px/year")

    elif args.image:
        label = Path(args.image).stem
        run(args.image, label)

    elif args.video:
        label = Path(args.video).stem
        run(args.video, label)


if __name__ == "__main__":
    main()
