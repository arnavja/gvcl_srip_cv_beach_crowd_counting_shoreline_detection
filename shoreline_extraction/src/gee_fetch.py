"""
Fetch Sentinel-2 imagery of a beach ROI from Google Earth Engine.
Exports cloud-masked median composites per date range to GeoTIFF.

Usage:
    python src/gee_fetch.py --auth          # first-time auth
    python src/gee_fetch.py                 # fetch and export imagery
"""

import ee
import geemap
import os
import argparse
from datetime import datetime

# ── Region of Interest ──────────────────────────────────────────────────────
# Default: Marina Beach, Chennai (one of the world's longest urban beaches)
# Change lat/lon to your target beach.
DEFAULT_LON, DEFAULT_LAT = 80.2707, 13.0500
BUFFER_M = 3000  # 3 km buffer around center point

DATE_RANGES = [
    ("2020-01-01", "2020-04-01"),
    ("2021-01-01", "2021-04-01"),
    ("2022-01-01", "2022-04-01"),
    ("2023-01-01", "2023-04-01"),
    ("2024-01-01", "2024-04-01"),
]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "gee_exports")


def mask_s2_clouds(image):
    """Mask clouds using the Sentinel-2 QA60 band."""
    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
        qa.bitwiseAnd(cirrus_bit_mask).eq(0)
    )
    return image.updateMask(mask).divide(10000)


def get_s2_composite(roi, start_date, end_date):
    """Return cloud-masked median Sentinel-2 composite for the date range."""
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(mask_s2_clouds)
    )
    return collection.median().clip(roi)


def export_composite(image, roi, label, output_dir):
    """Export a composite image to a local GeoTIFF via geemap."""
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"s2_{label}.tif")
    if os.path.exists(out_path):
        print(f"  [skip] {out_path} already exists")
        return out_path

    # Export bands: B4 (Red), B3 (Green), B2 (Blue), B8 (NIR) — needed for NDWI
    vis_image = image.select(["B4", "B3", "B2", "B8"])
    print(f"  Exporting {label} → {out_path}")
    geemap.ee_export_image(
        vis_image,
        filename=out_path,
        scale=10,
        region=roi.getInfo()["coordinates"],
        file_per_band=False,
    )
    return out_path


GEE_PROJECT = "shoreline-extraction-498213"


def authenticate():
    ee.Authenticate()
    ee.Initialize(project=GEE_PROJECT)
    print("Authentication successful.")


def main(lon=DEFAULT_LON, lat=DEFAULT_LAT, buffer=BUFFER_M):
    print("Initializing Earth Engine...")
    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception as e:
        print(f"Init failed: {e}")
        print("Not authenticated. Run: python src/gee_fetch.py --auth")
        return

    roi = ee.Geometry.Point([lon, lat]).buffer(buffer)
    print(f"ROI: {lon}, {lat} with {buffer}m buffer")

    exported = []
    for start, end in DATE_RANGES:
        label = start[:4]  # year
        print(f"Processing {label} ({start} → {end})...")
        composite = get_s2_composite(roi, start, end)
        path = export_composite(composite, roi, label, OUTPUT_DIR)
        exported.append((label, path))

    print(f"\nDone. {len(exported)} images in {OUTPUT_DIR}")
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth", action="store_true", help="Authenticate with GEE")
    parser.add_argument("--lon", type=float, default=DEFAULT_LON)
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT)
    parser.add_argument("--buffer", type=int, default=BUFFER_M)
    args = parser.parse_args()

    if args.auth:
        authenticate()
    else:
        main(args.lon, args.lat, args.buffer)
