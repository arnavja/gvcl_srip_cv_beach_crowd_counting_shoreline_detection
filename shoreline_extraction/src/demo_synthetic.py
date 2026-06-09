"""
Demo: run the full shoreline extraction pipeline on synthetic beach images.
No GEE auth required. Generates outputs/shoreline_*.png and beach_width_trend.png.

Run: python src/demo_synthetic.py
"""

import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from shoreline_extract import (
    compute_ndwi, otsu_threshold, clean_mask,
    extract_shoreline_contour, estimate_beach_width,
    visualise_and_save, plot_beach_width_trend,
)

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"


def make_synthetic_beach(width=400, height=300, water_fraction=0.45, noise=0.05, seed=0):
    """
    Generate a synthetic beach image:
    - Top portion: water (blue-ish, high Green, low Red)
    - Bottom portion: sand (yellow-ish)
    Returns (rgb uint8, ndwi float)
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.float32)

    # Wavy shoreline
    shoreline = np.array([
        int((water_fraction + 0.05 * np.sin(2 * np.pi * x / width * 3)) * height)
        for x in range(width)
    ])

    for y in range(height):
        for x in range(width):
            if y < shoreline[x]:
                # Water: G > R, somewhat blue
                img[y, x] = [0.10 + rng.random() * 0.05,
                              0.30 + rng.random() * 0.08,
                              0.55 + rng.random() * 0.10]
            else:
                # Sand: warm yellow
                img[y, x] = [0.75 + rng.random() * 0.10,
                              0.65 + rng.random() * 0.10,
                              0.40 + rng.random() * 0.10]

    rgb = (img * 255).clip(0, 255).astype(np.uint8)

    # Approximate NDWI from G and R (simulating Green + NIR unavailable)
    g = img[:, :, 1]
    r = img[:, :, 0]
    denom = g + r
    denom[denom == 0] = 1e-6
    ndwi = (g - r) / denom

    return rgb, ndwi


def main():
    # Simulate 5 years of beach images with gradually shrinking beach (erosion)
    years = [2020, 2021, 2022, 2023, 2024]
    year_widths = {}

    for i, year in enumerate(years):
        # Water fraction increases slightly each year → beach erosion
        water_frac = 0.42 + i * 0.025
        rgb, ndwi = make_synthetic_beach(water_fraction=water_frac, seed=i)

        mask    = clean_mask(otsu_threshold(ndwi))
        contour = extract_shoreline_contour(mask)
        widths  = estimate_beach_width(mask)

        visualise_and_save(rgb, mask, contour, widths, str(year), OUTPUT_DIR)
        year_widths[str(year)] = widths
        print(f"  {year}: mean beach width = {np.mean([w for _, w in widths]):.1f} px")

    slope = plot_beach_width_trend(year_widths, OUTPUT_DIR)
    print(f"\nBeach width trend: {slope:+.2f} px/year  (negative = erosion)")
    print(f"All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
