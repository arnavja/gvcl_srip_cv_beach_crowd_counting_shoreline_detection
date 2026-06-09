# Shoreline Extraction from Beach Monitoring Data

Extracts and tracks the waterline (shoreline) from Sentinel-2 satellite imagery and beach monitoring videos. Computes beach width trend over time.

## Setup

```bash
pip install earthengine-api geemap rasterio opencv-python numpy matplotlib shapely
```

## Quick demo (no GEE auth needed)

```bash
python src/demo_synthetic.py
# outputs/ will contain shoreline_2020–2024.png and beach_width_trend.png
```

## With real GEE satellite data

```bash
# 1. Authenticate (one-time)
python src/gee_fetch.py --auth

# 2. Fetch Sentinel-2 imagery for a beach (default: Marina Beach, Chennai)
python src/gee_fetch.py --lon 80.2707 --lat 13.0500

# 3. Run shoreline extraction on all exported images
python src/shoreline_extract.py --batch data/gee_exports/
```

## With beach monitoring video (when prof shares data)

```bash
python src/video_pipeline.py --video data/beach.mp4 --every 5
# outputs: annotated video + per-frame width CSV + width timeseries plot
```

## Pipeline

```
Input (GeoTIFF or video)
  │
  ▼
NDWI = (Green − NIR) / (Green + NIR)   ← satellite
     = (Green − Red)  / (Green + Red)   ← RGB video (approx)
  │
  ▼
Otsu threshold  →  water / land mask
  │
  ▼
Morphological cleanup (close + open)
  │
  ▼
Contour extraction  →  shoreline polyline
  │
  ▼
Transect beach width  →  trend plot
```

## Project structure

```
src/
  gee_fetch.py          GEE data retrieval (Sentinel-2)
  shoreline_extract.py  Core extraction pipeline
  video_pipeline.py     Frame-by-frame video processing
  demo_synthetic.py     End-to-end demo with synthetic data
data/
  gee_exports/          Downloaded GeoTIFFs (gitignored)
outputs/                All plots, annotated videos, CSVs
```
