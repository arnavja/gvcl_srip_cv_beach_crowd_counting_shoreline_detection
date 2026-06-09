# Shoreline Extraction from Beach Monitoring Imagery

Automated extraction of the shoreline (the white foamy surf line) from beach
monitoring images, using classical image processing and deep-learning
segmentation. Target site: **Rushikonda Beach, Visakhapatnam**; goal: a model
that generalizes across beaches.

> ⚠️ **Data is not included in this repo.** The Rushikonda monitoring imagery is
> shared privately by the research group and is **not** redistributed here.
> Public practice datasets are linked below and downloaded by the scripts.

---

## Repository layout

```
shoreline_extraction/      Classical baseline + Google Earth Engine retrieval
  src/
    gee_fetch.py           Fetch Sentinel-2 imagery from GEE
    shoreline_extract.py   NDWI -> Otsu -> contour -> beach-width pipeline
    video_pipeline.py      Frame-by-frame shoreline tracking for videos
    demo_synthetic.py      End-to-end demo on synthetic data (no GEE needed)

yolo_madrid/               YOLOv8-seg shoreline segmentation experiment
  convert_madrid_to_yolo.py  Convert coastline masks -> YOLO polygon labels
  madrid_yolo_kaggle.ipynb   Training notebook (Kaggle GPU)
  madrid_yolo_colab.ipynb    Training notebook (Google Colab)
```

(Folders for data, outputs, trained models, and run artifacts are git-ignored.)

---

## Datasets (downloaded by the scripts, not stored here)

| Dataset | Type | Link |
|---|---|---|
| SCLabels | Ground-camera shoreline labels (CoastSnap) | https://zenodo.org/records/10159978 |
| MADRID | High-res drone coastline imagery + masks | https://zenodo.org/records/14870761 |

Both are CC BY 4.0 — cite the original authors if you use them.

---

## Quick start

```bash
pip install ultralytics opencv-python numpy matplotlib rasterio earthengine-api geemap

# Classical baseline demo (no GPU / no auth needed)
python shoreline_extraction/src/demo_synthetic.py

# Train YOLOv8-seg: open yolo_madrid/madrid_yolo_kaggle.ipynb on Kaggle
# (set Accelerator = GPU T4, Internet = On, Run All)
```

---

## Results so far

**YOLOv8-seg on MADRID** (50 epochs, T4 GPU):

| Metric | Box (localization) | Mask (pixel-precise) |
|---|---|---|
| mAP50 | 0.98 | 0.37 |

The model locates the shoreline very well but is only moderate at pixel-precise
masks — a known limitation of representing a thin coastline as a polygon band.
**Next step: U-Net**, which is better suited to precise thin-line segmentation.

---

## Method summary

1. **NDWI** (classical) separates water from land for a baseline shoreline.
2. **YOLOv8-seg** (deep learning) detects + segments the shoreline as a region.
3. **U-Net / U-Net++** (planned) for precise per-pixel shoreline masks.
