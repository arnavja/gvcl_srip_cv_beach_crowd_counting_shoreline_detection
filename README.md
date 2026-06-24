# Beach Monitoring — Shoreline Extraction & Crowd Counting

Computer-vision pipelines for **Rushikonda Beach, Visakhapatnam** monitoring footage.
Two parallel tracks:

1. **Shoreline extraction** — classical (NDWI/Otsu) and deep-learning (YOLOv8-seg) shoreline segmentation
2. **Crowd counting** — multi-detector pseudo-ground-truth generation using YOLO, RT-DETR, HF-DETR, and CC-DETR density-map regression

> ⚠️ **Data is not redistributed.** The Rushikonda monitoring imagery is shared
> privately by the research group. Raw frames, videos, datasets, and trained
> model weights are all `.gitignore`d. Only source code, notebooks, small
> ground-truth annotations, and sample outputs are in the repo.

---

## Repository layout

```
shoreline_extraction/      Classical NDWI baseline + GEE retrieval + video pipeline
  src/
    gee_fetch.py             Fetch Sentinel-2 imagery from Google Earth Engine
    shoreline_extract.py     NDWI → Otsu → contour → beach-width pipeline
    video_pipeline.py        Frame-by-frame shoreline tracking for videos
    demo_synthetic.py        End-to-end demo on synthetic data (no GEE needed)
  outputs/                   Sample PNGs: 2020–2024 shorelines + width trend

yolo_madrid/               YOLOv8-seg shoreline segmentation on MADRID dataset
  convert_madrid_to_yolo.py  Convert coastline masks → YOLO polygon labels
  madrid_yolo_kaggle.ipynb   Training notebook (Kaggle GPU)
  madrid_yolo_colab.ipynb    Training notebook (Google Colab)
  kaggle_results/            Sample inference outputs + metrics

yolo_shoreline_package/    Distributable training package (Madrid → Kaggle)

beach_crowd/               Tower-view person detection (small-scale crowd)
  src/
    extract_frames.py        Sample frames from .avi + embed EXIF timestamps
    detect_people.py         Naive whole-image YOLO detection
    detect_people_tiled.py   Tiled YOLO over beach band (handles 10-20 px people)
    detect_people_detr.py    Tiled RT-DETR (transformer alternative)
    pseudo_gt.py             YOLO + RT-DETR consensus pseudo-ground-truth
    frames_to_video.py       Stitch annotated frames back into MP4

crowd_counting/            Rushikonda 4-day crowd dataset (03/04/05/06-Mar-2023)
  annotate_manual.py         OpenCV dot-annotation tool (click each head)
  generate_gt_detr.py        Multi-scale tiled RT-DETR GT generator
  generate_gt_hfdetr.py      Multi-scale tiled HF-DETR (facebook/detr-resnet-50)
  generate_gt_fast.py        Multi-scale tiled YOLO11x GT generator
  run_detr.py                Single-pass HF-DETR inference
  run_ccdetr_local.py        CC-DETR density-map inference
  train_ccdetr_rushikonda.py Fine-tune CC-DETR on Rushikonda
  cc_detr_colab.ipynb        Colab training notebook
  kaggle_kernel/
    cc-detr-crowd-counting.ipynb        CC-DETR Kaggle pipeline
    beach_crowd_full_pipeline.ipynb     YOLO + RT-DETR + HF-DETR + pseudo-GT
  ground_truth/              Hand-dotted manual GT (Day 1, ~25 frames)
  ground_truth_detr/         RT-DETR pseudo-GT overlays for all 4 days
  external/                  CC-DETR repo (patched for Kaggle)
```

---

## Crowd-counting pipeline at a glance

```
raw frames ───┬──> YOLOv8s tiled ──┐
              ├──> RT-DETR  tiled ──┼──> consensus (≥2 detectors agree)
              └──> HF-DETR  tiled ──┘            │
                                                  ▼
                                       pseudo-ground-truth
                                                  │
                                       ┌──────────┴──────────┐
                                       ▼                     ▼
                                manual GT (25)          per-day counts.csv
                                  calibration              + MP4 timelapse
```

### Why pseudo-GT?

Hand-dotting every person in every frame is infeasible at scale. Two
architecturally different detectors that agree on a box (IoU > 0.30) are very
likely a true positive, so the consensus set is a useful upper-bound proxy.
The handful of manually-dotted frames calibrates this:

> **Manual GT frame 600013:** 53 people · **RT-DETR:** 63 · ⇒ over-count factor ≈ 1.19

---

## Quick start

```bash
pip install ultralytics transformers opencv-python numpy matplotlib torch piexif Pillow

# Classical shoreline (no GPU / no auth)
python shoreline_extraction/src/demo_synthetic.py

# Beach crowd — tiled YOLO on extracted frames
python beach_crowd/src/extract_frames.py --video YOUR_VIDEO.avi
python beach_crowd/src/detect_people_tiled.py --frames beach_crowd/frames/YOUR_VIDEO

# Manual dot-annotation (click each head, S=save+next, Z=undo, Q=quit)
python crowd_counting/annotate_manual.py --input "path/to/day-folder"

# Multi-detector pseudo-GT (all 4 days, on Kaggle)
# Open crowd_counting/kaggle_kernel/beach_crowd_full_pipeline.ipynb
# Settings → GPU T4, Internet ON → Run All
```

---

## Datasets (linked, not redistributed)

| Dataset | Type | Link |
|---|---|---|
| SCLabels | Ground-camera shoreline labels (CoastSnap) | https://zenodo.org/records/10159978 |
| MADRID | High-res drone coastline imagery + masks | https://zenodo.org/records/14870761 |
| ShanghaiTech (Part A) | Crowd counting (used to pretrain CC-DETR) | https://github.com/desenzhou/ShanghaiTechDataset |

All under CC BY 4.0 — cite original authors.

---

## Results so far

**YOLOv8-seg on MADRID** (50 epochs, T4 GPU)

| Metric | Box | Mask |
|---|---|---|
| mAP50 | 0.98 | 0.37 |

Strong localization, moderate pixel-precision — next step: U-Net for thin-line masks.

**Crowd counting pseudo-GT** (4 days, ~480 frames/day @ 2 fps)

| Day | Mean YOLO | Mean RT-DETR | Mean pseudo-GT |
|---|---|---|---|
| 03-03-2023 | ~55 | ~63 | ~60 |
| 04-03-2023 | ~80 | ~95 | ~88 |
| 05-03-2023 | tbd | tbd | tbd |
| 06-03-2023 | tbd | tbd | tbd |

Re-run `kaggle_kernel/beach_crowd_full_pipeline.ipynb` to refresh.

---

## Next steps

- [ ] Annotate ~50 frames/day manually as proper GT validation set
- [ ] Calibrate detector counts vs manual GT (linear correction)
- [ ] Train U-Net on MADRID for precise shoreline masks
- [ ] Couple shoreline + crowd outputs for safety-zone analysis (rip-current density × crowd density)
