# Beach Monitoring via Computer Vision — Progress Report

**Project:** Crowd counting, person re-identification, shoreline extraction, and
water-danger detection on beach surveillance footage
**Datasets:** Rushikonda beach (March 2023) · Kozhikode / IPC fisheye camera (Feb 2024)
**Status:** work-in-progress — this report covers everything completed so far.

---

## 1. Overview

The project builds an end-to-end pipeline that, from raw beach CCTV frames, can:

1. **Count people** reliably, including small far-field figures near the waterline.
2. **Re-identify** each person with a persistent ID across frames (ReID / tracking).
3. **Extract the shoreline** — the sea/sand boundary — with no manual annotation.
4. **Classify danger** — flag every person as DANGER (in the water), CAUTION (at the
   water's edge), or SAFE (on dry sand), and measure per-person time spent in the water.

Two camera datasets were processed. The methodology was developed on the Rushikonda
footage and then adapted to the more challenging Kozhikode fisheye camera.

---

## 2. Foundational work — shoreline extraction from satellite & video

Before the crowd-counting/danger pipeline, the project started with a standalone
shoreline-extraction track, aimed at tracking coastline change over time:

- **Satellite pipeline (`shoreline_extraction/`):** fetches Sentinel-2 imagery via
  Google Earth Engine for a given lon/lat, then applies the classical NDWI → Otsu →
  contour pipeline to trace the shoreline and compute beach width per image. Produces
  a multi-year shoreline overlay (2020–2024) and a beach-width trend plot. A synthetic
  demo path (`demo_synthetic.py`) validates the method without needing GEE auth or
  real data.
- **Video pipeline (`shoreline_extraction/src/video_pipeline.py`):** the same
  extraction logic adapted to run frame-by-frame on monitoring video, producing an
  annotated video plus a per-frame width CSV and timeseries — the direct ancestor of
  the temporal-median shoreline method used later in the danger-detection pipeline.
- **YOLOv8-seg shoreline segmentation (`yolo_madrid/`, `yolo_shoreline_package/`):**
  a deep-learning alternative to the classical NDWI method. Coastline masks from the
  MADRID dataset were converted to YOLO polygon labels and used to train a YOLOv8-seg
  model (Kaggle and Colab notebooks), giving a learned segmentation baseline to compare
  against the classical approach. Trained weights and validation predictions/metrics
  (confusion matrix, results curves) are included.

## 3. Foundational work — tower-view crowd detection

Before the 4-day Rushikonda dataset, an earlier prototype (`beach_crowd/`) established
the detection approach on tower-view footage:

- Frame extraction from raw `.avi` video with EXIF timestamps preserved per frame.
- Progressively refined detectors: naive whole-image YOLO → **tiled YOLO** over the
  beach band (to catch the 10–20 px people that whole-image detection misses) →
  **tiled RT-DETR** as a transformer alternative.
- A YOLO + RT-DETR **consensus pseudo-ground-truth** generator — the direct precursor
  of the 3-model consensus method used for the Rushikonda dataset (Section 4).
- Frames re-stitched into annotated MP4 for review.

This is where the core ideas — tiling for small far-field people, and multi-detector
consensus for GT without manual labels — were first developed and validated, before
being scaled up to the full 4-day Rushikonda dataset and later the Kozhikode camera.

## 4. Crowd counting & pseudo-ground-truth generation

Because no human-labelled counts exist for this footage, ground truth was generated
automatically through **multi-detector consensus**:

- Three independent detectors: **YOLOv8s**, **RT-DETR-L**, and **HF-DETR** (CC-DETR).
- A detection is accepted only if it is confirmed by the **intersection** of the models
  (IoU ≥ 0.25); boxes seen by a single model are discarded as false positives.
- Surviving detections are fused with a confidence-weighted box average
  (Weighted-Boxes-Fusion).
- **6 multi-scale crop passes** catch tiny background people: native, 2×/3× upscales of
  the full frame, horizon band, and left/right side crops, merged per-model with NMS.

This consensus set serves as pseudo-GT for evaluating and refining the counters.

## 5. Person re-identification (ReID)

- Each detected crop is embedded by **OSNet** into a 512-dimensional appearance vector.
- A custom **greedy cosine tracker** assigns persistent IDs: a detection matches an
  active track if cosine distance < 0.35.
- Matched track features are updated by an exponential moving average
  (0.7 × new + 0.3 × old).
- Tracks unseen for 15 s (30 frames) are dropped; tracks shorter than 2 s are removed
  afterward as false positives.

**Rushikonda unique-person counts:** Day 1 — 73 · Day 2 — 104 · Day 3 — 122 · Day 4 — 115.

## 6. Shoreline extraction (video danger pipeline)

Two complementary methods, both fully unsupervised (no trained model):

- **Water-index method (default):** on a temporal-median frame (median of 40 frames, so
  moving people and waves vanish), compute NDWI = (Green − Red)/(Green + Red) per pixel;
  water scores high. Otsu thresholding separates water from sand. A secondary Blue > Red
  filter removes vegetation (trees also score high on NDWI). Morphology cleans the mask,
  and a per-column polyline is traced at the sea/sand boundary and smoothed. Tidal-pool
  and haze/shadow columns are rejected and interpolated from neighbours.
- **Sand-based method:** trace the top edge of the sand instead of the water. Robust
  where direct sun glare off the water breaks the water index (relevant to the evening
  Kozhikode session).

## 7. Danger classification

- Each person's **foot position** (bottom-centre of the box) is compared to the shoreline
  at that column.
- **DANGER** — foot past the shoreline, in the water.
- **CAUTION** — within a small band at the water's edge.
- **SAFE** — on dry sand.
- Persistent track IDs accumulate **per-person time in the water** across the session.

---

## 8. Datasets & results

### 8.1 Rushikonda (March 2023, 4 days)

| Day | Unique people | In water (danger) |
|-----|---------------|-------------------|
| 1   | 74            | 64                |
| 2   | 105           | 96                |
| 3   | 124           | 117               |
| 4   | 115           | 103               |

### 8.2 Kozhikode — IPC fisheye camera (02-02-2024)

Same pipeline adapted to the fisheye camera. Detection uses **tiled inference**
(full frame + a 2×3 grid of overlapping tiles at 1280 px, merged with cross-tile NMS)
so small far-field people are seen at higher effective resolution; a person-shape filter
(boxes must be taller than wide) rejects cars and umbrellas.

Two detectors were compared on the **same** pipeline (identical ReID, shoreline, zones):

| Session  | Detector   | Unique people | In water (danger) | Avg det/frame |
|----------|-----------|---------------|-------------------|---------------|
| Morning  | YOLOv8s   | 41            | 30                | 17.7          |
| Morning  | RT-DETR-L | 59            | 55                | 35.4          |
| Evening  | YOLOv8s   | 51            | 33                | 16.7          |
| Evening  | RT-DETR-L | 98            | 91                | 70.9          |

**Finding:** RT-DETR-L (a transformer detector) roughly doubles the detection rate,
mostly by recovering small, distant people near the waterline that YOLOv8s misses. This
raises both the unique-person and in-water counts substantially. Note that with a single
detector (no 3-model consensus on this dataset), false positives are suppressed only by
the confidence threshold and person-shape filter, so RT-DETR counts may run slightly hot.

---

## 9. Code

Pushed to the project repository
(`gvcl_srip_cv_beach_crowd_counting_shoreline_detection`):

| File | Purpose |
|------|---------|
| `crowd_counting/aprajita_reid_danger.py`  | Kozhikode ReID + danger pipeline (YOLOv8 detector) |
| `crowd_counting/aprajita_rtdetr_danger.py`| Same pipeline with RT-DETR-L detector |
| `crowd_counting/reid_from_consensus.py`   | OSNet feature extraction + greedy cosine tracker |
| `crowd_counting/shoreline_filter.py`      | Temporal-median, water-index & sand-based shoreline |
| `crowd_counting/danger_zone.py`           | DANGER/CAUTION/SAFE classification |
| `crowd_counting/person_reid.py`, `refine_counts.py`, `temporal_analysis.py` | ReID, count refinement, per-track temporal stats |

**External methods referenced:** RT-DETR (github.com/lyuwenyu/RT-DETR) ·
Ultralytics YOLOv8 (github.com/ultralytics/ultralytics) ·
OSNet / deep-person-reid (github.com/KaiyangZhou/deep-person-reid) ·
OpenCV (github.com/opencv/opencv-python) ·
Weighted-Boxes-Fusion (github.com/ZFTurbo/Weighted-Boxes-Fusion) ·
shoreline method: CoastSat (github.com/kvos/CoastSat) · NDWI: McFeeters (1996).

## 10. Presentations

- `presentations/ReID_Beach.pptx` — person re-identification results.
- `presentations/Danger_Beach.pptx` / `Danger_Beach_v2.pptx` — danger detection, both
  datasets, with embedded timelapse videos and the RT-DETR comparison slides.

---

## 11. Next steps

- Extend Kozhikode to a true **2-model consensus** (YOLO ∩ RT-DETR) for counts directly
  comparable to the Rushikonda methodology.
- Quantitative evaluation of ReID (ID switches, track fragmentation) against a small
  hand-labelled subset.
- Validate danger-zone accuracy against manually reviewed water-entry events.
