# Object Detection & Tracking with YOLO and ByteTrack

> Detect, identify and follow objects through video: a fine-tuned YOLO detector combined with ByteTrack multi-object tracking.

<!-- Replace with a GIF of your tracker in action (keep it under ~10 MB) -->
<p align="center">
  <img src="assets/demo.gif" alt="Tracking demo" width="720">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Ultralytics-YOLO-111F68" alt="Ultralytics YOLO">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/status-in%20progress-orange" alt="Status">
</p>

---

## Overview

Object **detection** finds what is in a single frame. Object **tracking** goes further: it gives each object a persistent identity, so the same object keeps the same ID as it moves through a video.

This project builds a complete pipeline that:

1. Fine-tunes a pre-trained YOLO model on a custom dataset (**[DATASET NAME]**, [N] classes)
2. Tracks every detection across frames with **ByteTrack**
3. Produces annotated output video plus analytics (object counts over time, spatial heatmaps)
4. Evaluates both stages with standard metrics: **mAP** for detection and **MOTA / IDF1** for tracking

**Why this dataset?** _[One or two sentences on why you chose this domain and what makes it interesting or hard: small objects, occlusion, camera motion, etc.]_

---

## Pipeline

```
Video input
    │
    ▼
Frame extraction ── OpenCV
    │
    ▼
Detection ───────── Fine-tuned YOLO  →  boxes, classes, confidences
    │
    ▼
Tracking ────────── ByteTrack        →  persistent object IDs
    │
    ▼
Visualisation ───── boxes, labels, IDs, trails
    │
    ▼
Output video  +  analytics (counts over time, heatmap)
```

---

## Results

### Detection: pre-trained baseline vs fine-tuned

Evaluated on the held-out test set of [DATASET NAME].

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS (CPU) | FPS (GPU) |
|---|---|---|---|---|---|---|
| YOLO pre-trained (COCO) | – | – | – | – | – | – |
| YOLO fine-tuned (n) | – | – | – | – | – | – |
| YOLO fine-tuned (s) | – | – | – | – | – | – |

### Tracking

| Sequence | MOTA | IDF1 | ID switches |
|---|---|---|---|
| – | – | – | – |

### Failure analysis

_[Show 3–5 example frames where the model got it wrong, with a short explanation of why (e.g. heavy occlusion, motion blur, class confusion) and what might fix it.]_

---

## Repository structure

```
├── assets/          # GIFs and images for this README
├── configs/         # dataset YAML and tracker configs
├── notebooks/       # Colab / Kaggle training notebooks
├── notes/           # write-ups on detection and tracking concepts
├── results/         # metrics, plots and confusion matrices
├── src/
│   ├── detect.py    # run detection on images or video
│   ├── track.py     # detection + ByteTrack tracking
│   ├── train.py     # fine-tuning script
│   └── analytics.py # counts over time and heatmaps
├── requirements.txt
└── README.md
```

---

## Getting started

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/[YOUR-USERNAME]/[REPO-NAME].git
cd [REPO-NAME]
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This installs the CPU build of PyTorch, which is enough to run inference on images and video. For training, see [Training on a GPU](#training-on-a-gpu).

### 3. Run tracking on a video

```bash
python src/track.py --source path/to/video.mp4 --weights weights/best.pt
```

The annotated video is saved to `outputs/`.

---

## Training on a GPU

Fine-tuning was done on a free cloud GPU ([Google Colab / Kaggle]). The notebook in `notebooks/` clones this repo, downloads the dataset and runs:

```bash
python src/train.py --data configs/dataset.yaml --model yolov8n.pt --epochs 100 --imgsz 640
```

Training runs were tracked with [Weights & Biases](https://wandb.ai/): _[link to your public W&B project]_

---

## Metrics explained

| Metric | What it measures |
|---|---|
| **IoU** | Overlap between a predicted box and the ground-truth box |
| **mAP@0.5** | Mean average precision across classes, counting a detection as correct at IoU ≥ 0.5 |
| **mAP@0.5:0.95** | mAP averaged over stricter IoU thresholds from 0.5 to 0.95 |
| **Precision / Recall** | Share of detections that are correct / share of real objects that were found |
| **MOTA** | Multi-Object Tracking Accuracy: combines misses, false positives and ID switches |
| **IDF1** | How consistently each object keeps the same ID over its whole track |

---

## Limitations

- _[e.g. Tracking metrics were computed on MOT17 sequences because the custom dataset has no ground-truth tracks]_
- _[e.g. Performance drops on small or heavily occluded objects]_
- _[e.g. CPU inference is below real time]_

## Next steps

- [ ] Interactive demo on Hugging Face Spaces (Gradio)
- [ ] Re-identification features to reduce ID switches after long occlusions
- [ ] Model export to ONNX for faster CPU inference

---

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [ByteTrack](https://github.com/ifzhang/ByteTrack): Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022
- [Roboflow Universe](https://universe.roboflow.com/) for the dataset
- [MOTChallenge](https://motchallenge.net/) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) for tracking evaluation

## License

Released under the AGPL-3.0 license, in line with the Ultralytics YOLO library it builds on.
