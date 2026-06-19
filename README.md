# Computer Vision & Object Detection Engineering — 16-Week Internship

A learning workspace by **Eljan** for an internship programme in Computer Vision
and Object Detection. The goal of the programme is a **real-time object detector
trained on a 50,000-image dataset**, built from the ground up: classical CV first,
then deep learning.

> **Learning principle:** the "implement-from-scratch" tasks (manual CLAHE, IoU/NMS
> by hand, custom CNN) are the point. Use libraries to *check* your work, not to
> *replace* the learning.

## Technical stack

- **Python**, **NumPy** — foundations
- **OpenCV** — classical computer vision (Phase 1)
- **PyTorch** — deep learning (Phase 2)
- **YOLOv10** — real-time object detection (the final goal)

## Repository layout

```
phase1-classical-cv/      Weeks 1-8  (OpenCV, math foundations)
  week01-image-arithmetic-color/
  week02-spatial-filtering/
  ...
phase2-deep-learning/     Weeks 9-16 (PyTorch, object detection)
  week09-pytorch-foundations/
  ...
```

Each week folder contains:
- `README.md` — concept notes, the assignment brief, and a guided walkthrough
- starter code with `TODO`s for you to implement
- your deliverables

## The plan at a glance

### Phase 1 — Classical Computer Vision (Weeks 1-8)

| Wk | Topic | Assignment | Status |
|----|-------|-----------|--------|
| 1 | Image arithmetic & color geometry | Manual CLAHE (NumPy only) | In progress |
| 2 | Spatial filtering & kernels | Noise suppression pipeline | Not started |
| 3 | Geometric invariance & warping | Document rectification | Not started |
| 4 | Edge gradients & structure | Industrial feature extractor | Not started |
| 5 | Segmentation & instance logic | Overlapping object counter (Watershed) | Not started |
| 6 | Classic motion tracking | Multi-object centroid tracker | Not started |
| 7 | High-performance video | Low-latency threaded streamer | Not started |
| 8 | **Capstone** | Autonomous parking-slot detector (no NN) | Not started |

### Phase 2 — Deep Learning & PyTorch (Weeks 9-16)

| Wk | Topic | Assignment | Status |
|----|-------|-----------|--------|
| 9  | PyTorch foundations | Custom 10-layer CNN on CIFAR-10 | Not started |
| 10 | Backbones & transfer learning | ResNet50 vs MobileNetV3 shootout | Not started |
| 11 | Detection theory (IoU/NMS) | IoU + NMS from scratch | Not started |
| 12 | Data engineering | 50k-image pipeline (clean/split/load) | Not started |
| 13 | Augmentation & robustness | 5-variation robustness generator | Not started |
| 14 | Scale training & monitoring | YOLO-50k training run | Not started |
| 15 | Pruning & optimization | TensorRT/ONNX edge optimizer | Not started |
| 16 | **Final project** | Real-time YOLO-50k deployment (>30 FPS) | Not started |

## Hardware notes

- **Local laptop (Ryzen 7, 16GB RAM):** great for all of Phase 1 and the lighter
  Phase 2 weeks (CIFAR-10 CNN, IoU/NMS, data engineering).
- **Cloud GPU (Colab / Kaggle / rented instance):** required for Weeks 14-16
  (50k-image training, DDP, TensorRT). We'll plan this around Week 12.

## Reference library

- **[Szeliski]** *Computer Vision: Algorithms and Applications* (2nd Ed, 2022)
- **[Bradski]** *Learning OpenCV 4* — Kaehler & Bradski
- **[PyTorch Docs]** Official PyTorch tutorials (pytorch.org/tutorials)
- **[Elgendy]** *Deep Learning for Vision Systems*

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
