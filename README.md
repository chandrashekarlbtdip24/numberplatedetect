# ANPR Vision — Number Plate Detection & Recognition (YOLOv8 + RapidOCR)

Rebuilt from the raw datasets in `C:\new_dataset` (original source folder left untouched).

## What Changed From the Original Folder
- **No pre-trained `.pt` file existed** in `C:\new_dataset` (nor inside the `TEMP` zip archives); the old `Automatic_Number_Plate_Detection_Recognition_YOLOv8-main` repo instructed downloading `best.pt` externally via `gdown`.
- **Both datasets were merged, validated, and deduplicated** (removing exact MD5 and near-duplicate perceptual-hash images so train/val/test have zero leakage):
  - Kaggle `License-Plate-Data`: 433 raw images
  - Roboflow `License Plate Detector.v1i.yolov8`: 390 raw images
  - Total raw: **823** → removed **169 duplicates** → **654 unique images** (`511` train / `78` val / `65` test)
- **Built on `D:\number_plate_detection`** because `C:\` had only ~0.4 GB free disk space. All Python packages, model caches, temp files, and training outputs stay inside `D:\number_plate_detection`.
- **Modernized stack**: Ultralytics YOLOv8n + ONNXRuntime RapidOCR (fast CPU OCR with multi-variant preprocessing & Indian plate format scoring) + FastAPI web app (Image, Video, Live Webcam, Model & Dataset metrics) + CLI.

## Quick Start

### 1. Launch the Web App
Double-click [`start_app.bat`](start_app.bat) or run:
```powershell
cd D:\number_plate_detection
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

Features:
- **Image tab**: Drag-and-drop upload, one-click held-out test samples, bounding-box overlay, cropped plate previews, OCR text badge, Indian format indicator, confidence bars, JSON export.
- **Video tab**: Upload MP4/AVI/MOV/MKV/WEBM, configurable frame skip & max frames, annotated video output, deduplicated unique plate table with timestamps, CSV download.
- **Live Webcam tab**: Real-time browser camera detection overlay + rolling unique plate log.
- **Model & Dataset tab**: Held-out test metrics (`mAP@50`, `mAP@50-95`, precision, recall), dataset audit, and training curves.

### 2. CLI Usage
```powershell
$py = "D:\number_plate_detection\.venv\Scripts\python.exe"

# Model and dataset info
& $py cli.py info

# Single image
& $py cli.py image "path\to\car.jpg" --save-crops

# Folder of images
& $py cli.py batch "path\to\folder"

# Video file (writes annotated MP4 + CSV + JSON log)
& $py cli.py video "path\to\traffic.mp4" --frame-skip 4

# Live webcam (OpenCV window, press 'q' to quit)
& $py cli.py webcam --camera 0
```

### 3. Retrain or Swap in Your Own Weights
- **Use an existing `best.pt`**: Copy it to `D:\number_plate_detection\models\best.pt` (the web app hot-reloads automatically) or pass `--model path\to\best.pt` to `cli.py`.
- **Retrain longer / higher resolution** (e.g. on a GPU machine or overnight on CPU):
```powershell
$py = "D:\number_plate_detection\.venv\Scripts\python.exe"
& $py scripts\train.py --epochs 80 --imgsz 640 --batch 16 --device cpu --export-onnx
```
- **Rebuild the dataset** from `C:\new_dataset`:
```powershell
& $py scripts\prepare_dataset.py
```

## Project Structure
```text
D:\number_plate_detection\
├── app.py                  # FastAPI server & REST endpoints
├── cli.py                  # Command-line tool (image, batch, video, webcam, info)
├── start_app.bat           # One-click launcher (keeps caches on D:\)
├── requirements.txt
├── src/
│   ├── config.py           # Paths & cache env vars
│   ├── detector.py         # YOLOv8 detector wrapper & drawing utilities
│   ├── ocr.py              # RapidOCR engine with preprocessing & Indian plate rules
│   └── pipeline.py         # Image and video processing pipelines
├── scripts/
│   ├── prepare_dataset.py  # Merge, validate, deduplicate, split datasets
│   └── train.py            # YOLOv8 training, test evaluation & ONNX export
├── static/                 # Web UI (index.html, styles.css, app.js)
├── dataset/                # Clean merged YOLOv8 dataset + data.yaml + stats.json
├── models/                 # Trained best.pt, best.onnx, metrics.json, plots
└── outputs/                # Generated annotated images/videos/logs
```
