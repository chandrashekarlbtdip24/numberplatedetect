"""Centralized configuration and paths for the ANPR project."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
IS_VERCEL = bool(os.environ.get("VERCEL"))

# On Vercel serverless functions, only /tmp is writable.
if IS_VERCEL:
    CACHE_DIR = Path("/tmp/anpr_cache")
    OUTPUTS_DIR = Path("/tmp/anpr_outputs")
else:
    CACHE_DIR = ROOT_DIR / ".cache"
    OUTPUTS_DIR = ROOT_DIR / "outputs"

# Keep all ML caches and temp files off C:\ locally and in /tmp on Vercel
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
if not IS_VERCEL:
    os.environ.setdefault("TMP", str(CACHE_DIR / "tmp"))
    os.environ.setdefault("TEMP", str(CACHE_DIR / "tmp"))

DATASET_DIR = ROOT_DIR / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
DATASET_STATS = DATASET_DIR / "stats.json"

MODELS_DIR = ROOT_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best.pt"
DEFAULT_ONNX_PATH = MODELS_DIR / "best.onnx"
MODEL_METRICS_PATH = MODELS_DIR / "metrics.json"

RUNS_DIR = ROOT_DIR / "runs"

SOURCE_DATASETS = [
    {
        "name": "kaggle_license_plate_data",
        "root": Path(r"C:\new_dataset\archive\License-Plate-Data"),
        "splits": ["train", "test"],
    },
    {
        "name": "roboflow_license_plate_detector",
        "root": Path(r"C:\new_dataset\License Plate Detector.v1i.yolov8 (1)"),
        "splits": ["train", "valid", "test"],
    },
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "license_plate"}

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMGSZ = 416
