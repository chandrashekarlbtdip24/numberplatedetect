"""FastAPI web application for Automatic Number Plate Detection & Recognition."""

from __future__ import annotations

import json
import sys
import threading
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATASET_DIR,
    DATASET_STATS,
    DEFAULT_CONF,
    DEFAULT_IOU,
    DEFAULT_MODEL_PATH,
    DEFAULT_ONNX_PATH,
    IMAGE_EXTENSIONS,
    MODELS_DIR,
    MODEL_METRICS_PATH,
    OUTPUTS_DIR,
)
from src.detector import PlateDetector  # noqa: E402
from src.pipeline import decode_image_bytes, process_image, process_video  # noqa: E402

STATIC_DIR = PROJECT_ROOT / "static"
WEB_OUTPUTS_DIR = OUTPUTS_DIR / "web"
WEB_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ANPR Vision — Number Plate Detection & OCR", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_detector_lock = threading.Lock()
_detector: PlateDetector | None = None
_detector_mtime: float | None = None


def _active_model_path() -> Path:
    if DEFAULT_ONNX_PATH.exists():
        return DEFAULT_ONNX_PATH
    return DEFAULT_MODEL_PATH


def get_detector() -> PlateDetector:
    """Lazy-load (and hot-reload if weights change) the shared PlateDetector."""
    global _detector, _detector_mtime
    model_path = _active_model_path()
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Model weights (models/best.onnx or models/best.pt) not found yet. Run training first.",
        )
    mtime = model_path.stat().st_mtime
    with _detector_lock:
        if _detector is None or _detector_mtime != mtime:
            _detector = PlateDetector(
                model_path=model_path,
                conf=DEFAULT_CONF,
                iou=DEFAULT_IOU,
                enable_ocr=True,
            )
            _detector_mtime = mtime
    return _detector


def _safe_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    model_path = _active_model_path()
    return {
        "status": "ok",
        "model_ready": model_path.exists(),
        "backend": "onnxruntime" if model_path.suffix.lower() == ".onnx" else "ultralytics",
    }


PLOT_NAMES = (
    "results.svg",
    "results.png",
    "confusion_matrix.svg",
    "confusion_matrix.png",
    "BoxPR_curve.svg",
    "BoxPR_curve.png",
    "BoxF1_curve.svg",
    "PR_curve.png",
)


@app.get("/api/info")
def info() -> dict:
    available_plots = [name for name in PLOT_NAMES if (MODELS_DIR / name).exists()]
    sample_images = []
    test_img_dir = DATASET_DIR / "test" / "images"
    if test_img_dir.exists():
        sample_images = [
            p.name
            for p in sorted(test_img_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ][:8]

    model_path = _active_model_path()
    return {
        "model_ready": model_path.exists(),
        "model_path": str(model_path),
        "backend": "onnxruntime" if model_path.suffix.lower() == ".onnx" else "ultralytics",
        "onnx_ready": DEFAULT_ONNX_PATH.exists(),
        "metrics": _safe_json(MODEL_METRICS_PATH),
        "dataset": _safe_json(DATASET_STATS),
        "plots": available_plots,
        "sample_images": sample_images,
    }


@app.get("/api/plots/{plot_name}")
def get_plot(plot_name: str) -> FileResponse:
    if plot_name not in PLOT_NAMES:
        raise HTTPException(status_code=404, detail="Unknown plot.")
    path = MODELS_DIR / plot_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Plot not available.")
    return FileResponse(path)


@app.get("/api/sample/{filename}")
def get_sample(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = DATASET_DIR / "test" / "images" / safe_name
    if not path.exists() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(path)


@app.post("/api/detect/sample/{filename}")
def detect_sample(
    filename: str,
    conf: float = Form(DEFAULT_CONF),
    run_ocr: bool = Form(True),
) -> JSONResponse:
    safe_name = Path(filename).name
    path = DATASET_DIR / "test" / "images" / safe_name
    if not path.exists() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    frame = cv2.imread(str(path))
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode sample image.")
    detector = get_detector()
    res = process_image(
        detector,
        frame,
        conf=max(0.05, min(0.95, conf)),
        run_ocr=run_ocr,
        fast_ocr=False,
        include_b64=True,
    )
    payload = res["payload"]
    payload["filename"] = safe_name
    return JSONResponse(payload)


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF),
    run_ocr: bool = Form(True),
) -> JSONResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        frame = decode_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detector = get_detector()
    res = process_image(
        detector,
        frame,
        conf=max(0.05, min(0.95, conf)),
        run_ocr=run_ocr,
        fast_ocr=False,
        include_b64=True,
    )
    payload = res["payload"]
    payload["filename"] = file.filename or "upload.jpg"
    return JSONResponse(payload)


@app.post("/api/detect/frame")
async def detect_frame(
    file: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF),
    run_ocr: bool = Form(True),
) -> JSONResponse:
    """Low-latency endpoint for browser webcam frames (returns boxes + text, no re-encoded frame)."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty frame.")
    try:
        frame = decode_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detector = get_detector()
    res = process_image(
        detector,
        frame,
        conf=max(0.05, min(0.95, conf)),
        run_ocr=run_ocr,
        fast_ocr=True,
        include_b64=False,
    )
    return JSONResponse(res["payload"])


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF),
    frame_skip: int = Form(4),
    run_ocr: bool = Form(True),
    max_frames: int = Form(450),
) -> JSONResponse:
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {suffix}")

    job_id = uuid.uuid4().hex[:10]
    job_dir = WEB_OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{suffix}"
    output_path = job_dir / "annotated.mp4"
    csv_path = job_dir / "plates.csv"
    json_path = job_dir / "plates.json"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    input_path.write_bytes(content)

    detector = get_detector()
    try:
        summary = process_video(
            detector,
            input_path,
            output_path,
            csv_log_path=csv_path,
            json_log_path=json_path,
            conf=max(0.05, min(0.95, conf)),
            run_ocr=run_ocr,
            frame_skip=max(1, min(30, frame_skip)),
            max_frames=max(10, min(3000, max_frames)) if max_frames > 0 else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {exc}") from exc

    summary["job_id"] = job_id
    summary["video_url"] = f"/api/outputs/{job_id}/annotated.mp4"
    summary["csv_url"] = f"/api/outputs/{job_id}/plates.csv"
    summary["json_url"] = f"/api/outputs/{job_id}/plates.json"
    return JSONResponse(summary)


@app.get("/api/outputs/{job_id}/{filename}")
def download_output(job_id: str, filename: str) -> FileResponse:
    safe_job = "".join(c for c in job_id if c.isalnum())
    allowed_files = {"annotated.mp4", "plates.csv", "plates.json"}
    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="File not found.")
    path = WEB_OUTPUTS_DIR / safe_job / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    media = {
        "annotated.mp4": "video/mp4",
        "plates.csv": "text/csv",
        "plates.json": "application/json",
    }[filename]
    return FileResponse(path, media_type=media, filename=f"{safe_job}_{filename}")
