"""High-level image, video, and webcam ANPR pipelines."""

from __future__ import annotations

import base64
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import PlateDetection, PlateDetector, draw_detections


def encode_image_b64(frame: np.ndarray, ext: str = ".jpg", quality: int = 90) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, frame, params)
    if not ok:
        raise RuntimeError("Failed to encode image.")
    mime = "image/png" if ext.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def process_image(
    detector: PlateDetector,
    frame: np.ndarray,
    conf: float | None = None,
    iou: float | None = None,
    run_ocr: bool = True,
    fast_ocr: bool = False,
    include_b64: bool = False,
) -> dict:
    """Run plate detection + OCR on a single image."""
    t0 = time.perf_counter()
    detections = detector.detect(frame, conf=conf, iou=iou, run_ocr=run_ocr, fast_ocr=fast_ocr)
    annotated = draw_detections(frame, detections)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    det_dicts = []
    for det in detections:
        d = det.to_dict()
        if include_b64:
            d["crop_b64"] = encode_image_b64(det.crop, ".jpg", 92)
        det_dicts.append(d)

    result = {
        "image_width": int(frame.shape[1]),
        "image_height": int(frame.shape[0]),
        "inference_ms": elapsed_ms,
        "count": len(det_dicts),
        "detections": det_dicts,
    }
    if include_b64:
        result["annotated_b64"] = encode_image_b64(annotated, ".jpg", 90)
    return {"annotated": annotated, "detections": detections, "payload": result}


def process_video(
    detector: PlateDetector,
    video_path: str | Path,
    output_video_path: str | Path,
    csv_log_path: str | Path | None = None,
    json_log_path: str | Path | None = None,
    conf: float | None = None,
    iou: float | None = None,
    run_ocr: bool = True,
    frame_skip: int = 3,
    max_frames: int | None = None,
) -> dict:
    """Process a video file, annotate detections, and log deduplicated plates."""
    video_path = Path(video_path)
    output_video_path = Path(output_video_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Try H.264 (avc1) first for browser playback; fall back to mp4v
    writer = None
    used_codec = "mp4v"
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        if candidate.isOpened():
            writer = candidate
            used_codec = codec
            break
        candidate.release()

    if writer is None:
        cap.release()
        raise RuntimeError("Could not initialize OpenCV VideoWriter.")

    t0 = time.perf_counter()
    frame_idx = 0
    processed_count = 0
    last_detections: list[PlateDetection] = []
    # Track unique plate texts with best metrics
    seen_plates: dict[str, dict] = {}
    all_events: list[dict] = []

    frame_skip = max(1, int(frame_skip))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            timestamp_s = round(frame_idx / fps, 2)
            if frame_idx % frame_skip == 0:
                last_detections = detector.detect(
                    frame,
                    conf=conf,
                    iou=iou,
                    run_ocr=run_ocr,
                    fast_ocr=True,
                )
                processed_count += 1
                for det in last_detections:
                    event = {
                        "frame": frame_idx,
                        "timestamp_s": timestamp_s,
                        **det.to_dict(),
                    }
                    all_events.append(event)
                    key = det.text.strip()
                    if len(key) >= 4:
                        existing = seen_plates.get(key)
                        score = det.ocr_confidence + (0.2 if det.is_indian_format else 0.0)
                        if existing is None:
                            seen_plates[key] = {
                                "text": key,
                                "first_seen_s": timestamp_s,
                                "last_seen_s": timestamp_s,
                                "appearances": 1,
                                "best_det_conf": round(det.confidence, 4),
                                "best_ocr_conf": round(det.ocr_confidence, 4),
                                "is_indian_format": det.is_indian_format,
                                "best_score": round(score, 4),
                                "crop_b64": encode_image_b64(det.crop, ".jpg", 85),
                            }
                        else:
                            existing["last_seen_s"] = timestamp_s
                            existing["appearances"] += 1
                            existing["best_det_conf"] = max(existing["best_det_conf"], round(det.confidence, 4))
                            existing["best_ocr_conf"] = max(existing["best_ocr_conf"], round(det.ocr_confidence, 4))
                            existing["is_indian_format"] = existing["is_indian_format"] or det.is_indian_format
                            if score > existing["best_score"]:
                                existing["best_score"] = round(score, 4)
                                existing["crop_b64"] = encode_image_b64(det.crop, ".jpg", 85)

            annotated = draw_detections(frame, last_detections)
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    elapsed_s = round(time.perf_counter() - t0, 2)
    unique_plates = sorted(
        seen_plates.values(),
        key=lambda p: (p["is_indian_format"], p["appearances"], p["best_ocr_conf"]),
        reverse=True,
    )

    # Save CSV log
    if csv_log_path:
        csv_path = Path(csv_log_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "text",
                "first_seen_s",
                "last_seen_s",
                "appearances",
                "best_det_conf",
                "best_ocr_conf",
                "is_indian_format",
            ]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for p in unique_plates:
                w.writerow({k: p[k] for k in fieldnames})

    summary = {
        "input_video": str(video_path.name),
        "output_video": str(output_video_path),
        "codec": used_codec,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "total_frames_in_video": total_frames,
        "frames_written": frame_idx,
        "frames_inferred": processed_count,
        "frame_skip": frame_skip,
        "processing_seconds": elapsed_s,
        "total_detections": len(all_events),
        "unique_plate_count": len(unique_plates),
        "unique_plates": unique_plates,
    }

    if json_log_path:
        jp = Path(json_log_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        # Omit large base64 thumbnails from JSON log file
        log_copy = dict(summary)
        log_copy["unique_plates"] = [{k: v for k, v in p.items() if k != "crop_b64"} for p in unique_plates]
        log_copy["events"] = all_events
        jp.write_text(json.dumps(log_copy, indent=2), encoding="utf-8")

    return summary
