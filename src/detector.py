"""YOLOv8 license plate detector wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_IOU, DEFAULT_MODEL_PATH
from .ocr import PlateOCR


@dataclass
class PlateDetection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    crop: np.ndarray
    text: str = ""
    raw_text: str = ""
    ocr_confidence: float = 0.0
    is_indian_format: bool = False
    ocr_variant: str = "none"

    def to_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        return {
            "bbox": [x1, y1, x2, y2],
            "width": x2 - x1,
            "height": y2 - y1,
            "confidence": round(self.confidence, 4),
            "text": self.text,
            "raw_text": self.raw_text,
            "ocr_confidence": round(self.ocr_confidence, 4),
            "is_indian_format": self.is_indian_format,
            "ocr_variant": self.ocr_variant,
        }


def draw_detections(frame: np.ndarray, detections: list[PlateDetection]) -> np.ndarray:
    """Render clean bounding boxes and plate labels onto a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.55, min(1.0, min(h, w) / 720))

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = (34, 197, 94) if det.is_indian_format else (56, 189, 248)  # BGR: green or cyan-amber?
        if det.is_indian_format:
            color = (94, 197, 34)  # emerald green in BGR
        else:
            color = (248, 189, 56)  # sky blue in BGR

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        # Corner accents for polished look
        corner = max(8, min(20, int(min(x2 - x1, y2 - y1) * 0.25)))
        c_thick = thickness + 1
        for (px, py, dx, dy) in [
            (x1, y1, corner, corner),
            (x2, y1, -corner, corner),
            (x1, y2, corner, -corner),
            (x2, y2, -corner, -corner),
        ]:
            cv2.line(out, (px, py), (px + dx, py), color, c_thick)
            cv2.line(out, (px, py), (px, py + dy), color, c_thick)

        label_text = f"{det.text} ({det.confidence:.0%})" if det.text else f"Plate ({det.confidence:.0%})"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pad_x, pad_y = 8, 6
        lx1 = max(0, x1)
        ly2 = y1 - 6 if y1 - (th + baseline + pad_y * 2) >= 0 else min(h, y2 + th + baseline + pad_y * 2 + 6)
        ly1 = max(0, ly2 - (th + baseline + pad_y * 2))
        lx2 = min(w, lx1 + tw + pad_x * 2)

        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            out,
            label_text,
            (lx1 + pad_x, ly2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    return out


class PlateDetector:
    """YOLOv8 license plate detector with optional integrated OCR."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        imgsz: int = DEFAULT_IMGSZ,
        enable_ocr: bool = True,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path}'. "
                "Train the model first with: python scripts/train.py"
            )
        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.ocr = PlateOCR() if enable_ocr else None

    def detect(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        run_ocr: bool = True,
        fast_ocr: bool = False,
        pad_ratio: float = 0.04,
    ) -> list[PlateDetection]:
        """Detect license plates in a BGR image and optionally run OCR on each crop."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        results = self.model.predict(
            source=frame,
            conf=self.conf if conf is None else conf,
            iou=self.iou if iou is None else iou,
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[PlateDetection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()

        for (fx1, fy1, fx2, fy2), score in zip(xyxy_arr, conf_arr):
            x1 = max(0, min(w - 1, int(round(fx1))))
            y1 = max(0, min(h - 1, int(round(fy1))))
            x2 = max(x1 + 1, min(w, int(round(fx2))))
            y2 = max(y1 + 1, min(h, int(round(fy2))))

            # Slight padding helps OCR read edge letters cleanly
            bw, bh = x2 - x1, y2 - y1
            px = int(bw * pad_ratio)
            py = int(bh * pad_ratio)
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            crop = frame[cy1:cy2, cx1:cx2].copy()

            det = PlateDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(score),
                crop=crop,
            )

            if run_ocr and self.ocr is not None:
                ocr_res = self.ocr.read_plate(crop, fast=fast_ocr)
                det.text = ocr_res.text
                det.raw_text = ocr_res.raw_text
                det.ocr_confidence = ocr_res.confidence
                det.is_indian_format = ocr_res.is_indian_format
                det.ocr_variant = ocr_res.variant

            detections.append(det)

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
