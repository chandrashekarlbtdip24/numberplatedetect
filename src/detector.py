"""YOLOv8 license plate detector wrapper (ONNXRuntime + optional Ultralytics PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_IOU, DEFAULT_MODEL_PATH, DEFAULT_ONNX_PATH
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
        color = (94, 197, 34) if det.is_indian_format else (248, 189, 56)  # BGR: green or sky-blue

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


def _letterbox(img: np.ndarray, new_shape: int = 416, color: tuple[int, int, int] = (114, 114, 114)):
    """Resize and pad image while keeping aspect ratio (matches Ultralytics letterbox)."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw = (new_shape - nw) / 2.0
    dh = (new_shape - nh) / 2.0

    if (w, h) != (nw, nh):
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


class _OnnxYOLORunner:
    """Lightweight pure-ONNXRuntime YOLOv8 single-class detector (no PyTorch required)."""

    def __init__(self, model_path: Path, imgsz: int = DEFAULT_IMGSZ) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        meta_in = self.session.get_inputs()[0]
        self.input_name = meta_in.name
        shape = meta_in.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = shape[2]
        else:
            self.imgsz = imgsz

    def predict(self, frame: np.ndarray, conf: float, iou: float) -> list[tuple[int, int, int, int, float]]:
        h, w = frame.shape[:2]
        padded, scale, pad_left, pad_top = _letterbox(frame, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = np.expand_dims(tensor, axis=0)

        outputs = self.session.run(None, {self.input_name: tensor})[0]
        # YOLOv8 export shape: (1, 4 + nc, num_anchors) -> (num_anchors, 4 + nc)
        preds = np.squeeze(outputs, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[0] == 0:
            return []

        boxes_xywh = preds[:, :4]
        scores_mat = preds[:, 4:]
        scores = scores_mat.max(axis=1) if scores_mat.ndim == 2 else scores_mat

        keep = scores >= conf
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]

        # Convert center xywh (in letterboxed space) -> original pixel xywh for cv2.dnn.NMSBoxes
        xc, yc, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (xc - bw / 2.0 - pad_left) / scale
        y1 = (yc - bh / 2.0 - pad_top) / scale
        x2 = (xc + bw / 2.0 - pad_left) / scale
        y2 = (yc + bh / 2.0 - pad_top) / scale

        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)
        x2 = np.clip(x2, 1, w)
        y2 = np.clip(y2, 1, h)

        nms_boxes = [[float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)] for bx1, by1, bx2, by2 in zip(x1, y1, x2, y2)]
        idxs = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), float(conf), float(iou))
        if len(idxs) == 0:
            return []

        results: list[tuple[int, int, int, int, float]] = []
        for idx in np.array(idxs).flatten():
            results.append(
                (
                    int(round(x1[idx])),
                    int(round(y1[idx])),
                    int(round(x2[idx])),
                    int(round(y2[idx])),
                    float(scores[idx]),
                )
            )
        return results


def _resolve_model_path(model_path: str | Path | None) -> Path:
    """Prefer ONNX in lightweight deployments (or when specified), fallback to best.pt."""
    if model_path is not None:
        return Path(model_path)
    # Use ONNXRuntime by default if best.onnx exists (faster on CPU, no PyTorch needed)
    if DEFAULT_ONNX_PATH.exists():
        return DEFAULT_ONNX_PATH
    return DEFAULT_MODEL_PATH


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
        resolved = _resolve_model_path(model_path)
        if not resolved.exists():
            # Last fallback: try best.pt if best.onnx wasn't found or vice-versa
            alt = DEFAULT_MODEL_PATH if resolved == DEFAULT_ONNX_PATH else DEFAULT_ONNX_PATH
            if alt.exists():
                resolved = alt
            else:
                raise FileNotFoundError(
                    f"Model weights not found at '{resolved}'. "
                    "Train the model first with: python scripts/train.py"
                )

        self.model_path = resolved
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.ocr = PlateOCR() if enable_ocr else None

        if resolved.suffix.lower() == ".onnx":
            self.backend = "onnxruntime"
            self._onnx = _OnnxYOLORunner(resolved, imgsz=imgsz)
            self._yolo = None
        else:
            from ultralytics import YOLO

            self.backend = "ultralytics"
            self._yolo = YOLO(str(resolved))
            self._onnx = None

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
        use_conf = self.conf if conf is None else conf
        use_iou = self.iou if iou is None else iou

        raw_boxes: list[tuple[int, int, int, int, float]] = []
        if self._onnx is not None:
            raw_boxes = self._onnx.predict(frame, conf=use_conf, iou=use_iou)
        else:
            results = self._yolo.predict(
                source=frame,
                conf=use_conf,
                iou=use_iou,
                imgsz=self.imgsz,
                verbose=False,
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                for (fx1, fy1, fx2, fy2), score in zip(xyxy_arr, conf_arr):
                    x1 = max(0, min(w - 1, int(round(fx1))))
                    y1 = max(0, min(h - 1, int(round(fy1))))
                    x2 = max(x1 + 1, min(w, int(round(fx2))))
                    y2 = max(y1 + 1, min(h, int(round(fy2))))
                    raw_boxes.append((x1, y1, x2, y2, float(score)))

        detections: list[PlateDetection] = []
        for x1, y1, x2, y2, score in raw_boxes:
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))

            bw, bh = x2 - x1, y2 - y1
            px = int(bw * pad_ratio)
            py = int(bh * pad_ratio)
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            crop = frame[cy1:cy2, cx1:cx2].copy()

            det = PlateDetection(bbox=(x1, y1, x2, y2), confidence=score, crop=crop)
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
