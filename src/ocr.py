"""License plate OCR with multi-variant preprocessing and Indian plate normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

# Standard Indian registration format: e.g. KL01CA2555, MH12DE1433, DL3CAF5030, 22BH1234AA
INDIAN_PLATE_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$")
BH_PLATE_RE = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")
TEMP_PLATE_RE = re.compile(r"^[A-Z]{2}\d{1,2}TR\d{2,8}$")

# Common OCR confusions when position is known to be letter vs digit
TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "C": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"})
TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"})


@dataclass
class OCRResult:
    text: str
    raw_text: str
    confidence: float
    is_indian_format: bool
    variant: str


def _clean_text(text: str) -> str:
    """Uppercase, strip punctuation/spaces, and drop leading 'IND' badge noise."""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    # Blue EU-style left strip on Indian HSRP plates often gets read as 'IND' or '1ND'
    if len(cleaned) >= 9 and cleaned.startswith(("IND", "1ND", "LND")):
        candidate = cleaned[3:]
        if len(candidate) >= 6 and candidate[:2].isalpha():
            cleaned = candidate
    return cleaned


def _format_indian_plate(text: str) -> str:
    """Apply positional OCR disambiguation for standard Indian plate layouts."""
    if len(text) < 8 or len(text) > 11:
        return text

    # BH series: 22BH1234AA
    if text[2:4] == "BH" and len(text) in (9, 10):
        part = text[:2].translate(TO_DIGIT) + "BH" + text[4:8].translate(TO_DIGIT) + text[8:].translate(TO_ALPHA)
        if BH_PLATE_RE.match(part):
            return part

    # Standard: [SS][RR][SSS?][NNNN] — test plausible series-letter lengths
    prefix = text[:2].translate(TO_ALPHA)
    rest = text[2:]
    if not prefix.isalpha():
        return text

    best = text
    for rto_len in (2, 1):
        for serial_len in (4, 3):
            series_len = len(rest) - rto_len - serial_len
            if series_len < 1 or series_len > 3:
                continue
            rto = rest[:rto_len].translate(TO_DIGIT)
            series = rest[rto_len : rto_len + series_len].translate(TO_ALPHA)
            serial = rest[rto_len + series_len :].translate(TO_DIGIT)
            candidate = prefix + rto + series + serial
            if INDIAN_PLATE_RE.match(candidate):
                # Prefer 2-digit RTO + 4-digit serial when valid
                if rto_len == 2 and serial_len == 4:
                    return candidate
                best = candidate
    return best


def _is_indian_plate(text: str) -> bool:
    return bool(INDIAN_PLATE_RE.match(text) or BH_PLATE_RE.match(text) or TEMP_PLATE_RE.match(text))


def _prepare_variants(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate preprocessed plate crop variants to maximize OCR accuracy."""
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return []

    # Upscale small crops so characters are crisp for RapidOCR
    target_h = 128
    scale = max(1.0, min(4.0, target_h / float(h)))
    if scale > 1.05:
        base = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        base = crop.copy()

    # Add light padding around crop so edge glyphs aren't clipped
    pad = max(8, int(base.shape[0] * 0.12))
    padded = cv2.copyMakeBorder(base, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    # Variant 2: CLAHE contrast enhancement on grayscale (handles shadows & glare)
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    # Variant 3: Bilateral denoise + mild unsharp mask
    denoised = cv2.bilateralFilter(padded, d=7, sigmaColor=50, sigmaSpace=50)
    blurred = cv2.GaussianBlur(denoised, (0, 0), 1.5)
    sharpened = cv2.addWeighted(denoised, 1.5, blurred, -0.5, 0)

    return [
        ("padded", padded),
        ("clahe", enhanced_bgr),
        ("sharpened", sharpened),
    ]


def _sort_ocr_boxes(result: list) -> list:
    """Sort RapidOCR lines top-to-bottom (row-grouped) then left-to-right for 2-line bike plates."""
    items = []
    for entry in result:
        box, text, conf = entry
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        box_h = max(ys) - min(ys)
        items.append((cy, cx, box_h, str(text), float(conf)))

    if not items:
        return []

    avg_h = sum(it[2] for it in items) / len(items)
    row_tol = max(10.0, avg_h * 0.55)
    items.sort(key=lambda it: (it[0], it[1]))

    rows: list[list] = []
    for it in items:
        if not rows or abs(it[0] - rows[-1][0][0]) > row_tol:
            rows.append([it])
        else:
            rows[-1].append(it)

    ordered = []
    for row in rows:
        row.sort(key=lambda it: it[1])
        ordered.extend(row)
    return ordered


class PlateOCR:
    """Lazy-loading RapidOCR engine tailored for car and two-wheeler plates."""

    def __init__(self) -> None:
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def read_plate(self, crop: np.ndarray, fast: bool = False) -> OCRResult:
        """Read text from a cropped license plate image (BGR ndarray)."""
        if crop is None or crop.size == 0:
            return OCRResult(text="", raw_text="", confidence=0.0, is_indian_format=False, variant="none")

        variants = _prepare_variants(crop)
        if fast:
            variants = variants[:1]

        engine = self._get_engine()
        candidates: list[tuple[float, OCRResult]] = []

        for name, img in variants:
            try:
                raw_out, _ = engine(img)
            except Exception:
                continue
            if not raw_out:
                continue

            ordered = _sort_ocr_boxes(raw_out)
            raw_joined = " ".join(it[3].strip() for it in ordered if it[3].strip())
            # Filter tiny badge tokens like "IND" alone if other tokens exist
            filtered_tokens = []
            for it in ordered:
                tok = re.sub(r"[^A-Z0-9]", "", it[3].upper())
                if not tok:
                    continue
                if tok in {"IND", "1ND"} and len(ordered) > 1:
                    continue
                filtered_tokens.append((tok, it[4]))

            if not filtered_tokens:
                continue

            cleaned = _clean_text("".join(t for t, _ in filtered_tokens))
            if not cleaned:
                continue

            formatted = _format_indian_plate(cleaned)
            avg_conf = sum(c for _, c in filtered_tokens) / len(filtered_tokens)
            is_indian = _is_indian_plate(formatted)

            # Composite score: confidence + strong bonus for valid Indian plate layout & sane length
            score = avg_conf
            if is_indian:
                score += 0.35
            if 6 <= len(formatted) <= 11:
                score += 0.15
            elif len(formatted) < 4:
                score -= 0.40

            candidates.append(
                (
                    score,
                    OCRResult(
                        text=formatted,
                        raw_text=raw_joined,
                        confidence=round(min(1.0, max(0.0, avg_conf)), 4),
                        is_indian_format=is_indian,
                        variant=name,
                    ),
                )
            )

            # Early exit if first variant already got a very confident valid Indian plate
            if avg_conf >= 0.88 and is_indian:
                break

        if not candidates:
            return OCRResult(text="", raw_text="", confidence=0.0, is_indian_format=False, variant="none")

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]
