"""Command-line interface for Automatic Number Plate Detection & Recognition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATASET_STATS,
    DEFAULT_CONF,
    DEFAULT_IOU,
    DEFAULT_MODEL_PATH,
    IMAGE_EXTENSIONS,
    MODEL_METRICS_PATH,
    OUTPUTS_DIR,
)
from src.detector import PlateDetector  # noqa: E402
from src.pipeline import process_image, process_video  # noqa: E402


def cmd_info(_args: argparse.Namespace) -> None:
    info = {
        "model_path": str(DEFAULT_MODEL_PATH),
        "model_exists": DEFAULT_MODEL_PATH.exists(),
        "dataset_stats": json.loads(DATASET_STATS.read_text(encoding="utf-8")) if DATASET_STATS.exists() else None,
        "model_metrics": json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8")) if MODEL_METRICS_PATH.exists() else None,
    }
    print(json.dumps(info, indent=2))


def cmd_image(args: argparse.Namespace) -> None:
    src = Path(args.source)
    if not src.exists():
        raise FileNotFoundError(f"Image not found: {src}")
    frame = cv2.imread(str(src))
    if frame is None:
        raise ValueError(f"Could not read image: {src}")

    detector = PlateDetector(model_path=args.model, conf=args.conf, iou=args.iou, enable_ocr=not args.no_ocr)
    res = process_image(detector, frame, run_ocr=not args.no_ocr)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img = out_dir / f"{src.stem}_annotated.jpg"
    cv2.imwrite(str(out_img), res["annotated"])

    if args.save_crops:
        crops_dir = out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        for i, det in enumerate(res["detections"], start=1):
            cv2.imwrite(str(crops_dir / f"{src.stem}_plate_{i}.jpg"), det.crop)

    payload = res["payload"]
    payload["annotated_image"] = str(out_img)
    print(json.dumps(payload, indent=2))


def cmd_batch(args: argparse.Namespace) -> None:
    src_dir = Path(args.source)
    if not src_dir.is_dir():
        raise NotADirectoryError(f"Directory not found: {src_dir}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = PlateDetector(model_path=args.model, conf=args.conf, iou=args.iou, enable_ocr=not args.no_ocr)

    images = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        print(f"No images found in {src_dir}")
        return

    all_results = []
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        res = process_image(detector, frame, run_ocr=not args.no_ocr)
        out_img = out_dir / f"{img_path.stem}_annotated.jpg"
        cv2.imwrite(str(out_img), res["annotated"])
        rec = {"file": img_path.name, **res["payload"]}
        all_results.append(rec)
        texts = [d["text"] or "(unreadable)" for d in rec["detections"]]
        print(f"[{img_path.name}] {rec['count']} plate(s): {', '.join(texts) or 'none'} ({rec['inference_ms']} ms)")

    summary_path = out_dir / "batch_results.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_results)} annotated images and summary to: {out_dir}")


def cmd_video(args: argparse.Namespace) -> None:
    src = Path(args.source)
    if not src.exists():
        raise FileNotFoundError(f"Video not found: {src}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_vid = out_dir / f"{src.stem}_annotated.mp4"
    csv_log = out_dir / f"{src.stem}_plates.csv"
    json_log = out_dir / f"{src.stem}_plates.json"

    detector = PlateDetector(model_path=args.model, conf=args.conf, iou=args.iou, enable_ocr=not args.no_ocr)
    summary = process_video(
        detector,
        src,
        out_vid,
        csv_log_path=csv_log,
        json_log_path=json_log,
        run_ocr=not args.no_ocr,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames,
    )
    summary_print = dict(summary)
    summary_print["unique_plates"] = [{k: v for k, v in p.items() if k != "crop_b64"} for p in summary["unique_plates"]]
    print(json.dumps(summary_print, indent=2))
    print(f"CSV log: {csv_log}")


def cmd_webcam(args: argparse.Namespace) -> None:
    detector = PlateDetector(model_path=args.model, conf=args.conf, iou=args.iou, enable_ocr=not args.no_ocr)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    print("Webcam active. Press 'q' to quit.")
    last_dets = []
    idx = 0
    try:
        from src.detector import draw_detections

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, args.frame_skip) == 0:
                last_dets = detector.detect(frame, run_ocr=not args.no_ocr, fast_ocr=True)
            vis = draw_detections(frame, last_dets)
            cv2.imshow("ANPR Live Webcam (press q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ANPR YOLOv8 + OCR CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to YOLO .pt/.onnx weights.")
        p.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold.")
        p.add_argument("--iou", type=float, default=DEFAULT_IOU, help="NMS IoU threshold.")
        p.add_argument("--no-ocr", action="store_true", help="Disable OCR text recognition.")

    p_info = sub.add_parser("info", help="Show model and dataset metadata.")
    p_info.set_defaults(func=cmd_info)

    p_img = sub.add_parser("image", help="Detect and read plates in a single image.")
    p_img.add_argument("source", help="Path to input image.")
    p_img.add_argument("--output", default=str(OUTPUTS_DIR / "cli"), help="Output directory.")
    p_img.add_argument("--save-crops", action="store_true", help="Save cropped plate images.")
    add_common(p_img)
    p_img.set_defaults(func=cmd_image)

    p_batch = sub.add_parser("batch", help="Process a folder of images.")
    p_batch.add_argument("source", help="Directory containing images.")
    p_batch.add_argument("--output", default=str(OUTPUTS_DIR / "batch"), help="Output directory.")
    add_common(p_batch)
    p_batch.set_defaults(func=cmd_batch)

    p_vid = sub.add_parser("video", help="Process a video file.")
    p_vid.add_argument("source", help="Path to input video.")
    p_vid.add_argument("--output", default=str(OUTPUTS_DIR / "video"), help="Output directory.")
    p_vid.add_argument("--frame-skip", type=int, default=3, help="Run detector every N frames.")
    p_vid.add_argument("--max-frames", type=int, default=None, help="Optional max frames to process.")
    add_common(p_vid)
    p_vid.set_defaults(func=cmd_video)

    p_cam = sub.add_parser("webcam", help="Run live webcam detection in an OpenCV window.")
    p_cam.add_argument("--camera", type=int, default=0, help="Camera index.")
    p_cam.add_argument("--frame-skip", type=int, default=3, help="Run detector every N frames.")
    add_common(p_cam)
    p_cam.set_defaults(func=cmd_webcam)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
