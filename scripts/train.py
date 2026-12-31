"""Train and evaluate YOLOv8n on the prepared number plate dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_YAML,
    DEFAULT_MODEL_PATH,
    MODELS_DIR,
    MODEL_METRICS_PATH,
    RUNS_DIR,
)

from ultralytics import YOLO  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 license plate detector.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base pretrained model weights.")
    parser.add_argument("--data", default=str(DATA_YAML), help="Path to data.yaml.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=416, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 is safest on Windows CPU).")
    parser.add_argument("--device", default="cpu", help="Training device (cpu, 0, etc.).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience.")
    parser.add_argument("--name", default="anpr_yolov8n", help="Run name inside runs/detect.")
    parser.add_argument("--no-test-eval", action="store_true", help="Skip held-out test split evaluation.")
    parser.add_argument("--export-onnx", action="store_true", help="Also export ONNX model alongside best.pt.")
    return parser.parse_args()


def read_last_epoch_metrics(results_csv: Path) -> dict:
    if not results_csv.exists():
        return {}
    rows = []
    with results_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k.strip(): v.strip() for k, v in row.items()})
    if not rows:
        return {}
    best_row = max(
        rows,
        key=lambda r: float(r.get("metrics/mAP50-95(B)", 0.0) or 0.0),
    )
    def fval(key: str) -> float | None:
        raw = best_row.get(key)
        try:
            return round(float(raw), 4) if raw is not None else None
        except ValueError:
            return None

    return {
        "epochs_completed": len(rows),
        "best_epoch": int(float(best_row.get("epoch", len(rows)))),
        "val_precision": fval("metrics/precision(B)"),
        "val_recall": fval("metrics/recall(B)"),
        "val_mAP50": fval("metrics/mAP50(B)"),
        "val_mAP50_95": fval("metrics/mAP50-95(B)"),
    }


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(
        f"Starting training: data={args.data}, epochs={args.epochs}, "
        f"imgsz={args.imgsz}, batch={args.batch}, device={args.device}"
    )
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        patience=args.patience,
        project=str(RUNS_DIR / "detect"),
        name=args.name,
        exist_ok=True,
        cache=False,
        plots=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_pt}")

    shutil.copy2(best_pt, DEFAULT_MODEL_PATH)
    print(f"Saved best model to: {DEFAULT_MODEL_PATH}")

    # Copy useful plots into models/ for quick UI inspection (Ultralytics 8.4 emits .svg)
    for plot_name in (
        "results.svg",
        "results.png",
        "confusion_matrix.svg",
        "confusion_matrix.png",
        "BoxPR_curve.svg",
        "BoxPR_curve.png",
        "BoxF1_curve.svg",
        "PR_curve.png",
    ):
        src = save_dir / plot_name
        if src.exists():
            shutil.copy2(src, MODELS_DIR / plot_name)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.model,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "run_dir": str(save_dir),
        "model_path": str(DEFAULT_MODEL_PATH),
        "model_size_mb": round(DEFAULT_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        **read_last_epoch_metrics(save_dir / "results.csv"),
    }

    if not args.no_test_eval:
        print("\nEvaluating best.pt on held-out test split...")
        eval_model = YOLO(str(DEFAULT_MODEL_PATH))
        test_res = eval_model.val(
            data=args.data,
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=str(RUNS_DIR / "val"),
            name=f"{args.name}_test",
            exist_ok=True,
        )
        metrics["test_precision"] = round(float(test_res.box.mp), 4)
        metrics["test_recall"] = round(float(test_res.box.mr), 4)
        metrics["test_mAP50"] = round(float(test_res.box.map50), 4)
        metrics["test_mAP50_95"] = round(float(test_res.box.map), 4)

    if args.export_onnx:
        print("\nExporting ONNX model for fast CPU inference...")
        eval_model = YOLO(str(DEFAULT_MODEL_PATH))
        onnx_path = eval_model.export(format="onnx", imgsz=args.imgsz, simplify=False)
        target_onnx = MODELS_DIR / "best.onnx"
        if Path(onnx_path).resolve() != target_onnx.resolve():
            shutil.copy2(onnx_path, target_onnx)
        metrics["onnx_path"] = str(target_onnx)

    MODEL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nTraining & evaluation metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
