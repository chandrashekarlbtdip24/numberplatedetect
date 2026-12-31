"""Merge, validate, deduplicate, and split both license plate datasets.

Reads from C:\new_dataset in read-only mode and writes a clean YOLOv8 dataset
to D:\number_plate_detection\dataset with zero exact or near-duplicate leakage
between train, val, and test splits.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import imagehash
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES,
    DATASET_DIR,
    DATASET_STATS,
    DATA_YAML,
    IMAGE_EXTENSIONS,
    SOURCE_DATASETS,
)

PHASH_THRESHOLD = 4
SEED = 42
TRAIN_RATIO = 0.78
VAL_RATIO = 0.12
# Remainder (0.10) goes to test


def parse_and_validate_label(label_path: Path) -> list[str]:
    """Return normalized YOLO label lines (class 0) or empty list if invalid."""
    if not label_path.exists():
        return []
    valid_lines: list[str] = []
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            # Normalize both datasets to single class 0: license_plate
            _cls = int(float(parts[0]))
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        # Clamp slightly out-of-bounds boxes from annotation exports
        x1 = max(0.0, min(1.0, xc - w / 2.0))
        y1 = max(0.0, min(1.0, yc - h / 2.0))
        x2 = max(0.0, min(1.0, xc + w / 2.0))
        y2 = max(0.0, min(1.0, yc + h / 2.0))
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 0.002 or nh <= 0.002:
            continue
        nxc = x1 + nw / 2.0
        nyc = y1 + nh / 2.0
        valid_lines.append(f"0 {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}")
    return valid_lines


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_samples() -> tuple[list[dict], dict]:
    samples: list[dict] = []
    skipped = Counter()
    source_counts = Counter()

    for ds in SOURCE_DATASETS:
        root: Path = ds["root"]
        name: str = ds["name"]
        if not root.exists():
            print(f"[WARN] Dataset root missing: {root}")
            continue
        for split in ds["splits"]:
            img_dir = root / split / "images"
            lbl_dir = root / split / "labels"
            if not img_dir.exists():
                continue
            for img_path in sorted(img_dir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                label_lines = parse_and_validate_label(lbl_path)
                if not label_lines:
                    skipped["missing_or_invalid_label"] += 1
                    continue
                try:
                    with Image.open(img_path) as im:
                        im_rgb = im.convert("RGB")
                        width, height = im_rgb.size
                        ph = imagehash.phash(im_rgb)
                except Exception:
                    skipped["corrupt_image"] += 1
                    continue
                source_counts[name] += 1
                samples.append(
                    {
                        "source": name,
                        "orig_split": split,
                        "img_path": img_path,
                        "label_lines": label_lines,
                        "num_boxes": len(label_lines),
                        "width": width,
                        "height": height,
                        "md5": md5_file(img_path),
                        "phash": ph,
                        "resolution": width * height,
                    }
                )

    return samples, {"skipped": dict(skipped), "raw_source_counts": dict(source_counts)}


def deduplicate(samples: list[dict]) -> tuple[list[dict], int, int]:
    """Remove exact MD5 and near-duplicate pHash images.

    Prefer higher-resolution image or one with more annotated boxes.
    """
    # Sort so higher-quality candidates come first
    ordered = sorted(
        samples,
        key=lambda s: (s["num_boxes"], s["resolution"], 1 if s["source"] == "kaggle_license_plate_data" else 0),
        reverse=True,
    )
    seen_md5: set[str] = set()
    kept_phashes: list[imagehash.ImageHash] = []
    unique: list[dict] = []
    exact_dups = 0
    near_dups = 0

    for s in ordered:
        if s["md5"] in seen_md5:
            exact_dups += 1
            continue
        if any((s["phash"] - kp) <= PHASH_THRESHOLD for kp in kept_phashes):
            near_dups += 1
            continue
        seen_md5.add(s["md5"])
        kept_phashes.append(s["phash"])
        unique.append(s)

    return unique, exact_dups, near_dups


def main() -> None:
    print("Collecting samples from C:\\new_dataset (read-only)...")
    samples, collect_info = collect_samples()
    print(f"Found {len(samples)} valid labeled images: {collect_info['raw_source_counts']}")

    unique, exact_dups, near_dups = deduplicate(samples)
    print(
        f"After deduplication: {len(unique)} unique images "
        f"(removed {exact_dups} exact MD5 dups, {near_dups} near-duplicate pHash matches)"
    )

    # Stratified shuffle split by source
    rng = random.Random(SEED)
    by_source: dict[str, list[dict]] = {}
    for s in unique:
        by_source.setdefault(s["source"], []).append(s)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for src_name, items in sorted(by_source.items()):
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * TRAIN_RATIO))
        n_val = int(round(n * VAL_RATIO))
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    # Rebuild dataset directory cleanly
    for split in ("train", "val", "test"):
        split_dir = DATASET_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "labels").mkdir(parents=True, exist_ok=True)

    split_summary = {}
    total_boxes = 0
    kept_source_counts = Counter()
    widths, heights = [], []

    idx = 0
    for split in ("train", "val", "test"):
        rng.shuffle(splits[split])
        split_boxes = 0
        split_sources = Counter()
        for item in splits[split]:
            idx += 1
            src_tag = "kgl" if "kaggle" in item["source"] else "rbf"
            ext = item["img_path"].suffix.lower()
            out_stem = f"{src_tag}_{idx:04d}"
            dst_img = DATASET_DIR / split / "images" / f"{out_stem}{ext}"
            dst_lbl = DATASET_DIR / split / "labels" / f"{out_stem}.txt"
            shutil.copy2(item["img_path"], dst_img)
            dst_lbl.write_text("\n".join(item["label_lines"]) + "\n", encoding="utf-8")

            split_boxes += item["num_boxes"]
            total_boxes += item["num_boxes"]
            split_sources[item["source"]] += 1
            kept_source_counts[item["source"]] += 1
            widths.append(item["width"])
            heights.append(item["height"])

        split_summary[split] = {
            "images": len(splits[split]),
            "boxes": split_boxes,
            "sources": dict(split_sources),
        }

    # Write YOLOv8 data.yaml
    data_cfg = {
        "path": str(DATASET_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": CLASS_NAMES,
    }
    DATA_YAML.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    stats = {
        "raw_total": len(samples),
        "raw_source_counts": collect_info["raw_source_counts"],
        "skipped": collect_info["skipped"],
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
        "phash_threshold": PHASH_THRESHOLD,
        "unique_images": len(unique),
        "total_bounding_boxes": total_boxes,
        "unique_source_counts": dict(kept_source_counts),
        "avg_width": round(sum(widths) / len(widths), 1) if widths else 0,
        "avg_height": round(sum(heights) / len(heights), 1) if heights else 0,
        "splits": split_summary,
        "seed": SEED,
    }
    DATASET_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\nDataset ready!")
    print(json.dumps(stats, indent=2))
    print(f"data.yaml written to: {DATA_YAML}")


if __name__ == "__main__":
    main()
