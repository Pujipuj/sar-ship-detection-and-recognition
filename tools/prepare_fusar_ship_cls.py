from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path


SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42

# Four-class setting used by the thesis experiments.
CLASS_MAPPING = {
    "cargo": ["Cargo"],
    "fishing": ["Fishing"],
    "tanker": ["Tanker"],
    "other": [
        "Dredger",
        "Other",
        "Passenger",
        "Tug",
        "Unspecified",
        "LawEnforce",
        "HighSpeedCraft",
        "PortTender",
        "DiveVessel",
        "Reserved",
        "WingInGrnd",
    ],
}

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def iter_source_files(source_root: Path, category: str) -> list[Path]:
    src_dir = source_root / category
    files: list[Path] = []
    for path in src_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            files.append(path)
    return sorted(files)


def split_group(files: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    files = files[:]
    rng.shuffle(files)
    n = len(files)
    n_train = round(n * SPLIT_RATIOS["train"])
    n_val = round(n * SPLIT_RATIOS["val"])
    n_test = n - n_train - n_val
    return {
        "train": files[:n_train],
        "val": files[n_train : n_train + n_val],
        "test": files[n_train + n_val : n_train + n_val + n_test],
    }


def ensure_layout(target_root: Path) -> None:
    for split in SPLIT_RATIOS:
        for cls in CLASS_MAPPING:
            (target_root / split / cls).mkdir(parents=True, exist_ok=True)


def build_dataset(source_root: Path, target_root: Path, seed: int, reset: bool) -> None:
    rng = random.Random(seed)
    split_counts = {split: defaultdict(int) for split in SPLIT_RATIOS}

    if reset and target_root.exists():
        shutil.rmtree(target_root)
    ensure_layout(target_root)

    for target_class, source_categories in CLASS_MAPPING.items():
        grouped: dict[str, list[Path]] = defaultdict(list)
        for source_category in source_categories:
            for path in iter_source_files(source_root, source_category):
                rel = path.relative_to(source_root)
                parts = rel.parts
                subgroup = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
                grouped[subgroup].append(path)

        for files in grouped.values():
            parts = split_group(files, rng)
            for split, split_files in parts.items():
                for src in split_files:
                    dst = target_root / split / target_class / src.name
                    shutil.copy2(src, dst)
                    split_counts[split][target_class] += 1

    print("Finished building FUSAR-Ship-cls4")
    for split in ("train", "val", "test"):
        print(f"[{split}]")
        for cls in CLASS_MAPPING:
            print(f"  {cls}: {split_counts[split][cls]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the four-class FUSAR-Ship dataset.")
    parser.add_argument("--source-root", required=True, type=Path, help="Original FUSAR-Ship root directory.")
    parser.add_argument("--target-root", required=True, type=Path, help="Output ImageFolder-style dataset root.")
    parser.add_argument("--seed", default=DEFAULT_SEED, type=int, help="Random seed for train/val/test split.")
    parser.add_argument("--reset", action="store_true", help="Remove the target directory before rebuilding.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(args.source_root, args.target_root, args.seed, args.reset)
