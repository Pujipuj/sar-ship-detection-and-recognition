from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict, deque
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "Experiments" / "Infer" / "inputs" / "images" / "defense_showcase_mixed_260"

# Balanced for答辩展示:
# - SSDD/HRSID: full-scene detection and counting
# - FUSAR-Ship: ship-type diversity
FUSAR_TARGETS = {
    "Cargo": 55,
    "Fishing": 40,
    "Tanker": 30,
    "Tug": 10,
    "Passenger": 10,
    "Dredger": 5,
    "LawEnforce": 5,
    "HighSpeedCraft": 5,
}

SCENE_SPECS = {
    "HRSID": {
        "total": 70,
        "sources": [
            ("HRSID_test", ROOT / "Datasets" / "HRSID" / "yolo" / "images" / "test", ROOT / "Datasets" / "HRSID" / "yolo" / "labels" / "test"),
            ("HRSID_val", ROOT / "Datasets" / "HRSID" / "yolo" / "images" / "val", ROOT / "Datasets" / "HRSID" / "yolo" / "labels" / "val"),
        ],
        "buckets": [
            ("dense", 20, 15, None),
            ("medium", 25, 5, 14),
            ("sparse", 25, 1, 4),
        ],
    },
    "SSDD": {
        "total": 30,
        "sources": [
            ("SSDD_test", ROOT / "Datasets" / "SSDD" / "yolo" / "images" / "test", ROOT / "Datasets" / "SSDD" / "yolo" / "labels" / "test"),
            ("SSDD_val", ROOT / "Datasets" / "SSDD" / "yolo" / "images" / "val", ROOT / "Datasets" / "SSDD" / "yolo" / "labels" / "val"),
        ],
        "buckets": [
            ("dense", 10, 8, None),
            ("medium", 10, 3, 7),
            ("sparse", 10, 1, 2),
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a mixed defense showcase input set for SAR ship system demo.")
    parser.add_argument("--fusar-root", type=Path, required=True, help="Path to FUSAR_Ship1.0 root")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder under inputs/images")
    parser.add_argument("--seed", type=int, default=20260414, help="Random seed for deterministic sampling")
    return parser.parse_args()


def image_ext(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_scene_records(sources: list[tuple[str, Path, Path]]) -> list[dict]:
    records: list[dict] = []
    for source_name, image_dir, label_dir in sources:
        if not image_dir.exists() or not label_dir.exists():
            continue
        for label_path in sorted(label_dir.glob("*.txt")):
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                continue
            image_path = image_dir / f"{label_path.stem}.jpg"
            if not image_path.exists():
                image_path = image_dir / f"{label_path.stem}.png"
            if not image_path.exists():
                continue
            records.append(
                {
                    "source_set": source_name,
                    "image_path": image_path,
                    "label_path": label_path,
                    "ship_count_gt": len(lines),
                }
            )
    return records


def in_bucket(value: int, min_count: int, max_count: int | None) -> bool:
    if value < min_count:
        return False
    if max_count is not None and value > max_count:
        return False
    return True


def sample_scene_records(name: str, spec: dict, rng: random.Random) -> list[dict]:
    records = collect_scene_records(spec["sources"])
    chosen: list[dict] = []
    used: set[str] = set()

    for bucket_name, target, min_count, max_count in spec["buckets"]:
        candidates = [r for r in records if in_bucket(r["ship_count_gt"], min_count, max_count)]
        rng.shuffle(candidates)
        for record in candidates:
            key = str(record["image_path"])
            if key in used:
                continue
            chosen.append({**record, "bucket": bucket_name, "dataset_group": name})
            used.add(key)
            if sum(1 for x in chosen if x["bucket"] == bucket_name) >= target:
                break

    if len(chosen) < spec["total"]:
        remaining = [r for r in records if str(r["image_path"]) not in used]
        remaining.sort(key=lambda r: (-r["ship_count_gt"], r["image_path"].name))
        for record in remaining:
            chosen.append({**record, "bucket": "fill", "dataset_group": name})
            used.add(str(record["image_path"]))
            if len(chosen) >= spec["total"]:
                break

    return chosen[: spec["total"]]


def round_robin_sample(groups: dict[str, list[Path]], target: int, rng: random.Random) -> list[tuple[str, Path]]:
    queues: dict[str, deque[Path]] = {}
    for subtype, items in groups.items():
        pool = items[:]
        rng.shuffle(pool)
        queues[subtype] = deque(pool)

    order = sorted(queues.keys())
    chosen: list[tuple[str, Path]] = []
    while len(chosen) < target and order:
        next_order: list[str] = []
        for subtype in order:
            queue = queues[subtype]
            if queue:
                chosen.append((subtype, queue.popleft()))
                if len(chosen) >= target:
                    break
            if queue:
                next_order.append(subtype)
        order = next_order
    return chosen


def collect_fusar_records(fusar_root: Path, rng: random.Random) -> list[dict]:
    chosen: list[dict] = []
    for top_class, target in FUSAR_TARGETS.items():
        top_dir = fusar_root / top_class
        if not top_dir.exists():
            continue
        by_subtype: dict[str, list[Path]] = defaultdict(list)
        for path in top_dir.rglob("*"):
            if path.is_file() and image_ext(path):
                subtype = path.parent.name
                by_subtype[subtype].append(path)
        samples = round_robin_sample(by_subtype, target, rng)
        for idx, (subtype, path) in enumerate(samples, start=1):
            chosen.append(
                {
                    "dataset_group": "FUSAR",
                    "source_set": top_class,
                    "subtype": subtype,
                    "image_path": path,
                    "sample_index": idx,
                }
            )
    return chosen


def convert_fusar_to_png(src: Path, dst: Path) -> None:
    with Image.open(src) as image:
        try:
            image.seek(0)
        except Exception:
            pass
        gray = image.convert("L")
        gray.save(dst, format="PNG")


def export_records(output_dir: Path, scene_records: list[dict], fusar_records: list[dict]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    for idx, record in enumerate(scene_records, start=1):
        src = record["image_path"]
        dst_name = f"A_{record['dataset_group']}_{idx:03d}_{src.name}"
        dst = output_dir / dst_name
        shutil.copy2(src, dst)
        manifest.append(
            {
                "kind": "scene_detection",
                "output_name": dst_name,
                "source_dataset": record["dataset_group"],
                "source_split": record["source_set"],
                "source_path": str(src),
                "gt_ship_count": record["ship_count_gt"],
                "bucket": record["bucket"],
            }
        )

    offset = len(scene_records)
    for idx, record in enumerate(fusar_records, start=1):
        src = record["image_path"]
        subtype = record["subtype"].replace(" ", "_")
        dst_name = f"B_FUSAR_{record['source_set']}_{subtype}_{idx:03d}.png"
        dst = output_dir / dst_name
        convert_fusar_to_png(src, dst)
        manifest.append(
            {
                "kind": "ship_type_chip",
                "output_name": dst_name,
                "source_dataset": "FUSAR_Ship1.0",
                "source_class": record["source_set"],
                "source_subtype": record["subtype"],
                "source_path": str(src),
                "note": "Converted from FUSAR TIFF to PNG for stable inference/UI loading.",
            }
        )

    manifest_path = output_dir / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "output_dir": str(output_dir),
        "total_images": len(scene_records) + len(fusar_records),
        "scene_detection_images": len(scene_records),
        "fusar_ship_type_images": len(fusar_records),
        "scene_breakdown": defaultdict(int),
        "fusar_breakdown": defaultdict(int),
    }
    for item in manifest:
        if item["kind"] == "scene_detection":
            summary["scene_breakdown"][item["source_dataset"]] += 1
        else:
            summary["fusar_breakdown"][item["source_class"]] += 1

    summary["scene_breakdown"] = dict(summary["scene_breakdown"])
    summary["fusar_breakdown"] = dict(summary["fusar_breakdown"])
    summary_path = output_dir / "_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    scene_records: list[dict] = []
    for dataset_name, spec in SCENE_SPECS.items():
        scene_records.extend(sample_scene_records(dataset_name, spec, rng))

    fusar_records = collect_fusar_records(args.fusar_root, rng)
    summary = export_records(args.output_dir, scene_records, fusar_records)

    print("Created showcase input folder:")
    print(args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
