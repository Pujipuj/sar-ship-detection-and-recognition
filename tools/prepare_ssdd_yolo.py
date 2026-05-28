from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


CLASS_NAMES = ["ship"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def convert_bbox(img_w: int, img_h: int, xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[float, float, float, float]:
    x = ((xmin + xmax) / 2.0) / img_w
    y = ((ymin + ymax) / 2.0) / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    return (
        min(max(x, 0.0), 1.0),
        min(max(y, 0.0), 1.0),
        min(max(w, 0.0), 1.0),
        min(max(h, 0.0), 1.0),
    )


def parse_voc_xml(xml_path: Path) -> list[tuple[int, float, float, float, float]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")

    img_w = int(size.findtext("width", "0"))
    img_h = int(size.findtext("height", "0"))

    labels = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name not in CLASS_NAMES:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        cls_id = CLASS_NAMES.index(name)
        labels.append(
            (
                cls_id,
                *convert_bbox(
                    img_w,
                    img_h,
                    float(bnd.findtext("xmin", "0")),
                    float(bnd.findtext("ymin", "0")),
                    float(bnd.findtext("xmax", "0")),
                    float(bnd.findtext("ymax", "0")),
                ),
            )
        )
    return labels


def copy_pair(img_path: Path, xml_path: Path, img_out: Path, label_out: Path) -> None:
    shutil.copy2(img_path, img_out)
    labels = parse_voc_xml(xml_path)
    with label_out.open("w", encoding="utf-8") as f:
        for cls_id, x, y, w, h in labels:
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def list_images(folder: Path) -> list[Path]:
    files: list[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(folder.glob(f"*{ext}"))
    return sorted(files)


def prepare_ssdd(voc_root: Path, out_root: Path, val_ratio: float, seed: int) -> None:
    random.seed(seed)

    voc_train_img = voc_root / "JPEGImages_train"
    voc_train_ann = voc_root / "Annotations_train"
    voc_test_img = voc_root / "JPEGImages_test"
    voc_test_ann = voc_root / "Annotations_test"

    if not voc_train_img.exists() or not voc_train_ann.exists():
        raise FileNotFoundError("VOC train folders not found. Check --voc-root.")

    out_images = out_root / "images"
    out_labels = out_root / "labels"
    for split in ["train", "val", "test"]:
        ensure_dir(out_images / split)
        ensure_dir(out_labels / split)

    train_imgs = list_images(voc_train_img)
    ids = [p.stem for p in train_imgs]
    random.shuffle(ids)
    val_count = int(len(ids) * val_ratio)
    val_ids = set(ids[:val_count])

    for img in train_imgs:
        img_id = img.stem
        xml = voc_train_ann / f"{img_id}.xml"
        if not xml.exists():
            continue
        split = "val" if img_id in val_ids else "train"
        copy_pair(img, xml, out_images / split / img.name, out_labels / split / f"{img_id}.txt")

    if voc_test_img.exists() and voc_test_ann.exists():
        for img in list_images(voc_test_img):
            img_id = img.stem
            xml = voc_test_ann / f"{img_id}.xml"
            if xml.exists():
                copy_pair(img, xml, out_images / "test" / img.name, out_labels / "test" / f"{img_id}.txt")

    yaml_text = f"""path: {out_root.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: ship
"""
    yaml_path = out_root / "ssdd.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"YOLO dataset: {out_root}")
    print(f"YAML: {yaml_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SSDD VOC-style annotations to YOLO format.")
    parser.add_argument("--voc-root", required=True, type=Path, help="SSDD VOC root directory.")
    parser.add_argument("--out-root", required=True, type=Path, help="Output YOLO dataset root.")
    parser.add_argument("--val-ratio", default=0.2, type=float, help="Validation split ratio from training set.")
    parser.add_argument("--seed", default=42, type=int, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_ssdd(args.voc_root, args.out_root, args.val_ratio, args.seed)
