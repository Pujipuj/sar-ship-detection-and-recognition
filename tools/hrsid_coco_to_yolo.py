import json
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def coco_bbox_to_yolo(bbox_xywh, img_w, img_h):
    x, y, w, h = bbox_xywh
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    ww = w / img_w
    hh = h / img_h
    # clip
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    ww = min(max(ww, 0.0), 1.0)
    hh = min(max(hh, 0.0), 1.0)
    return cx, cy, ww, hh

def write_yaml(yaml_path: Path, dataset_root: Path):
    content = f"""# Auto-generated
path: {dataset_root.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: ship
"""
    yaml_path.write_text(content, encoding="utf-8")

def load_coco(coco_json: Path):
    with open(coco_json, "r", encoding="utf-8") as f:
        return json.load(f)

def build_maps(coco: dict):
    # ship -> cls 0
    cat_id_to_cls = {}
    for c in coco.get("categories", []):
        if str(c.get("name", "")).lower() == "ship":
            cat_id_to_cls[int(c["id"])] = 0
    if not cat_id_to_cls:
        raise RuntimeError("No 'ship' category found in categories.")

    id_to_image = {}
    for im in coco.get("images", []):
        iid = int(im["id"])
        id_to_image[iid] = {
            "file_name": im["file_name"],
            "width": int(im["width"]),
            "height": int(im["height"]),
        }

    ann_by_image = {}
    for ann in coco.get("annotations", []):
        image_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        if cat_id not in cat_id_to_cls:
            continue
        bbox = ann.get("bbox", None)
        if bbox is None or len(bbox) != 4:
            continue
        ann_by_image.setdefault(image_id, []).append((cat_id_to_cls[cat_id], bbox))

    return id_to_image, ann_by_image

def convert_split(
    coco_json: Path,
    img_src_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    copy_images: bool = True
):
    coco = load_coco(coco_json)
    id_to_image, ann_by_image = build_maps(coco)

    ensure_dir(out_images_dir)
    ensure_dir(out_labels_dir)

    valid_ids = []
    missing = 0
    for iid, info in id_to_image.items():
        fn = info["file_name"]
        if Path(fn).suffix.lower() not in IMG_EXTS:
            continue
        if not (img_src_dir / fn).exists():
            missing += 1
            continue
        valid_ids.append(iid)

    converted = 0
    for iid in valid_ids:
        info = id_to_image[iid]
        fn = info["file_name"]
        w, h = info["width"], info["height"]

        src_img = img_src_dir / fn
        dst_img = out_images_dir / Path(fn).name
        dst_lbl = out_labels_dir / (Path(fn).stem + ".txt")

        if copy_images:
            shutil.copy2(src_img, dst_img)

        yolo_lines = []
        for cls, bbox_xywh in ann_by_image.get(iid, []):
            cx, cy, ww, hh = coco_bbox_to_yolo(bbox_xywh, w, h)
            if ww * hh < 1e-7:
                continue
            yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}")

        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        converted += 1

    return len(valid_ids), converted, missing

def move_some_train_to_val(out_root: Path, val_ratio: float, seed: int = 42):
    """
    从 images/train 抽一部分到 images/val（labels 同步移动）
    """
    random.seed(seed)
    train_img_dir = out_root / "images" / "train"
    train_lbl_dir = out_root / "labels" / "train"
    val_img_dir = out_root / "images" / "val"
    val_lbl_dir = out_root / "labels" / "val"

    ensure_dir(val_img_dir)
    ensure_dir(val_lbl_dir)

    imgs = [p for p in train_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    random.shuffle(imgs)

    n_val = int(len(imgs) * val_ratio)
    to_move = imgs[:n_val]

    for img_path in to_move:
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")

        shutil.move(str(img_path), str(val_img_dir / img_path.name))
        if lbl_path.exists():
            shutil.move(str(lbl_path), str(val_lbl_dir / lbl_path.name))
        else:
            # 没label就写空
            (val_lbl_dir / (img_path.stem + ".txt")).write_text("", encoding="utf-8")

    return len(imgs), n_val

def main(project_root: Path, val_ratio: float = 0.1, seed: int = 42, copy_images: bool = True):
    hrsid_original = project_root / "Datasets" / "HRSID" / "original"
    img_src_dir = hrsid_original / "JPEGImages"
    ann_dir = hrsid_original / "annotations"

    train_json = ann_dir / "train2017.json"
    test_json = ann_dir / "test2017.json"

    out_root = project_root / "Datasets" / "HRSID" / "yolo"

    # 准备目录
    for sp in ["train", "val", "test"]:
        ensure_dir(out_root / "images" / sp)
        ensure_dir(out_root / "labels" / sp)

    # 先清空（避免你多次运行叠加）
    for sp in ["train", "val", "test"]:
        shutil.rmtree(out_root / "images" / sp, ignore_errors=True)
        shutil.rmtree(out_root / "labels" / sp, ignore_errors=True)
        ensure_dir(out_root / "images" / sp)
        ensure_dir(out_root / "labels" / sp)

    if not train_json.exists():
        raise FileNotFoundError(f"train json not found: {train_json}")
    if not test_json.exists():
        raise FileNotFoundError(f"test json not found: {test_json}")
    if not img_src_dir.exists():
        raise FileNotFoundError(f"image dir not found: {img_src_dir}")

    # 转 train -> train
    n_ids, converted, missing = convert_split(
        coco_json=train_json,
        img_src_dir=img_src_dir,
        out_images_dir=out_root / "images" / "train",
        out_labels_dir=out_root / "labels" / "train",
        copy_images=copy_images
    )

    # 从 train 抽 val
    n_train_imgs, n_val = move_some_train_to_val(out_root, val_ratio=val_ratio, seed=seed)

    # 转 test -> test
    n_ids_t, converted_t, missing_t = convert_split(
        coco_json=test_json,
        img_src_dir=img_src_dir,
        out_images_dir=out_root / "images" / "test",
        out_labels_dir=out_root / "labels" / "test",
        copy_images=copy_images
    )

    # 写 yaml
    yaml_path = out_root / "hrsid.yaml"
    write_yaml(yaml_path, out_root)

    print("HRSID COCO -> YOLO (train/val/test) Done")
    print(f"  images src: {img_src_dir}")
    print(f"  out: {out_root}")
    print(f"  train: ids={n_ids}, converted={converted}, missing_files_skipped={missing}")
    print(f"  val: moved_from_train={n_val} / train_total_before_move={n_train_imgs}")
    print(f"  test: ids={n_ids_t}, converted={converted_t}, missing_files_skipped={missing_t}")
    print(f"  yaml: {yaml_path}")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    main(project_root=project_root, val_ratio=0.1, seed=42, copy_images=True)
