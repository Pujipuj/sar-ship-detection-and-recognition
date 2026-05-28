import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def clear_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

def safe_write_empty_label(lbl_path: Path):
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    if not lbl_path.exists():
        lbl_path.write_text("", encoding="utf-8")

def copy_one(img_path: Path, src_lbl_dir: Path, dst_img_dir: Path, dst_lbl_dir: Path, new_stem: str):
    dst_img = dst_img_dir / (new_stem + img_path.suffix.lower())
    shutil.copy2(img_path, dst_img)

    src_lbl = src_lbl_dir / (img_path.stem + ".txt")
    dst_lbl = dst_lbl_dir / (new_stem + ".txt")
    if src_lbl.exists():
        shutil.copy2(src_lbl, dst_lbl)
    else:
        safe_write_empty_label(dst_lbl)

def copy_split_all(src_root: Path, dst_root: Path, split: str, prefix: str):
    src_img_dir = src_root / "images" / split
    src_lbl_dir = src_root / "labels" / split
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split

    ensure_dir(dst_img_dir)
    ensure_dir(dst_lbl_dir)

    imgs = list_images(src_img_dir)
    count = 0
    for img_path in imgs:
        new_stem = f"{prefix}_{img_path.stem}"
        copy_one(img_path, src_lbl_dir, dst_img_dir, dst_lbl_dir, new_stem)
        count += 1
    return count

def copy_split_sample_by_count(src_root: Path, dst_root: Path, split: str, prefix: str, target_count: int, seed: int):
    """
    从 src_root 的 split 中随机采样 target_count 张复制到 dst_root
    """
    src_img_dir = src_root / "images" / split
    src_lbl_dir = src_root / "labels" / split
    dst_img_dir = dst_root / "images" / split
    dst_lbl_dir = dst_root / "labels" / split

    ensure_dir(dst_img_dir)
    ensure_dir(dst_lbl_dir)

    imgs = list_images(src_img_dir)
    if not imgs or target_count <= 0:
        return 0

    if target_count >= len(imgs):
        chosen = imgs
    else:
        random.seed(seed)
        chosen = random.sample(imgs, target_count)

    count = 0
    for img_path in chosen:
        new_stem = f"{prefix}_{img_path.stem}"
        copy_one(img_path, src_lbl_dir, dst_img_dir, dst_lbl_dir, new_stem)
        count += 1
    return count

def write_shipdet_yaml(yaml_path: Path, shipdet_root: Path):
    content = f"""# Auto-generated
path: {shipdet_root.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: ship
"""
    yaml_path.write_text(content, encoding="utf-8")

def assert_dataset_layout(ds_root: Path, name: str):
    if not ds_root.exists():
        raise FileNotFoundError(f"[{name}] not found: {ds_root}")
    if not (ds_root / "images").exists():
        raise FileNotFoundError(f"[{name}] missing images/: {ds_root / 'images'}")
    if not (ds_root / "labels").exists():
        raise FileNotFoundError(f"[{name}] missing labels/: {ds_root / 'labels'}")

def main(project_root: Path, hrsid_frac_of_ssdd_train: float = 0.25, hrsid_frac_of_ssdd_val: float = 0.25, seed: int = 42):
    """
    hrsid_frac_of_ssdd_train:
      表示 HRSID_train 目标数量 = SSDD_train * hrsid_frac_of_ssdd_train
      例如 0.25 -> 约等于 80:20（因为 20/80=0.25）
    """
    ssdd_yolo = project_root / "Datasets" / "SSDD" / "yolo"
    hrsid_yolo = project_root / "Datasets" / "HRSID" / "yolo"
    shipdet_yolo = project_root / "Datasets" / "ShipDet" / "yolo"

    assert_dataset_layout(ssdd_yolo, "SSDD")
    assert_dataset_layout(hrsid_yolo, "HRSID")

    # 重建输出
    clear_dir(shipdet_yolo)
    for sp in ["train", "val", "test"]:
        ensure_dir(shipdet_yolo / "images" / sp)
        ensure_dir(shipdet_yolo / "labels" / sp)

    stats = {}

    # 1) SSDD 全量
    stats["SSDD_train"] = copy_split_all(ssdd_yolo, shipdet_yolo, "train", "SSDD")
    stats["SSDD_val"]   = copy_split_all(ssdd_yolo, shipdet_yolo, "val", "SSDD")
    stats["SSDD_test"]  = copy_split_all(ssdd_yolo, shipdet_yolo, "test", "SSDD")

    # 2) HRSID 按“目标数量”采样 —— 关键改动
    target_train = int(stats["SSDD_train"] * hrsid_frac_of_ssdd_train)
    target_val   = int(stats["SSDD_val"]   * hrsid_frac_of_ssdd_val)

    stats["HRSID_train"] = copy_split_sample_by_count(hrsid_yolo, shipdet_yolo, "train", "HRSID", target_train, seed=seed)
    stats["HRSID_val"]   = copy_split_sample_by_count(hrsid_yolo, shipdet_yolo, "val", "HRSID", target_val, seed=seed + 1)

    # 3) test：只用 SSDD（保证公平）
    stats["HRSID_test"] = 0

    # 4) 写 yaml
    yaml_path = shipdet_yolo / "shipdet.yaml"
    write_shipdet_yaml(yaml_path, shipdet_yolo)

    # 5) 打印统计
    print("Build ShipDet (SSDD + sampled HRSID) Done")
    print(f"  output: {shipdet_yolo}")
    print(f"  yaml  : {yaml_path}")
    print("  ---- counts ----")
    for k in ["SSDD_train","SSDD_val","SSDD_test","HRSID_train","HRSID_val","HRSID_test"]:
        print(f"  {k:12s}: {stats.get(k, 0)}")

    total_train = stats["SSDD_train"] + stats["HRSID_train"]
    total_val   = stats["SSDD_val"] + stats["HRSID_val"]
    total_test  = stats["SSDD_test"] + stats["HRSID_test"]
    print("  ---- merged total ----")
    print(f"  train_total : {total_train}")
    print(f"  val_total   : {total_val}")
    print(f"  test_total  : {total_test}")

    # 额外：给你打印最终训练占比（你写论文方便）
    if total_train > 0:
        ssdd_pct = stats["SSDD_train"] / total_train * 100
        hrsid_pct = stats["HRSID_train"] / total_train * 100
        print("  ---- train ratio ----")
        print(f"  SSDD: {ssdd_pct:.1f}%   HRSID: {hrsid_pct:.1f}%   (target HRSID ~= {hrsid_frac_of_ssdd_train:.2f} * SSDD)")

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    # 默认：0.25 -> 约等于 80:20（HRSID 目标数量 = SSDD * 0.25）
    main(
        project_root=project_root,
        hrsid_frac_of_ssdd_train=0.25,
        hrsid_frac_of_ssdd_val=0.25,
        seed=42
    )
