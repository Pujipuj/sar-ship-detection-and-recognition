import json
import math
import os
import statistics
import csv
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from sar_cfar_dedup import DEFAULT_CFAR_DEDUP_CONFIG, apply_cfar_connected_dedup, config_to_dict
from ship_application import (
    DEFAULT_SHIP_APPLICATION_CONFIG,
    build_ship_application_record,
    config_to_dict as ship_app_config_to_dict,
)
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

ROOT = Path(__file__).resolve().parent

INFER_ROOT = ROOT / "Experiments" / "Infer"
INPUT_IMAGES_ROOT = INFER_ROOT / "inputs" / "images"
INPUT_VIDEOS = INFER_ROOT / "inputs" / "videos"
OUTPUT_IMAGES_ROOT = INFER_ROOT / "outputs" / "images"
OUTPUT_IMAGES_SOFT_NMS_ROOT = INFER_ROOT / "outputs" / "images_soft_nms"
OUTPUT_VIDEOS_ROOT = INFER_ROOT / "outputs" / "videos"
OUTPUT_CFAR_DEDUP_ROOT = INFER_ROOT / "outputs" / "cfar_connected_dedup"
OUTPUT_SHIP_APPLICATION_ROOT = INFER_ROOT / "outputs" / "ship_application"
META_DIR = INFER_ROOT / "meta"
PREPARED_INPUT_IMAGES_ROOT = INFER_ROOT / "inputs" / "_prepared_images"


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)

# Choose which image set under Experiments/Infer/inputs/images to infer.
# Examples: "shipdettest_legacy", "iceye_rotterdam_press_samples"
INPUT_IMAGE_SUBDIR = os.getenv("SAR_INPUT_IMAGE_SUBDIR", "iceye_rotterdam_press_samples").strip()
INPUT_IMAGE_DIR_OVERRIDE = os.getenv("SAR_INPUT_IMAGE_DIR", "").strip()

# Set this manually when you want a fixed source name in the experiment title.
# Examples: "SSDDtest", "HRSIDtest", "ShipDettest", "SSDDInshoreTest", "SSDDOffshoreTest"
INFER_DATASET_NAME_OVERRIDE = os.getenv("SAR_INFER_DATASET_NAME", "").strip()
for path in [INPUT_IMAGES_ROOT, INPUT_VIDEOS, OUTPUT_IMAGES_ROOT, OUTPUT_IMAGES_SOFT_NMS_ROOT, OUTPUT_VIDEOS_ROOT, OUTPUT_CFAR_DEDUP_ROOT, OUTPUT_SHIP_APPLICATION_ROOT, META_DIR, PREPARED_INPUT_IMAGES_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

if INPUT_IMAGE_DIR_OVERRIDE:
    INPUT_IMAGES = Path(INPUT_IMAGE_DIR_OVERRIDE).expanduser()
else:
    INPUT_IMAGES = INPUT_IMAGES_ROOT / INPUT_IMAGE_SUBDIR if INPUT_IMAGE_SUBDIR else INPUT_IMAGES_ROOT

if INPUT_IMAGE_DIR_OVERRIDE and not INPUT_IMAGES.exists():
    raise FileNotFoundError(f"Selected input image dir not found: {INPUT_IMAGES}")

if not INPUT_IMAGE_DIR_OVERRIDE and INPUT_IMAGE_SUBDIR and not INPUT_IMAGES.exists():
    available_sets = sorted([p.name for p in INPUT_IMAGES_ROOT.iterdir() if p.is_dir()])
    raise FileNotFoundError(
        f"Selected input image set not found: {INPUT_IMAGES}\nAvailable sets: {available_sets}"
    )
if not INPUT_IMAGE_DIR_OVERRIDE and INPUT_IMAGE_SUBDIR:
    INPUT_IMAGES.mkdir(parents=True, exist_ok=True)

INPUT_SET_NAME = INPUT_IMAGES.name if INPUT_IMAGES.name else (INPUT_IMAGE_SUBDIR or "root")

# Update this run name when you want to infer with a different trained model.
TRAIN_RUN_NAME = os.getenv("SAR_TRAIN_RUN_NAME", "exp-ShipDet+YOLO11N-P2-BiFPN+Train").strip()
BEST_PT = ROOT / "runs" / TRAIN_RUN_NAME / "weights" / "best.pt"
if not BEST_PT.exists():
    raise FileNotFoundError(f"best.pt not found: {BEST_PT}")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}

image_files = [p for p in INPUT_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
video_files = [p for p in INPUT_VIDEOS.iterdir() if p.is_file() and p.suffix.lower() in VID_EXTS]

if not image_files and not video_files:
    raise RuntimeError("No images or videos were found in Experiments/Infer/inputs.")

USE_DEDUP = _env_flag("SAR_USE_DEDUP", False)
USE_SOFT_NMS = _env_flag("SAR_USE_SOFT_NMS", True)
USE_CFAR_CONNECTED_DEDUP = _env_flag("SAR_USE_CFAR_CONNECTED_DEDUP", True)
USE_SHIP_APPLICATION = _env_flag("SAR_USE_SHIP_APPLICATION", True)
DEVICE = _env_int("SAR_DEVICE", 0)
UNIFIED_IMAGE_INFER = {
    "imgsz": _env_int("SAR_IMGSZ", 1024),
    "conf": _env_float("SAR_CONF", 0.15),
    "iou": _env_float("SAR_IOU", 0.50),
    "max_det": _env_int("SAR_MAX_DET", 300),
}

DEDUP_RULES = {
    "cluttered": {
        "iou_thr": 0.50,
        "norm_center_thr": 0.30,
        "area_ratio_thr": 0.70,
        "aspect_diff_thr": 0.30,
        "conf_gap_thr": 0.10,
        "min_match_count": 4,
        "high_conf_keep_thr": 0.75,
    },
    "clean": {
        "iou_thr": 0.45,
        "norm_center_thr": 0.35,
        "area_ratio_thr": 0.65,
        "aspect_diff_thr": 0.35,
        "conf_gap_thr": 0.08,
        "min_match_count": 4,
        "high_conf_keep_thr": 0.75,
    },
}

SOFT_NMS_CONFIG = {
    "method": "linear",  # linear / gaussian
    "iou_thr": 0.45,
    "sigma": 0.50,
    "score_thr": 0.12,
    "max_det": UNIFIED_IMAGE_INFER["max_det"],
}
CFAR_CONNECTED_DEDUP_CONFIG = DEFAULT_CFAR_DEDUP_CONFIG
SHIP_APPLICATION_CONFIG = DEFAULT_SHIP_APPLICATION_CONFIG


def prepare_image_for_inference(image_path: Path) -> Path:
    suffix = image_path.suffix.lower()
    if suffix not in {".tif", ".tiff"}:
        return image_path

    prepared_dir = PREPARED_INPUT_IMAGES_ROOT / (INPUT_SET_NAME or "root")
    prepared_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = prepared_dir / f"{image_path.stem}.png"

    src_mtime = image_path.stat().st_mtime
    if prepared_path.exists() and prepared_path.stat().st_mtime >= src_mtime:
        return prepared_path

    with Image.open(image_path) as im:
        im.seek(0)  # ICEYE QLK TIFFs are multi-resolution pyramids; use the base-resolution page.
        frame = im.convert("L")
        frame.save(prepared_path)

    return prepared_path


def parse_train_dataset_name(best_pt: Path) -> str:
    run_name = best_pt.parents[1].name.lower()
    if run_name.startswith("exp-") and "+" in run_name:
        dataset_token = run_name[4:].split("+", 1)[0]
        if dataset_token == "shipdet":
            return "ShipDet"
        if dataset_token == "ssdd":
            return "SSDD"
        if dataset_token == "hrsid":
            return "HRSID"
    if run_name.startswith("shipdet"):
        return "ShipDet"
    if run_name.startswith("ssdd"):
        return "SSDD"
    if run_name.startswith("hrsid"):
        return "HRSID"
    return "TrainSet"


def parse_weight_name(best_pt: Path) -> str:
    run_name = best_pt.parents[1].name.lower()
    if "yolo11n" in run_name:
        base = "YOLO11n"
    elif "yolo11s" in run_name:
        base = "YOLO11s"
    elif "yolo11m" in run_name:
        base = "YOLO11m"
    elif "yolo11l" in run_name:
        base = "YOLO11l"
    elif "yolo11x" in run_name:
        base = "YOLO11x"
    else:
        base = "YOLO"
    if "p2" in run_name:
        base += "-P2"
    if "bifpn" in run_name:
        base += "-BiFPN"
    return base


def image_name_set_from_dir(dir_path: Path) -> set[str]:
    if not dir_path.exists():
        return set()
    return {p.name for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}


def image_name_set_from_scene_csv(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    names = set()
    for line in csv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        if ".jpg" in line:
            candidate = line.split(",")[0].strip()
            if candidate.lower().endswith(".jpg"):
                names.add(candidate)
    return names


def parse_selected_input_set_name() -> str:
    if INPUT_IMAGE_DIR_OVERRIDE:
        return Path(INPUT_IMAGE_DIR_OVERRIDE).name
    if not INPUT_IMAGE_SUBDIR:
        return ""
    name = INPUT_IMAGE_SUBDIR.lower()
    if name == "shipdettest_legacy":
        return "ShipDettest"
    if name.startswith("iceye_rotterdam"):
        return "ICEYE-Rotterdam"
    return INPUT_IMAGE_SUBDIR


def parse_infer_dataset_name() -> str:
    if INFER_DATASET_NAME_OVERRIDE:
        return INFER_DATASET_NAME_OVERRIDE
    selected_name = parse_selected_input_set_name()
    if selected_name:
        return selected_name

    current_image_names = {p.name for p in image_files}
    ssdd_test_dir = ROOT / "Datasets" / "SSDD" / "yolo" / "images" / "test"
    hrsid_test_dir = ROOT / "Datasets" / "HRSID" / "yolo" / "images" / "test"
    shipdet_test_dir = ROOT / "Datasets" / "ShipDet" / "yolo" / "images" / "test"
    inshore_csv = ROOT / "Datasets" / "SSDD" / "original" / "test_inshore_labels.csv"
    offshore_csv = ROOT / "Datasets" / "SSDD" / "original" / "test_offshore_labels.csv"

    named_sets = [
        ("SSDDInshoreTest", image_name_set_from_scene_csv(inshore_csv)),
        ("SSDDOffshoreTest", image_name_set_from_scene_csv(offshore_csv)),
        ("SSDDtest", image_name_set_from_dir(ssdd_test_dir)),
        ("HRSIDtest", image_name_set_from_dir(hrsid_test_dir)),
        ("ShipDettest", image_name_set_from_dir(shipdet_test_dir)),
    ]

    if image_files:
        for dataset_name, dataset_names in named_sets:
            if dataset_names and current_image_names == dataset_names:
                return dataset_name
        for dataset_name, dataset_names in named_sets:
            if dataset_names and current_image_names and current_image_names.issubset(dataset_names):
                return dataset_name.replace("Test", "Subset")
    if image_files and video_files:
        return f"CustomMixedI{len(image_files)}V{len(video_files)}"
    if video_files:
        return f"CustomVideos{len(video_files)}"
    return f"CustomImages{len(image_files)}"


def build_exp_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    train_dataset = parse_train_dataset_name(BEST_PT)
    infer_dataset = parse_infer_dataset_name()
    weight_name = parse_weight_name(BEST_PT)
    return f"exp-{timestamp}-{train_dataset}+{infer_dataset}+{weight_name}"


def box_iou_xyxy(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def soft_nms_boxes(result) -> dict:
    if not USE_SOFT_NMS:
        return {"before": 0 if result.boxes is None else len(result.boxes), "after": 0 if result.boxes is None else len(result.boxes)}
    if result.boxes is None or len(result.boxes) <= 1:
        return {"before": 0 if result.boxes is None else len(result.boxes), "after": 0 if result.boxes is None else len(result.boxes)}

    boxes_data = result.boxes.data
    if not isinstance(boxes_data, torch.Tensor):
        boxes_data = torch.as_tensor(boxes_data)
    boxes_data = boxes_data.detach().cpu().clone()

    cfg = SOFT_NMS_CONFIG
    method = cfg["method"].lower()
    score_thr = float(cfg["score_thr"])
    iou_thr = float(cfg["iou_thr"])
    sigma = float(cfg["sigma"])
    max_det = int(cfg["max_det"])

    kept = []
    working = boxes_data

    while working.numel() > 0 and len(kept) < max_det:
        scores = working[:, 4]
        best_idx = int(torch.argmax(scores).item())
        best = working[best_idx].clone()
        kept.append(best)

        if len(working) == 1:
            break

        remaining_mask = torch.ones(len(working), dtype=torch.bool)
        remaining_mask[best_idx] = False
        remaining = working[remaining_mask].clone()

        if remaining.numel() == 0:
            break

        for i in range(len(remaining)):
            iou = box_iou_xyxy(best[:4], remaining[i, :4])
            if method == "linear":
                if iou > iou_thr:
                    remaining[i, 4] *= max(0.0, 1.0 - iou)
            elif method == "gaussian":
                remaining[i, 4] *= math.exp(-(iou * iou) / sigma)
            else:
                raise ValueError(f"Unsupported Soft-NMS method: {method}")

        working = remaining[remaining[:, 4] >= score_thr]

    filtered = torch.stack(kept, dim=0) if kept else boxes_data[:0]
    result.boxes = Boxes(filtered, result.orig_shape)
    return {"before": int(len(boxes_data)), "after": int(len(filtered))}


def should_suppress_duplicate(candidate: torch.Tensor, kept: torch.Tensor, scene_mode: str = "clean") -> bool:
    cfg = DEDUP_RULES[scene_mode]
    conf_c = float(candidate[-2])
    conf_k = float(kept[-2])

    # Keep both when both detections are already very confident.
    if conf_c > cfg["high_conf_keep_thr"] and conf_k > cfg["high_conf_keep_thr"]:
        return False

    box_c = candidate[:4]
    box_k = kept[:4]

    iou = box_iou_xyxy(box_c, box_k)

    cx_c = float((box_c[0] + box_c[2]) * 0.5)
    cy_c = float((box_c[1] + box_c[3]) * 0.5)
    cx_k = float((box_k[0] + box_k[2]) * 0.5)
    cy_k = float((box_k[1] + box_k[3]) * 0.5)
    center_dist = math.hypot(cx_c - cx_k, cy_c - cy_k)

    w_c = max(float(box_c[2] - box_c[0]), 1e-6)
    h_c = max(float(box_c[3] - box_c[1]), 1e-6)
    w_k = max(float(box_k[2] - box_k[0]), 1e-6)
    h_k = max(float(box_k[3] - box_k[1]), 1e-6)
    diag_ref = max(min(math.hypot(w_c, h_c), math.hypot(w_k, h_k)), 1e-6)
    norm_center_dist = center_dist / diag_ref

    area_c = w_c * h_c
    area_k = w_k * h_k
    area_ratio = min(area_c, area_k) / max(area_c, area_k)
    aspect_ratio_diff = abs(math.log((w_c / h_c) / (w_k / h_k)))
    conf_gap = abs(conf_c - conf_k)

    match_count = 0
    match_count += iou > cfg["iou_thr"]
    match_count += norm_center_dist < cfg["norm_center_thr"]
    match_count += area_ratio > cfg["area_ratio_thr"]
    match_count += aspect_ratio_diff < cfg["aspect_diff_thr"]
    match_count += conf_gap > cfg["conf_gap_thr"]

    return match_count >= cfg["min_match_count"]


def deduplicate_result_boxes(result, scene_mode: str = "clean") -> dict:
    if not USE_DEDUP:
        return {"before": 0 if result.boxes is None else len(result.boxes), "after": 0 if result.boxes is None else len(result.boxes)}
    if result.boxes is None or len(result.boxes) <= 1:
        return {"before": 0 if result.boxes is None else len(result.boxes), "after": 0 if result.boxes is None else len(result.boxes)}

    boxes_data = result.boxes.data
    if not isinstance(boxes_data, torch.Tensor):
        boxes_data = torch.as_tensor(boxes_data)
    boxes_data = boxes_data.detach().cpu()

    order = torch.argsort(boxes_data[:, -2], descending=True)
    boxes_sorted = boxes_data[order]

    kept = []
    for candidate in boxes_sorted:
        suppress = any(should_suppress_duplicate(candidate, prev, scene_mode) for prev in kept)
        if not suppress:
            kept.append(candidate)

    filtered = torch.stack(kept, dim=0) if kept else boxes_sorted[:0]
    result.boxes = Boxes(filtered, result.orig_shape)
    return {"before": int(len(boxes_sorted)), "after": int(len(filtered))}


EXP_NAME = build_exp_name()
model = YOLO(str(BEST_PT))
all_results = []
image_output_dir = OUTPUT_IMAGES_ROOT / EXP_NAME
image_output_dir.mkdir(parents=True, exist_ok=True)
image_soft_nms_output_dir = OUTPUT_IMAGES_SOFT_NMS_ROOT / EXP_NAME
image_soft_nms_output_dir.mkdir(parents=True, exist_ok=True)
cfar_dedup_output_dir = OUTPUT_CFAR_DEDUP_ROOT / EXP_NAME
cfar_dedup_output_dir.mkdir(parents=True, exist_ok=True)
ship_application_output_dir = OUTPUT_SHIP_APPLICATION_ROOT / EXP_NAME
ship_application_output_dir.mkdir(parents=True, exist_ok=True)
dedup_summary = {"before": 0, "after": 0}
soft_nms_summary = {"before": 0, "after": 0}
cfar_connected_dedup_summary = {"before": 0, "after": 0, "num_components": 0, "num_groups": 0, "num_removed": 0}
ship_application_records = []
per_image_stats = []

print("Start inference...")
print("EXP_NAME:", EXP_NAME)
if INPUT_IMAGE_DIR_OVERRIDE:
    print("Selected image dir:", INPUT_IMAGES)
elif INPUT_IMAGE_SUBDIR:
    print("Selected image set:", INPUT_IMAGE_SUBDIR)

if image_files:
    print(f"Images: {len(image_files)}, output -> outputs/images/{EXP_NAME}")
    print(
        "Using unified image infer params: "
        f"imgsz={UNIFIED_IMAGE_INFER['imgsz']}, "
        f"conf={UNIFIED_IMAGE_INFER['conf']}, iou={UNIFIED_IMAGE_INFER['iou']}, "
        f"max_det={UNIFIED_IMAGE_INFER['max_det']}"
    )

    total_images = len(image_files)
    for image_idx, image_path in enumerate(image_files, start=1):
        print(f"[{image_idx}/{total_images}] Preparing: {image_path.name}")
        prepared_image_path = prepare_image_for_inference(image_path)
        if prepared_image_path != image_path:
            print(f"[{image_idx}/{total_images}] TIFF page-0 extracted -> {prepared_image_path.name}")

        img_results = model.predict(
            source=str(prepared_image_path),
            imgsz=UNIFIED_IMAGE_INFER["imgsz"],
            conf=UNIFIED_IMAGE_INFER["conf"],
            iou=UNIFIED_IMAGE_INFER["iou"],
            max_det=UNIFIED_IMAGE_INFER["max_det"],
            device=DEVICE,
            save=False,
            save_txt=False,
            show_labels=True,
            show_conf=True,
            project=str(OUTPUT_IMAGES_ROOT),
            name=EXP_NAME,
            exist_ok=True,
        )
        for result in img_results:
            image_stat = {
                "image_name": image_path.name,
                "prepared_image_name": Path(result.path).name,
                "input_image_path": str(image_path),
                "prepared_image_path": str(prepared_image_path),
                "infer_ms": float(result.speed["inference"]) if getattr(result, "speed", None) and "inference" in result.speed else 0.0,
                "soft_nms_stats": {},
                "cfar_dedup_stats": {},
                "final_ship_count": 0,
                "final_conf_mean": 0.0,
                "soft_result_image": "",
                "final_result_image": "",
                "cfar_clean_mask_image": "",
                "cfar_raw_mask_image": "",
            }
            soft_nms_stats = soft_nms_boxes(result)
            soft_nms_summary["before"] += soft_nms_stats["before"]
            soft_nms_summary["after"] += soft_nms_stats["after"]
            image_stat["soft_nms_stats"] = dict(soft_nms_stats)
            print(
                f"[{image_idx}/{total_images}] Soft-NMS: "
                f"{soft_nms_stats['before']} -> {soft_nms_stats['after']}"
            )
            soft_output_path = image_soft_nms_output_dir / Path(result.path).name
            result.save(filename=str(soft_output_path))
            image_stat["soft_result_image"] = str(soft_output_path)
            if USE_CFAR_CONNECTED_DEDUP:
                result, cfar_stats = apply_cfar_connected_dedup(
                    prepared_image_path,
                    result,
                    CFAR_CONNECTED_DEDUP_CONFIG,
                    output_dir=cfar_dedup_output_dir,
                )
                cfar_connected_dedup_summary["before"] += cfar_stats["before"]
                cfar_connected_dedup_summary["after"] += cfar_stats["after"]
                cfar_connected_dedup_summary["num_components"] += cfar_stats["num_components"]
                cfar_connected_dedup_summary["num_groups"] += cfar_stats["num_groups"]
                cfar_connected_dedup_summary["num_removed"] += cfar_stats["num_removed"]
                image_stat["cfar_dedup_stats"] = dict(cfar_stats)
                image_stat["cfar_clean_mask_image"] = str((cfar_dedup_output_dir / "masks_clean" / f"{prepared_image_path.stem}.png"))
                image_stat["cfar_raw_mask_image"] = str((cfar_dedup_output_dir / "masks_raw" / f"{prepared_image_path.stem}.png"))
                print(
                    f"[{image_idx}/{total_images}] CFAR dedup: "
                    f"{cfar_stats['before']} -> {cfar_stats['after']} "
                    f"(components={cfar_stats['num_components']}, groups={cfar_stats['num_groups']}, "
                    f"removed={cfar_stats['num_removed']}, scale={cfar_stats.get('cfar_scale', 1.0):.3f})"
                )
            dedup_stats = deduplicate_result_boxes(result, "clean")
            dedup_summary["before"] += dedup_stats["before"]
            dedup_summary["after"] += dedup_stats["after"]
            if USE_SHIP_APPLICATION:
                ship_app_record = build_ship_application_record(
                    source_image_path=prepared_image_path,
                    display_image_name=image_path.name,
                    result=result,
                    output_dir=ship_application_output_dir,
                    cfg=SHIP_APPLICATION_CONFIG,
                )
                image_stat["final_ship_count"] = int(ship_app_record.get("ship_count", 0))
                confidences = [float(det.get("confidence", 0.0)) for det in ship_app_record.get("detections", [])]
                image_stat["final_conf_mean"] = float(statistics.mean(confidences)) if confidences else 0.0
                ship_app_record["image_processing_stats"] = image_stat
                per_image_json_path = Path(ship_app_record.get("per_image_json", ""))
                if per_image_json_path:
                    per_image_json_path.write_text(json.dumps(ship_app_record, indent=2, ensure_ascii=False), encoding="utf-8")
                ship_application_records.append(ship_app_record)
                print(
                    f"[{image_idx}/{total_images}] Ship app: "
                    f"count={ship_app_record['ship_count']}, "
                    f"types={ship_app_record['ship_type_summary']}"
                )
            output_path = image_output_dir / Path(result.path).name
            result.save(filename=str(output_path))
            image_stat["final_result_image"] = str(output_path)
            if not image_stat["final_ship_count"]:
                image_stat["final_ship_count"] = int(len(result.boxes) if result.boxes is not None else 0)
                confs = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None and hasattr(result.boxes, "conf") else []
                image_stat["final_conf_mean"] = float(statistics.mean(confs)) if confs else 0.0
            per_image_stats.append(image_stat)
            print(f"[{image_idx}/{total_images}] Saved: {output_path.name}")
        all_results.extend(img_results)

if video_files:
    print(f"Videos: {len(video_files)}, output -> outputs/videos/{EXP_NAME}")
    for video_file in video_files:
        _ = model.predict(
            source=str(video_file),
            imgsz=640,
            conf=0.25,
            device=DEVICE,
            save=True,
            save_txt=False,
            show_labels=True,
            show_conf=True,
            project=str(OUTPUT_VIDEOS_ROOT),
            name=EXP_NAME,
        )


def collect_stats(results):
    det_counts = []
    confs = []
    infer_ms = []

    for result in results:
        det_count = 0
        if result.boxes is not None:
            det_count = len(result.boxes)
            try:
                confs.extend(result.boxes.conf.detach().cpu().tolist())
            except Exception:
                pass
        det_counts.append(det_count)

        if getattr(result, "speed", None) and isinstance(result.speed, dict) and "inference" in result.speed:
            infer_ms.append(float(result.speed["inference"]))

    return {
        "num_images_inferred": len(results),
        "total_detections": int(sum(det_counts)),
        "avg_det_per_image": float(sum(det_counts) / len(det_counts)) if det_counts else 0.0,
        "conf_mean": float(statistics.mean(confs)) if confs else 0.0,
        "conf_max": float(max(confs)) if confs else 0.0,
        "infer_ms_mean": float(statistics.mean(infer_ms)) if infer_ms else 0.0,
        "infer_ms_min": float(min(infer_ms)) if infer_ms else 0.0,
        "infer_ms_max": float(max(infer_ms)) if infer_ms else 0.0,
    }


def collect_ship_application_summary(records: list[dict]) -> dict:
    total_ship_count = sum(int(record.get("ship_count", 0)) for record in records)
    type_counter = {}
    for record in records:
        for label, count in record.get("ship_type_summary", {}).items():
            type_counter[label] = type_counter.get(label, 0) + int(count)
    return {
        "num_images": len(records),
        "total_ship_count": int(total_ship_count),
        "avg_ship_count_per_image": float(total_ship_count / len(records)) if records else 0.0,
        "ship_type_totals": type_counter,
    }


def write_ship_application_exports(exp_name: str, records: list[dict]) -> tuple[Path, Path]:
    counts_csv_path = META_DIR / f"{exp_name}_image_counts.csv"
    detections_csv_path = META_DIR / f"{exp_name}_ship_detections.csv"

    with counts_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_name",
                "ship_count",
                "cargo_count",
                "tanker_count",
                "fishing_count",
                "other_count",
                "per_image_json",
            ],
        )
        writer.writeheader()
        for record in records:
            summary = record.get("ship_type_summary", {})
            writer.writerow(
                {
                    "image_name": record.get("image_name", ""),
                    "ship_count": int(record.get("ship_count", 0)),
                    "cargo_count": int(summary.get("cargo", 0)),
                    "tanker_count": int(summary.get("tanker", 0)),
                    "fishing_count": int(summary.get("fishing", 0)),
                    "other_count": int(summary.get("other", 0)),
                    "per_image_json": record.get("per_image_json", ""),
                }
            )

    with detections_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_name",
                "detection_index",
                "confidence",
                "bbox_x1",
                "bbox_y1",
                "bbox_x2",
                "bbox_y2",
                "ship_type_label",
                "ship_type_score",
                "ship_type_rationale",
                "patch_path",
            ],
        )
        writer.writeheader()
        for record in records:
            for det in record.get("detections", []):
                bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
                writer.writerow(
                    {
                        "image_name": record.get("image_name", ""),
                        "detection_index": int(det.get("index", 0)),
                        "confidence": float(det.get("confidence", 0.0)),
                        "bbox_x1": int(bbox[0]),
                        "bbox_y1": int(bbox[1]),
                        "bbox_x2": int(bbox[2]),
                        "bbox_y2": int(bbox[3]),
                        "ship_type_label": det.get("ship_type_label", ""),
                        "ship_type_score": float(det.get("ship_type_score", 0.0)),
                        "ship_type_rationale": det.get("ship_type_rationale", ""),
                        "patch_path": det.get("patch_path", ""),
                    }
                )

    return counts_csv_path, detections_csv_path


stats = collect_stats(all_results)
ship_application_summary = collect_ship_application_summary(ship_application_records) if USE_SHIP_APPLICATION else {}
ship_counts_csv_path = Path("")
ship_detections_csv_path = Path("")
if USE_SHIP_APPLICATION and ship_application_records:
    ship_counts_csv_path, ship_detections_csv_path = write_ship_application_exports(EXP_NAME, ship_application_records)
train_dataset_name = parse_train_dataset_name(BEST_PT)
infer_dataset_name = parse_infer_dataset_name()
weight_name = parse_weight_name(BEST_PT)

meta = {
    "experiment": EXP_NAME,
    "train_dataset": train_dataset_name,
    "infer_dataset": infer_dataset_name,
    "train_weight": weight_name,
    "model_best_pt": str(BEST_PT),
    "inputs": {
        "images_dir": str(INPUT_IMAGES),
        "images_subdir": INPUT_IMAGE_SUBDIR,
        "videos_dir": str(INPUT_VIDEOS),
        "num_images_found": len(image_files),
        "num_videos_found": len(video_files),
    },
    "outputs": {
        "images_out_dir": str(OUTPUT_IMAGES_ROOT / EXP_NAME) if image_files else "",
        "images_soft_nms_out_dir": str(OUTPUT_IMAGES_SOFT_NMS_ROOT / EXP_NAME) if image_files else "",
        "videos_out_dir": str(OUTPUT_VIDEOS_ROOT / EXP_NAME) if video_files else "",
        "cfar_connected_dedup_out_dir": str(OUTPUT_CFAR_DEDUP_ROOT / EXP_NAME) if image_files and USE_CFAR_CONNECTED_DEDUP else "",
        "ship_application_out_dir": str(OUTPUT_SHIP_APPLICATION_ROOT / EXP_NAME) if image_files and USE_SHIP_APPLICATION else "",
    },
    "stats": stats,
    "soft_nms_enabled": USE_SOFT_NMS,
    "cfar_connected_dedup_enabled": USE_CFAR_CONNECTED_DEDUP,
    "dedup_enabled": USE_DEDUP,
    "unified_image_infer": UNIFIED_IMAGE_INFER if image_files else {},
    "soft_nms_config": SOFT_NMS_CONFIG if image_files and USE_SOFT_NMS else {},
    "soft_nms_summary": soft_nms_summary if image_files and USE_SOFT_NMS else {},
    "cfar_connected_dedup_config": config_to_dict(CFAR_CONNECTED_DEDUP_CONFIG) if image_files and USE_CFAR_CONNECTED_DEDUP else {},
    "cfar_connected_dedup_summary": cfar_connected_dedup_summary if image_files and USE_CFAR_CONNECTED_DEDUP else {},
    "dedup_rules": DEDUP_RULES if image_files and USE_DEDUP else {},
    "dedup_summary": dedup_summary if image_files and USE_DEDUP else {},
    "ship_application_enabled": USE_SHIP_APPLICATION,
    "ship_application_config": ship_app_config_to_dict(SHIP_APPLICATION_CONFIG) if image_files and USE_SHIP_APPLICATION else {},
    "ship_application_summary": ship_application_summary if image_files and USE_SHIP_APPLICATION else {},
    "ship_application_exports": {
        "image_counts_csv": str(ship_counts_csv_path) if ship_counts_csv_path else "",
        "ship_detections_csv": str(ship_detections_csv_path) if ship_detections_csv_path else "",
    },
    "per_image_stats": per_image_stats if image_files else [],
}

json_path = META_DIR / f"{EXP_NAME}.json"
json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

md_path = META_DIR / f"{EXP_NAME}.md"
md_text = f"""# 推理统计报告（{EXP_NAME}）

## 1. 模型
- best.pt: `{BEST_PT}`
- 训练数据集: `{train_dataset_name}`
- 推理数据集: `{infer_dataset_name}`
- 训练权重: `{weight_name}`

## 2. 输入
- images: `{INPUT_IMAGES}`（{len(image_files)}）
- videos: `{INPUT_VIDEOS}`（{len(video_files)}）

## 3. 输出
- 输出图片目录: `{OUTPUT_IMAGES_ROOT / EXP_NAME if image_files else "（本次未推理图片）"}`
- 输出视频目录: `{OUTPUT_VIDEOS_ROOT / EXP_NAME if video_files else "（本次未推理视频）"}`

## 4. 统计
- 推理图片数: {stats["num_images_inferred"]}
- 总检测框数: {stats["total_detections"]}
- 平均每张检测框数: {stats["avg_det_per_image"]:.3f}
- 置信度均值: {stats["conf_mean"]:.4f}
- 置信度最大值: {stats["conf_max"]:.4f}
- 平均推理耗时(ms/张): {stats["infer_ms_mean"]:.3f}
- 推理耗时范围(ms/张): [{stats["infer_ms_min"]:.3f}, {stats["infer_ms_max"]:.3f}]
"""
md_text = f"""# 推理统计报告（{EXP_NAME}）

## 1. 模型
- best.pt: `{BEST_PT}`
- 训练数据集: `{train_dataset_name}`
- 推理数据集: `{infer_dataset_name}`
- 训练权重: `{weight_name}`

## 2. 输入
- images: `{INPUT_IMAGES}`（{len(image_files)}）
- videos: `{INPUT_VIDEOS}`（{len(video_files)}）

## 3. 输出
- 输出图片目录: `{OUTPUT_IMAGES_ROOT / EXP_NAME if image_files else "（本次未推理图片）"}`
- 输出视频目录: `{OUTPUT_VIDEOS_ROOT / EXP_NAME if video_files else "（本次未推理视频）"}`
- CFAR 去重目录: `{OUTPUT_CFAR_DEDUP_ROOT / EXP_NAME if image_files and USE_CFAR_CONNECTED_DEDUP else "（未启用）"}`
- 应用结果目录: `{OUTPUT_SHIP_APPLICATION_ROOT / EXP_NAME if image_files and USE_SHIP_APPLICATION else "（未启用）"}`

## 4. 检测统计
- 推理图片数: {stats["num_images_inferred"]}
- 总检测框数: {stats["total_detections"]}
- 平均每张检测框数: {stats["avg_det_per_image"]:.3f}
- 平均置信度: {stats["conf_mean"]:.4f}
- 最大置信度: {stats["conf_max"]:.4f}
- 平均推理耗时(ms/张): {stats["infer_ms_mean"]:.3f}
- 推理耗时范围(ms/张): [{stats["infer_ms_min"]:.3f}, {stats["infer_ms_max"]:.3f}]

## 5. 应用层结果
- 图像计数 CSV: `{ship_counts_csv_path if ship_counts_csv_path else "（未生成）"}`
- 检测明细 CSV: `{ship_detections_csv_path if ship_detections_csv_path else "（未生成）"}`
- 总船数: {ship_application_summary.get("total_ship_count", 0)}
- 平均每张船数: {ship_application_summary.get("avg_ship_count_per_image", 0.0):.3f}
- 船型识别方法: `{SHIP_APPLICATION_CONFIG.type_method}`
- 船型统计: `{ship_application_summary.get("ship_type_totals", {})}`
"""
md_path.write_text(md_text, encoding="utf-8")

print("Inference finished.")
if image_files:
    print("Image output:", OUTPUT_IMAGES_ROOT / EXP_NAME)
if video_files:
    print("Video output:", OUTPUT_VIDEOS_ROOT / EXP_NAME)
if USE_SHIP_APPLICATION and ship_application_records:
    print("Ship application output:", OUTPUT_SHIP_APPLICATION_ROOT / EXP_NAME)
    print("Image counts CSV:", ship_counts_csv_path)
    print("Ship detections CSV:", ship_detections_csv_path)
print("Report:", md_path)
print("JSON:", json_path)
