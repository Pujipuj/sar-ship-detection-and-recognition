from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ship_type_cls.predictor import ShipTypePredictor


ROOT = Path(__file__).resolve().parent
DEFAULT_SHIP_TYPE_CKPT = ROOT / "runs" / "exp-FUSARShip+ShipTypeCLS4+Train" / "weights" / "best.pt"
DEFAULT_RESNET18_WEIGHTS = ROOT / "Weights" / "resnet18-f37072fd.pth"

_SHIP_TYPE_PREDICTOR: ShipTypePredictor | None = None
_SHIP_TYPE_PREDICTOR_ERROR: str = ""


@dataclass(frozen=True)
class ShipApplicationConfig:
    save_patches: bool = True
    patch_pad_ratio: float = 0.04
    min_patch_size: int = 12
    type_method: str = "ship_type_classifier_final_v1"
    use_classifier: bool = True
    classifier_checkpoint: str = str(DEFAULT_SHIP_TYPE_CKPT)
    classifier_weights: str = str(DEFAULT_RESNET18_WEIGHTS)
    classifier_device: str = "cuda:0"
    classifier_crop_ratio: float = 0.90
    classifier_tta_modes: tuple[str, ...] = ("hflip", "rot_p10", "rot_m10")


DEFAULT_SHIP_APPLICATION_CONFIG = ShipApplicationConfig()


def _title_ship_type(label: str) -> str:
    mapping = {
        "cargo": "Cargo",
        "tanker": "Tanker",
        "fishing": "Fishing",
        "other": "Other",
    }
    return mapping.get(label, label.title())


def _compact_output_stem(name: str | Path, max_prefix_len: int = 16) -> str:
    stem = Path(name).stem
    if len(stem) <= max_prefix_len:
        return stem
    digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:10]
    return f"{stem[:max_prefix_len]}_{digest}"


def config_to_dict(cfg: ShipApplicationConfig) -> dict:
    return asdict(cfg)


def _open_grayscale_u8(image_path: str | Path) -> np.ndarray:
    with Image.open(image_path) as im:
        return np.array(im.convert("L"))


def _clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return x1, y1, x2, y2


def _expand_box(box: tuple[int, int, int, int], width: int, height: int, pad_ratio: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    pad_x = max(1, int(round(w * pad_ratio)))
    pad_y = max(1, int(round(h * pad_ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _largest_component_stats(gray_patch: np.ndarray) -> dict:
    if gray_patch.size == 0:
        return {"bright_ratio": 0.0, "body_aspect_ratio": 0.0, "body_fill_ratio": 0.0}

    blur = cv2.GaussianBlur(gray_patch, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_ratio = float(mask.mean() / 255.0)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return {"bright_ratio": bright_ratio, "body_aspect_ratio": 0.0, "body_fill_ratio": 0.0}

    best_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    w = int(stats[best_id, cv2.CC_STAT_WIDTH])
    h = int(stats[best_id, cv2.CC_STAT_HEIGHT])
    area = int(stats[best_id, cv2.CC_STAT_AREA])
    bbox_area = max(w * h, 1)
    body_aspect_ratio = max(float(w) / max(float(h), 1.0), float(h) / max(float(w), 1.0))
    body_fill_ratio = float(area) / float(bbox_area)
    return {
        "bright_ratio": bright_ratio,
        "body_aspect_ratio": body_aspect_ratio,
        "body_fill_ratio": body_fill_ratio,
    }


def _heuristic_ship_type_hint(
    gray_patch: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> dict:
    image_h, image_w = image_shape
    x1, y1, x2, y2 = box_xyxy
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    area = w * h
    aspect_ratio = max(float(w) / float(h), float(h) / float(w))
    area_ratio = float(area) / float(image_w * image_h)

    mean_intensity = float(gray_patch.mean()) / 255.0 if gray_patch.size else 0.0
    std_intensity = float(gray_patch.std()) / 255.0 if gray_patch.size else 0.0
    component_stats = _largest_component_stats(gray_patch)
    body_aspect = component_stats["body_aspect_ratio"]
    body_fill = component_stats["body_fill_ratio"]
    bright_ratio = component_stats["bright_ratio"]

    label = "other"
    score = 0.35
    rationale = "heuristic_fallback"

    if area_ratio < 0.0015 and max(w, h) < 90:
        label = "fishing"
        score = 0.66
        rationale = "small_target"
    elif aspect_ratio > 4.0 and body_aspect > 3.2 and std_intensity < 0.18 and body_fill > 0.22:
        label = "tanker"
        score = 0.72
        rationale = "long_uniform_body"
    elif aspect_ratio > 2.5 and body_aspect > 2.2 and std_intensity >= 0.14:
        label = "cargo"
        score = 0.68
        rationale = "elongated_textured_body"
    elif bright_ratio < 0.10 and area_ratio < 0.002:
        label = "fishing"
        score = 0.58
        rationale = "small_sparse_response"

    return {
        "label": label,
        "score": float(score),
        "rationale": rationale,
        "method": "heuristic_baseline_v1",
        "probabilities": {},
        "features": {
            "box_width": int(w),
            "box_height": int(h),
            "box_area_ratio": float(area_ratio),
            "box_aspect_ratio": float(aspect_ratio),
            "mean_intensity": float(mean_intensity),
            "std_intensity": float(std_intensity),
            "bright_ratio": float(bright_ratio),
            "body_aspect_ratio": float(body_aspect),
            "body_fill_ratio": float(body_fill),
        },
    }


def _get_ship_type_predictor(cfg: ShipApplicationConfig) -> ShipTypePredictor | None:
    global _SHIP_TYPE_PREDICTOR, _SHIP_TYPE_PREDICTOR_ERROR

    if not cfg.use_classifier:
        return None
    if _SHIP_TYPE_PREDICTOR is not None:
        return _SHIP_TYPE_PREDICTOR
    if _SHIP_TYPE_PREDICTOR_ERROR:
        return None

    try:
        _SHIP_TYPE_PREDICTOR = ShipTypePredictor(
            checkpoint_path=cfg.classifier_checkpoint,
            pretrained_weights_path=cfg.classifier_weights,
            device=cfg.classifier_device,
            crop_ratio=cfg.classifier_crop_ratio,
            tta_modes=cfg.classifier_tta_modes,
        )
        return _SHIP_TYPE_PREDICTOR
    except Exception as exc:
        _SHIP_TYPE_PREDICTOR_ERROR = str(exc)
        print(f"[ship_application] classifier disabled, fallback to heuristic: {exc}")
        return None


def classify_ship_type(
    gray_patch: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    cfg: ShipApplicationConfig,
) -> dict:
    heuristic = _heuristic_ship_type_hint(gray_patch, box_xyxy, image_shape)
    predictor = _get_ship_type_predictor(cfg)
    if predictor is None:
        return heuristic

    pred = predictor.predict_gray_patch(gray_patch)
    heuristic["label"] = pred["label"]
    heuristic["score"] = pred["score"]
    heuristic["rationale"] = "classifier_prediction"
    heuristic["method"] = cfg.type_method
    heuristic["probabilities"] = pred["probabilities"]
    heuristic["tta_count"] = pred.get("tta_count", 1)
    return heuristic


def build_ship_application_record(
    source_image_path: str | Path,
    display_image_name: str,
    result,
    output_dir: str | Path,
    cfg: ShipApplicationConfig = DEFAULT_SHIP_APPLICATION_CONFIG,
) -> dict:
    output_dir = Path(output_dir)
    compact_stem = _compact_output_stem(display_image_name)
    patches_root = output_dir / "patches" / compact_stem
    grouped_patches_root = output_dir / "patches_by_type" / compact_stem
    per_image_root = output_dir / "per_image"
    patches_root.mkdir(parents=True, exist_ok=True)
    grouped_patches_root.mkdir(parents=True, exist_ok=True)
    per_image_root.mkdir(parents=True, exist_ok=True)

    gray_image = _open_grayscale_u8(source_image_path)
    image_h, image_w = gray_image.shape[:2]

    detections = []
    type_running_index: dict[str, int] = {}
    if result.boxes is not None:
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        confs = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy() if result.boxes.cls is not None else np.zeros(len(boxes))

        for idx, (box, conf, cls_id) in enumerate(zip(boxes, confs, classes), start=1):
            clipped_box = _clip_box(tuple(float(v) for v in box.tolist()), image_w, image_h)
            crop_box = _expand_box(clipped_box, image_w, image_h, cfg.patch_pad_ratio)
            crop = gray_image[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

            if crop.shape[0] < cfg.min_patch_size or crop.shape[1] < cfg.min_patch_size:
                crop = gray_image[clipped_box[1]:clipped_box[3], clipped_box[0]:clipped_box[2]]

            type_hint = classify_ship_type(crop, clipped_box, (image_h, image_w), cfg)

            patch_path = ""
            grouped_patch_path = ""
            if cfg.save_patches and crop.size:
                patch_filename = f"s{idx:03d}_{type_hint['label']}.png"
                patch_path = str(patches_root / patch_filename)
                Image.fromarray(crop).save(patch_path)
                type_name = _title_ship_type(type_hint["label"])
                type_running_index[type_name] = type_running_index.get(type_name, 0) + 1
                grouped_dir = grouped_patches_root / type_name
                grouped_dir.mkdir(parents=True, exist_ok=True)
                grouped_filename = f"{type_name}{type_running_index[type_name]:02d}.png"
                grouped_patch_path = str(grouped_dir / grouped_filename)
                Image.fromarray(crop).save(grouped_patch_path)

            detections.append(
                {
                    "index": idx,
                    "bbox_xyxy": [int(v) for v in clipped_box],
                    "confidence": float(conf),
                    "class_id": int(cls_id),
                    "ship_type_label": type_hint["label"],
                    "ship_type_score": type_hint["score"],
                    "ship_type_rationale": type_hint["rationale"],
                    "ship_type_method": type_hint["method"],
                    "ship_type_probs": type_hint["probabilities"],
                    "ship_type_tta_count": type_hint.get("tta_count", 1),
                    "patch_path": patch_path,
                    "grouped_patch_path": grouped_patch_path,
                    "features": type_hint["features"],
                }
            )

    type_counter = Counter(det["ship_type_label"] for det in detections)
    grouped_patch_summary: dict[str, list[str]] = {}
    for det in detections:
        label = det.get("ship_type_label", "")
        grouped_path = det.get("grouped_patch_path", "")
        if label and grouped_path:
            grouped_patch_summary.setdefault(label, []).append(grouped_path)
    image_record = {
        "image_name": display_image_name,
        "image_path": str(source_image_path),
        "image_width": int(image_w),
        "image_height": int(image_h),
        "ship_count": int(len(detections)),
        "ship_type_method": cfg.type_method,
        "ship_type_summary": dict(type_counter),
        "classifier_checkpoint": cfg.classifier_checkpoint if cfg.use_classifier else "",
        "classifier_crop_ratio": cfg.classifier_crop_ratio,
        "classifier_tta_modes": list(cfg.classifier_tta_modes),
        "detections": detections,
        "artifact_stem": compact_stem,
        "patches_by_type_root": str(grouped_patches_root),
        "patches_by_type": grouped_patch_summary,
    }

    json_path = per_image_root / f"{compact_stem}.json"
    json_path.write_text(json.dumps(image_record, indent=2, ensure_ascii=False), encoding="utf-8")
    image_record["per_image_json"] = str(json_path)
    return image_record
