from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Boxes


@dataclass(frozen=True)
class CFARConnectedDedupConfig:
    guard: int = 3
    train: int = 10
    pfa: float = 1e-4
    alpha_scale: float = 0.10
    median_ksize: int = 3
    open_kernel: tuple[int, int] = (3, 3)
    close_kernel: tuple[int, int] = (5, 3)
    min_component_area: int = 8
    min_component_overlap: float = 0.20
    large_component_area_ratio: float = 0.015
    peak_window: int = 5
    peak_prominence: float = 0.25
    center_dist_scale: float = 0.40
    area_ratio_thr: float = 0.55
    aspect_diff_thr: float = 0.50
    min_box_iou: float = 0.05
    component_aspect_thr: float = 2.0
    component_fill_thr: float = 0.70
    max_peak_count_for_single: int = 4
    max_single_component_area_ratio: float = 0.05
    group_center_span_thr: float = 0.45
    compact_component_aspect_thr: float = 1.45
    compact_component_fill_thr: float = 0.78
    compact_component_area_ratio_thr: float = 0.04
    max_peak_count_for_compact_group: int = 6
    max_cfar_side: int = 1536


DEFAULT_CFAR_DEDUP_CONFIG = CFARConnectedDedupConfig()


def config_to_dict(cfg: CFARConnectedDedupConfig) -> dict:
    return asdict(cfg)


def _write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for write: {path}")
    buf.tofile(str(path))


def _read_grayscale_float(image_path: str | Path) -> np.ndarray:
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    image = image.astype(np.float32) / 255.0
    return image


def _resize_for_cfar(image: np.ndarray, boxes_xyxy: torch.Tensor, cfg: CFARConnectedDedupConfig) -> tuple[np.ndarray, torch.Tensor, float]:
    h, w = image.shape[:2]
    max_side = max(h, w)
    if max_side <= cfg.max_cfar_side:
        return image, boxes_xyxy, 1.0

    scale = float(cfg.max_cfar_side) / float(max_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    scaled_boxes = boxes_xyxy.clone()
    scaled_boxes[:, :4] *= scale
    return resized, scaled_boxes, scale


def _ca_cfar_mask(image: np.ndarray, cfg: CFARConnectedDedupConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.median_ksize >= 3 and cfg.median_ksize % 2 == 1:
        image = cv2.medianBlur((image * 255).astype(np.uint8), cfg.median_ksize).astype(np.float32) / 255.0

    outer_r = cfg.guard + cfg.train
    outer_ksize = 2 * outer_r + 1
    inner_ksize = 2 * cfg.guard + 1

    outer_sum = cv2.boxFilter(image, ddepth=-1, ksize=(outer_ksize, outer_ksize), normalize=False, borderType=cv2.BORDER_REFLECT_101)
    inner_sum = cv2.boxFilter(image, ddepth=-1, ksize=(inner_ksize, inner_ksize), normalize=False, borderType=cv2.BORDER_REFLECT_101)

    outer_area = float(outer_ksize * outer_ksize)
    inner_area = float(inner_ksize * inner_ksize)
    training_count = max(outer_area - inner_area, 1.0)
    training_mean = (outer_sum - inner_sum) / training_count

    alpha = training_count * ((cfg.pfa ** (-1.0 / training_count)) - 1.0)
    threshold = cfg.alpha_scale * alpha * training_mean
    mask = (image > threshold).astype(np.uint8)
    return mask, threshold


def _clean_mask(mask: np.ndarray, cfg: CFARConnectedDedupConfig) -> np.ndarray:
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.open_kernel)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.close_kernel)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)
    return cleaned


def _count_component_peaks(image: np.ndarray, component_mask: np.ndarray, cfg: CFARConnectedDedupConfig) -> int:
    if not np.any(component_mask):
        return 0

    masked = np.where(component_mask, image, 0.0)
    k = max(3, cfg.peak_window | 1)
    dilated = cv2.dilate(masked, np.ones((k, k), np.uint8))

    values = masked[component_mask]
    comp_mean = float(values.mean())
    comp_max = float(values.max())
    peak_thr = comp_mean + cfg.peak_prominence * max(comp_max - comp_mean, 1e-6)

    peak_mask = component_mask & np.isclose(masked, dilated) & (masked >= peak_thr)
    peak_mask = cv2.morphologyEx(peak_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_peaks, _, _, _ = cv2.connectedComponentsWithStats(peak_mask, connectivity=8)
    return max(0, int(num_peaks - 1))


def _component_stats_from_mask(component_mask: np.ndarray, image: np.ndarray, cfg: CFARConnectedDedupConfig) -> dict:
    ys, xs = np.where(component_mask)
    if len(xs) == 0:
        return {
            "area": 0,
            "aspect_ratio": 0.0,
            "fill_ratio": 0.0,
            "peak_count": 0,
        }

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    w = max(x2 - x1, 1)
    h = max(y2 - y1, 1)
    area = int(component_mask.sum())
    bbox_area = float(w * h)
    aspect_ratio = max(float(w) / max(float(h), 1.0), float(h) / max(float(w), 1.0))
    fill_ratio = float(area) / max(bbox_area, 1.0)
    peak_count = _count_component_peaks(image, component_mask, cfg)
    return {
        "area": area,
        "aspect_ratio": aspect_ratio,
        "fill_ratio": fill_ratio,
        "peak_count": peak_count,
        "bbox": (x1, y1, x2, y2),
    }


def _extract_components(image: np.ndarray, cfg: CFARConnectedDedupConfig) -> tuple[np.ndarray, dict[int, dict], np.ndarray, np.ndarray]:
    raw_mask, _ = _ca_cfar_mask(image, cfg)
    mask = _clean_mask(raw_mask, cfg)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    image_h, image_w = image.shape[:2]
    image_area = float(image_h * image_w)
    components: dict[int, dict] = {}

    for comp_id in range(1, num_labels):
        x, y, w, h, area = stats[comp_id]
        if area < cfg.min_component_area:
            labels[labels == comp_id] = 0
            continue

        bbox_area = max(float(w * h), 1.0)
        aspect_ratio = max(float(w) / max(float(h), 1.0), float(h) / max(float(w), 1.0))
        fill_ratio = float(area) / bbox_area
        component_mask = labels == comp_id
        local_stats = _component_stats_from_mask(component_mask, image, cfg)

        components[comp_id] = {
            "id": comp_id,
            "bbox": (int(x), int(y), int(x + w), int(y + h)),
            "area": int(area),
            "area_ratio": float(area) / image_area,
            "aspect_ratio": aspect_ratio,
            "fill_ratio": fill_ratio,
            "centroid": (float(centroids[comp_id][0]), float(centroids[comp_id][1])),
            "peak_count": local_stats["peak_count"],
            "is_large": float(area) / image_area > cfg.large_component_area_ratio,
        }

    return labels, components, raw_mask, mask


def _box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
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


def _map_boxes_to_components(boxes_xyxy: np.ndarray, labels: np.ndarray, components: dict[int, dict], cfg: CFARConnectedDedupConfig) -> list[dict]:
    mapped: list[dict] = []

    for idx, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1 = max(0, min(x1, labels.shape[1] - 1))
        y1 = max(0, min(y1, labels.shape[0] - 1))
        x2 = max(x1 + 1, min(x2, labels.shape[1]))
        y2 = max(y1 + 1, min(y2, labels.shape[0]))

        region = labels[y1:y2, x1:x2]
        box_area = max((x2 - x1) * (y2 - y1), 1)
        component_id = 0
        component_pixels = 0

        if region.size:
            ids, counts = np.unique(region[region > 0], return_counts=True)
            if len(ids):
                best_idx = int(np.argmax(counts))
                component_id = int(ids[best_idx])
                component_pixels = int(counts[best_idx])

        overlap_ratio = component_pixels / float(box_area)
        component = components.get(component_id)
        component_cover_ratio = component_pixels / float(component["area"]) if component else 0.0

        mapped.append(
            {
                "box_index": idx,
                "component_id": component_id,
                "component_overlap_ratio": overlap_ratio,
                "component_cover_ratio": component_cover_ratio,
                "component": component,
            }
        )

    return mapped


class _DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        pa = self.find(a)
        pb = self.find(b)
        if pa != pb:
            self.parent[pb] = pa


def _build_candidate_groups(boxes_data: np.ndarray, mapped: list[dict], cfg: CFARConnectedDedupConfig) -> list[list[int]]:
    n = len(boxes_data)
    dsu = _DisjointSet(n)

    for i in range(n):
        comp_i = mapped[i]["component"]
        if not comp_i or mapped[i]["component_overlap_ratio"] < cfg.min_component_overlap:
            continue
        for j in range(i + 1, n):
            comp_j = mapped[j]["component"]
            if not comp_j or mapped[j]["component_overlap_ratio"] < cfg.min_component_overlap:
                continue
            if mapped[i]["component_id"] != mapped[j]["component_id"]:
                continue

            box_i = boxes_data[i, :4]
            box_j = boxes_data[j, :4]

            w_i = max(float(box_i[2] - box_i[0]), 1e-6)
            h_i = max(float(box_i[3] - box_i[1]), 1e-6)
            w_j = max(float(box_j[2] - box_j[0]), 1e-6)
            h_j = max(float(box_j[3] - box_j[1]), 1e-6)
            diag_ref = max(min(math.hypot(w_i, h_i), math.hypot(w_j, h_j)), 1e-6)

            cx_i = float((box_i[0] + box_i[2]) * 0.5)
            cy_i = float((box_i[1] + box_i[3]) * 0.5)
            cx_j = float((box_j[0] + box_j[2]) * 0.5)
            cy_j = float((box_j[1] + box_j[3]) * 0.5)
            center_dist = math.hypot(cx_i - cx_j, cy_i - cy_j)

            area_i = w_i * h_i
            area_j = w_j * h_j
            area_ratio = min(area_i, area_j) / max(area_i, area_j)
            aspect_diff = abs(math.log((w_i / h_i) / (w_j / h_j)))
            iou = _box_iou_xyxy(box_i, box_j)

            if (
                center_dist < cfg.center_dist_scale * diag_ref
                and area_ratio > cfg.area_ratio_thr
                and aspect_diff < cfg.aspect_diff_thr
                and iou > cfg.min_box_iou
            ):
                dsu.union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        root = dsu.find(idx)
        groups.setdefault(root, []).append(idx)
    return [group for group in groups.values() if len(group) > 1]


def _group_local_component_stats(
    group: list[int],
    boxes_data: torch.Tensor,
    mapped: list[dict],
    labels: np.ndarray,
    image: np.ndarray,
    cfg: CFARConnectedDedupConfig,
) -> dict:
    component_id = mapped[group[0]]["component_id"]
    if component_id <= 0:
        return {"area": 0, "aspect_ratio": 0.0, "fill_ratio": 0.0, "peak_count": 0, "bbox": (0, 0, 0, 0)}

    x1 = int(min(float(boxes_data[idx, 0]) for idx in group))
    y1 = int(min(float(boxes_data[idx, 1]) for idx in group))
    x2 = int(max(float(boxes_data[idx, 2]) for idx in group))
    y2 = int(max(float(boxes_data[idx, 3]) for idx in group))

    x1 = max(0, min(x1, labels.shape[1] - 1))
    y1 = max(0, min(y1, labels.shape[0] - 1))
    x2 = max(x1 + 1, min(x2, labels.shape[1]))
    y2 = max(y1 + 1, min(y2, labels.shape[0]))

    component_mask = labels[y1:y2, x1:x2] == component_id
    image_patch = image[y1:y2, x1:x2]
    return _component_stats_from_mask(component_mask, image_patch, cfg)


def apply_cfar_connected_dedup(
    image_path: str | Path,
    result,
    cfg: CFARConnectedDedupConfig = DEFAULT_CFAR_DEDUP_CONFIG,
    output_dir: str | Path | None = None,
) -> tuple[object, dict]:
    before = 0 if result.boxes is None else len(result.boxes)
    if result.boxes is None or len(result.boxes) <= 1:
        return result, {"before": before, "after": before, "num_components": 0, "num_groups": 0, "num_removed": 0}

    boxes_data = result.boxes.data
    if not isinstance(boxes_data, torch.Tensor):
        boxes_data = torch.as_tensor(boxes_data)
    boxes_cpu = boxes_data.detach().cpu().clone()
    image = _read_grayscale_float(image_path)
    cfar_image, cfar_boxes_cpu, cfar_scale = _resize_for_cfar(image, boxes_cpu, cfg)
    labels, components, raw_mask, clean_mask = _extract_components(cfar_image, cfg)

    boxes_np = cfar_boxes_cpu[:, :4].numpy()

    mapped = _map_boxes_to_components(boxes_np, labels, components, cfg)
    groups = _build_candidate_groups(cfar_boxes_cpu.numpy(), mapped, cfg)

    keep_mask = np.ones(len(boxes_cpu), dtype=bool)
    removed = 0

    image_area = float(cfar_image.shape[0] * cfar_image.shape[1])

    for group in groups:
        component = mapped[group[0]]["component"]
        if not component:
            continue

        local_stats = _group_local_component_stats(group, cfar_boxes_cpu, mapped, labels, cfar_image, cfg)
        candidate_aspect = max(component["aspect_ratio"], local_stats["aspect_ratio"])
        candidate_fill = min(component["fill_ratio"], local_stats["fill_ratio"]) if local_stats["fill_ratio"] > 0 else component["fill_ratio"]
        candidate_peaks = min(component["peak_count"], local_stats["peak_count"]) if local_stats["peak_count"] > 0 else component["peak_count"]
        candidate_area_ratio = min(component["area_ratio"], local_stats["area"] / image_area if image_area > 0 else component["area_ratio"])

        centers = []
        for idx in group:
            box = boxes_cpu[idx, :4]
            centers.append(
                (
                    float((box[0] + box[2]) * 0.5),
                    float((box[1] + box[3]) * 0.5),
                )
            )
        if centers:
            xs = [p[0] for p in centers]
            ys = [p[1] for p in centers]
            span_w = max(xs) - min(xs)
            span_h = max(ys) - min(ys)
            local_bbox = local_stats.get("bbox", (0, 0, 0, 0))
            local_w = max(float(local_bbox[2] - local_bbox[0]), 1.0)
            local_h = max(float(local_bbox[3] - local_bbox[1]), 1.0)
            local_diag = max(math.hypot(local_w, local_h), 1.0)
            group_center_span = math.hypot(span_w, span_h) / local_diag
        else:
            group_center_span = 0.0

        base_single_target_like = (
            candidate_peaks <= cfg.max_peak_count_for_single
            and candidate_aspect > cfg.component_aspect_thr
            and candidate_fill < cfg.component_fill_thr
            and candidate_area_ratio < cfg.max_single_component_area_ratio
        )

        compact_group_like = (
            group_center_span < cfg.group_center_span_thr
            and candidate_aspect > cfg.compact_component_aspect_thr
            and candidate_fill < cfg.compact_component_fill_thr
            and candidate_area_ratio < cfg.compact_component_area_ratio_thr
            and candidate_peaks <= cfg.max_peak_count_for_compact_group
        )

        is_single_target_like = base_single_target_like or compact_group_like

        if not is_single_target_like:
            continue

        confidences = boxes_cpu[group, 4]
        keep_idx = group[int(torch.argmax(confidences).item())]
        for idx in group:
            if idx != keep_idx and keep_mask[idx]:
                keep_mask[idx] = False
                removed += 1

    filtered = boxes_cpu[keep_mask]
    result.boxes = Boxes(filtered, result.orig_shape)
    after = len(filtered)
    stats = {
        "before": int(before),
        "after": int(after),
        "num_components": int(len(components)),
        "num_groups": int(len(groups)),
        "num_removed": int(removed),
        "image_area": int(image_area),
        "cfar_scale": float(cfar_scale),
        "cfar_image_shape": [int(cfar_image.shape[0]), int(cfar_image.shape[1])],
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        stem = Path(image_path).stem
        raw_mask_path = output_dir / "masks_raw" / f"{stem}.png"
        clean_mask_path = output_dir / "masks_clean" / f"{stem}.png"
        stats_path = output_dir / "stats" / f"{stem}.json"
        _write_image(raw_mask_path, (raw_mask * 255).astype(np.uint8))
        _write_image(clean_mask_path, (clean_mask * 255).astype(np.uint8))
        stats_payload = {
            "image_name": Path(image_path).name,
            "raw_mask_path": str(raw_mask_path),
            "clean_mask_path": str(clean_mask_path),
            "config": config_to_dict(cfg),
            "stats": stats,
            "components": [
                {
                    "id": comp["id"],
                    "bbox": list(comp["bbox"]),
                    "area": comp["area"],
                    "area_ratio": comp["area_ratio"],
                    "aspect_ratio": comp["aspect_ratio"],
                    "fill_ratio": comp["fill_ratio"],
                    "peak_count": comp["peak_count"],
                    "is_large": comp["is_large"],
                }
                for comp in components.values()
            ],
        }
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return result, stats
