from __future__ import annotations

import json
import os
import re
import sys
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from PyQt5.QtCore import QProcess, Qt, QSize
from PyQt5.QtGui import QFont, QIcon, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


ROOT = Path(__file__).resolve().parent
INFER_SCRIPT = ROOT / "infer_best.py"
INFER_ROOT = ROOT / "Experiments" / "Infer"
INPUT_IMAGES_ROOT = INFER_ROOT / "inputs" / "images"
META_ROOT = INFER_ROOT / "meta"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class ImageRecord:
    name: str
    stem: str
    input_path: Path
    soft_result_path: Path | None
    final_result_path: Path | None
    cfar_clean_path: Path | None
    cfar_raw_path: Path | None
    app_json_path: Path | None
    image_stats: dict[str, Any]


def iter_image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS], key=lambda p: p.name.lower())


def find_first_by_stem(folder: Path | None, stem: str) -> Path | None:
    if folder is None or not folder.exists():
        return None
    for path in sorted(folder.glob(f"{stem}.*")):
        if path.suffix.lower() in IMG_EXTS or path.suffix.lower() == ".json":
            return path
    return None


def compact_output_stem(name: str | Path, max_prefix_len: int = 16) -> str:
    stem = Path(name).stem
    if len(stem) <= max_prefix_len:
        return stem
    digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:10]
    return f"{stem[:max_prefix_len]}_{digest}"


def safe_json_load(path: Path | None) -> Any:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def is_run_meta_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    inputs = payload.get("inputs")
    outputs = payload.get("outputs")
    return isinstance(inputs, dict) and isinstance(outputs, dict) and "images_dir" in inputs


def load_run_bundle(meta_path: Path) -> dict[str, Any]:
    meta = safe_json_load(meta_path)
    if not is_run_meta_payload(meta):
        raise RuntimeError(f"无法读取结果文件: {meta_path}")

    input_dir_str = meta.get("inputs", {}).get("images_dir", "")
    image_out_str = meta.get("outputs", {}).get("images_out_dir", "")
    soft_image_out_str = meta.get("outputs", {}).get("images_soft_nms_out_dir", "")
    cfar_out_str = meta.get("outputs", {}).get("cfar_connected_dedup_out_dir", "")
    ship_out_str = meta.get("outputs", {}).get("ship_application_out_dir", "")
    experiment_name = meta.get("experiment", "")

    input_dir = Path(input_dir_str) if input_dir_str else Path()
    images_out_dir = Path(image_out_str) if image_out_str else None
    soft_images_out_dir = Path(soft_image_out_str) if soft_image_out_str else None
    cfar_out_dir = Path(cfar_out_str) if cfar_out_str else None
    ship_out_dir = Path(ship_out_str) if ship_out_str else None

    if cfar_out_dir is None and experiment_name:
        candidate = INFER_ROOT / "outputs" / "cfar_connected_dedup" / experiment_name
        if candidate.exists():
            cfar_out_dir = candidate
    if ship_out_dir is None and experiment_name:
        candidate = INFER_ROOT / "outputs" / "ship_application" / experiment_name
        if candidate.exists():
            ship_out_dir = candidate

    cfar_clean_dir = cfar_out_dir / "masks_clean" if cfar_out_dir and cfar_out_dir.exists() else None
    cfar_raw_dir = cfar_out_dir / "masks_raw" if cfar_out_dir and cfar_out_dir.exists() else None
    per_image_dir = ship_out_dir / "per_image" if ship_out_dir and ship_out_dir.exists() else None
    image_stats_by_name = {item.get("image_name", ""): item for item in meta.get("per_image_stats", [])}

    app_json_by_image_name: dict[str, Path] = {}
    if per_image_dir and per_image_dir.exists():
        for json_path in sorted(per_image_dir.glob("*.json")):
            payload = safe_json_load(json_path)
            if not isinstance(payload, dict):
                continue
            for key in ("image_name", "prepared_image_name"):
                image_name = str(payload.get(key, "")).strip()
                if image_name and image_name not in app_json_by_image_name:
                    app_json_by_image_name[image_name] = json_path

    def resolve_app_json_path(input_path: Path) -> Path | None:
        exact = find_first_by_stem(per_image_dir, input_path.stem)
        if exact is not None:
            return exact
        compact = find_first_by_stem(per_image_dir, compact_output_stem(input_path.name))
        if compact is not None:
            return compact
        return app_json_by_image_name.get(input_path.name)

    records: list[ImageRecord] = []
    for input_path in iter_image_files(input_dir):
        stem = input_path.stem
        records.append(
            ImageRecord(
                name=input_path.name,
                stem=stem,
                input_path=input_path,
                soft_result_path=find_first_by_stem(soft_images_out_dir, stem),
                final_result_path=find_first_by_stem(images_out_dir, stem),
                cfar_clean_path=find_first_by_stem(cfar_clean_dir, stem),
                cfar_raw_path=find_first_by_stem(cfar_raw_dir, stem),
                app_json_path=resolve_app_json_path(input_path),
                image_stats=image_stats_by_name.get(input_path.name, {}),
            )
        )

    return {
        "meta_path": meta_path,
        "meta": meta,
        "records": records,
        "input_dir": input_dir,
        "images_out_dir": images_out_dir,
        "soft_images_out_dir": soft_images_out_dir,
        "cfar_out_dir": cfar_out_dir,
        "ship_out_dir": ship_out_dir,
    }


def resolve_record_app_json(run_bundle: dict[str, Any] | None, record: ImageRecord) -> Path | None:
    if run_bundle is None:
        return record.app_json_path
    ship_out_dir = run_bundle.get("ship_out_dir")
    if not isinstance(ship_out_dir, Path) or not ship_out_dir.exists():
        return record.app_json_path
    per_image_dir = ship_out_dir / "per_image"
    if not per_image_dir.exists():
        return record.app_json_path

    for candidate in (
        record.app_json_path,
        find_first_by_stem(per_image_dir, record.stem),
        find_first_by_stem(per_image_dir, compact_output_stem(record.name)),
    ):
        if candidate is not None and candidate.exists():
            return candidate

    for json_path in sorted(per_image_dir.glob("*.json")):
        payload = safe_json_load(json_path)
        if not isinstance(payload, dict):
            continue
        if payload.get("image_name") == record.name or payload.get("prepared_image_name") == record.name:
            return json_path

    return record.app_json_path


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimage = QImage(data, rgba.width, rgba.height, QImage.Format_RGBA8888)
    return QPixmap.fromImage(qimage.copy())


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        try:
            image.seek(0)
        except Exception:
            pass
        return ImageOps.exif_transpose(image).convert("RGB").copy()


def open_image_pixmap(
    path: Path,
    max_size: QSize,
    *,
    margin_ratio: float = 0.96,
    background: tuple[int, int, int] = (16, 29, 40),
) -> QPixmap:
    image = _load_rgb_image(path)
    width = max(1, max_size.width())
    height = max(1, max_size.height())
    inner_w = max(1, int(width * margin_ratio))
    inner_h = max(1, int(height * margin_ratio))
    scale = min(inner_w / max(image.width, 1), inner_h / max(image.height, 1))
    scale = max(scale, 0.01)
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), background)
    paste_x = max(0, (width - new_w) // 2)
    paste_y = max(0, (height - new_h) // 2)
    canvas.paste(resized, (paste_x, paste_y))
    return pil_to_pixmap(canvas)


def open_patch_focus_pixmap(path: Path, max_size: QSize) -> QPixmap:
    image = _load_rgb_image(path)
    width = max(1, max_size.width())
    height = max(1, max_size.height())
    target_w = max(1, int(width * 0.82))
    target_h = max(1, int(height * 0.86))
    scale = min(target_w / max(image.width, 1), target_h / max(image.height, 1))
    scale = max(scale, 1.0)
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.NEAREST if max(image.size) < 72 else Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (16, 29, 40))
    paste_x = max(0, (width - new_w) // 2)
    paste_y = max(0, (height - new_h) // 2)
    canvas.paste(resized, (paste_x, paste_y))
    return pil_to_pixmap(canvas)


def card_widget(object_name: str) -> QFrame:
    frame = QFrame()
    frame.setObjectName(object_name)
    frame.setFrameShape(QFrame.NoFrame)
    effect = QGraphicsDropShadowEffect(frame)
    effect.setBlurRadius(24)
    effect.setOffset(0, 10)
    effect.setColor(Qt.gray)
    effect.setEnabled(False)
    frame.setGraphicsEffect(effect)
    return frame


class ImageCanvas(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("imageCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        layout.addWidget(self.title_label)

        self.caption_label = QLabel("未加载")
        self.caption_label.setObjectName("hintText")
        self.caption_label.setWordWrap(True)
        layout.addWidget(self.caption_label)

        self.image_label = QLabel("暂无图像")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(500)
        self.image_label.setObjectName("imageStage")
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.image_label, 1)
        self.current_path: Path | None = None
        self.empty_text = "暂无图像"

    def set_image(self, path: Path | None, empty_text: str) -> None:
        self.current_path = path
        self.empty_text = empty_text
        if path is None or not path.exists():
            self.caption_label.setText(empty_text)
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(empty_text)
            return
        self.caption_label.setText(path.name)
        self._render_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.current_path is not None and self.current_path.exists():
            self._render_pixmap()

    def _render_pixmap(self) -> None:
        if self.current_path is None or not self.current_path.exists():
            return
        target = self.image_label.size()
        pixmap = open_image_pixmap(self.current_path, QSize(max(200, target.width() - 10), max(160, target.height() - 10)))
        self.image_label.setText("")
        self.image_label.setPixmap(pixmap)


class CompareCanvas(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("imageCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        self.title_label = QLabel("前后处理对比")
        self.title_label.setObjectName("cardTitle")
        self.caption_label = QLabel("未加载")
        self.caption_label.setObjectName("hintText")
        self.caption_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        layout.addWidget(self.caption_label)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.left_label = QLabel("左：一轮推理结果图")
        self.left_label.setAlignment(Qt.AlignCenter)
        self.left_label.setObjectName("imageStage")
        self.left_label.setMinimumHeight(500)
        self.left_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.right_label = QLabel("右：最终推理结果图")
        self.right_label.setAlignment(Qt.AlignCenter)
        self.right_label.setObjectName("imageStage")
        self.right_label.setMinimumHeight(500)
        self.right_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        row.addWidget(self.left_label, 1)
        row.addWidget(self.right_label, 1)
        layout.addLayout(row, 1)
        self.left_path: Path | None = None
        self.right_path: Path | None = None

    def set_images(self, left_path: Path | None, right_path: Path | None, caption: str) -> None:
        self.left_path = left_path
        self.right_path = right_path
        self.caption_label.setText(caption)
        self._render()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        for path, label, empty in [
            (self.left_path, self.left_label, "左：一轮推理结果图"),
            (self.right_path, self.right_label, "右：最终推理结果图"),
        ]:
            if path is None or not path.exists():
                label.setPixmap(QPixmap())
                label.setText(empty)
            else:
                pixmap = open_image_pixmap(path, QSize(max(180, label.width() - 10), max(180, label.height() - 10)))
                label.setText("")
                label.setPixmap(pixmap)


class PatchThumb(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("patchThumb")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.image_label = QLabel("无 Patch")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedSize(112, 80)
        self.image_label.setObjectName("patchImage")
        self.info_label = QLabel("-")
        self.info_label.setObjectName("patchInfo")
        self.info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image_label)
        layout.addWidget(self.info_label)
        self._pixmap: QPixmap | None = None
        self.current_path: Path | None = None

    def set_patch(self, patch_path: Path | None, info_text: str) -> None:
        self.current_path = patch_path
        if patch_path is None or not patch_path.exists():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("无 Patch")
        else:
            pixmap = open_image_pixmap(patch_path, QSize(112, 80))
            self._pixmap = pixmap
            self.image_label.setText("")
            self.image_label.setPixmap(pixmap)
        self.info_label.setText(info_text)


class StatBarRow(QWidget):
    def __init__(self, label: str, color: str) -> None:
        super().__init__()
        self.color = color
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.label = QLabel(label)
        self.label.setObjectName("statLabel")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximum(100)
        self.bar.setObjectName("typeBar")
        self.bar.setStyleSheet(
            f"QProgressBar#typeBar{{background:#D7E8EF;border:none;border-radius:6px;height:12px;}}"
            f"QProgressBar#typeBar::chunk{{background:{color};border-radius:6px;}}"
        )
        self.value = QLabel("0")
        self.value.setObjectName("statValue")
        self.value.setFixedWidth(24)
        layout.addWidget(self.label)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.value)

    def set_value(self, count: int, ratio_percent: float) -> None:
        self.bar.setValue(int(ratio_percent))
        self.value.setText(str(count))


class SarShipDashboard(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SAR 舰船智能解译系统")
        self.resize(1560, 920)
        self.setMinimumSize(1420, 860)

        self.run_bundle: dict[str, Any] | None = None
        self.records: list[ImageRecord] = []
        self.current_index = -1
        self.current_app_data: dict[str, Any] = {}
        self.latest_json_path: Path | None = None
        self.process: QProcess | None = None
        self.current_patch_path: Path | None = None

        self._build_ui()
        self._apply_styles()
        self._load_latest_result(silent=True)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("root")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(12)

        header = QFrame()
        header.setObjectName("hero")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 14, 18, 14)
        header_layout.setSpacing(14)

        plus = QLabel("+")
        plus.setObjectName("heroPlus")
        plus.setAlignment(Qt.AlignCenter)
        plus.setFixedSize(40, 40)
        header_layout.addWidget(plus, 0, Qt.AlignVCenter)

        title = QLabel("SAR 舰船智能解译系统")
        title.setObjectName("heroTitle")
        header_layout.addWidget(title, 0, Qt.AlignVCenter)
        header_layout.addStretch(1)
        root_layout.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(18)
        root_layout.addLayout(body, 1)

        self.left_panel = self._build_left_panel()
        self.center_panel = self._build_center_panel()
        self.right_panel = self._build_right_panel()

        body.addWidget(self.left_panel, 0)
        body.addWidget(self.center_panel, 1)
        body.addWidget(self.right_panel, 0)

        self.statusBar().showMessage("准备就绪")

    def _build_left_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(292)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        title = QLabel("控制面板")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.dataset_card = card_widget("smallCard")
        data_layout = QVBoxLayout(self.dataset_card)
        data_layout.setContentsMargins(16, 14, 16, 14)
        data_layout.setSpacing(8)
        cap = QLabel("输入数据集")
        cap.setObjectName("smallHint")
        self.dataset_label = QLabel("未选择")
        self.dataset_label.setObjectName("datasetValue")
        self.choose_btn = QPushButton("选择文件夹")
        self.choose_btn.setObjectName("tealButton")
        self.choose_btn.clicked.connect(self._choose_input_dir)
        self.input_line = QLineEdit(str(INPUT_IMAGES_ROOT))
        self.input_line.setObjectName("pathEdit")
        data_layout.addWidget(cap)
        data_layout.addWidget(self.dataset_label)
        data_layout.addWidget(self.input_line)
        data_layout.addWidget(self.choose_btn)
        layout.addWidget(self.dataset_card)

        list_card = card_widget("smallCard")
        list_layout = QVBoxLayout(list_card)
        list_layout.setContentsMargins(16, 14, 16, 14)
        list_layout.setSpacing(10)
        list_label = QLabel("图片列表")
        list_label.setObjectName("smallHint")
        self.image_list = QListWidget()
        self.image_list.setObjectName("sceneList")
        self.image_list.currentRowChanged.connect(self._display_record)
        list_layout.addWidget(list_label)
        list_layout.addWidget(self.image_list)
        layout.addWidget(list_card, 1)

        param_card = card_widget("smallCard")
        param_layout = QVBoxLayout(param_card)
        param_layout.setContentsMargins(16, 14, 16, 14)
        param_layout.setSpacing(10)
        param_layout.addWidget(self._make_slider_row("imgsz", 640, 1536, 1024, 32, "imgsz"))
        param_layout.addWidget(self._make_slider_row("conf", 1, 100, 15, 1, "conf"))
        param_layout.addWidget(self._make_slider_row("iou", 1, 100, 50, 1, "iou"))
        layout.addWidget(param_card)

        switch_card = card_widget("smallCard")
        switch_layout = QVBoxLayout(switch_card)
        switch_layout.setContentsMargins(16, 14, 16, 14)
        switch_layout.setSpacing(12)
        switch_title = QLabel("功能开关")
        switch_title.setObjectName("smallHint")
        switch_layout.addWidget(switch_title)
        self.soft_btn = self._make_toggle_button("Soft-NMS", True)
        self.cfar_btn = self._make_toggle_button("CFAR 去重", True)
        self.type_btn = self._make_toggle_button("船型识别", True)
        switch_layout.addWidget(self.soft_btn)
        switch_layout.addWidget(self.cfar_btn)
        switch_layout.addWidget(self.type_btn)
        layout.addWidget(switch_card)

        self.start_btn = QPushButton("开始分析")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.clicked.connect(self._start_inference)
        layout.addWidget(self.start_btn)

        nav = QHBoxLayout()
        self.prev_btn = QPushButton("上一张")
        self.prev_btn.setObjectName("ghostButton")
        self.prev_btn.clicked.connect(self._prev_image)
        self.next_btn = QPushButton("下一张")
        self.next_btn.setObjectName("ghostButton")
        self.next_btn.clicked.connect(self._next_image)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        layout.addLayout(nav)

        self.latest_btn = QPushButton("载入最近结果")
        self.latest_btn.setObjectName("ghostButton")
        self.latest_btn.clicked.connect(self._load_latest_result)
        layout.addWidget(self.latest_btn)

        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("centerPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        title = QLabel("联动分析视图")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        tab_shell = QFrame()
        tab_shell.setObjectName("tabShell")
        tab_layout = QHBoxLayout(tab_shell)
        tab_layout.setContentsMargins(12, 8, 12, 8)
        tab_layout.setSpacing(10)
        self.tab_buttons: list[QPushButton] = []
        for idx, name in enumerate(["输入图像", "一轮推理结果图", "CFAR结果", "最终推理结果图", "前后处理对比"]):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setObjectName("tabButton")
            btn.clicked.connect(lambda checked=False, i=idx: self._switch_tab(i))
            self.tab_buttons.append(btn)
            tab_layout.addWidget(btn)
        tab_layout.addStretch(1)
        layout.addWidget(tab_shell)

        self.main_stack = QStackedWidget()
        self.main_stack.setMinimumHeight(560)
        self.input_view = ImageCanvas("输入图像")
        self.soft_view = ImageCanvas("一轮推理结果图")
        self.cfar_view = ImageCanvas("CFAR 结果")
        self.final_view = ImageCanvas("最终推理结果图")
        self.compare_view = CompareCanvas()
        self.main_stack.addWidget(self.input_view)
        self.main_stack.addWidget(self.soft_view)
        self.main_stack.addWidget(self.cfar_view)
        self.main_stack.addWidget(self.final_view)
        self.main_stack.addWidget(self.compare_view)
        layout.addWidget(self.main_stack, 1)

        patch_card = card_widget("patchCard")
        patch_layout = QVBoxLayout(patch_card)
        patch_layout.setContentsMargins(18, 14, 18, 14)
        patch_layout.setSpacing(12)
        patch_title = QLabel("单船 Patch 与识别结果")
        patch_title.setObjectName("cardTitle")
        patch_layout.addWidget(patch_title)
        self.patch_notice = QLabel("")
        self.patch_notice.setObjectName("hintText")
        self.patch_notice.setWordWrap(True)
        patch_layout.addWidget(self.patch_notice)

        bottom = QHBoxLayout()
        bottom.setSpacing(16)

        left_buttons = QVBoxLayout()
        left_buttons.setSpacing(10)
        self.type_filter_buttons: dict[str, QPushButton] = {}
        for key, label in [("cargo", "Cargo"), ("tanker", "Tanker"), ("fishing", "Fishing"), ("other", "Other")]:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setObjectName("typeFilterButton")
            btn.clicked.connect(lambda checked=False, k=key: self._select_patch_type(k))
            self.type_filter_buttons[key] = btn
            left_buttons.addWidget(btn)
        left_buttons.addStretch(1)
        bottom.addLayout(left_buttons, 0)

        right_patch = QVBoxLayout()
        right_patch.setSpacing(10)
        self.patch_display = QLabel("当前类型暂无 Patch")
        self.patch_display.setAlignment(Qt.AlignCenter)
        self.patch_display.setObjectName("patchDisplay")
        self.patch_display.setMinimumHeight(280)
        right_patch.addWidget(self.patch_display)
        self.patch_strip = QListWidget()
        self.patch_strip.setObjectName("patchStrip")
        self.patch_strip.setViewMode(QListWidget.IconMode)
        self.patch_strip.setFlow(QListWidget.LeftToRight)
        self.patch_strip.setMovement(QListWidget.Static)
        self.patch_strip.setResizeMode(QListWidget.Adjust)
        self.patch_strip.setIconSize(QSize(128, 96))
        self.patch_strip.setFixedHeight(148)
        self.patch_strip.currentRowChanged.connect(self._on_patch_selected)
        right_patch.addWidget(self.patch_strip)
        bottom.addLayout(right_patch, 5)

        self.detail_box = QFrame()
        self.detail_box.setObjectName("detailBox")
        detail_layout = QVBoxLayout(self.detail_box)
        detail_layout.setContentsMargins(16, 12, 16, 12)
        detail_layout.setSpacing(8)
        detail_label = QLabel("检测明细")
        detail_label.setObjectName("smallHint")
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setObjectName("detailText")
        detail_layout.addWidget(detail_label)
        detail_layout.addWidget(self.detail_text)
        bottom.addWidget(self.detail_box, 3)

        patch_layout.addLayout(bottom)
        layout.addWidget(patch_card)

        self._switch_tab(3)
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(328)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        title = QLabel("结果汇总")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        metric_row = QHBoxLayout()
        metric_row.setSpacing(12)
        self.ship_count_card = self._make_dark_metric("船舶数量", "16")
        self.avg_conf_card = self._make_dark_metric("平均置信度", "0.73")
        metric_row.addWidget(self.ship_count_card)
        metric_row.addWidget(self.avg_conf_card)
        layout.addLayout(metric_row)

        reduce_row = QHBoxLayout()
        reduce_row.setSpacing(12)
        self.soft_card = self._make_light_metric("Soft-NMS", "-7")
        self.cfar_card = self._make_light_metric("CFAR 去重", "-4")
        reduce_row.addWidget(self.soft_card)
        reduce_row.addWidget(self.cfar_card)
        layout.addLayout(reduce_row)

        type_card = card_widget("rightCard")
        type_layout = QVBoxLayout(type_card)
        type_layout.setContentsMargins(18, 16, 18, 16)
        type_layout.setSpacing(12)
        type_title = QLabel("船型统计")
        type_title.setObjectName("cardTitle")
        type_layout.addWidget(type_title)
        self.type_rows = {
            "cargo": StatBarRow("Cargo", "#2CC6A8"),
            "tanker": StatBarRow("Tanker", "#3A8CB4"),
            "fishing": StatBarRow("Fishing", "#FF9E42"),
            "other": StatBarRow("Other", "#7EA8C0"),
        }
        for row in self.type_rows.values():
            type_layout.addWidget(row)
        layout.addWidget(type_card)

        task_card = card_widget("rightCard")
        task_layout = QGridLayout(task_card)
        task_layout.setContentsMargins(18, 16, 18, 16)
        task_layout.setHorizontalSpacing(18)
        task_layout.setVerticalSpacing(12)
        task_title = QLabel("任务信息")
        task_title.setObjectName("cardTitle")
        task_layout.addWidget(task_title, 0, 0, 1, 2)
        self.task_size_value = self._add_info_row(task_layout, 1, "图像尺寸")
        self.task_time_value = self._add_info_row(task_layout, 2, "推理耗时")
        self.task_scene_value = self._add_info_row(task_layout, 3, "当前场景")
        layout.addWidget(task_card)

        export_card = QFrame()
        export_card.setObjectName("exportCard")
        export_layout = QVBoxLayout(export_card)
        export_layout.setContentsMargins(18, 16, 18, 16)
        export_layout.setSpacing(14)
        export_title = QLabel("导出结果")
        export_title.setObjectName("exportTitle")
        export_layout.addWidget(export_title)
        export_row = QHBoxLayout()
        export_row.setSpacing(12)
        self.json_btn = QPushButton("导出整批 JSON")
        self.json_btn.setObjectName("exportGreen")
        self.json_btn.clicked.connect(self._open_json_export)
        self.csv_btn = QPushButton("导出整批 CSV")
        self.csv_btn.setObjectName("exportBlue")
        self.csv_btn.clicked.connect(self._open_csv_export)
        export_row.addWidget(self.json_btn)
        export_row.addWidget(self.csv_btn)
        export_layout.addLayout(export_row)
        layout.addWidget(export_card)
        layout.addStretch(1)
        return panel

    def _make_slider_row(self, label: str, min_v: int, max_v: int, value: int, step: int, kind: str) -> QWidget:
        box = QWidget()
        row = QVBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        name = QLabel(label)
        name.setObjectName("paramName")
        val = QLabel("")
        val.setObjectName("paramValue")
        top.addWidget(name)
        top.addStretch(1)
        top.addWidget(val)
        row.addLayout(top)
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(min_v)
        slider.setMaximum(max_v)
        slider.setSingleStep(step)
        slider.setValue(value)
        slider.setProperty("kind", kind)
        slider.valueChanged.connect(self._on_slider_changed)
        row.addWidget(slider)
        box.slider = slider  # type: ignore[attr-defined]
        box.value_label = val  # type: ignore[attr-defined]
        setattr(self, f"{kind}_slider_box", box)
        self._sync_slider_label(box, value)
        return box

    def _make_toggle_button(self, text: str, checked: bool) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setObjectName("toggleButton")
        btn.setProperty("baseText", text)
        btn.clicked.connect(self._refresh_toggle_styles)
        self._refresh_toggle_styles()
        return btn

    def _make_dark_metric(self, title: str, value: str) -> QFrame:
        card = QFrame()
        card.setObjectName("metricDark")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("metricTitle")
        value_label = QLabel(value)
        value_label.setObjectName("metricValue")
        value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(label)
        layout.addWidget(value_label, 1)
        card.value_label = value_label  # type: ignore[attr-defined]
        return card

    def _make_light_metric(self, title: str, value: str) -> QFrame:
        card = QFrame()
        card.setObjectName("metricLight")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("smallHint")
        value_label = QLabel(value)
        value_label.setObjectName("lightMetricValue")
        value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(label)
        layout.addWidget(value_label, 1)
        card.value_label = value_label  # type: ignore[attr-defined]
        return card

    def _add_info_row(self, layout: QGridLayout, row: int, label_text: str) -> QLabel:
        label = QLabel(label_text)
        label.setObjectName("infoName")
        value = QLabel("-")
        value.setObjectName("infoValue")
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(label, row, 0)
        layout.addWidget(value, row, 1)
        return value

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget#root { background: #E9F3F8; }
            QFrame#hero {
                background: #1A4C68;
                border-radius: 22px;
            }
            QLabel#heroPlus {
                background: rgba(44, 198, 195, 0.16);
                color: #70E2DD;
                border-radius: 20px;
                font: 700 30px 'Microsoft YaHei UI';
            }
            QLabel#heroTitle {
                color: #F0FAFF;
                font: 700 19px 'Microsoft YaHei UI';
            }
            QFrame#sidePanel, QFrame#centerPanel {
                background: transparent;
            }
            QLabel#sectionTitle {
                color: #16394D;
                font: 700 21px 'Microsoft YaHei UI';
            }
            QFrame#smallCard, QFrame#rightCard, QFrame#imageCard, QFrame#patchCard {
                background: #F8FBFD;
                border: 1px solid #D6E4EC;
                border-radius: 20px;
            }
            QLabel#cardTitle {
                color: #153347;
                font: 700 17px 'Microsoft YaHei UI';
            }
            QLabel#smallHint, QLabel#hintText, QLabel#metricTitle, QLabel#infoName, QLabel#statLabel, QLabel#patchInfo {
                color: #628399;
                font: 12px 'Microsoft YaHei UI';
            }
            QLabel#datasetValue {
                color: #153347;
                font: 700 17px 'Microsoft YaHei UI';
            }
            QLineEdit#pathEdit {
                background: #FFFFFF;
                border: 1px solid #D6E4EC;
                border-radius: 12px;
                padding: 8px 10px;
                color: #16394D;
                font: 12px 'Microsoft YaHei UI';
            }
            QPushButton#tealButton {
                background: #2CC6C3;
                color: #083239;
                border: none;
                border-radius: 12px;
                padding: 10px 14px;
                font: 700 12px 'Microsoft YaHei UI';
            }
            QPushButton#primaryButton {
                background: #14384C;
                color: #F2FBFE;
                border: none;
                border-radius: 15px;
                padding: 14px;
                font: 700 14px 'Microsoft YaHei UI';
            }
            QPushButton#ghostButton {
                background: #EEF5F9;
                color: #537289;
                border: none;
                border-radius: 12px;
                padding: 11px;
                font: 12px 'Microsoft YaHei UI';
            }
            QListWidget#sceneList {
                background: transparent;
                border: none;
                outline: none;
                padding-right: 2px;
            }
            QListWidget#sceneList::item {
                background: #EEF5F9;
                color: #6A8598;
                border-radius: 12px;
                padding: 12px 12px;
                margin: 4px 0;
                font: 12px 'Microsoft YaHei UI';
            }
            QListWidget#sceneList::item:selected {
                background: #DFF3F2;
                color: #14384C;
                border: 1px solid #99D9D6;
                font: 700 12px 'Microsoft YaHei UI';
            }
            QLabel#paramName {
                color: #567488;
                font: 12px 'Microsoft YaHei UI';
            }
            QLabel#paramValue {
                color: #153347;
                font: 12px 'Microsoft YaHei UI';
            }
            QSlider::groove:horizontal {
                background: #D8E7EF;
                height: 8px;
                border-radius: 4px;
            }
            QSlider::sub-page:horizontal {
                background: #2CC6C3;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #2CC6C3;
                width: 16px;
                margin: -5px 0;
                border-radius: 8px;
            }
            QPushButton#toggleButton {
                background: #D7F3ED;
                color: #153347;
                border: none;
                border-radius: 16px;
                padding: 10px 14px;
                text-align: left;
                font: 12px 'Microsoft YaHei UI';
            }
            QPushButton#toggleButton:checked {
                background: #CFF3EA;
            }
            QFrame#tabShell {
                background: #EAF4F9;
                border: 1px solid #D6E4EC;
                border-radius: 18px;
            }
            QPushButton#tabButton {
                background: transparent;
                color: #648398;
                border: none;
                border-radius: 12px;
                padding: 10px 18px;
                font: 12px 'Microsoft YaHei UI';
            }
            QPushButton#tabButton:checked {
                background: #14384C;
                color: #E9F6FB;
                font: 700 12px 'Microsoft YaHei UI';
            }
            QLabel#imageStage, QLabel#patchImage {
                background: #101D28;
                border-radius: 22px;
                color: #8AB4C9;
                border: none;
            }
            QLabel#patchDisplay {
                background: #101D28;
                border-radius: 18px;
                color: #8AB4C9;
                border: none;
            }
            QFrame#detailBox {
                background: #EEF5F9;
                border-radius: 16px;
            }
            QTextEdit#detailText {
                background: transparent;
                border: none;
                color: #153347;
                font: 14px 'Microsoft YaHei UI';
                line-height: 1.45em;
            }
            QFrame#metricDark {
                background: #14384C;
                border-radius: 18px;
                min-height: 106px;
            }
            QLabel#metricTitle {
                color: #8AB4C9;
                font: 12px 'Microsoft YaHei UI';
            }
            QLabel#metricValue {
                color: #F1FBFF;
                font: 700 30px 'Microsoft YaHei UI';
            }
            QFrame#metricLight {
                background: #F4FAFD;
                border: 1px solid #D6E4EC;
                border-radius: 18px;
                min-height: 106px;
            }
            QLabel#lightMetricValue {
                color: #153347;
                font: 700 28px 'Microsoft YaHei UI';
            }
            QLabel#infoValue, QLabel#statValue {
                color: #153347;
                font: 700 13px 'Microsoft YaHei UI';
            }
            QPushButton#typeFilterButton {
                background: #EEF5F9;
                color: #5B7688;
                border: none;
                border-radius: 12px;
                padding: 12px 16px;
                text-align: left;
                font: 700 13px 'Microsoft YaHei UI';
                min-width: 88px;
            }
            QPushButton#typeFilterButton:checked {
                background: #14384C;
                color: #F0FBFF;
            }
            QListWidget#patchStrip {
                background: transparent;
                border: none;
                outline: none;
            }
            QListWidget#patchStrip::item {
                background: #EEF5F9;
                border-radius: 12px;
                padding: 8px;
                margin-right: 8px;
                color: #537289;
                font: 12px 'Microsoft YaHei UI';
            }
            QListWidget#patchStrip::item:selected {
                background: #DFF3F2;
                color: #14384C;
                border: 1px solid #99D9D6;
            }
            QFrame#exportCard {
                background: #14384C;
                border-radius: 18px;
            }
            QLabel#exportTitle {
                color: #8AB4C9;
                font: 12px 'Microsoft YaHei UI';
            }
            QPushButton#exportGreen {
                background: #1FC49D;
                color: #083239;
                border: none;
                border-radius: 12px;
                padding: 11px 12px;
                font: 700 12px 'Microsoft YaHei UI';
            }
            QPushButton#exportBlue {
                background: #2A84A7;
                color: #F0FBFF;
                border: none;
                border-radius: 12px;
                padding: 11px 12px;
                font: 700 12px 'Microsoft YaHei UI';
            }
            """
        )

    def _sync_slider_label(self, box: QWidget, value: int) -> None:
        kind = box.slider.property("kind")  # type: ignore[attr-defined]
        if kind == "conf" or kind == "iou":
            box.value_label.setText(f"{value / 100:.2f}")  # type: ignore[attr-defined]
        else:
            box.value_label.setText(str(value))  # type: ignore[attr-defined]

    def _on_slider_changed(self, value: int) -> None:
        slider = self.sender()
        for kind in ("imgsz", "conf", "iou"):
            box = getattr(self, f"{kind}_slider_box", None)
            if box is not None and box.slider is slider:  # type: ignore[attr-defined]
                self._sync_slider_label(box, value)
                break

    def _refresh_toggle_styles(self) -> None:
        for btn in (getattr(self, "soft_btn", None), getattr(self, "cfar_btn", None), getattr(self, "type_btn", None)):
            if btn is None:
                continue
            base_text = btn.property("baseText") or btn.text()
            btn.setText(f"{base_text}  {'开启' if btn.isChecked() else '关闭'}")

    def _choose_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择待推理图像文件夹", str(INPUT_IMAGES_ROOT))
        if folder:
            self.input_line.setText(folder)
            self.dataset_label.setText(Path(folder).name)
            self.statusBar().showMessage("已选择输入文件夹")

    def _switch_tab(self, index: int) -> None:
        self.main_stack.setCurrentIndex(index)
        for i, btn in enumerate(self.tab_buttons):
            btn.setChecked(i == index)

    def _env_for_infer(self) -> dict[str, str]:
        env = os.environ.copy()
        env["SAR_INPUT_IMAGE_DIR"] = self.input_line.text().strip()
        env["SAR_IMGSZ"] = self.imgsz_slider_box.slider.value().__str__()  # type: ignore[attr-defined]
        env["SAR_CONF"] = f"{self.conf_slider_box.slider.value() / 100:.2f}"  # type: ignore[attr-defined]
        env["SAR_IOU"] = f"{self.iou_slider_box.slider.value() / 100:.2f}"  # type: ignore[attr-defined]
        env["SAR_USE_SOFT_NMS"] = "1" if self.soft_btn.isChecked() else "0"
        env["SAR_USE_CFAR_CONNECTED_DEDUP"] = "1" if self.cfar_btn.isChecked() else "0"
        env["SAR_USE_SHIP_APPLICATION"] = "1" if self.type_btn.isChecked() else "0"
        return env

    def _start_inference(self) -> None:
        input_dir = Path(self.input_line.text().strip())
        if not input_dir.exists():
            QMessageBox.critical(self, "错误", f"输入文件夹不存在：\n{input_dir}")
            return
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "提示", "当前已有推理任务正在运行。")
            return

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        env = self._env_for_infer()
        process_env = self.process.processEnvironment()
        for k, v in env.items():
            process_env.insert(k, v)
        self.process.setProcessEnvironment(process_env)
        self.process.readyReadStandardOutput.connect(self._on_process_output)
        self.process.finished.connect(self._on_process_finished)
        self.latest_json_path = None
        self.statusBar().showMessage("正在推理...")
        self.process.start(sys.executable, ["-u", str(INFER_SCRIPT)])

    def _on_process_output(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        match = re.findall(r"JSON:\s*(.+)", text)
        if match:
            self.latest_json_path = Path(match[-1].strip())
        if text.strip():
            self.statusBar().showMessage(text.strip().splitlines()[-1][:140])

    def _on_process_finished(self, code: int, _status: QProcess.ExitStatus) -> None:
        if code == 0:
            json_path = self.latest_json_path or self._find_latest_meta()
            if json_path is not None:
                self._load_meta(json_path)
                self.statusBar().showMessage("推理完成，结果已载入")
                return
            self.statusBar().showMessage("推理完成，但未找到结果文件")
        else:
            QMessageBox.critical(self, "推理失败", f"infer_best.py 退出码为 {code}")
            self.statusBar().showMessage(f"推理失败，退出码 {code}")

    def _find_latest_meta(self) -> Path | None:
        candidates = sorted(META_ROOT.glob("exp-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in candidates:
            if is_run_meta_payload(safe_json_load(path)):
                return path
        return None

    def _load_latest_result(self, silent: bool = False) -> None:
        latest = self._find_latest_meta()
        if latest is None:
            if not silent:
                QMessageBox.information(self, "提示", "还没有可载入的推理结果。")
            return
        try:
            self._load_meta(latest)
        except Exception as exc:
            if not silent:
                QMessageBox.critical(self, "加载失败", f"最新结果文件无法加载：\n{latest}\n\n{exc}")

    def _load_meta(self, meta_path: Path) -> None:
        self.run_bundle = load_run_bundle(meta_path)
        self.records = self.run_bundle["records"]
        self.image_list.clear()
        self.latest_json_path = meta_path
        self.dataset_label.setText(self.run_bundle["input_dir"].name if self.run_bundle["input_dir"] else "未选择")
        self.input_line.setText(str(self.run_bundle["input_dir"]))
        for record in self.records:
            item = QListWidgetItem(record.name)
            self.image_list.addItem(item)
        if self.records:
            self.image_list.setCurrentRow(0)
        else:
            self._update_global_summary({})

    def _update_global_summary(self, image_stats: dict[str, Any]) -> None:
        soft_stats = image_stats.get("soft_nms_stats", {})
        cfar_stats = image_stats.get("cfar_dedup_stats", {})
        soft_removed = int(soft_stats.get("before", 0)) - int(soft_stats.get("after", 0))
        cfar_removed = int(cfar_stats.get("num_removed", 0))
        getattr(self.soft_card, "value_label").setText(f"-{soft_removed}" if soft_removed else "0")
        getattr(self.cfar_card, "value_label").setText(f"-{cfar_removed}" if cfar_removed else "0")

    def _display_record(self, index: int) -> None:
        if not (0 <= index < len(self.records)):
            return
        self.current_index = index
        record = self.records[index]
        record.app_json_path = resolve_record_app_json(self.run_bundle, record)
        self.current_app_data = safe_json_load(record.app_json_path)
        detections = self.current_app_data.get("detections", [])
        type_summary = self.current_app_data.get("ship_type_summary", {})
        image_stats = record.image_stats or self.current_app_data.get("image_processing_stats", {})
        all_other = bool(detections) and all(str(det.get("ship_type_label", "")).lower() == "other" for det in detections)

        self.input_view.set_image(record.input_path, "没有输入图像")
        self.soft_view.set_image(record.soft_result_path, "没有一轮推理结果图")
        self.cfar_view.set_image(record.cfar_clean_path or record.cfar_raw_path, "没有 CFAR 结果")
        self.final_view.set_image(record.final_result_path, "没有最终推理结果图")
        self.compare_view.set_images(
            record.soft_result_path,
            record.final_result_path,
            f"{record.name}：左为一轮推理结果图，右为最终推理结果图",
        )

        self.task_scene_value.setText(record.name)
        try:
            with Image.open(record.input_path) as image:
                self.task_size_value.setText(f"{image.width} × {image.height}")
        except Exception:
            self.task_size_value.setText("-")
        infer_mean = float(image_stats.get("infer_ms", 0.0) or (self.run_bundle or {}).get("meta", {}).get("stats", {}).get("infer_ms_mean", 0.0))
        self.task_time_value.setText(f"{infer_mean:.2f} ms" if infer_mean else "-")

        ship_count = int(image_stats.get("final_ship_count", len(detections)))
        confs = [float(det.get("confidence", 0.0)) for det in detections] if detections else []
        conf_mean = float(image_stats.get("final_conf_mean", (sum(confs) / len(confs)) if confs else 0.0))
        getattr(self.ship_count_card, "value_label").setText(str(ship_count))
        getattr(self.avg_conf_card, "value_label").setText(f"{conf_mean:.2f}" if conf_mean else "0.00")
        self._update_global_summary(image_stats)

        total = max(sum(int(v) for v in type_summary.values()), 1)
        for key, row in self.type_rows.items():
            count = int(type_summary.get(key, 0))
            row.set_value(count, count * 100.0 / total)

        if all_other:
            self.patch_notice.setText("当前图像的船型结果全部为 Other。这里保留的是分类器原始输出，说明该 ShipDet 小目标场景与 FUSAR-Ship 船型分类训练域存在明显差异。")
        else:
            self.patch_notice.setText("左侧可切换船型按钮，右侧查看该类单船 Patch 及检测明细。")

        self._update_patch_browser()
        self._update_detail_text(detections)
        self.statusBar().showMessage(f"当前场景：{record.name}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.patch_strip.count() > 0 and self.patch_strip.currentRow() >= 0:
            self._on_patch_selected(self.patch_strip.currentRow())

    def _update_patch_browser(self) -> None:
        patches_by_type = self.current_app_data.get("patches_by_type", {})
        available = [k for k in ("cargo", "tanker", "fishing", "other") if patches_by_type.get(k)]
        selected = available[0] if available else "cargo"
        self._select_patch_type(selected)

    def _select_patch_type(self, patch_type: str) -> None:
        patches_by_type = self.current_app_data.get("patches_by_type", {})
        for key, btn in self.type_filter_buttons.items():
            btn.setChecked(key == patch_type)

        self.patch_strip.clear()
        self.current_patch_path = None
        self.patch_display.setPixmap(QPixmap())
        self.patch_display.setText("当前类型暂无 Patch")

        patch_list = patches_by_type.get(patch_type, [])
        for idx, patch_str in enumerate(patch_list, start=1):
            patch_path = Path(patch_str)
            item = QListWidgetItem(f"{patch_type.title()}{idx:02d}")
            if patch_path.exists():
                item.setIcon(QIcon(open_patch_focus_pixmap(patch_path, QSize(128, 96))))
            item.setData(Qt.UserRole, str(patch_path))
            self.patch_strip.addItem(item)

        if patch_list:
            self.patch_strip.setCurrentRow(0)

    def _on_patch_selected(self, row: int) -> None:
        if row < 0:
            self.patch_display.setPixmap(QPixmap())
            self.patch_display.setText("当前类型暂无 Patch")
            return
        item = self.patch_strip.item(row)
        if item is None:
            return
        patch_path = Path(item.data(Qt.UserRole))
        if not patch_path.exists():
            self.patch_display.setPixmap(QPixmap())
            self.patch_display.setText("当前类型暂无 Patch")
            return
        self.current_patch_path = patch_path
        pixmap = open_patch_focus_pixmap(
            patch_path,
            QSize(max(420, self.patch_display.width() - 20), max(260, self.patch_display.height() - 20)),
        )
        self.patch_display.setText("")
        self.patch_display.setPixmap(pixmap)

    def _update_detail_text(self, detections: list[dict[str, Any]]) -> None:
        lines = []
        for det in detections[:8]:
            bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
            conf = float(det.get("confidence", 0.0))
            ship_type = str(det.get("ship_type_label", "-")).title()
            type_score = float(det.get("ship_type_score", 0.0))
            lines.append(
                (
                    f"<div style='margin-bottom:12px;'>"
                    f"<span style='font-size:15px;font-weight:700;color:#153347;'>#{int(det.get('index', 0)):02d}</span>"
                    f"<span style='font-size:14px;color:#547287;'>　conf {conf:.2f}</span><br>"
                    f"<span style='font-size:14px;color:#153347;'>类型：<b>{ship_type}</b></span>"
                    f"<span style='font-size:13px;color:#6C8CA2;'>　type score {type_score:.2f}</span><br>"
                    f"<span style='font-size:13px;color:#6C8CA2;'>bbox: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]</span>"
                    f"</div>"
                )
            )
        if lines:
            self.detail_text.setHtml("".join(lines))
        else:
            self.detail_text.setHtml("<div style='font-size:14px;color:#6C8CA2;'>当前图像暂无检测明细。</div>")

    def _prev_image(self) -> None:
        if not self.records:
            return
        self.image_list.setCurrentRow((self.current_index - 1) % len(self.records))

    def _next_image(self) -> None:
        if not self.records:
            return
        self.image_list.setCurrentRow((self.current_index + 1) % len(self.records))

    def _open_json_export(self) -> None:
        if self.latest_json_path and self.latest_json_path.exists():
            os.startfile(str(self.latest_json_path))

    def _open_csv_export(self) -> None:
        if not self.run_bundle:
            return
        csv_path = self.run_bundle["meta"].get("ship_application_exports", {}).get("image_counts_csv", "")
        if csv_path and Path(csv_path).exists():
            os.startfile(csv_path)


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    win = SarShipDashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
