"""模型测试页：相机测试 / 屏幕测试（另附单张图片、图片文件夹、视频）。"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config, dataset, models
from ..predict import InferThread
from .capture_page import CameraProbe
from .widgets import ImageView, RegionPicker, danger_button, primary_button


class TestPage(QWidget):
    """实时推理测试。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.thread: InferThread | None = None
        self.probe: CameraProbe | None = None
        self.latest = None
        self.image_files: list[Path] = []
        self.image_index = 0
        self.save_dir = config.CAPTURES_DIR

        # ---------------- 模型选择
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(320)
        self.refresh_models()
        refresh_btn = QPushButton("🔄")
        refresh_btn.setToolTip("重新扫描模型")
        refresh_btn.clicked.connect(self.refresh_models)
        goto_models_btn = QPushButton("选择模型…")
        goto_models_btn.clicked.connect(lambda: self.ctx.goto("models"))

        # ---------------- 测试来源
        self.source_combo = QComboBox()
        self.source_combo.addItem("相机测试", "camera")
        self.source_combo.addItem("屏幕测试", "screen")
        self.source_combo.addItem("单张图片", "image")
        self.source_combo.addItem("图片文件夹", "folder")
        self.source_combo.addItem("视频文件", "video")

        # 相机
        self.camera_combo = QComboBox()
        self.refresh_cameras()
        refresh_cam = QPushButton("重新探测")
        refresh_cam.clicked.connect(self.refresh_cameras)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(320, 7680)
        self.width_spin.setValue(int(self.ctx.settings.get("camera_width", 1280)))
        self.height_spin = QSpinBox()
        self.height_spin.setRange(240, 4320)
        self.height_spin.setValue(int(self.ctx.settings.get("camera_height", 720)))

        # 屏幕
        self.region_picker = RegionPicker()
        self.region_picker.set_region(self.ctx.settings.get("screen_region", (0, 0, 1, 1)))

        # 文件
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("尚未选择文件")
        pick_btn = QPushButton("浏览…")
        pick_btn.clicked.connect(self._pick_file)
        self.prev_img_btn = QPushButton("◀ 上一张")
        self.next_img_btn = QPushButton("下一张 ▶")
        self.prev_img_btn.clicked.connect(lambda: self._step_image(-1))
        self.next_img_btn.clicked.connect(lambda: self._step_image(1))
        self.file_label = QLabel("-")

        file_row = QHBoxLayout()
        file_row.addWidget(self.path_edit, 1)
        file_row.addWidget(pick_btn)
        nav_row = QHBoxLayout()
        nav_row.addWidget(self.prev_img_btn)
        nav_row.addWidget(self.next_img_btn)
        nav_row.addWidget(self.file_label, 1)
        file_widget = QWidget()
        file_layout = QVBoxLayout(file_widget)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.addLayout(file_row)
        file_layout.addLayout(nav_row)

        # 同一时间只显示当前来源对应的选项
        self.source_stack = QStackedWidget()
        camera_widget = QWidget()
        camera_layout = QVBoxLayout(camera_widget)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("摄像头："))
        cam_row.addWidget(self.camera_combo, 1)
        cam_row.addWidget(refresh_cam)
        camera_layout.addLayout(cam_row)
        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("分辨率："))
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.height_spin)
        size_row.addStretch(1)
        camera_layout.addLayout(size_row)

        screen_widget = QWidget()
        screen_layout = QVBoxLayout(screen_widget)
        screen_layout.setContentsMargins(0, 0, 0, 0)
        screen_layout.addWidget(self.region_picker)

        self.source_stack.addWidget(camera_widget)      # 0
        self.source_stack.addWidget(screen_widget)      # 1
        self.source_stack.addWidget(file_widget)        # 2

        self.source_combo.currentIndexChanged.connect(self._on_source_changed)

        # ---------------- 参数
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(float(self.ctx.settings.get("conf", 0.25)))
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.05, 0.95)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(float(self.ctx.settings.get("iou", 0.45)))
        self.imgsz_combo = QComboBox()
        for size in (320, 416, 512, 640, 768, 960, 1280):
            self.imgsz_combo.addItem(str(size), size)
        self.imgsz_combo.setCurrentText(str(self.ctx.settings.get("imgsz", 640)))

        # ---------------- 控制
        self.start_btn = primary_button("▶ 开始测试")
        self.stop_btn = danger_button("■ 停止")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("📷 保存标注结果")
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save_frame)
        self.conf_spin.valueChanged.connect(self._on_param_changed)
        self.iou_spin.valueChanged.connect(self._on_param_changed)

        # ---------------- 显示
        self.preview = ImageView(min_size=(720, 440))
        self.metrics_label = QLabel("尚未开始")
        self.metrics_label.setStyleSheet("color:#8b949e;")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "类别", "置信度", "位置(像素)"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setColumnWidth(0, 36)
        self.table.setColumnWidth(1, 100)
        self.table.setColumnWidth(2, 80)

        self._table_timer = QTimer(self)
        self._table_timer.setInterval(300)
        self._table_timer.timeout.connect(self._update_table)
        self._table_timer.start()

        # ---------------- 布局
        source_box = QGroupBox("测试来源")
        source_layout = QVBoxLayout(source_box)
        source_layout.addWidget(self.source_combo)
        source_layout.addWidget(self.source_stack)

        param_box = QGroupBox("推理参数")
        param_layout = QVBoxLayout(param_box)
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信度阈值："))
        conf_row.addWidget(self.conf_spin)
        conf_row.addStretch(1)
        param_layout.addLayout(conf_row)
        iou_row = QHBoxLayout()
        iou_row.addWidget(QLabel("NMS IoU："))
        iou_row.addWidget(self.iou_spin)
        iou_row.addStretch(1)
        param_layout.addLayout(iou_row)
        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("推理尺寸："))
        sz_row.addWidget(self.imgsz_combo)
        sz_row.addStretch(1)
        param_layout.addLayout(sz_row)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.save_btn)
        param_layout.addLayout(btn_row)

        self.reset_module_btn = QPushButton("♻ 重置本模块（清空测试截图）")
        self.reset_module_btn.setToolTip("清空 captures/ 里保存的测试截图")
        self.reset_module_btn.clicked.connect(self.reset_module_data)
        param_layout.addWidget(self.reset_module_btn)

        model_box = QGroupBox("当前模型")
        model_layout = QVBoxLayout(model_box)
        model_layout.addWidget(self.model_combo)
        model_btn_row = QHBoxLayout()
        model_btn_row.addWidget(refresh_btn)
        model_btn_row.addWidget(goto_models_btn)
        model_btn_row.addStretch(1)
        model_layout.addLayout(model_btn_row)

        result_box = QGroupBox("检测结果")
        result_layout = QVBoxLayout(result_box)
        result_layout.addWidget(self.metrics_label)
        result_layout.addWidget(self.table, 1)

        left = QVBoxLayout()
        left.addWidget(model_box)
        left.addWidget(source_box)
        left.addWidget(param_box)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(result_box, 1)
        right.addWidget(self.ctx.home_button("返回主菜单"))

        center = QVBoxLayout()
        center.addWidget(self.preview, 1)

        root = QHBoxLayout(self)
        root.addLayout(center, 5)
        root.addLayout(left, 3)
        root.addLayout(right, 3)

        self._on_source_changed()

    # ------------------------------------------------------------ 模型/来源
    def refresh_models(self, select: str | None = None) -> None:
        wanted = select or self.ctx.settings.get("model") or ""
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for info in models.discover_models():
            tag = "训练" if info.source == "训练输出" else info.source
            self.model_combo.addItem(f"{info.name} · {tag} · {info.mtime_text}", str(info.path))
        self.model_combo.blockSignals(False)
        index = self.model_combo.findData(wanted)
        if index < 0 and self.model_combo.count():
            index = 0
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
            self.ctx.settings["model"] = self.model_combo.currentData()
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

    def _on_model_changed(self) -> None:
        path = self.model_combo.currentData()
        if path:
            self.ctx.settings["model"] = path
            self.ctx.save()
            self.ctx.status(f"当前模型：{Path(path).name}")

    def refresh_cameras(self) -> None:
        if self.probe is not None and self.probe.isRunning():
            return
        self.camera_combo.clear()
        self.camera_combo.addItem("探测中…", None)
        self.probe = CameraProbe(self)
        self.probe.done.connect(self._on_cameras)
        self.probe.start()

    def _on_cameras(self, cameras: list) -> None:
        self.camera_combo.clear()
        if not cameras:
            self.camera_combo.addItem("未发现摄像头", None)
            return
        wanted = int(self.ctx.settings.get("camera_index", 0))
        for index, text in cameras:
            self.camera_combo.addItem(text, index)
        position = self.camera_combo.findData(wanted)
        self.camera_combo.setCurrentIndex(max(position, 0))

    def _on_source_changed(self) -> None:
        kind = self.source_combo.currentData()
        index = {"camera": 0, "screen": 1}.get(kind, 2)
        self.source_stack.setCurrentIndex(index)
        is_folder = kind == "folder"
        self.prev_img_btn.setEnabled(is_folder)
        self.next_img_btn.setEnabled(is_folder)
        self.stop()

    def _on_param_changed(self) -> None:
        self.ctx.settings["conf"] = float(self.conf_spin.value())
        self.ctx.settings["iou"] = float(self.iou_spin.value())
        self.ctx.settings["imgsz"] = int(self.imgsz_combo.currentData() or 640)
        self.ctx.save()
        if self.thread is not None and self.thread.isRunning():
            self.stop()
            self.start()

    def _pick_file(self) -> None:
        kind = self.source_combo.currentData()
        if kind == "folder":
            folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹", str(config.PROJECT_ROOT))
            if not folder:
                return
            self.image_files = dataset.list_images(Path(folder))
            if not self.image_files:
                QMessageBox.information(self, "提示", "该文件夹里没有图片。")
                return
            self.image_index = 0
            self._load_current_image()
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择视频或图片",
                str(config.PROJECT_ROOT),
                "媒体文件 (*.mp4 *.avi *.mkv *.mov *.jpg *.jpeg *.png *.bmp *.webp)",
            )
            if not path:
                return
            self.path_edit.setText(path)
            self.file_label.setText(Path(path).name)

    def _step_image(self, delta: int) -> None:
        if not self.image_files:
            return
        self.image_index = (self.image_index + delta) % len(self.image_files)
        self._load_current_image()

    def _load_current_image(self) -> None:
        if not self.image_files:
            return
        image = self.image_files[self.image_index]
        self.path_edit.setText(str(image))
        self.file_label.setText(f"{self.image_index + 1}/{len(self.image_files)} · {image.name}")

    # ------------------------------------------------------------ 运行
    def _source_options(self) -> tuple[str, dict]:
        kind = self.source_combo.currentData()
        if kind == "camera":
            index = self.camera_combo.currentData()
            if index is None:
                raise RuntimeError("没有可用摄像头：请重新探测，或改用“屏幕测试”。")
            self.ctx.settings["camera_index"] = int(index)
            return "camera", {
                "index": int(index),
                "width": int(self.width_spin.value()),
                "height": int(self.height_spin.value()),
            }
        if kind == "screen":
            region = self.region_picker.region()
            self.ctx.settings["screen_region"] = list(region)
            return "screen", {"region": region}
        if kind == "folder":
            if not self.image_files:
                raise RuntimeError("还没有选择图片文件夹。")
            return "video", {"path": str(self.image_files[self.image_index]), "image_mode": True}
        path = self.path_edit.text().strip()
        if not path:
            raise RuntimeError("还没有选择文件：请点“浏览…”。")
        is_image = Path(path).suffix.lower() in config.IMAGE_SUFFIXES
        return "video", {"path": path, "image_mode": is_image}

    def start(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            return
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(
                self,
                "没有模型",
                "还没有可用模型。\n请先到“模型训练”训练一个，或在“选择模型”里导入 .pt 文件。",
            )
            return
        try:
            kind, options = self._source_options()
        except RuntimeError as exc:
            QMessageBox.warning(self, "无法开始测试", str(exc))
            return

        self.ctx.settings["conf"] = float(self.conf_spin.value())
        self.ctx.settings["iou"] = float(self.iou_spin.value())
        self.ctx.save()

        self.thread = InferThread(self)
        self.thread.configure(
            model_path=Path(model_path),
            source_kind=kind,
            source_opts=options,
            conf=float(self.conf_spin.value()),
            iou=float(self.iou_spin.value()),
            imgsz=int(self.imgsz_combo.currentData() or 640),
            max_fps=60.0,
        )
        self.thread.result_ready.connect(self._on_result)
        self.thread.status.connect(self.metrics_label.setText)
        self.thread.failed.connect(self._on_failed)
        self.thread.finished_clean.connect(self._on_thread_finished)
        self.thread.saved_requested.connect(self._save_image)
        self.thread.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.metrics_label.setText("正在启动…")

    def stop(self) -> None:
        if self.thread is not None:
            self.thread.stop()
            self.thread.wait(2000)
            self.thread = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if self.latest is None:
            self.save_btn.setEnabled(False)

    def _on_thread_finished(self) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _on_failed(self, message: str) -> None:
        self.stop()
        QMessageBox.warning(self, "测试失败", message)
        self.metrics_label.setText("测试已停止")

    def _on_result(self, result) -> None:
        self.latest = result
        self.preview.set_frame(result.annotated)
        self.metrics_label.setText(
            f"推理 {result.infer_ms:.0f} ms（约 {1000 / max(result.infer_ms, 1e-3):.1f} FPS）"
            f"｜检测到 {len(result.detections)} 个目标"
        )

    def _update_table(self) -> None:
        if self.latest is None:
            return
        detections = self.latest.detections
        self.table.setRowCount(len(detections))
        for row, det in enumerate(detections):
            values = [str(row + 1), det.name, f"{det.conf:.2f}", det.box_text]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))

    def save_frame(self) -> None:
        if self.latest is None or self.latest.annotated is None:
            QMessageBox.information(self, "提示", "还没有可保存的画面。")
            return
        try:
            path = dataset.save_frame(self.latest.annotated, self.save_dir, prefix="test")
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self.ctx.status(f"已保存：{path}")

    def _save_image(self, image) -> None:
        try:
            dataset.save_frame(image, self.save_dir, prefix="test")
        except Exception:
            pass

    def apply_settings(self) -> None:
        """重置设置后刷新推理参数与模型列表。"""
        self.conf_spin.blockSignals(True)
        self.iou_spin.blockSignals(True)
        self.conf_spin.setValue(float(self.ctx.settings.get("conf", 0.25)))
        self.iou_spin.setValue(float(self.ctx.settings.get("iou", 0.45)))
        self.conf_spin.blockSignals(False)
        self.iou_spin.blockSignals(False)
        self.imgsz_combo.setCurrentText(str(self.ctx.settings.get("imgsz", 640)))
        self.width_spin.setValue(int(self.ctx.settings.get("camera_width", 1280)))
        self.height_spin.setValue(int(self.ctx.settings.get("camera_height", 720)))
        self.region_picker.set_region(self.ctx.settings.get("screen_region", (0, 0, 1, 1)))
        self.refresh_models()

    def reset_module_data(self) -> None:
        """只重置“模型测试”这一个模块产生的截图。"""
        files = [p for p in config.CAPTURES_DIR.iterdir() if p.is_file()] if config.CAPTURES_DIR.exists() else []
        if not files:
            QMessageBox.information(self, "没有可重置的内容", "captures/ 里还没有测试截图。")
            return
        reply = QMessageBox.question(
            self,
            "重置模型测试模块",
            f"将清空 {len(files)} 个测试截图（captures/）。\n"
            "文件会放进 Windows 回收站，可以恢复。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if self.thread is not None:
            self.stop()
        message = self.ctx.reset_module("captures")
        QMessageBox.information(self, "已重置", message)

    def shutdown(self) -> None:
        self._table_timer.stop()
        self.stop()
        if self.probe is not None and self.probe.isRunning():
            self.probe.wait(3000)
        self.probe = None
