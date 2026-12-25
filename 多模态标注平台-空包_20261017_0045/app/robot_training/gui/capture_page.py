"""数据采集页：相机采集 / 屏幕采集 / 图片导入。"""
from __future__ import annotations

import time
from pathlib import Path

from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import config, dataset, frames
from .widgets import ImageView, Panel, RegionPicker, danger_button, primary_button


class CaptureWorker(QThread):
    """后台取帧线程：只负责读帧，保存动作由界面线程完成。"""

    frame_ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, kind: str, options: dict, parent=None) -> None:
        super().__init__(parent)
        self._kind = kind
        self._options = dict(options)
        self._running = False

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        source = None
        try:
            source = frames.open_source(self._kind, **self._options)
            while self._running:
                frame = source.read()
                if frame is None:
                    time.sleep(0.03)
                    continue
                self.frame_ready.emit(frame)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if source is not None:
                source.release()
            self._running = False


class CameraProbe(QThread):
    """探测可用摄像头（避免界面卡住）。"""

    done = pyqtSignal(list)

    def run(self) -> None:
        try:
            self.done.emit(frames.list_cameras())
        except Exception:
            self.done.emit([])


class CapturePage(QWidget):
    """图片采集：相机 / 屏幕，支持手动与自动连拍。"""

    stats_changed = pyqtSignal()

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.worker: CaptureWorker | None = None
        self.probe: CameraProbe | None = None
        self.saved_count = 0
        self._last_save = 0.0
        self._auto = False

        self.preview = ImageView(min_size=(760, 460))
        self.info = QLabel("未开始")
        self.info.setStyleSheet("color:#8b949e;")

        self.source_combo = QComboBox()
        self.source_combo.addItem("相机采集", "camera")
        self.source_combo.addItem("屏幕采集", "screen")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)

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

        self.region_picker = RegionPicker()
        self.region_picker.set_region(self.ctx.settings.get("screen_region", (0, 0, 1, 1)))
        self.region_picker.changed.connect(self._on_region_changed)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("直接采集到数据集（my_dataset/images/train，可立即标注）", "dataset")
        self.mode_combo.addItem("先存到待整理区（my_dataset/images_raw）", "raw")
        mode = self.ctx.settings.get("capture_mode", "dataset")
        self.mode_combo.setCurrentIndex(1 if mode == "raw" else 0)

        self.prefix_edit = QLineEdit("cap")
        self.prefix_edit.setMaximumWidth(120)

        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(0.05, 60.0)
        self.interval_spin.setSingleStep(0.05)
        self.interval_spin.setValue(float(self.ctx.settings.get("capture_interval", 0.5)))
        self.interval_spin.setSuffix(" 秒")

        self.start_btn = primary_button("开始采集 / 预览")
        self.stop_btn = danger_button("停止")
        self.stop_btn.setEnabled(False)
        self.shot_btn = QPushButton("📷 保存当前帧")
        self.shot_btn.setEnabled(False)
        self.auto_btn = QPushButton("⏱ 自动连拍：关")
        self.auto_btn.setCheckable(True)
        self.auto_btn.setEnabled(False)
        self.auto_btn.toggled.connect(self._on_auto_toggled)
        self.import_btn = QPushButton("📂 图片导入（从文件夹/文件）")

        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.undo_label = QLabel()
        self.undo_label.setWordWrap(True)
        self.undo_label.setStyleSheet("color:#8b949e;")
        self.open_dir_btn = QPushButton("打开数据集文件夹")
        self.reset_module_btn = QPushButton("♻ 重置本模块（清空采集/导入的图片）")
        self.reset_module_btn.setToolTip("清空数据集图片与标签、以及待整理区（进回收站）")
        self.reset_module_btn.clicked.connect(self.reset_module_data)
        self.goto_label_btn = primary_button("下一步：数据处理（标注）")

        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.shot_btn.clicked.connect(lambda: self.save_frame(manual=True))
        self.import_btn.clicked.connect(self.import_images)
        self.open_dir_btn.clicked.connect(self._open_dataset_dir)
        self.goto_label_btn.clicked.connect(
            lambda: self.ctx.goto("label")
        )

        left = QVBoxLayout()
        left.addWidget(self.preview, 1)
        left.addWidget(self.info)

        right = QVBoxLayout()
        source_box = QGroupBox("采集来源")
        source_layout = QVBoxLayout(source_box)
        source_layout.addWidget(self.source_combo)

        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("摄像头："))
        cam_row.addWidget(self.camera_combo, 1)
        cam_row.addWidget(refresh_cam)
        source_layout.addLayout(cam_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("请求分辨率："))
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.height_spin)
        size_row.addStretch(1)
        source_layout.addLayout(size_row)
        source_layout.addWidget(self.region_picker)

        save_box = QGroupBox("保存方式")
        save_layout = QVBoxLayout(save_box)
        save_layout.addWidget(self.mode_combo)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("文件名前缀："))
        name_row.addWidget(self.prefix_edit)
        name_row.addStretch(1)
        save_layout.addLayout(name_row)
        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("自动连拍间隔："))
        interval_row.addWidget(self.interval_spin)
        interval_row.addStretch(1)
        save_layout.addLayout(interval_row)

        action_row = QHBoxLayout()
        action_row.addWidget(self.start_btn)
        action_row.addWidget(self.stop_btn)
        right.addWidget(source_box)
        right.addWidget(save_box)
        right.addLayout(action_row)

        shot_row = QHBoxLayout()
        shot_row.addWidget(self.shot_btn)
        shot_row.addWidget(self.auto_btn)
        right.addLayout(shot_row)
        right.addWidget(self.import_btn)

        step_box = QGroupBox("数据集")
        step_layout = QVBoxLayout(step_box)
        step_layout.addWidget(self.stats_label)
        step_layout.addWidget(self.undo_label)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.open_dir_btn)
        dir_row.addWidget(self.goto_label_btn)
        step_layout.addLayout(dir_row)
        step_layout.addWidget(self.reset_module_btn)
        right.addWidget(step_box)
        right.addStretch(1)

        root = QHBoxLayout(self)
        root.addLayout(left, 3)
        root.addLayout(right, 2)

        self._on_source_changed()
        self.refresh_stats()

    # ------------------------------------------------------------ 摄像头/来源
    def refresh_cameras(self) -> None:
        if self.probe is not None and self.probe.isRunning():
            return
        self.camera_combo.clear()
        self.camera_combo.addItem("探测中…", None)
        self.info.setText("正在探测摄像头…")
        self.probe = CameraProbe(self)
        self.probe.done.connect(self._on_cameras)
        self.probe.start()

    def _on_cameras(self, cameras: list) -> None:
        self.camera_combo.clear()
        if not cameras:
            self.camera_combo.addItem("未发现摄像头", None)
            self.info.setText("未发现可用摄像头：可改用“屏幕采集”。")
            return
        wanted = int(self.ctx.settings.get("camera_index", 0))
        for index, text in cameras:
            self.camera_combo.addItem(text, index)
            if index == wanted:
                self.camera_combo.setCurrentIndex(self.camera_combo.count() - 1)

    def _on_source_changed(self) -> None:
        is_camera = self.source_combo.currentData() == "camera"
        self.camera_combo.setEnabled(is_camera)
        self.width_spin.setEnabled(is_camera)
        self.height_spin.setEnabled(is_camera)
        self.region_picker.setEnabled(not is_camera)
        self._restart_if_running()

    def _on_region_changed(self, _ratio) -> None:
        self._restart_if_running()

    def _restart_if_running(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.stop()
            self.start()

    # ------------------------------------------------------------ 采集
    def _source_options(self) -> dict:
        kind = self.source_combo.currentData()
        if kind == "camera":
            index = self.camera_combo.currentData()
            if index is None:
                raise RuntimeError("没有可用摄像头：请点“重新探测”，或改用“屏幕采集”。")
            return kind, {
                "index": int(index),
                "width": int(self.width_spin.value()),
                "height": int(self.height_spin.value()),
            }
        return kind, {"region": self.region_picker.region()}

    def start(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            kind, options = self._source_options()
        except RuntimeError as exc:
            QMessageBox.warning(self, "无法开始采集", str(exc))
            return

        self.ctx.settings["camera_index"] = self.camera_combo.currentData() or 0
        self.ctx.settings["camera_width"] = int(self.width_spin.value())
        self.ctx.settings["camera_height"] = int(self.height_spin.value())
        self.ctx.settings["screen_region"] = list(self.region_picker.region())
        self.ctx.settings["capture_interval"] = float(self.interval_spin.value())
        self.ctx.settings["capture_mode"] = self.mode_combo.currentData()
        self.ctx.save()

        self.saved_count = 0
        self.ctx.begin_batch("采集保存", "相机/屏幕采集")
        self.worker = CaptureWorker(kind, options, self)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.shot_btn.setEnabled(True)
        self.auto_btn.setEnabled(True)
        self.info.setText("已开始：空格键=保存当前帧（先点一下画面）")

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)
            self.worker = None
        self.ctx.flush_batch()
        self.auto_btn.setChecked(False)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.shot_btn.setEnabled(False)
        self.auto_btn.setEnabled(False)
        self.info.setText("已停止")
        self.refresh_stats()

    def _on_failed(self, message: str) -> None:
        self.stop()
        QMessageBox.warning(self, "采集失败", message)

    def _on_frame(self, frame) -> None:
        self.preview.set_frame(frame)
        self.ctx.last_frame = frame
        if self._auto and (time.time() - self._last_save) >= self.interval_spin.value():
            self.save_frame()
    def _on_auto_toggled(self, checked: bool) -> None:
        self._auto = checked
        self.auto_btn.setText("⏱ 自动连拍：开" if checked else "⏱ 自动连拍：关")
        if checked:
            self._last_save = 0.0

    # ------------------------------------------------------------ 保存
    def save_frame(self, manual: bool = False) -> None:
        frame = self.ctx.last_frame
        if frame is None:
            if manual:
                QMessageBox.information(self, "提示", "还没有画面，请先点“开始采集 / 预览”。")
            return
        to_dataset = self.mode_combo.currentData() == "dataset"
        target = config.TRAIN_IMAGES if to_dataset else config.RAW_IMAGES
        prefix = (self.prefix_edit.text().strip() or "cap") + ("_ds" if to_dataset else "_raw")
        try:
            path = dataset.save_frame(frame, target, prefix=prefix)
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self.saved_count += 1
        self._last_save = time.time()
        self.ctx.record_added(path)
        self.undo_label.setText(
            f"已保存 {self.saved_count} 张（本次运行可撤销）｜最近：{path.parent.name}\\{path.name}"
        )
        self.info.setText(f"已保存 {self.saved_count} 张 → {path.parent.name}｜{path.name}")
        if self.saved_count % 5 == 0 or manual:
            self.refresh_stats()

    def import_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择要导入的图片（可多选）",
            str(Path.home()),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        )
        if not files:
            folder = QFileDialog.getExistingDirectory(self, "或选择一个图片文件夹")
            if not folder:
                return
            files = [
                str(p)
                for p in Path(folder).iterdir()
                if p.suffix.lower() in config.IMAGE_SUFFIXES
            ]
        if not files:
            QMessageBox.information(self, "提示", "没有找到可导入的图片。")
            return
        count, _added = dataset.import_images([Path(f) for f in files], split="train")
        self.refresh_stats()
        QMessageBox.information(
            self,
            "导入完成",
            f"成功导入 {count} 张到 my_dataset/images/train。\n"
            "接下来到“数据处理”里标注，并点击“按比例切分 train/val”。",
        )

    def reset_module_data(self) -> None:
        """只重置“数据采集”这一个模块放进来的东西：数据集图片/标签与待整理区。"""
        stats = dataset.dataset_stats()
        if stats.total_images == 0:
            QMessageBox.information(self, "没有可重置的内容", "数据集里还没有图片。")
            return
        reply = QMessageBox.question(
            self,
            "重置数据采集模块",
            f"将清空数据集里的图片与标签：\n"
            f"  训练 {stats.train_images} 张 / 验证 {stats.val_images} 张 / 待整理 {stats.raw_images} 张\n\n"
            "文件会放进 Windows 回收站，可以恢复。\n"
            "注意：这会连同「数据处理」里标注的结果一起清空。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if self.worker is not None:
            self.stop()
        message = self.ctx.reset_module("data")
        self.refresh_stats()
        QMessageBox.information(self, "已重置", message)

    def refresh_stats(self) -> None:
        stats = dataset.dataset_stats()
        self.stats_label.setText(stats.describe(config.read_classes()))
        batch = self.ctx.last_batch()
        if batch is None:
            self.undo_label.setText("提示：导入/采集的图片可用 Ctrl+Z 或菜单「撤销最近一次导入/采集」移出数据集")
        else:
            self.undo_label.setText(
                f"最近一批：{batch['label']}，{len(batch['paths'])} 张"
                "（Ctrl+Z 可撤销，文件进回收站）"
            )
        self.stats_changed.emit()

    def apply_settings(self) -> None:
        """重置设置后刷新界面控件。"""
        self.camera_combo.setEnabled(self.source_combo.currentData() == "camera")
        self.width_spin.setValue(int(self.ctx.settings.get("camera_width", 1280)))
        self.height_spin.setValue(int(self.ctx.settings.get("camera_height", 720)))
        self.interval_spin.setValue(float(self.ctx.settings.get("capture_interval", 0.5)))
        self.region_picker.set_region(self.ctx.settings.get("screen_region", (0, 0, 1, 1)))
        mode = self.ctx.settings.get("capture_mode", "dataset")
        self.mode_combo.setCurrentIndex(1 if mode == "raw" else 0)
        self.refresh_stats()

    def _open_dataset_dir(self) -> None:
        config.ensure_dirs()
        import os

        os.startfile(str(config.DATASET_DIR))  # type: ignore[attr-defined]

    # ------------------------------------------------------------ 收尾
    def shutdown(self) -> None:
        self.stop()
        self.ctx.flush_batch()
        if self.probe is not None and self.probe.isRunning():
            self.probe.wait(3000)
        self.probe = None
