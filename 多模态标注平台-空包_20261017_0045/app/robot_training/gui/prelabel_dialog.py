"""预标注对话框：用已训练/已导入的模型给未标注图片批量打框。

界面流程：
    1. 显示：数据集里有多少张没标注、用哪个模型
    2. 可选：置信度阈值、是否把预标注过的图片整理进 train、是否跳过已有标注
    3. 开始 → 后台线程推理，显示进度
    4. 完成后显示统计，并可"撤销本次预标注"（把自动写的标签删掉）

设计要点：
    * 推理在 QThread 里跑，界面不卡；
    * 只写"还没有标注"的图片，默认不覆盖人工标注；
    * 结果只写标签文件，不动图片（除非勾选"整理进 train"）。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from .. import config, dataset, models, prelabel


class _PrelabelThread(QThread):
    """后台跑批量预标注。"""

    progressed = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)      # PrelabelReport
    failed = pyqtSignal(str)

    def __init__(self, worker: prelabel.Prelabeler, images: list[Path], parent=None) -> None:
        super().__init__(parent)
        self._worker = worker
        self._images = images

    def run(self) -> None:  # noqa: D102
        try:
            report = self._worker.run(
                self._images,
                on_progress=lambda i, n, name: self.progressed.emit(i, n, name),
            )
            self.finished_ok.emit(report)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    def stop(self) -> None:
        self._worker.stop_requested = True


class PrelabelDialog(QDialog):
    """预标注设置 + 执行 + 结果展示。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("AI 预标注（用成品模型批量打框）")
        self.setMinimumWidth(560)
        self._thread: _PrelabelThread | None = None
        self._report = None
        self._written_labels: list[Path] = []

        self.images = dataset.all_images(include_raw=True)
        self.pending = prelabel.count_pending()

        # ---------------- 顶部信息
        info = QLabel(
            f"数据集共 {len(self.images)} 张图片，其中 <b>{self.pending}</b> 张尚未标注。<br>"
            "预标注会用模型自动打出候选框，之后你在标注页里做修正，比从零画框快得多。"
        )
        info.setWordWrap(True)

        # ---------------- 设置表单
        form = QFormLayout()
        self.model_combo = QComboBox()
        self._model_paths: list[Path | None] = []
        # 已训练/导入的普通 YOLO 模型；分割权重不在这里列出（下面单独列，带"（分割）"标记），
        # 否则用户把 FastSAM 放进 models\ 后会看到重的两项。
        for info_item in models.discover_models(probe=False):
            if prelabel.looks_like_segment_model(info_item.path):
                continue
            self.model_combo.addItem(f"{info_item.path.name}", info_item.path)
            self._model_paths.append(info_item.path)
        # 分割权重（FastSAM / SAM）：选中它自动走分割模式
        seen = set()
        for seg in (config.MODELS_DIR / "FastSAM-s.pt", config.MODELS_DIR / "mobile_sam.pt"):
            if seg.exists() and seg not in seen:
                seen.add(seg)
                self.model_combo.addItem(f"{seg.name}（分割）", seg)
                self._model_paths.append(seg)
        selected = models.resolve_selected(config.load_settings())
        if selected is not None:
            for i, p in enumerate(self._model_paths):
                if p == selected:
                    self.model_combo.setCurrentIndex(i)
                    break
        if not self._model_paths:
            self.model_combo.addItem("（没有可用模型，请先训练或导入）", None)
        form.addRow("使用的模型：", self.model_combo)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(prelabel.DEFAULT_CONF)
        self.conf_spin.setToolTip("低于这个置信度的框不会写入。调高更干净，调低更全但噪声多。")
        form.addRow("置信度阈值：", self.conf_spin)

        self.imgsz_combo = QComboBox()
        for size in (320, 416, 512, 640, 960):
            self.imgsz_combo.addItem(str(size), size)
        self.imgsz_combo.setCurrentIndex(3)      # 640
        form.addRow("推理尺寸：", self.imgsz_combo)

        self.map_unmatched_check = QCheckBox("模型类别与数据集不一致时，按 0 号类写入（推荐）")
        self.map_unmatched_check.setChecked(True)
        self.map_unmatched_check.setToolTip(
            "取消勾选则只写名称能对上的类别（适合多类别数据集，宁可少标也不错标）"
        )
        form.addRow("", self.map_unmatched_check)

        self.skip_labelled_check = QCheckBox("跳过已经有标注的图片（推荐）")
        self.skip_labelled_check.setChecked(True)
        form.addRow("", self.skip_labelled_check)

        self.move_train_check = QCheckBox("预标注成功的图片整理进 train（含标签）")
        self.move_train_check.setChecked(False)
        form.addRow("", self.move_train_check)

        # ---------------- 进度与日志
        self.progress = QProgressBar()
        self.progress.setValue(0)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(140)

        # ---------------- 按钮
        self.buttons = QDialogButtonBox()
        self.start_btn = QPushButton("开始预标注")
        self.start_btn.setDefault(True)
        self.undo_btn = QPushButton("撤销本次预标注")
        self.undo_btn.setEnabled(False)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.close_btn = QPushButton("关闭")
        self.buttons.addButton(self.start_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(self.undo_btn, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.stop_btn, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.close_btn, QDialogButtonBox.ButtonRole.RejectRole)

        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.undo_btn.clicked.connect(self.undo)
        self.close_btn.clicked.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(info)
        root.addLayout(form)
        root.addWidget(self.progress)
        root.addWidget(self.log)
        root.addWidget(self.buttons)

    # ------------------------------------------------------------ 执行
    def start(self) -> None:
        model_path = self.model_combo.currentData()
        if not model_path:
            QMessageBox.warning(self, "没有模型", "请先训练一个模型，或在“选择模型”里导入一个 .pt 模型。")
            return
        if self.pending == 0 and self.skip_labelled_check.isChecked():
            QMessageBox.information(self, "没有待标注的图片",
                                    "数据集里的图片都已经有标注了。"
                                    "如果想重新预标注，请取消勾选“跳过已经有标注的图片”。")
            return

        model_path = Path(model_path)
        worker = prelabel.Prelabeler(
            model_path,
            conf=self.conf_spin.value(),
            imgsz=int(self.imgsz_combo.currentData()),
            only_unlabelled=self.skip_labelled_check.isChecked(),
            move_to_train=self.move_train_check.isChecked(),
            map_unmatched=self.map_unmatched_check.isChecked(),
        )
        self._model_path = model_path
        self._before = {p: dataset.label_path_for(p).exists() for p in self.images}

        self.log.clear()
        self.log.append(f"模型：{model_path}")
        self.progress.setValue(0)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.undo_btn.setEnabled(False)

        # 先加载模型并对齐类别（放在线程外，失败立刻提示）
        try:
            hint = worker.prepare(config.read_classes())
        except Exception as exc:
            QMessageBox.critical(self, "模型加载失败", f"{type(exc).__name__}: {exc}")
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            return
        self.log.append(f"类别对齐：{hint}")
        if worker.segment:
            self.log.append(
                "分割模式：该权重是 SAM / FastSAM 类分割模型，会把目标的轮廓转成紧贴的框。"
                "它不知道类别名称，所有框都会写成 0 号类，需要人工核对类别。"
            )
        if worker.ignored_classes:
            self.log.append(
                f"注意：模型有 {len(worker.ignored_classes)} 个类别在数据集里找不到"
                f"（例如 {', '.join(worker.ignored_classes[:5])}），"
                + ("已按 0 号类写入，请人工核对。" if worker.map_unmatched else "已跳过。")
            )

        self._thread = _PrelabelThread(worker, self.images, self)
        self._thread.progressed.connect(self._on_progress)
        self._thread.finished_ok.connect(self._on_done)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

    def _on_progress(self, index: int, total: int, name: str) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(index - 1)
        self.log.append(f"[{index}/{total}] {name}")
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _on_done(self, report) -> None:
        self._report = report
        self.progress.setValue(self.progress.maximum())
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log.append("")
        self.log.append("完成：" + report.summary)
        for err in report.errors[:5]:
            self.log.append("  ! " + err)
        if report.boxes:
            self.undo_btn.setEnabled(True)
        self._collect_written()
        if self.ctx is not None and hasattr(self.ctx, "refresh_status"):
            try:
                self.ctx.refresh_status()
            except Exception:
                pass

    def _on_failed(self, message: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log.append("失败：" + message)
        QMessageBox.critical(self, "预标注失败", message)

    def stop(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.stop()
            self.log.append("已请求停止，正在收尾…")

    # ------------------------------------------------------------ 撤销
    def _collect_written(self) -> None:
        """记录本次新写出的标签文件，供撤销使用。"""
        self._written_labels = []
        for image, had in getattr(self, "_before", {}).items():
            if had:
                continue
            label = dataset.label_path_for(image)
            if label.exists():
                self._written_labels.append(label)

    def undo(self) -> None:
        if not self._written_labels:
            return
        answer = QMessageBox.question(
            self, "撤销预标注",
            f"将删除本次自动写出的 {len(self._written_labels)} 个标签文件"
            "（人工标注的不会被删除，图片也不会被删）。要继续吗？",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        removed = 0
        for label in self._written_labels:
            try:
                label.unlink()
                removed += 1
            except OSError:
                pass
        self._written_labels = []
        self.undo_btn.setEnabled(False)
        self.log.append(f"已撤销：删除 {removed} 个标签文件")
        if self.ctx is not None and hasattr(self.ctx, "refresh_status"):
            try:
                self.ctx.refresh_status()
            except Exception:
                pass
