"""外部数据集导入对话框：选目录 → 自动识别格式 → 预览 → 导入。

关于"导入大数据集会卡死"的优化（实测 8000 张时复制要 ~19 秒）：
  * 识别（detect）在点了"开始导入"之后也在**后台线程**里做——大目录扫描同样会卡；
  * 复制 + 改标签改写走 `_ImportWorker`（QThread），主线程只接信号刷进度条；
  * 进度对话框带"取消"，取消后**已导入的部分保留**，并在报告里说明还剩多少；
  * 单个文件出错只记进 `report.failed`，不再让整次导入炸掉。
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from .. import config, external


class _ImportWorker(QThread):
    """后台线程：先识别、再导入。所有结果通过信号回主线程。"""

    progressed = pyqtSignal(int, int, str)      # done, total, 当前文件名
    staged = pyqtSignal(str)                    # 阶段说明（识别中 / 导入中）
    finished_ok = pyqtSignal(object, object)     # DetectResult, ExternalImportReport
    failed = pyqtSignal(str)

    def __init__(self, root: Path, plan: external.ImportPlan, parent=None) -> None:
        super().__init__(parent)
        self.root = root
        self.plan = plan
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def _cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:  # noqa: D102 - QThread 入口
        try:
            self.staged.emit("正在识别数据集…")
            detected = external.detect(self.root)
            if not detected.fmt or not detected.items:
                self.finished_ok.emit(detected, None)
                return
            self.staged.emit(f"正在导入 {detected.count} 张…")
            report = external.import_external(
                detected,
                self.plan,
                on_progress=lambda done, total, name: self.progressed.emit(done, total, name),
                should_cancel=self._cancelled,
            )
            self.finished_ok.emit(detected, report)
        except Exception as exc:                      # 兜底：绝不让后台线程静默死掉
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ExternalImportDialog(QDialog):
    """把别人给的数据集（YOLO 目录 / data.yaml / COCO JSON）导进来。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("外部导入数据集")
        self.setMinimumWidth(760)
        self.detected: external.DetectResult | None = None
        self.report: external.ExternalImportReport | None = None

        intro = QLabel(
            "支持的格式（选到数据集根目录即可，程序自动识别）：\n"
            "  · YOLO 目录：images/ 与 labels/（可含 train、val 子目录）\n"
            "  · YOLO 配置：data.yaml / dataset.yaml（含 path、train、val、names）\n"
            "  · COCO 标注：annotations.json（或 instances_*.json）+ 图片\n"
            "  · 只有图片没有标注：可以导进来自行标注\n\n"
            "类别按名字对齐：与现有类别同名的直接复用编号，只有新类别才追加，"
            "因此不会打乱你已有的标签。"
        )
        intro.setWordWrap(True)

        # ---------------- 选择目录
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("数据集根目录，例如 D:\\datasets\\mydata")
        browse_btn = QPushButton("浏览…")
        browse_btn.clicked.connect(self._browse)
        scan_btn = QPushButton("重新识别")
        scan_btn.clicked.connect(self._detect)
        self.path_edit.editingFinished.connect(self._detect)

        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("数据集目录："))
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(browse_btn)
        path_row.addWidget(scan_btn)

        # ---------------- 识别结果
        self.info_label = QLabel("尚未选择目录")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet(
            "color:#c9d1d9; background:#0b0f14; border:1px solid #30363d;"
            "border-radius:6px; padding:8px;"
        )
        self.class_view = QPlainTextEdit()
        self.class_view.setReadOnly(True)
        self.class_view.setMaximumHeight(120)
        self.class_view.setPlaceholderText("类别对照会显示在这里")

        # ---------------- 导入选项
        self.only_labelled = QRadioButton("只导入带标注的图片（推荐）")
        self.only_labelled.setChecked(True)
        self.all_images = QRadioButton("导入全部图片（没标注的当作待标注）")

        self.target_combo = QComboBox()
        self.target_combo.addItem("自动分配 train/val（推荐，尊重原数据划分）", "auto")
        self.target_combo.addItem("全部放进 train（之后可再切分）", "train")
        self.target_combo.addItem("全部放进 val", "val")
        self.target_combo.currentIndexChanged.connect(self._update_ratio_state)

        self.ratio_spin = QDoubleSpinBox()
        self.ratio_spin.setRange(0.05, 0.9)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setDecimals(2)
        self.ratio_spin.setValue(0.2)

        ratio_row = QHBoxLayout()
        ratio_row.addWidget(QLabel("自动分配时验证集占比："))
        ratio_row.addWidget(self.ratio_spin)
        ratio_row.addStretch(1)

        policy_box = QGroupBox("导入方式")
        policy_layout = QVBoxLayout(policy_box)
        policy_layout.addWidget(self.only_labelled)
        policy_layout.addWidget(self.all_images)
        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("放入："))
        target_row.addWidget(self.target_combo, 1)
        policy_layout.addLayout(target_row)
        policy_layout.addLayout(ratio_row)

        # ---------------- 按钮
        self.import_btn = QPushButton("开始导入")
        self.import_btn.setEnabled(False)
        self.import_btn.setStyleSheet(
            "QPushButton{background:#238636;color:white;border:none;border-radius:6px;padding:6px 16px;}"
            "QPushButton:hover{background:#2ea043;}"
            "QPushButton:disabled{background:#30363d;color:#8b949e;}"
        )
        self.import_btn.clicked.connect(self._do_import)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.import_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(path_row)
        layout.addWidget(self.info_label)
        layout.addWidget(QLabel("类别对照（外部编号 → 本程序编号）："))
        layout.addWidget(self.class_view)
        layout.addWidget(policy_box)
        layout.addLayout(btn_row)

        self._update_ratio_state()

    # ------------------------------------------------------------ 选择与识别
    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "选择外部数据集根目录", str(Path.home())
        )
        if folder:
            self.path_edit.setText(folder)
            self._detect()

    def _update_ratio_state(self) -> None:
        self.ratio_spin.setEnabled(self.target_combo.currentData() == "auto")

    def _detect(self) -> None:
        raw = self.path_edit.text().strip()
        if not raw:
            return
        root = Path(raw)
        if not root.is_dir():
            self.info_label.setText(f"⚠ 目录不存在：{root}")
            self.import_btn.setEnabled(False)
            self.detected = None
            return

        try:
            detected = external.detect(root)
        except Exception as exc:
            self.info_label.setText(f"⚠ 识别失败：{exc}")
            self.import_btn.setEnabled(False)
            self.detected = None
            return

        if not detected.fmt or not detected.items:
            candidates = external.scan_candidates(root)
            hint = ""
            if candidates:
                hint = "\n\n这个目录下可能的数据集（把路径改成它们试试）：\n" + "\n".join(
                    f"  · {p}" for p in candidates[:6]
                )
            self.info_label.setText(
                "⚠ 没能识别出数据集格式。请确认选的是数据集根目录"
                "（含 images/ 和 labels/，或 data.yaml，或 COCO json）。" + hint
            )
            self.import_btn.setEnabled(False)
            self.detected = None
            return

        self.detected = detected
        splits = "、".join(f"{k} {v} 张" for k, v in detected.split_counts.items())
        warn = ""
        if detected.warnings:
            warn = "\n⚠ " + "；".join(detected.warnings[:3])
        unlabelled = detected.count - detected.labelled
        self.info_label.setText(
            f"✅ 识别为：{detected.format_label}\n"
            f"图片共 {detected.count} 张（带标注 {detected.labelled} 张，无标注 {unlabelled} 张）\n"
            f"划分情况：{splits or '未指定'}\n"
            f"数据集里声明的类别 {len(detected.classes)} 个" + warn
        )

        # 类别对照预览
        current = config.read_classes()
        lines = []
        new_classes: list[str] = []
        for old_id, name in enumerate(detected.classes):
            if name in current:
                lines.append(f"  {old_id:>3} {name}  →  {current.index(name)}（复用现有类别）")
            else:
                new_classes.append(name)
                lines.append(f"  {old_id:>3} {name}  →  新增（将追加到类别表末尾）")
        if not detected.classes:
            lines.append("  （数据集中没有声明类别名；若标签里的编号超出本程序已有类别，")
            lines.append("    导入后请到「数据处理」补齐类别名）")
        self.class_view.setPlainText("\n".join(lines))

        self.import_btn.setEnabled(detected.labelled > 0 or self.all_images.isChecked())

    # ------------------------------------------------------------ 导入
    def _do_import(self) -> None:
        if self.detected is None:
            return
        if self.detected.labelled == 0 and self.only_labelled.isChecked():
            QMessageBox.warning(
                self,
                "没有可导入的标注",
                "这个数据集里没有找到任何标注文件。\n"
                "可以改选「导入全部图片（没标注的当作待标注）」，导入后再自己画框。",
            )
            return

        plan = external.ImportPlan(
            target=str(self.target_combo.currentData()),
            val_ratio=float(self.ratio_spin.value()),
            only_labelled=self.only_labelled.isChecked(),
            copy_labels=True,
        )
        total = self.detected.count
        if self.only_labelled.isChecked():
            total = self.detected.labelled

        # 进度对话框：大数据集下这是"程序没死"的唯一视觉证据
        dlg = QProgressDialog(
            f"正在导入 {total} 张图片…", "取消导入", 0, max(total, 1), self
        )
        dlg.setWindowTitle("导入数据集")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setValue(0)

        self.import_btn.setEnabled(False)
        self.import_btn.setText("正在导入…")

        worker = _ImportWorker(Path(self.path_edit.text().strip()), plan, self)
        self._worker = worker          # 保住引用，避免线程对象被回收

        def on_stage(text: str) -> None:
            dlg.setLabelText(text)

        def on_progress(done: int, tot: int, name: str) -> None:
            dlg.setMaximum(max(tot, 1))
            dlg.setValue(done)
            dlg.setLabelText(f"正在导入 {done}/{tot}\n{name}")

        def on_failed(msg: str) -> None:
            dlg.close()
            self.import_btn.setEnabled(True)
            self.import_btn.setText("开始导入")
            QMessageBox.critical(self, "导入出错", f"导入过程中出了问题，已停止：\n\n{msg}")

        def on_finished(detected, report) -> None:
            dlg.close()
            self.import_btn.setEnabled(True)
            self.import_btn.setText("开始导入")
            if report is None:
                QMessageBox.warning(
                    self, "没能识别出数据集",
                    "没能识别出数据集格式，或里面没有图片。\n"
                    "请确认选的是数据集根目录（含 images/ 和 labels/，或 data.yaml，或 COCO json）。",
                )
                return
            self.report = report
            if report.count == 0:
                QMessageBox.warning(
                    self,
                    "没有导入任何图片",
                    "可能原因：勾选了「只导入带标注的图片」但数据集没有标注，"
                    "或者文件无法读取。\n\n" + report.summary(),
                )
                return
            detail = report.summary()
            if report.added_classes:
                detail += "\n\n新增类别：" + "、".join(report.added_classes)
            if report.failed:
                detail += f"\n\n失败 {len(report.failed)} 个文件（前 5 个）：\n" + "\n".join(
                    report.failed[:5]
                )
            if report.cancelled:
                detail += "\n\n已按你的要求中止；已导入的部分保留在数据集里。"
            detail += "\n\n导入错了可以按 Ctrl+Z 撤销（文件进回收站）。"
            QMessageBox.information(self, "导入完成", detail)
            self.accept()

        dlg.canceled.connect(worker.cancel)
        worker.staged.connect(on_stage)
        worker.progressed.connect(on_progress)
        worker.failed.connect(on_failed)
        worker.finished_ok.connect(on_finished)
        worker.start()
