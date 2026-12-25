"""选择模型页：扫描训练产出/已导入权重，供用户自行选择使用。"""
from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config, models
from .widgets import danger_button, primary_button


class ModelScan(QThread):
    """后台扫描（读取 .pt 里的类别数比较慢，放线程里）。"""

    done = pyqtSignal(list)

    def run(self) -> None:
        try:
            self.done.emit(models.discover_models(probe=True))
        except Exception:
            self.done.emit([])


class ModelsPage(QWidget):
    """模型清单：设为当前、导入、删除、打开所在目录。"""

    model_changed = pyqtSignal(str)

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.scanner: ModelScan | None = None
        self.infos: list[models.ModelInfo] = []

        self.current_label = QLabel()
        self.current_label.setWordWrap(True)
        self.current_label.setStyleSheet("font-size:13px; color:#e6edf3;")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["模型文件", "来源", "大小", "修改时间", "类别数"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 320)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 90)
        self.table.setColumnWidth(3, 140)
        self.table.doubleClicked.connect(lambda _index: self.use_selected())

        self.use_btn = primary_button("✅ 使用选中模型")
        self.use_btn.clicked.connect(self.use_selected)
        self.import_btn = QPushButton("📂 导入 .pt 文件")
        self.import_btn.clicked.connect(self.import_model)
        self.open_btn = QPushButton("打开所在目录")
        self.open_btn.clicked.connect(self.open_location)
        self.refresh_btn = QPushButton("🔄 重新扫描")
        self.refresh_btn.clicked.connect(self.reload)
        self.delete_btn = danger_button("删除选中模型")
        self.delete_btn.clicked.connect(self.delete_selected)
        self.goto_test_btn = primary_button("去模型测试")
        self.goto_test_btn.clicked.connect(lambda: self.ctx.goto("test"))
        self.goto_train_btn = QPushButton("去模型训练")
        self.goto_train_btn.clicked.connect(lambda: self.ctx.goto("train"))
        self.reset_module_btn = danger_button("♻ 重置本模块（清空已归档模型）")
        self.reset_module_btn.setToolTip("删除 models/ 目录里已归档的模型，并清空“当前模型”设置")
        self.reset_module_btn.clicked.connect(self.reset_module_data)

        self.hint = QLabel(
            "说明：训练完成后 best.pt 会自动复制到 models/ 并设为当前模型；"
            "也可以在这里导入别人给好的 .pt。双击某一行即可直接选用。"
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#8b949e;")

        current_box = QGroupBox("当前使用的模型")
        current_layout = QVBoxLayout(current_box)
        current_layout.addWidget(self.current_label)

        list_box = QGroupBox("可用模型（项目根目录、models/、runs/**/weights）")
        list_layout = QVBoxLayout(list_box)
        list_layout.addWidget(self.table, 1)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.use_btn)
        btn_row.addWidget(self.import_btn)
        btn_row.addWidget(self.delete_btn)
        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.refresh_btn)
        btn_row.addStretch(1)
        list_layout.addLayout(btn_row)

        nav_row = QHBoxLayout()
        nav_row.addWidget(self.goto_train_btn)
        nav_row.addWidget(self.goto_test_btn)
        nav_row.addWidget(self.reset_module_btn)
        nav_row.addStretch(1)
        nav_row.addWidget(self.ctx.home_button("返回主菜单"))

        root = QVBoxLayout(self)
        root.addWidget(current_box)
        root.addWidget(list_box, 1)
        root.addWidget(self.hint)
        root.addLayout(nav_row)

        self.reload()

    # ------------------------------------------------------------ 扫描
    def reload(self) -> None:
        if self.scanner is not None and self.scanner.isRunning():
            return
        self.hint.setText("正在扫描模型…")
        self.scanner = ModelScan(self)
        self.scanner.done.connect(self._on_scanned)
        self.scanner.start()

    def _on_scanned(self, infos: list) -> None:
        self.infos = list(infos)
        self.table.setRowCount(len(self.infos))
        for row, info in enumerate(self.infos):
            classes_text = str(info.classes) if info.classes else "-"
            if info.note:
                classes_text = "?"
            values = [info.name, info.source, info.size_text, info.mtime_text, classes_text]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setToolTip(f"{info.path}\n{info.note}".strip())
                self.table.setItem(row, col, item)
        self._select_current_row()
        self.refresh_current_label()
        self.hint.setText(
            f"共发现 {len(self.infos)} 个模型。双击某一行即可直接选用；"
            "训练产出的 best.pt 会自动出现在这里。"
        )

    def _select_current_row(self) -> None:
        current = Path(self.ctx.settings.get("model") or "")
        for row, info in enumerate(self.infos):
            if info.path == current:
                self.table.selectRow(row)
                return

    def refresh_current_label(self) -> None:
        path = models.resolve_selected(self.ctx.settings)
        if path is None:
            self.current_label.setText(
                "还没有可用模型。请先到“模型训练”训练，或用“导入 .pt 文件”添加。"
            )
            return
        self.ctx.settings["model"] = str(path)
        self.current_label.setText(f"<b>{path.name}</b><br><span style='color:#8b949e'>{path}</span>")

    # ------------------------------------------------------------ 操作
    def _selected_info(self) -> models.ModelInfo | None:
        rows = {index.row() for index in self.table.selectedIndexes()}
        if not rows:
            return None
        row = min(rows)
        if 0 <= row < len(self.infos):
            return self.infos[row]
        return None

    def use_selected(self) -> None:
        info = self._selected_info()
        if info is None:
            QMessageBox.information(self, "提示", "请先在列表里选择一个模型。")
            return
        self.ctx.set_model(info.path)
        self.refresh_current_label()
        self.model_changed.emit(str(info.path))
        QMessageBox.information(
            self, "已切换模型", f"当前模型：{info.name}\n\n到“模型测试”即可用它推理。"
        )

    def import_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 .pt 模型", str(Path.home()), "PyTorch 权重 (*.pt)"
        )
        if not path:
            return
        source = Path(path)
        if source.parent == config.MODELS_DIR:
            target = source
        else:
            config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            target = models.unique_name(config.MODELS_DIR / source.name)
            try:
                import shutil

                shutil.copy2(source, target)
            except OSError as exc:
                QMessageBox.warning(self, "导入失败", str(exc))
                return
        self.reload()
        self.ctx.set_model(target)
        self.refresh_current_label()
        self.model_changed.emit(str(target))
        self.ctx.status(f"已导入模型：{target.name}")

    def delete_selected(self) -> None:
        info = self._selected_info()
        if info is None:
            QMessageBox.information(self, "提示", "请先在列表里选择一个模型。")
            return
        reply = QMessageBox.question(
            self,
            "删除模型",
            f"确定删除 {info.name} 吗？\n{info.path}\n\n文件将被永久删除（训练结果目录不受影响）。",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            models.delete_model(info.path)
        except OSError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        if Path(self.ctx.settings.get("model") or "") == info.path:
            self.ctx.settings["model"] = ""
            self.ctx.save()
        self.reload()
        self.refresh_current_label()

    def reset_module_data(self) -> None:
        """只重置“选择模型”这一个模块：清空 models/ 里已归档的模型。"""
        archived = sorted(config.MODELS_DIR.glob("*.pt")) if config.MODELS_DIR.exists() else []
        if not archived:
            QMessageBox.information(self, "没有可重置的内容", "models/ 里还没有已归档的模型。")
            return
        reply = QMessageBox.question(
            self,
            "重置选择模型模块",
            f"将删除 models/ 里的 {len(archived)} 个模型：\n"
            + "\n".join(f"  · {p.name}" for p in archived[:8])
            + ("\n  …" if len(archived) > 8 else "")
            + "\n\n并清空“当前模型”设置。runs/ 下的训练产物不受影响。\n"
            "训练产出的 best.pt 若需要保留，请先复制到别处。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        message = self.ctx.reset_module("models")
        self.reload()
        self.refresh_current_label()
        QMessageBox.information(self, "已重置", message)

    def open_location(self) -> None:
        info = self._selected_info()
        target = info.path.parent if info else config.MODELS_DIR
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))  # type: ignore[attr-defined]
