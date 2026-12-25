"""数据管理页：按模块列出「引入的 / 程序产生的」文件，让用户自己勾选删除。

对应需求：各模块都能自行选择并删除自己引入或产生的数据，且只删选中的、不动别的。
"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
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

from .. import config, data_manager, dataset
from .widgets import danger_button, primary_button

# 表格列
COL_CHECK, COL_NAME, COL_KIND, COL_ORIGIN, COL_SIZE, COL_TIME, COL_NOTE = range(7)


class DataManagerPage(QWidget):
    """数据管理：看得清来源，删得动指定的东西。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.rows: list[tuple[str, data_manager.Item]] = []   # (模块key, 条目)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(
            "color:#c9d1d9; background:#0b0f14; border:1px solid #30363d;"
            "border-radius:6px; padding:8px;"
        )

        # 模块筛选
        self.module_boxes: dict[str, QCheckBox] = {}
        self.module_widgets: dict[str, QWidget] = {}
        module_box = QGroupBox("按模块查看")
        module_layout = QHBoxLayout(module_box)
        for key, title in (
            ("images", "数据集图片"),
            ("labels", "标注标签"),
            ("models", "模型文件"),
            ("captures", "测试截图"),
            ("runs", "训练输出"),
        ):
            box = QCheckBox(title)
            box.setChecked(True)
            box.stateChanged.connect(self.reload)
            self.module_boxes[key] = box
            module_layout.addWidget(box)
        module_layout.addStretch(1)

        # 来源筛选
        self.origin_combo = QCheckBox("只看「引入的」（采集/导入/外部导入）")
        self.origin_combo.stateChanged.connect(self.reload)
        self.unknown_combo = QCheckBox("包含来源未知的")
        self.unknown_combo.setChecked(True)
        self.unknown_combo.stateChanged.connect(self.reload)

        filter_row = QHBoxLayout()
        filter_row.addWidget(self.origin_combo)
        filter_row.addWidget(self.unknown_combo)
        filter_row.addStretch(1)

        # 表格
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["选", "名称 / 路径", "类型", "来源", "大小", "时间", "说明"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(COL_CHECK, 40)
        self.table.setColumnWidth(COL_NAME, 330)
        self.table.setColumnWidth(COL_KIND, 70)
        self.table.setColumnWidth(COL_ORIGIN, 190)
        self.table.setColumnWidth(COL_SIZE, 80)
        self.table.setColumnWidth(COL_TIME, 130)
        self.table.itemChanged.connect(self._on_item_changed)

        # 操作
        self.select_imported_btn = QPushButton("全选「引入的」")
        self.select_imported_btn.clicked.connect(lambda: self._select_origin(data_manager.ORIGIN_IMPORTED))
        self.select_trained_btn = QPushButton("全选「程序产生的」")
        self.select_trained_btn.clicked.connect(lambda: self._select_origin(data_manager.ORIGIN_TRAINED))
        self.select_none_btn = QPushButton("全不选")
        self.select_none_btn.clicked.connect(lambda: self._select_origin(None))
        self.delete_btn = danger_button("🗑 删除选中项")
        self.delete_btn.clicked.connect(self.delete_selected)
        self.recycle_check = QCheckBox("删除时送进回收站（可恢复，推荐）")
        self.recycle_check.setChecked(True)
        refresh_btn = QPushButton("🔄 重新扫描")
        refresh_btn.clicked.connect(self.reload)
        open_btn = QPushButton("打开所在目录")
        open_btn.clicked.connect(self._open_location)

        action_row = QHBoxLayout()
        action_row.addWidget(self.select_imported_btn)
        action_row.addWidget(self.select_trained_btn)
        action_row.addWidget(self.select_none_btn)
        action_row.addStretch(1)
        action_row.addWidget(self.recycle_check)
        action_row.addWidget(self.delete_btn)

        bottom_row = QHBoxLayout()
        bottom_row.addWidget(refresh_btn)
        bottom_row.addWidget(open_btn)
        self.cache_btn = QPushButton("🧹 释放程序缓存（内存/显存）")
        self.cache_btn.setToolTip(
            "卸载已加载的模型并清空 torch/CUDA 缓存，占用高或长时间运行后变卡时使用"
        )
        self.cache_btn.clicked.connect(self.release_cache)
        bottom_row.addWidget(self.cache_btn)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.ctx.home_button("返回主菜单"))

        root = QVBoxLayout(self)
        root.addWidget(self.hint)
        root.addWidget(module_box)
        root.addLayout(filter_row)
        root.addWidget(self.table, 1)
        root.addLayout(action_row)
        root.addLayout(bottom_row)

        self.reload()

    # ------------------------------------------------------------ 扫描
    def reload(self) -> None:
        checked_modules = [key for key, box in self.module_boxes.items() if box.isChecked()]
        only_imported = self.origin_combo.isChecked()
        include_unknown = self.unknown_combo.isChecked()

        groups = data_manager.inventory()
        self.rows = []
        self.table.blockSignals(True)
        self.table.setRowCount(0)

        for group in groups:
            if group.key not in checked_modules:
                continue
            for item in group.items:
                if only_imported and item.origin != data_manager.ORIGIN_IMPORTED:
                    continue
                if not include_unknown and item.origin == data_manager.ORIGIN_UNKNOWN:
                    continue
                self.rows.append((group.key, item))

        self.table.setRowCount(len(self.rows))
        for row, (module_key, item) in enumerate(self.rows):
            check = QTableWidgetItem()
            check.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            )
            check.setCheckState(Qt.CheckState.Unchecked)
            self.table.setItem(row, COL_CHECK, check)

            name_item = QTableWidgetItem(str(item.path))
            name_item.setToolTip(str(item.path))
            self.table.setItem(row, COL_NAME, name_item)
            self.table.setItem(row, COL_KIND, QTableWidgetItem("目录" if item.is_dir else "文件"))
            self.table.setItem(row, COL_ORIGIN, QTableWidgetItem(item.origin_text))
            self.table.setItem(row, COL_SIZE, QTableWidgetItem(item.size_text))
            self.table.setItem(row, COL_TIME, QTableWidgetItem(item.mtime_text))
            self.table.setItem(row, COL_NOTE, QTableWidgetItem(item.detail))

            if item.origin == data_manager.ORIGIN_IMPORTED:
                name_item.setForeground(Qt.GlobalColor.white)
            elif item.origin == data_manager.ORIGIN_UNKNOWN:
                name_item.setForeground(Qt.GlobalColor.gray)
        self.table.blockSignals(False)

        # 汇总信息
        total = sum(item.size_bytes for _, item in self.rows)
        imported = sum(1 for _, item in self.rows if item.origin == data_manager.ORIGIN_IMPORTED)
        trained = sum(1 for _, item in self.rows if item.origin == data_manager.ORIGIN_TRAINED)
        unknown = sum(1 for _, item in self.rows if item.origin == data_manager.ORIGIN_UNKNOWN)
        size_mb = total / 1024 / 1024
        self.hint.setText(
            f"当前列出 {len(self.rows)} 项（约 {size_mb:.1f} MB）："
            f"引入的 {imported} 项、程序产生的 {trained} 项、来源未知 {unknown} 项。\n"
            "· 「引入的」＝你通过采集/导入/外部数据集放进来的；「程序产生的」＝训练与推理写出来的。\n"
            "· 勾选后点「删除选中项」；默认送回收站，可随时恢复。删除只影响清单里的这一项，"
            "不会连带删除别处文件（标签会随图片一起删，因为它是该图片的配套文件）。\n"
            "· 训练输出按目录整删；删掉含 best.pt 的目录后，「选择模型」里对应的条目会一并消失。"
        )
        self._update_delete_button()

    def _on_item_changed(self, _item) -> None:
        self._update_delete_button()

    def _update_delete_button(self) -> None:
        count = len(self._checked_paths())
        self.delete_btn.setText(f"🗑 删除选中项（{count}）" if count else "🗑 删除选中项")
        self.delete_btn.setEnabled(count > 0)

    def _checked_paths(self) -> list[Path]:
        picked: list[Path] = []
        for row, (_module, item) in enumerate(self.rows):
            cell = self.table.item(row, COL_CHECK)
            if cell is not None and cell.checkState() == Qt.CheckState.Checked:
                picked.append(item.path)
        return picked

    def _select_origin(self, origin: str | None) -> None:
        self.table.blockSignals(True)
        for row, (_module, item) in enumerate(self.rows):
            cell = self.table.item(row, COL_CHECK)
            if cell is None:
                continue
            should = origin is not None and item.origin == origin
            cell.setCheckState(Qt.CheckState.Checked if should else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        self._update_delete_button()

    # ------------------------------------------------------------ 删除
    def delete_selected(self) -> None:
        picked = self._checked_paths()
        if not picked:
            return
        images = [p for p in picked if p.suffix.lower() in config.IMAGE_SUFFIXES]
        labels_note = ""
        if images:
            labels = [dataset.label_path_for(p) for p in images if dataset.label_path_for(p).exists()]
            if labels:
                labels_note = f"\n其中 {len(labels)} 张图片带有标签文件，会一并删除。"
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"将删除 {len(picked)} 项：\n"
            + "\n".join(f"  · {p.name}" for p in picked[:8])
            + ("\n  …" if len(picked) > 8 else "")
            + labels_note
            + "\n\n"
            + (
                "文件会被放进 Windows 回收站，可恢复。"
                if self.recycle_check.isChecked()
                else "⚠ 未勾选回收站：文件将被直接删除，无法恢复！"
            )
            + "\n是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        report = data_manager.delete_items(
            picked, recycle=self.recycle_check.isChecked(), reason="数据管理页删除"
        )
        # 刷新所有页面（数据集、模型列表、状态栏都变了）
        for page in self.ctx.pages.values():
            for name in ("reload", "refresh_stats", "refresh_current_label"):
                handler = getattr(page, name, None)
                if callable(handler):
                    try:
                        handler()
                    except Exception:
                        pass
        self.ctx.refresh_models()
        self.ctx.set_dataset_summary(dataset.dataset_stats(), config.read_classes())
        self.reload()

        if report.failed:
            QMessageBox.warning(
                self,
                "部分未能删除",
                report.summary() + "\n\n失败：\n" + "\n".join(report.failed[:5]),
            )
        else:
            QMessageBox.information(
                self,
                "删除完成",
                report.summary() + "\n\n删除记录已写入 deleted_log.txt。",
            )

    def release_cache(self) -> None:
        """完全释放程序缓存：停任务 → 卸载模型 → 清空 torch/CUDA 缓存 → GC。"""
        reply = QMessageBox.question(
            self,
            "释放程序缓存",
            "将执行：\n"
            "  · 停止正在运行的预览 / 推理 / 训练\n"
            "  · 卸载已加载的模型（释放内存与显存）\n"
            "  · 清空 PyTorch / CUDA 缓存分配器，并做一次垃圾回收\n\n"
            "不会删除任何文件（数据、模型、训练结果都保留），只是把占用的内存还给系统。\n"
            "释放后下次开始测试/训练会重新加载模型（第一次稍慢）。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        info = self.ctx.release_cache(unload_models=True)
        before = info.get("before", {})
        after = info.get("after", {})
        freed = 0.0
        try:
            freed = float(before.get("rss_mb", 0)) - float(after.get("rss_mb", 0))  # type: ignore[arg-type]
        except Exception:
            freed = 0.0
        stopped = info.get("stopped") or ["（无正在运行的任务）"]
        QMessageBox.information(
            self,
            "缓存已释放",
            f"已停止：{', '.join(stopped)}\n"  # type: ignore[arg-type]
            f"已卸载模型：{info.get('models_unloaded', 0)} 个\n"
            f"垃圾回收：{info.get('gc_collected', 0)} 个对象\n"
            f"进程内存：{before.get('rss_mb')} MB → {after.get('rss_mb')} MB"
            + (f"（释放约 {freed:.0f} MB）" if freed > 0 else "")
            + f"\n\n磁盘上数据占用约 {info.get('disk_mb', 0)} MB（未改动）。",
        )
        self.ctx.status("已释放程序缓存（模型已卸载，下次使用会重新加载）")
        self.reload()

    def _open_location(self) -> None:
        import os

        picked = self._checked_paths()
        target = picked[0].parent if picked else config.PROJECT_ROOT
        if picked and picked[0].is_dir():
            target = picked[0]
        os.startfile(str(target))  # type: ignore[attr-defined]

    def apply_settings(self) -> None:
        self.reload()
