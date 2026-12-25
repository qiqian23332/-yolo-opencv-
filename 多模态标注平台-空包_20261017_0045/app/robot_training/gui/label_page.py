"""数据处理页：内置矩形框标注器（YOLO txt），可一键调用 X-AnyLabeling。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config, dataset
from .widgets import ImageView, danger_button, numpy_to_qimage, primary_button

COLORS = [
    QColor("#e5484d"), QColor("#f5a524"), QColor("#46a758"), QColor("#0090ff"),
    QColor("#8e4ec6"), QColor("#e93d82"), QColor("#12a594"), QColor("#ffb224"),
]


class AnnotatorCanvas(ImageView):
    """在图片上画/选/拖矩形框。框一律以归一化坐标存储。"""

    boxes_changed = pyqtSignal()

    HANDLE = 8

    def __init__(self, parent=None) -> None:
        super().__init__(min_size=(720, 460), parent=parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._image = QImage()
        self._boxes: list[list[float]] = []     # [cls, cx, cy, w, h] 归一化
        self._class_names: list[str] = []
        self._active_class = 0
        self._selected: int | None = None
        self._drawing: tuple[float, float] | None = None
        self._drag_start: tuple[float, float] | None = None
        self._drag_original: list[float] | None = None
        self._mode = "idle"                     # idle / draw / move / resize
        self._handle: str | None = None

    # ------------------------------------------------------------ 数据
    def set_class_names(self, names: list[str], active: int = 0) -> None:
        self._class_names = list(names)
        self._active_class = max(0, min(active, max(len(names) - 1, 0)))
        self.update()

    def set_active_class(self, index: int) -> None:
        self._active_class = index

    def load(self, image: QImage, boxes: list[tuple], class_names: list[str]) -> None:
        self._image = image
        self._boxes = [[float(v) for v in box] for box in boxes]
        self._class_names = list(class_names)
        self._selected = None
        self._drawing = None
        self._mode = "idle"
        self.set_image(image)
        self.update()

    def boxes(self) -> list[tuple[int, float, float, float, float]]:
        return [(int(b[0]), b[1], b[2], b[3], b[4]) for b in self._boxes]

    @property
    def has_image(self) -> bool:
        return not self._image.isNull()

    @property
    def image_size(self) -> tuple[int, int]:
        return self._image.width(), self._image.height()

    def selected_index(self) -> int | None:
        return self._selected

    def delete_selected(self) -> bool:
        if self._selected is None:
            return False
        del self._boxes[self._selected]
        self._selected = None
        self.update()
        self.boxes_changed.emit()
        return True

    def clear_boxes(self) -> None:
        if not self._boxes:
            return
        self._boxes = []
        self._selected = None
        self.update()
        self.boxes_changed.emit()

    def select_index(self, index: int | None) -> None:
        self._selected = index
        self.update()

    def set_selected_class(self, cls_id: int) -> None:
        if self._selected is None:
            return
        self._boxes[self._selected][0] = float(cls_id)
        self.update()
        self.boxes_changed.emit()

    # ------------------------------------------------------------ 坐标换算
    def _display_rect(self) -> tuple[float, float, float]:
        """返回（缩放比, 左上角 x, 左上角 y）。"""
        if self._image.isNull() or self.width() <= 0 or self.height() <= 0:
            return 1.0, 0.0, 0.0
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        draw_w = self._image.width() * scale
        draw_h = self._image.height() * scale
        return scale, (self.width() - draw_w) / 2.0, (self.height() - draw_h) / 2.0

    def _to_image(self, x: float, y: float) -> tuple[float, float]:
        scale, offset_x, offset_y = self._display_rect()
        if scale <= 0:
            return 0.0, 0.0
        return (x - offset_x) / scale, (y - offset_y) / scale

    def _to_widget(self, x: float, y: float) -> tuple[float, float]:
        scale, offset_x, offset_y = self._display_rect()
        return offset_x + x * scale, offset_y + y * scale

    def _norm_box(self, index: int) -> tuple[float, float, float, float]:
        _, cx, cy, w, h = self._boxes[index]
        iw, ih = self.image_size
        return (cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih

    def _hit_test(self, x: float, y: float) -> tuple[int | None, str | None]:
        """返回 (框索引, 手柄名)。手柄：nw/n/ne/e/se/s/sw/w。"""
        for index in reversed(range(len(self._boxes))):
            x1, y1, x2, y2 = self._norm_box(index)
            near = [
                ("nw", x1, y1), ("ne", x2, y1), ("se", x2, y2), ("sw", x1, y2),
                ("n", (x1 + x2) / 2, y1), ("e", x2, (y1 + y2) / 2),
                ("s", (x1 + x2) / 2, y2), ("w", x1, (y1 + y2) / 2),
            ]
            for name, hx, hy in near:
                if abs(x - hx) <= self.HANDLE and abs(y - hy) <= self.HANDLE:
                    return index, name
            if x1 <= x <= x2 and y1 <= y <= y2:
                return index, None
        return None, None

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().paintEvent(event)
        if self._image.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        iw, ih = self.image_size

        for index, box in enumerate(self._boxes):
            cls_id = int(box[0])
            x1, y1, x2, y2 = self._norm_box(index)
            wx1, wy1 = self._to_widget(x1, y1)
            wx2, wy2 = self._to_widget(x2, y2)
            color = COLORS[cls_id % len(COLORS)]
            selected = index == self._selected
            pen = QPen(color, 3 if selected else 2)
            painter.setPen(pen)
            painter.drawRect(int(wx1), int(wy1), int(wx2 - wx1), int(wy2 - wy1))

            name = (
                self._class_names[cls_id]
                if 0 <= cls_id < len(self._class_names)
                else f"类别{cls_id}"
            )
            label = f"{index + 1}. {name}"
            painter.fillRect(int(wx1), int(wy1) - 20, 8 * len(label) + 10, 20, color)
            painter.setPen(QPen(QColor("white")))
            painter.drawText(int(wx1) + 5, int(wy1) - 5, label)

            if selected:
                painter.setBrush(color)
                for hx, hy in (
                    (x1, y1), (x2, y1), (x2, y2), (x1, y2),
                    ((x1 + x2) / 2, y1), (x2, (y1 + y2) / 2),
                    ((x1 + x2) / 2, y2), (x1, (y1 + y2) / 2),
                ):
                    px, py = self._to_widget(hx, hy)
                    painter.drawRect(
                        int(px - self.HANDLE / 2), int(py - self.HANDLE / 2),
                        self.HANDLE, self.HANDLE,
                    )
                painter.setBrush(Qt.BrushStyle.NoBrush)

        if self._drawing is not None:
            (sx, sy), (ex, ey) = self._drawing
            wx1, wy1 = self._to_widget(min(sx, ex), min(sy, ey))
            wx2, wy2 = self._to_widget(max(sx, ex), max(sy, ey))
            painter.setPen(QPen(QColor("#58a6ff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(int(wx1), int(wy1), int(wx2 - wx1), int(wy2 - wy1))

        painter.setPen(QPen(QColor("#8b949e")))
        painter.drawText(8, self.height() - 8, f"{iw}×{ih} · 框数 {len(self._boxes)}")
        painter.end()

    # ------------------------------------------------------------ 鼠标
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._image.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = self._to_image(event.position().x(), event.position().y())
        index, handle = self._hit_test(x, y)
        if index is None:
            self._mode = "draw"
            self._drawing = ((x, y), (x, y))
            self._selected = None
        else:
            self._selected = index
            self._drag_start = (x, y)
            self._drag_original = list(self._boxes[index])
            self._mode = "resize" if handle else "move"
            self._handle = handle
        self.update()
        self.boxes_changed.emit()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._image.isNull():
            return
        x, y = self._to_image(event.position().x(), event.position().y())
        iw, ih = self.image_size
        x = min(max(x, 0.0), float(iw))
        y = min(max(y, 0.0), float(ih))

        if self._mode == "draw" and self._drawing is not None:
            self._drawing = (self._drawing[0], (x, y))
            self.update()
        elif self._mode in ("move", "resize") and self._selected is not None:
            assert self._drag_start is not None and self._drag_original is not None
            dx = (x - self._drag_start[0]) / iw
            dy = (y - self._drag_start[1]) / ih
            _, cx, cy, w, h = self._drag_original
            if self._mode == "move":
                cx = min(max(cx + dx, w / 2), 1 - w / 2)
                cy = min(max(cy + dy, h / 2), 1 - h / 2)
            else:
                left, top = cx - w / 2, cy - h / 2
                right, bottom = cx + w / 2, cy + h / 2
                handle = self._handle or ""
                if "w" in handle:
                    left = min(max(left + dx, 0.0), right - 0.005)
                if "e" in handle:
                    right = max(min(right + dx, 1.0), left + 0.005)
                if "n" in handle:
                    top = min(max(top + dy, 0.0), bottom - 0.005)
                if "s" in handle:
                    bottom = max(min(bottom + dy, 1.0), top + 0.005)
                cx, cy, w, h = (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
            self._boxes[self._selected] = [self._drag_original[0], cx, cy, w, h]
            self.update()
        else:
            index, handle = self._hit_test(x, y)
            if handle:
                cursors = {
                    "nw": Qt.CursorShape.SizeFDiagCursor, "se": Qt.CursorShape.SizeFDiagCursor,
                    "ne": Qt.CursorShape.SizeBDiagCursor, "sw": Qt.CursorShape.SizeBDiagCursor,
                    "n": Qt.CursorShape.SizeVerCursor, "s": Qt.CursorShape.SizeVerCursor,
                    "e": Qt.CursorShape.SizeHorCursor, "w": Qt.CursorShape.SizeHorCursor,
                }
                self.setCursor(cursors.get(handle, Qt.CursorShape.ArrowCursor))
            elif index is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._image.isNull():
            return
        iw, ih = self.image_size
        if self._mode == "draw" and self._drawing is not None:
            (sx, sy), (ex, ey) = self._drawing
            x1, x2 = sorted((sx, ex))
            y1, y2 = sorted((sy, ey))
            if (x2 - x1) > 4 and (y2 - y1) > 4:  # 太小的框视为误触
                cx = (x1 + x2) / 2 / iw
                cy = (y1 + y2) / 2 / ih
                w = (x2 - x1) / iw
                h = (y2 - y1) / ih
                self._boxes.append([float(self._active_class), cx, cy, w, h])
                self._selected = len(self._boxes) - 1
            self._drawing = None
        self._mode = "idle"
        self._handle = None
        self.update()
        self.boxes_changed.emit()

    def wheelEvent(self, event) -> None:  # noqa: N802
        # 在框内滚轮可快速切换该框的类别
        if self._selected is not None and self._boxes:
            step = 1 if event.angleDelta().y() > 0 else -1
            total = max(len(self._class_names), 1)
            cls = (int(self._boxes[self._selected][0]) + step) % total
            self._boxes[self._selected][0] = float(cls)
            self.update()
            self.boxes_changed.emit()


class LabelPage(QWidget):
    """数据处理：标注 + 类别管理 + train/val 切分。"""

    stats_changed = pyqtSignal()

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.images: list[Path] = []
        self.current: Path | None = None
        self.dirty = False
        # 拖动时限制右侧列表的刷新频率，避免大图上卡顿
        self._table_timer = QTimer(self)
        self._table_timer.setSingleShot(True)
        self._table_timer.setInterval(120)
        self._table_timer.timeout.connect(self.refresh_table)
        self._dirty_indicator = QLabel("")
        self._dirty_indicator.setStyleSheet("color:#f5a524;")

        # 左：图片列表（支持多选后批量删除自己引入的图片）
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.list_widget.currentRowChanged.connect(self._on_row_changed)

        # 中：画布
        self.canvas = AnnotatorCanvas()
        self.canvas.boxes_changed.connect(self._on_boxes_changed)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # 右上：类别
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        add_class_btn = QPushButton("＋ 新类别")
        add_class_btn.clicked.connect(self.add_class)
        remove_class_btn = QPushButton("－ 删除类别")
        remove_class_btn.clicked.connect(self.remove_class)

        # 右下：框列表
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["#", "类别", "位置(像素)"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_table_select)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(1, 90)

        self.del_btn = QPushButton("🗑 删除选中框 (D)")
        self.del_btn.clicked.connect(self.delete_selected)
        self.clear_btn = danger_button("清空本图所有框")
        self.clear_btn.clicked.connect(self.clear_boxes)
        self.save_btn = primary_button("💾 保存标签 (Ctrl+S)")
        self.save_btn.clicked.connect(lambda: self.save(silent=False))

        # 导航
        self.prev_btn = QPushButton("◀ 上一张 (A)")
        self.next_btn = QPushButton("下一张 (Q) ▶")
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn.clicked.connect(lambda: self.step(1))

        # 数据集操作
        self.split_spin = QComboBox()
        for ratio in ("0.1", "0.15", "0.2", "0.25", "0.3"):
            self.split_spin.addItem(f"{float(ratio) * 100:.0f}%", float(ratio))
        self.split_spin.setCurrentIndex(2)
        split_btn = QPushButton("按比例切分 train/val")
        split_btn.clicked.connect(self.split_dataset)
        import_btn = QPushButton("📂 追加导入图片")
        import_btn.clicked.connect(self.import_images)
        self.undo_btn = QPushButton("↩ 撤销上次导入")
        self.undo_btn.clicked.connect(self.undo_last_import)
        self.reset_module_btn = QPushButton("♻ 重置本模块（清空图片与标签）")
        self.reset_module_btn.setToolTip("清空数据集图片与标签、待整理区（进回收站）")
        self.reset_module_btn.clicked.connect(self.reset_module_data)
        external_btn = QPushButton("🗂 外部导入数据集")
        external_btn.setToolTip(
            "导入别人给的或下载的数据集：YOLO 目录 / data.yaml / COCO JSON 都支持"
        )
        external_btn.clicked.connect(self.import_external_dataset)
        prelabel_btn = QPushButton("🤖 AI 预标注（用成品模型批量打框）")
        prelabel_btn.setToolTip(
            "选一个已训练/已导入的模型，对未标注的图片自动生成候选框，"
            "之后你只需修正，不用从零画框"
        )
        prelabel_btn.clicked.connect(self.open_prelabel_dialog)
        xany_btn = QPushButton("启动 X-AnyLabeling（高级标注）")
        xany_btn.clicked.connect(self.launch_anylabeling)
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        refresh_btn = QPushButton("🔄 刷新列表")
        refresh_btn.clicked.connect(self.reload)
        self.delete_selected_btn = QPushButton("🗑 删除选中图片")
        self.delete_selected_btn.setToolTip(
            "在左侧列表里按住 Ctrl / Shift 多选，然后删除它们（连同标签，进回收站）"
        )
        self.delete_selected_btn.clicked.connect(self.delete_selected_images)

        # ---------------- 选择工具（多选删除时最常用）
        self.sel_count_label = QLabel()
        self.sel_count_label.setStyleSheet("color:#8b949e;")
        select_all_btn = QPushButton("全选")
        select_all_btn.setToolTip("选中列表里全部图片（Ctrl+A）")
        select_all_btn.clicked.connect(self.select_all_images)
        invert_btn = QPushButton("反选")
        invert_btn.setToolTip("把已选与未选的互换")
        invert_btn.clicked.connect(self.invert_selection)
        clear_sel_btn = QPushButton("清空选择")
        clear_sel_btn.setToolTip("取消所有选中（不会删除任何东西）")
        clear_sel_btn.clicked.connect(self.clear_selection)
        pick_unlabelled_btn = QPushButton("选中未标注")
        pick_unlabelled_btn.setToolTip("一次选中所有还没有标注的图片，适合批量删除废图")
        pick_unlabelled_btn.clicked.connect(lambda: self.select_by_state("unlabelled"))
        pick_labelled_btn = QPushButton("选中已标注")
        pick_labelled_btn.setToolTip("一次选中所有已标注的图片")
        pick_labelled_btn.clicked.connect(lambda: self.select_by_state("labelled"))
        pick_raw_btn = QPushButton("选中待整理")
        pick_raw_btn.setToolTip("一次选中所有还没切分到 train/val 的图片")
        pick_raw_btn.clicked.connect(lambda: self.select_by_state("raw"))
        self.list_widget.itemSelectionChanged.connect(self._update_sel_count)

        # 快捷键（绑定在画布上，避免在输入框里打字时误触发）
        for keys, func in (
            ("Q", lambda: self.step(1)),
            ("A", lambda: self.step(-1)),
            ("D", self.delete_selected),
            ("Ctrl+S", lambda: self.save(silent=False)),
            ("Delete", self.delete_selected),
        ):
            QShortcut(QKeySequence(keys), self.canvas, activated=func)

        # ---------------- 布局
        list_box = QGroupBox("图片列表")
        list_layout = QVBoxLayout(list_box)
        list_layout.addWidget(self.list_widget, 1)
        select_row = QHBoxLayout()
        select_row.addWidget(select_all_btn)
        select_row.addWidget(invert_btn)
        list_layout.addLayout(select_row)
        select_row2 = QHBoxLayout()
        select_row2.addWidget(clear_sel_btn)
        list_layout.addLayout(select_row2)
        list_layout.addWidget(pick_unlabelled_btn)
        list_layout.addWidget(pick_labelled_btn)
        list_layout.addWidget(pick_raw_btn)
        list_layout.addWidget(self.sel_count_label)
        list_layout.addWidget(refresh_btn)
        list_layout.addWidget(self.delete_selected_btn)
        list_layout.setContentsMargins(8, 8, 8, 8)

        class_box = QGroupBox("标注类别（画框时使用）")
        class_layout = QVBoxLayout(class_box)
        class_layout.addWidget(self.class_combo)
        class_row = QHBoxLayout()
        class_row.addWidget(add_class_btn)
        class_row.addWidget(remove_class_btn)
        class_layout.addLayout(class_row)

        box_box = QGroupBox("本图标注框")
        box_layout = QVBoxLayout(box_box)
        box_layout.addWidget(self.table, 1)
        box_layout.addWidget(self.del_btn)
        box_layout.addWidget(self.clear_btn)

        dataset_box = QGroupBox("数据集整理")
        ds_layout = QVBoxLayout(dataset_box)
        ratio_row = QHBoxLayout()
        ratio_row.addWidget(QLabel("验证集比例："))
        ratio_row.addWidget(self.split_spin)
        ratio_row.addWidget(split_btn)
        ds_layout.addLayout(ratio_row)
        ds_layout.addWidget(import_btn)
        ds_layout.addWidget(external_btn)
        ds_layout.addWidget(prelabel_btn)
        ds_layout.addWidget(self.undo_btn)
        ds_layout.addWidget(self.reset_module_btn)
        ds_layout.addWidget(xany_btn)
        ds_layout.addWidget(self.stats_label)

        right = QVBoxLayout()
        right.addWidget(class_box)
        right.addWidget(box_box, 1)
        right.addWidget(dataset_box)
        right.addWidget(self.save_btn)
        right.addWidget(self._dirty_indicator)

        nav_row = QHBoxLayout()
        nav_row.addWidget(self.prev_btn)
        nav_row.addWidget(self.next_btn)
        nav_row.addStretch(1)
        nav_row.addWidget(self.ctx.home_button("返回主菜单"))

        center = QVBoxLayout()
        center.addLayout(nav_row)
        center.addWidget(self.canvas, 1)
        self.hint = QLabel(
            "操作：按住左键拖拽画框｜点框选中，拖动移动，拖角缩放｜滚轮切换该框类别｜"
            "Q 下一张 / A 上一张 / D 删除 / Ctrl+S 保存（点一下画面后这些快捷键才生效）"
        )
        self.hint.setStyleSheet("color:#8b949e;")
        center.addWidget(self.hint)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left.setLayout(list_layout)
        middle = QWidget()
        middle.setLayout(center)
        right_widget = QWidget()
        right_widget.setLayout(right)
        right_widget.setMaximumWidth(360)
        splitter.addWidget(left)
        splitter.addWidget(middle)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 760, 330])

        root = QHBoxLayout(self)
        root.addWidget(splitter)

        self.reload()

    # ------------------------------------------------------------ 列表与加载
    def reload(self) -> None:
        self._save_if_dirty()
        config.ensure_dirs()
        self.images = dataset.all_images(include_raw=True)
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for image in self.images:
            split = dataset.image_split(image)
            labelled = dataset.label_path_for(image).exists()
            mark = "✅" if labelled else "⬜"
            item = QListWidgetItem(f"{mark} [{split}] {image.name}")
            item.setToolTip(str(image))
            if split == "raw":
                item.setForeground(QColor("#8b949e"))
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        self.refresh_classes()
        if self.images:
            row = 0
            if self.current in self.images:
                row = self.images.index(self.current)
            self.list_widget.setCurrentRow(row)
            # setCurrentRow 会顺带“选中”这一行，会让“未选中就点删除”误删第一张图。
            # 这里加载完画面后清掉选中状态，删除只对用户真正点选的项生效。
            self.list_widget.clearSelection()
            self.list_widget.setCurrentItem(None)
        else:
            self.current = None
            self.canvas.clear("数据集里还没有图片：请先到“数据采集”采集或导入")
        self.refresh_stats()
        self.refresh_undo_hint()
        self._update_sel_count()

    def _on_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self.images):
            return
        target = self.images[row]
        if target == self.current:
            return
        self._save_if_dirty()
        self.load_image(target)

    def load_image(self, image: Path) -> None:
        frame = dataset.read_image(image)
        if frame is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片：{image}")
            return
        self.current = image
        self.canvas.load(
            numpy_to_qimage(frame),
            dataset.read_boxes(image),
            config.read_classes(),
        )
        self.dirty = False
        self._update_dirty_label()
        self.refresh_table()
        self.canvas.setFocus()
        split = dataset.image_split(image)
        self.hint.setText(
            f"当前：{image.name}（{split}）｜拖拽画框｜Q 下一张 / A 上一张 / D 删除 / Ctrl+S 保存"
        )

    def refresh_classes(self) -> None:
        classes = config.read_classes()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for index, name in enumerate(classes):
            self.class_combo.addItem(f"{index}. {name}", index)
        self.class_combo.blockSignals(False)
        self.canvas.set_class_names(classes, self.class_combo.currentIndex())
        self.ctx.settings["classes"] = classes

    def add_class(self) -> None:
        name, ok = QInputDialog.getText(self, "新类别", "类别名称（例如：face、person、目标A）：")
        name = (name or "").strip()
        if not ok or not name:
            return
        classes = config.read_classes()
        if name in classes:
            QMessageBox.information(self, "提示", f"类别“{name}”已存在。")
            return
        classes.append(name)
        config.write_classes(classes)
        self.refresh_classes()
        self.class_combo.setCurrentIndex(len(classes) - 1)
        self.stats_changed.emit()
        self.refresh_stats()

    def remove_class(self) -> None:
        index = self.class_combo.currentIndex()
        classes = config.read_classes()
        if index < 0 or index >= len(classes):
            return
        name = classes[index]
        reply = QMessageBox.question(
            self,
            "删除类别",
            f"确定删除类别“{name}”吗？\n"
            "注意：已标注数据中该类别以及其后类别的编号会整体前移，"
            "请确认现有标签仍与类别顺序一致（通常建议先删数据再改类别）。",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        classes.pop(index)
        config.write_classes(classes)
        self.refresh_classes()
        self.refresh_stats()

    # ------------------------------------------------------------ 标注动作
    def _on_class_changed(self, index: int) -> None:
        self.canvas.set_active_class(index)
        if self.canvas.selected_index() is not None:
            self.canvas.set_selected_class(index)
            self.refresh_table()

    def _on_boxes_changed(self) -> None:
        self.dirty = True
        self._update_dirty_label()
        if not self._table_timer.isActive():
            self._table_timer.start()

    def _update_dirty_label(self) -> None:
        self._dirty_indicator.setText("● 有未保存的修改（Ctrl+S 保存）" if self.dirty else "已保存")

    def refresh_table(self) -> None:
        boxes = self.canvas.boxes()
        classes = config.read_classes()
        iw, ih = self.canvas.image_size
        self.table.blockSignals(True)
        self.table.setRowCount(len(boxes))
        for row, (cls, cx, cy, w, h) in enumerate(boxes):
            name = classes[cls] if 0 <= cls < len(classes) else f"类别{cls}"
            x1 = (cx - w / 2) * iw
            y1 = (cy - h / 2) * ih
            x2 = (cx + w / 2) * iw
            y2 = (cy + h / 2) * ih
            values = [str(row + 1), name, f"({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})"]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.blockSignals(False)
        selected = self.canvas.selected_index()
        if selected is not None and 0 <= selected < self.table.rowCount():
            self.table.selectRow(selected)

    def _on_table_select(self) -> None:
        rows = {index.row() for index in self.table.selectedIndexes()}
        if rows:
            self.canvas.select_index(min(rows))

    def delete_selected(self) -> None:
        if not self.canvas.delete_selected():
            QMessageBox.information(self, "提示", "先用鼠标点选一个框，再删除。")

    def clear_boxes(self) -> None:
        if not self.canvas.has_image:
            return
        reply = QMessageBox.question(self, "确认", "清空当前图片的所有标注框？")
        if reply == QMessageBox.StandardButton.Yes:
            self.canvas.clear_boxes()
            self.save(silent=True)

    # ------------------------------------------------------------ 保存/导航
    def save(self, silent: bool = True) -> None:
        if self.current is None:
            return
        classes = config.read_classes()
        boxes = self.canvas.boxes()
        for cls, *_ in boxes:
            if cls >= len(classes):
                QMessageBox.warning(
                    self,
                    "类别缺失",
                    f"有框使用了类别号 {cls}，但类别只有 {len(classes)} 个。请先补类别名。",
                )
                return
        path = dataset.write_boxes(self.current, boxes)
        self.dirty = False
        self._update_dirty_label()
        self.refresh_list_row(self.current)
        self.stats_changed.emit()
        self.refresh_stats()
        if not silent:
            self.ctx.status(f"已保存标签：{path.name}（{len(boxes)} 个框）")

    def _save_if_dirty(self) -> None:
        if self.dirty and self.current is not None:
            self.save(silent=True)

    def refresh_list_row(self, image: Path) -> None:
        if image not in self.images:
            return
        row = self.images.index(image)
        item = self.list_widget.item(row)
        if item is None:
            return
        split = dataset.image_split(image)
        mark = "✅" if dataset.label_path_for(image).exists() else "⬜"
        item.setText(f"{mark} [{split}] {image.name}")

    def step(self, delta: int) -> None:
        if not self.images:
            return
        row = self.list_widget.currentRow()
        target = max(0, min(row + delta, len(self.images) - 1))
        if target == row:
            self.ctx.status("已经是第一张/最后一张了")
            return
        self._save_if_dirty()
        self.list_widget.setCurrentRow(target)

    # ------------------------------------------------------------ 数据集操作
    def split_dataset(self) -> None:
        self._save_if_dirty()
        ratio = float(self.split_spin.currentData())
        report = dataset.split_dataset(val_ratio=ratio, seed=0)
        self.ctx.settings["val_ratio"] = ratio
        self.ctx.save()
        self.reload()
        message = report.summary
        if report.errors:
            message += "\n\n部分文件移动失败：\n" + "\n".join(report.errors[:5])
        QMessageBox.information(self, "切分完成", message)

    def import_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片（可多选）",
            str(Path.home()),
            "图片 (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        )
        if not files:
            return
        self._save_if_dirty()
        self.ctx.begin_batch("导入图片", f"导入图片 ×{len(files)}")
        report = dataset.import_images([Path(f) for f in files])
        for path in report.added:
            self.ctx.record_added(path)
        self.ctx.flush_batch()
        self.reload()
        self.refresh_undo_hint()
        message = report.summary()
        if report.failed:
            shown = "\n".join(report.failed[:6])
            message += f"\n\n未导入的 {len(report.failed)} 个：\n{shown}"
            if len(report.failed) > 6:
                message += "\n…"
        message += "\n\n导入错了可以点「↩ 撤销上次导入」，或用菜单 文件 → 撤销最近一次导入/采集（Ctrl+Z）。"
        QMessageBox.information(self, "导入完成", message)

    def import_external_dataset(self) -> None:
        """外部导入数据集：识别格式 → 预览 → 导入（可撤销）。"""
        from .external_dialog import ExternalImportDialog

        self._save_if_dirty()
        dialog = ExternalImportDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.report is None:
            return
        report = dialog.report
        # 记进撤销历史，导入错了能一键回退
        self.ctx.begin_batch("外部导入数据集", f"外部导入数据集 ×{report.count}")
        for path in report.imported:
            self.ctx.record_added(path)
        self.ctx.flush_batch()

        self.current = None
        self.reload()
        self.refresh_undo_hint()

    def open_prelabel_dialog(self) -> None:
        """AI 预标注：用成品模型给未标注的图片批量打框。"""
        from .prelabel_dialog import PrelabelDialog

        self._save_if_dirty()
        dialog = PrelabelDialog(self.ctx, self)
        dialog.exec()
        # 预标注可能动了图片（整理进 train）或写了标签，刷新列表与统计
        self.current = None
        self.reload()
        self.refresh_stats()
        self.stats_changed.emit()

    def undo_last_import(self) -> None:
        """撤销最近一次导入/采集：把图片（和标签）移出数据集。"""
        batch = self.ctx.last_batch()
        if batch is None:
            QMessageBox.information(
                self, "没有可撤销的操作", "本次运行还没有导入或采集过图片。"
            )
            return
        reply = QMessageBox.question(
            self,
            "撤销上次导入",
            f"最近一次「{batch['label']}」加入了 {len(batch['paths'])} 张图片。\n\n"
            "将把它们以及对应的标签文件移出数据集（放进 Windows 回收站，可恢复）。\n"
            "是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._save_if_dirty()
        report = self.ctx.undo_last(recycle=True)
        self.current = None
        self.reload()
        self.refresh_undo_hint()
        if report is None:
            return
        text = report.summary()
        if report.failed:
            QMessageBox.warning(
                self,
                "部分文件未能移除",
                text + "\n\n失败：\n" + "\n".join(report.failed[:5]),
            )
        else:
            QMessageBox.information(self, "已撤销", text + "。")
        self.stats_changed.emit()

    def refresh_undo_hint(self) -> None:
        """刷新撤销按钮的提示文字（显示最近一批是什么）。"""
        batch = self.ctx.last_batch()
        if batch is None:
            self.undo_btn.setEnabled(False)
            self.undo_btn.setText("↩ 撤销上次导入")
            self.undo_btn.setToolTip("本次运行还没有导入或采集过图片")
        else:
            self.undo_btn.setEnabled(True)
            self.undo_btn.setText(f"↩ 撤销上次导入（{batch['label']}，{len(batch['paths'])} 张）")
            self.undo_btn.setToolTip("把这一批新增的图片和标签移出数据集（进回收站，可恢复）")

    def launch_anylabeling(self) -> None:
        """调用已安装的 X-AnyLabeling（在 my_dataset 里打开，标注结果即 YOLO 格式）。"""
        try:
            subprocess.Popen(
                [sys.executable, "-m", "anylabeling", str(config.TRAIN_IMAGES)],
                cwd=str(config.PROJECT_ROOT),
            )
            self.ctx.status(
                "已启动 X-AnyLabeling（外部窗口）。标注完成后请把 labels 放回 "
                "my_dataset/labels/train，再回到本页刷新。"
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "启动失败",
                f"无法启动 X-AnyLabeling：{exc}\n\n"
                f"可以手动在项目目录执行：\n{sys.executable} -m anylabeling",
            )

    def refresh_stats(self) -> None:
        stats = dataset.dataset_stats()
        self.stats_label.setText(stats.describe(config.read_classes()))
        self.ctx.set_dataset_summary(stats, config.read_classes())

    # ------------------------------------------------------------ 选择工具
    def _update_sel_count(self) -> None:
        """实时显示"已选 N / 共 M 张"，让用户清楚自己将要操作多少东西。"""
        total = len(self.images)
        picked = len(self.list_widget.selectedItems())
        if picked:
            self.sel_count_label.setText(f"已选 {picked} / 共 {total} 张")
            self.delete_selected_btn.setText(f"🗑 删除选中的 {picked} 张")
        else:
            self.sel_count_label.setText(f"共 {total} 张（未选择）")
            self.delete_selected_btn.setText("🗑 删除选中图片")

    def select_all_images(self) -> None:
        self._save_if_dirty()
        self.list_widget.selectAll()
        self._update_sel_count()

    def clear_selection(self) -> None:
        self.list_widget.clearSelection()
        self.list_widget.setCurrentItem(None)
        self._update_sel_count()

    def invert_selection(self) -> None:
        # 注意：QListWidgetItem 不可哈希，不能塞进 set，所以用行号判断
        selected_rows = {self.list_widget.row(it) for it in self.list_widget.selectedItems()}
        self.list_widget.blockSignals(True)
        try:
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item is not None:
                    item.setSelected(row not in selected_rows)
        finally:
            self.list_widget.blockSignals(False)
        self._update_sel_count()

    def select_by_state(self, state: str) -> None:
        """按状态批量选择：unlabelled（未标注）/ labelled（已标注）/ raw（待整理）。"""
        self._save_if_dirty()
        self.list_widget.blockSignals(True)
        matched = 0
        try:
            self.list_widget.clearSelection()
            for row, image in enumerate(self.images):
                labelled = dataset.label_path_for(image).exists()
                split = dataset.image_split(image)
                if state == "unlabelled":
                    hit = not labelled
                elif state == "labelled":
                    hit = labelled
                elif state == "raw":
                    hit = split == "raw"
                else:
                    hit = False
                if hit:
                    item = self.list_widget.item(row)
                    if item is not None:
                        item.setSelected(True)
                    matched += 1
        finally:
            self.list_widget.blockSignals(False)
        self._update_sel_count()
        if matched == 0:
            names = {"unlabelled": "未标注", "labelled": "已标注", "raw": "待整理"}
            QMessageBox.information(
                self, "没有匹配的图片",
                f"当前列表里没有「{names.get(state, state)}」的图片。",
            )

    def delete_selected_images(self) -> None:
        """删除左侧列表里选中的图片（可多选），连同它们的标签一起删除。

        这里必须用 selectedItems() 而不是 selectedIndexes()：QListWidget 打开后
        当前项会被视为“已选中”，用 selectedIndexes() 会让“什么都没选就点删除”
        误删第一张图（实测踩过）。
        """
        items = self.list_widget.selectedItems()
        picked: list[Path] = []
        for entry in items:
            row = self.list_widget.row(entry)
            if 0 <= row < len(self.images):
                path = self.images[row]
                if path not in picked:
                    picked.append(path)
        if not picked:
            QMessageBox.information(
                self,
                "没有选中图片",
                "请在左侧列表里点选图片；按住 Ctrl 或 Shift 可以多选，然后点这个按钮。",
            )
            return

        with_labels = sum(1 for p in picked if dataset.label_path_for(p).exists())
        detail = (
            f"将删除选中的 {len(picked)} 张图片"
            + (f"（其中 {with_labels} 张已有标注，标签会一并删除）" if with_labels else "")
        )
        reply = QMessageBox.question(
            self,
            "确认删除图片",
            detail
            + "\n\n"
            + "\n".join(f"  · {p.name}" for p in picked[:8])
            + ("\n  …" if len(picked) > 8 else "")
            + "\n\n文件会放进 Windows 回收站，可以恢复。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._save_if_dirty()
        report = dataset.remove_images(picked, recycle=True)
        self.current = None
        self.reload()
        self.refresh_undo_hint()
        self.stats_changed.emit()
        if report.failed:
            QMessageBox.warning(
                self,
                "部分未能删除",
                report.summary() + "\n\n失败：\n" + "\n".join(report.failed[:5]),
            )
        else:
            self.ctx.status(report.summary())

    def reset_module_data(self) -> None:
        """只重置“数据处理”涉及的图片与标签（整个数据集）。"""
        stats = dataset.dataset_stats()
        if stats.total_images == 0:
            QMessageBox.information(self, "没有可重置的内容", "数据集里还没有图片。")
            return
        reply = QMessageBox.question(
            self,
            "重置数据处理模块",
            f"将清空数据集里的图片与标签：\n"
            f"  训练 {stats.train_images} 张 / 验证 {stats.val_images} 张 / 待整理 {stats.raw_images} 张\n\n"
            "文件会放进 Windows 回收站，可以恢复。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._save_if_dirty()
        message = self.ctx.reset_module("data")
        self.current = None
        self.reload()
        self.stats_changed.emit()
        QMessageBox.information(self, "已重置", message)

    def apply_settings(self) -> None:
        """重置设置后刷新界面（类别、比例、列表、撤销按钮）。"""
        classes = config.read_classes()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for index, name in enumerate(classes):
            self.class_combo.addItem(f"{index}. {name}", index)
        self.class_combo.blockSignals(False)
        ratio = float(self.ctx.settings.get("val_ratio", 0.2))
        for index in range(self.split_spin.count()):
            if abs(float(self.split_spin.itemData(index)) - ratio) < 1e-6:
                self.split_spin.setCurrentIndex(index)
                break
        self.reload()

    def shutdown(self) -> None:
        self._table_timer.stop()
        self._save_if_dirty()
