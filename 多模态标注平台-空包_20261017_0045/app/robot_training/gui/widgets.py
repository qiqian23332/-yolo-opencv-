"""通用 Qt 小组件：图像显示、屏幕区域选择。"""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import config


def numpy_to_qimage(frame) -> QImage:
    """numpy BGR -> QImage（拷贝数据，避免底层缓冲被回收）。"""
    if frame is None:
        return QImage()
    array = np.ascontiguousarray(frame)
    if array.ndim == 2:
        height, width = array.shape
        return QImage(array.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
    height, width, channels = array.shape
    if channels == 4:
        return QImage(
            array.data, width, height, width * 4, QImage.Format.Format_BGRA8888
        ).copy()
    return QImage(array.data, width, height, width * 3, QImage.Format.Format_BGR888).copy()


class ImageView(QLabel):
    """等比缩放显示图像，额外支持在图上叠加提示文字。"""

    def __init__(self, min_size: tuple[int, int] = (640, 400), parent=None) -> None:
        super().__init__(parent)
        self._image = QImage()
        self._pixmap = QPixmap()
        self.setText("暂无画面")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(*min_size)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background:#14161a; color:#8b949e; border:1px solid #30363d; border-radius:6px;"
        )

    def set_frame(self, frame) -> None:
        self.set_image(numpy_to_qimage(frame))

    def set_image(self, image: QImage) -> None:
        self._image = image
        self._pixmap = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        self._refresh()

    def clear(self, text: str = "暂无画面") -> None:
        self._image = QImage()
        self._pixmap = QPixmap()
        self.setText(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap.isNull():
            return
        self.setText("")
        self.setPixmap(
            self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().paintEvent(event)
        if not self.text():
            return
        painter = QPainter(self)
        painter.setPen(Qt.GlobalColor.gray)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class RegionPicker(QWidget):
    """屏幕识别范围选择（比例值，自动适配任意分辨率）。"""

    changed = pyqtSignal(tuple)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.combo = QComboBox()
        for name, ratio in config.region_presets().items():
            self.combo.addItem(name, ratio)
        self.label = QLabel()
        self.combo.currentIndexChanged.connect(self._emit)
        self._emit()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("识别范围："))
        layout.addWidget(self.combo)
        layout.addWidget(self.label)
        layout.addStretch(1)

    def _emit(self) -> None:
        ratio = self.region()
        self.label.setText(
            "比例 左{:.3f} 上{:.3f} 宽{:.3f} 高{:.3f}".format(*ratio)
        )
        self.changed.emit(ratio)

    def region(self) -> tuple[float, float, float, float]:
        value = self.combo.currentData()
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return tuple(float(v) for v in value)  # type: ignore[return-value]
        return (0.0, 0.0, 1.0, 1.0)

    def set_region(self, ratio) -> None:
        for index in range(self.combo.count()):
            data = self.combo.itemData(index)
            if data and tuple(round(float(v), 4) for v in data) == tuple(
                round(float(v), 4) for v in ratio
            ):
                self.combo.setCurrentIndex(index)
                return


class Panel(QWidget):
    """带标题的分组面板，统一各功能页的视觉风格。"""

    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(parent)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(10, 10, 10, 10)
        self.body.setSpacing(8)
        if title:
            heading = QLabel(title)
            heading.setStyleSheet("font-weight:600; color:#e6edf3; font-size:14px;")
            self.body.addWidget(heading)

    def add(self, widget) -> None:
        self.body.addWidget(widget)

    def add_layout(self, layout) -> None:
        self.body.addLayout(layout)


def primary_button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setMinimumHeight(34)
    button.setStyleSheet(
        "QPushButton{background:#238636;color:white;border:none;border-radius:6px;padding:6px 14px;}"
        "QPushButton:hover{background:#2ea043;}"
        "QPushButton:disabled{background:#30363d;color:#8b949e;}"
    )
    return button


def danger_button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setMinimumHeight(34)
    button.setStyleSheet(
        "QPushButton{background:#8b2c2c;color:white;border:none;border-radius:6px;padding:6px 14px;}"
        "QPushButton:hover{background:#a33434;}"
        "QPushButton:disabled{background:#30363d;color:#8b949e;}"
    )
    return button
