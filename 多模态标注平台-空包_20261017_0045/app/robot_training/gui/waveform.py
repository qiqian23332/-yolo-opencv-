"""音频波形画布：显示波形、区间标注，并支持鼠标框选时间段。

只用 numpy + QPainter 自绘，不引入任何绘图库。
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QWheelEvent
from PyQt6.QtWidgets import QWidget


class WaveformCanvas(QWidget):
    """波形显示 + 区间交互。

    信号：
        seek_requested(float)      点击波形请求跳转到某个时间
        segment_created(float,float) 拖拽出一个新区间
        segment_clicked(str)       点中某个区间（传区间 id）
        segment_moved(str,float,float) 拖动区间的边界
    """

    seek_requested = pyqtSignal(float)
    segment_created = pyqtSignal(float, float)
    segment_clicked = pyqtSignal(str)
    segment_moved = pyqtSignal(str, float, float)

    HANDLE_PX = 6          # 边界拖拽的命中宽度

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.mins = None
        self.maxs = None
        self.duration = 0.0
        self.segments: list = []          # list[audio_annot.Segment]
        self.colors: dict[str, str] = {}  # 标签名 -> 颜色
        self.playhead = 0.0
        self.selected_id: str | None = None
        self.zoom = 1.0                   # 1.0 = 全览
        self.view_start = 0.0             # 视窗起点（秒）

        self._drag_mode: str | None = None   # 'new' | 'move-left' | 'move-right'
        self._drag_id: str | None = None
        self._drag_from = 0.0
        self._drag_to = 0.0

    # ------------------------------------------------------------ 数据
    def set_waveform(self, mins, maxs, duration: float) -> None:
        self.mins = mins
        self.maxs = maxs
        self.duration = max(0.0, float(duration))
        self.zoom = 1.0
        self.view_start = 0.0
        self.update()

    def set_segments(self, segments: list, colors: dict[str, str]) -> None:
        self.segments = list(segments)
        self.colors = dict(colors)
        self.update()

    def set_playhead(self, seconds: float) -> None:
        self.playhead = max(0.0, min(float(seconds), self.duration))
        self.update()

    def clear(self) -> None:
        self.mins = self.maxs = None
        self.duration = 0.0
        self.segments = []
        self.playhead = 0.0
        self.update()

    # ------------------------------------------------------------ 坐标换算
    def _view_span(self) -> float:
        return max(0.001, self.duration / max(1.0, self.zoom))

    def _time_to_x(self, seconds: float) -> float:
        span = self._view_span()
        return (seconds - self.view_start) / span * max(1, self.width())

    def _x_to_time(self, x: float) -> float:
        span = self._view_span()
        t = self.view_start + (x / max(1, self.width())) * span
        return max(0.0, min(t, self.duration))

    # ------------------------------------------------------------ 交互
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.mins is None or self.duration <= 0:
            return
        x = event.position().x()
        y = event.position().y()
        t = self._x_to_time(x)
        if y < self.height() * 0.42:
            # 上半部分：音频轨道 —— 点中已有区间则选中/拖动，否则开始框选新区间
            hit = self._hit_segment(t, x)
            if hit is not None:
                seg, edge = hit
                self.selected_id = seg.id
                self.segment_clicked.emit(seg.id)
                if edge == "left":
                    self._drag_mode = "move-left"
                elif edge == "right":
                    self._drag_mode = "move-right"
                else:
                    self._drag_mode = None
                    self.seek_requested.emit(t)
                self._drag_id = seg.id
                self.update()
                return
            self._drag_mode = "new"
            self._drag_from = self._drag_to = t
            self.update()
            return
        # 下半部分：点击跳转
        self.seek_requested.emit(t)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_mode is None:
            # 悬停时把光标变成左右箭头，提示可以拖边界
            if self.mins is not None:
                hit = self._hit_segment(self._x_to_time(event.position().x()),
                                        event.position().x())
                if hit is not None and hit[1] in ("left", "right"):
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                else:
                    self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        t = self._x_to_time(event.position().x())
        if self._drag_mode == "new":
            self._drag_to = t
        elif self._drag_mode in ("move-left", "move-right"):
            self._drag_to = t
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        mode = self._drag_mode
        self._drag_mode = None
        if mode == "new":
            a, b = sorted((self._drag_from, self._drag_to))
            if b - a >= 0.01:
                self.segment_created.emit(a, b)
        elif mode in ("move-left", "move-right"):
            seg = next((s for s in self.segments if s.id == self._drag_id), None)
            if seg is not None:
                t = max(0.0, min(self._drag_to, self.duration))
                if mode == "move-left":
                    new_start, new_end = min(t, seg.end - 0.01), seg.end
                else:
                    new_start, new_end = seg.start, max(t, seg.start + 0.01)
                self.segment_moved.emit(seg.id, new_start, new_end)
        self._drag_id = None
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """滚轮缩放（以鼠标位置为中心）。"""
        if self.mins is None or self.duration <= 0:
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        anchor = self._x_to_time(event.position().x())
        old_zoom = self.zoom
        self.zoom = max(1.0, min(200.0, self.zoom * factor))
        # 保持鼠标下的时间点不动
        span = self._view_span()
        ratio = (event.position().x() / max(1, self.width()))
        self.view_start = max(0.0, min(anchor - ratio * span, max(0.0, self.duration - span)))
        if abs(self.zoom - old_zoom) > 1e-9:
            self.update()

    def _hit_segment(self, t: float, x: float):
        """返回 (segment, edge)；edge 为 'left' / 'right' / None。"""
        for seg in self.segments:
            if seg.start <= t <= seg.end:
                left_x = self._time_to_x(seg.start)
                right_x = self._time_to_x(seg.end)
                if abs(x - left_x) <= self.HANDLE_PX:
                    return seg, "left"
                if abs(x - right_x) <= self.HANDLE_PX:
                    return seg, "right"
                return seg, None
        return None

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#0d1117"))

        track_top = 0
        track_h = int(h * 0.42)
        mid = track_top + track_h / 2

        if self.mins is None or self.maxs is None or len(self.mins) == 0:
            painter.setPen(QColor("#8b949e"))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter,
                             "还没有音频：点“导入音频”加入 wav 文件")
            return

        # --- 区间底色
        for seg in self.segments:
            x1 = self._time_to_x(seg.start)
            x2 = self._time_to_x(seg.end)
            if x2 < 0 or x1 > w:
                continue
            color = QColor(self.colors.get(seg.label, "#1f6feb"))
            color.setAlpha(70 if seg.id != self.selected_id else 110)
            painter.fillRect(QRectF(x1, track_top, max(1.0, x2 - x1), track_h), color)
            painter.setPen(QPen(QColor(self.colors.get(seg.label, "#1f6feb")), 2))
            painter.drawRect(QRectF(x1, track_top, max(1.0, x2 - x1), track_h))
            if x2 - x1 > 30:
                painter.setPen(QColor("#e6edf3"))
                painter.setFont(QFont("Microsoft YaHei UI", 8))
                painter.drawText(QPointF(x1 + 4, track_top + 12), seg.label)
            # 拖拽手柄
            if seg.id == self.selected_id:
                painter.setPen(QPen(QColor("#e6edf3"), 2))
                painter.drawLine(QPointF(x1, track_top), QPointF(x1, track_top + track_h))
                painter.drawLine(QPointF(x2, track_top), QPointF(x2, track_top + track_h))

        # --- 正在框选的临时区间
        if self._drag_mode == "new":
            a, b = sorted((self._drag_from, self._drag_to))
            x1, x2 = self._time_to_x(a), self._time_to_x(b)
            painter.fillRect(QRectF(x1, track_top, max(1.0, x2 - x1), track_h),
                             QColor(255, 255, 255, 40))

        # --- 波形
        painter.setPen(QPen(QColor("#2ea043"), 1))
        n = len(self.mins)
        span = self._view_span()
        for px in range(w):
            t = self._view_start_time() + (px / max(1, w)) * span
            idx = int(t / max(1e-9, self.duration) * n)
            if idx < 0 or idx >= n:
                continue
            lo = float(self.mins[idx]) * (track_h / 2 - 2)
            hi = float(self.maxs[idx]) * (track_h / 2 - 2)
            painter.drawLine(QPointF(px, mid - hi), QPointF(px, mid - lo))

        # --- 中线
        painter.setPen(QPen(QColor("#30363d"), 1))
        painter.drawLine(QPointF(0, mid), QPointF(w, mid))

        # --- 播放头
        x = self._time_to_x(self.playhead)
        if 0 <= x <= w:
            painter.setPen(QPen(QColor("#f85149"), 2))
            painter.drawLine(QPointF(x, 0), QPointF(x, h))

        # --- 时间刻度
        painter.setPen(QColor("#8b949e"))
        painter.setFont(QFont("Consolas", 8))
        span = self._view_span()
        step = self._nice_step(span)
        t = self._view_start_time()
        first = int(t / step) * step
        while first <= t + span:
            if first >= t:
                px = self._time_to_x(first)
                painter.drawLine(QPointF(px, track_h), QPointF(px, track_h + 5))
                painter.drawText(QPointF(px + 3, track_h + 16), self._fmt(first))
            first += step

        # --- 视窗信息
        painter.setPen(QColor("#8b949e"))
        painter.drawText(QPointF(6, h - 6),
                         f"视窗 {self._fmt(self._view_start_time())} ~ "
                         f"{self._fmt(self._view_start_time() + span)}　"
                         f"缩放 ×{self.zoom:.1f}（滚轮缩放，下半区点击跳转）")

    def _view_start_time(self) -> float:
        return self.view_start

    @staticmethod
    def _fmt(seconds: float) -> str:
        seconds = max(0.0, seconds)
        m, s = divmod(seconds, 60)
        return f"{int(m):d}:{s:05.2f}"

    @staticmethod
    def _nice_step(span: float) -> float:
        for candidate in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300):
            if span / candidate <= 12:
                return candidate
        return span / 6
