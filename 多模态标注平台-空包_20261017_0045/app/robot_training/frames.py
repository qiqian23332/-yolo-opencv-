"""帧源：摄像头采集 / 屏幕采集 / 视频文件。GUI 与推理都通过这里的统一接口取帧。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def enable_dpi_awareness() -> None:
    """Windows 高 DPI 适配，保证屏幕坐标与物理像素 1:1（需在创建窗口前调用）。"""
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _open_capture(index: int):
    """打开摄像头：优先 DSHOW（延迟更低），不可用时回退默认后端（新版 OpenCV 已弃用 DSHOW 按索引打开）。"""
    import cv2

    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        try:
            cap = cv2.VideoCapture(index, backend)
        except Exception:
            continue
        if cap.isOpened():
            return cap
        cap.release()
    return None


def list_cameras(max_index: int = 6) -> list[tuple[int, str]]:
    """探测可用摄像头索引。"""
    found: list[tuple[int, str]] = []
    for index in range(max_index):
        cap = _open_capture(index)
        if cap is None:
            continue
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append((index, f"摄像头 {index} · {w}×{h}"))
        finally:
            cap.release()
    return found


class CameraSource:
    """摄像头帧源。"""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.index = index
        self.cap = _open_capture(index)
        if self.cap is None:
            raise RuntimeError(
                f"打不开摄像头（索引 {index}）：请换一个索引，"
                "或检查 Windows 隐私设置里是否允许桌面应用使用相机。"
            )
        self.cap.set(3, width)   # CAP_PROP_FRAME_WIDTH
        self.cap.set(4, height)  # CAP_PROP_FRAME_HEIGHT

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


class ScreenSource:
    """屏幕区域帧源（mss 抓屏）。region 为比例 (left, top, width, height)。"""

    def __init__(
        self,
        region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        monitor: int = 1,
    ) -> None:
        from mss import mss

        self._sct = mss()
        self.region = region
        self.monitor = monitor
        self._refresh()

    def _refresh(self) -> None:
        monitors = self._sct.monitors
        index = self.monitor if 0 <= self.monitor < len(monitors) else 1
        self._base = monitors[index]
        left, top, width, height = self.region
        self.rect = {
            "left": int(self._base["left"] + self._base["width"] * left),
            "top": int(self._base["top"] + self._base["height"] * top),
            "width": max(1, int(self._base["width"] * width)),
            "height": max(1, int(self._base["height"] * height)),
        }

    def set_region(self, region: tuple[float, float, float, float]) -> None:
        self.region = region
        self._refresh()

    @property
    def size(self) -> tuple[int, int]:
        return self.rect["width"], self.rect["height"]

    @property
    def screen_size(self) -> tuple[int, int]:
        return self._base["width"], self._base["height"]

    def read(self):
        import cv2

        try:
            shot = self._sct.grab(self.rect)
        except Exception:
            return None
        return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)

    def release(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


class VideoFileSource:
    """视频/单张图片帧源（单图模式只返回一帧）。"""

    def __init__(self, path: str | Path, image_mode: bool = False) -> None:
        import cv2

        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"打不开视频/图片文件：{self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.image_mode = bool(image_mode)
        self._single_read = False

    def read(self):
        if self.image_mode:
            if self._single_read:
                return None
            self._single_read = True
        ok, frame = self.cap.read()
        if not ok:
            return None
        if not self.image_mode:
            time.sleep(1.0 / max(self.fps, 1.0))
        return frame

    def release(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def open_source(kind: str, **kwargs):
    """按类型创建帧源：camera / screen / video。"""
    if kind == "camera":
        return CameraSource(
            index=int(kwargs.get("index", 0)),
            width=int(kwargs.get("width", 1280)),
            height=int(kwargs.get("height", 720)),
        )
    if kind == "screen":
        return ScreenSource(region=kwargs.get("region", (0.0, 0.0, 1.0, 1.0)))
    if kind == "video":
        return VideoFileSource(kwargs["path"], image_mode=bool(kwargs.get("image_mode", False)))
    raise ValueError(f"未知帧源类型：{kind}")
