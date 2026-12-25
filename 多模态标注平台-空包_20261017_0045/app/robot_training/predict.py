"""YOLO 推理：后台线程 + 帧源，供“模型测试”和实时预览使用。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from PyQt6.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from . import frames


@dataclass
class Detection:
    cls_id: int
    name: str
    conf: float
    xyxy: tuple[float, float, float, float]

    @property
    def box_text(self) -> str:
        x1, y1, x2, y2 = self.xyxy
        return f"({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})"


@dataclass
class FrameResult:
    annotated: object | None = None      # 画好框的图（numpy BGR）
    raw: object | None = None            # 原图
    detections: list[Detection] = field(default_factory=list)
    infer_ms: float = 0.0
    source_fps: float = 0.0


class InferThread(QThread):
    """持续从帧源取帧并推理，结果通过信号回到界面线程。"""

    result_ready = pyqtSignal(object)        # FrameResult
    status = pyqtSignal(str)
    failed = pyqtSignal(str)
    finished_clean = pyqtSignal()
    saved_requested = pyqtSignal(object)     # 需要保存的图像（numpy BGR）

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mutex = QMutex()
        self.model_reloaded = False
        self._running = False
        self._save_request = False
        self._model_path: Path | None = None
        self._source_kind = "camera"
        self._source_opts: dict = {}
        self._conf = 0.25
        self._iou = 0.45
        self._imgsz = 640
        self._max_fps = 60.0
        self.reload_model = False

    # ------------------------------------------------------------ 配置
    def configure(
        self,
        *,
        model_path: Path | None,
        source_kind: str,
        source_opts: dict,
        conf: float,
        iou: float,
        imgsz: int = 640,
        max_fps: float = 60.0,
    ) -> None:
        self._model_path = Path(model_path) if model_path else None
        self._source_kind = source_kind
        self._source_opts = dict(source_opts)
        self._conf = float(conf)
        self._iou = float(iou)
        self._imgsz = int(imgsz)
        self._max_fps = float(max_fps)
        self.reload_model = True

    def request_save(self) -> None:
        self._save_request = True

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------ 主循环
    def run(self) -> None:  # noqa: C901 - 线程主循环，逻辑线性直白
        self._running = True
        model = None
        source = None
        try:
            if self._model_path is not None and not Path(self._model_path).exists():
                self.failed.emit(f"模型文件不存在：{self._model_path}")
                return
            if self._model_path is None:
                self.failed.emit("还没有可用模型：请先训练，或在“选择模型”里指定一个 .pt 文件。")
                return

            self.status.emit(f"加载模型 {Path(self._model_path).name} …")
            from ultralytics import YOLO

            from . import models as models_mod

            model = YOLO(str(self._model_path))
            models_mod.remember_model(model)   # 供“释放缓存”时卸载
            self.model_reloaded = True

            self.status.emit("打开视频源 …")
            source = frames.open_source(self._source_kind, **self._source_opts)
            self.status.emit("推理中")

            last = 0.0
            while self._running:
                loop_start = time.time()
                frame = source.read()
                if frame is None:
                    if self._source_kind == "video":
                        self.status.emit("视频播放结束")
                        break
                    time.sleep(0.05)
                    continue

                begin = time.time()
                results = model.predict(
                    frame, conf=self._conf, iou=self._iou, imgsz=self._imgsz, verbose=False
                )
                infer_ms = (time.time() - begin) * 1000.0
                result = results[0]

                detections: list[Detection] = []
                names = getattr(result, "names", None) or getattr(model, "names", {}) or {}
                for box in getattr(result, "boxes", []) or []:
                    try:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    except Exception:
                        continue
                    detections.append(
                        Detection(
                            cls_id=cls_id,
                            name=str(names.get(cls_id, cls_id)),
                            conf=conf,
                            xyxy=(x1, y1, x2, y2),
                        )
                    )

                try:
                    annotated = result.plot()
                except Exception:
                    annotated = frame

                now = time.time()
                fps = 1.0 / max(now - last, 1e-6) if last else 0.0
                last = now
                self.result_ready.emit(
                    FrameResult(
                        annotated=annotated,
                        raw=frame,
                        detections=detections,
                        infer_ms=infer_ms,
                        source_fps=fps,
                    )
                )

                with QMutexLocker(self._mutex):
                    pending_save = self._save_request
                    self._save_request = False
                if pending_save:
                    self.saved_requested.emit(annotated)
                    self.status.emit("已保存当前帧到 captures/")

                if self._max_fps > 0:
                    elapsed = time.time() - loop_start
                    sleep = 1.0 / self._max_fps - elapsed
                    if sleep > 0:
                        time.sleep(sleep)
        except Exception as exc:  # 线程内任何异常都要回报给界面
            import traceback

            self.failed.emit(f"{exc}\n{traceback.format_exc()}")
        finally:
            if source is not None:
                source.release()
            self._running = False
            self.finished_clean.emit()
