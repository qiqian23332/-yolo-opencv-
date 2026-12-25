"""程序入口：主窗口 + 主菜单（数据采集 / 数据处理 / 模型训练 / 模型测试 / 选择模型）。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from . import config, data_manager, dataset, models

APP_TITLE = "多模态数据标注与训练平台"
VERSION = "1.0"

STYLE = """
QWidget { background:#0d1117; color:#c9d1d9; font-size:13px; }
QLabel { background:transparent; }
QGroupBox {
    border:1px solid #30363d; border-radius:8px; margin-top:14px; padding-top:10px;
    background:#111722;
}
QGroupBox::title {
    subcontrol-origin: margin; left:12px; padding:0 6px; color:#e6edf3; font-weight:600;
}
QPushButton {
    background:#21262d; color:#c9d1d9; border:1px solid #30363d;
    border-radius:6px; padding:6px 12px;
}
QPushButton:hover { background:#30363d; }
QPushButton:disabled { color:#6e7681; background:#161b22; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTableWidget, QListWidget {
    background:#0b0f14; color:#c9d1d9; border:1px solid #30363d; border-radius:6px;
    padding:3px 6px; selection-background-color:#1f6feb;
}
QTableWidget::item:selected, QListWidget::item:selected { background:#1f6feb; color:white; }
QHeaderView::section {
    background:#161b22; color:#8b949e; border:none; border-right:1px solid #30363d;
    border-bottom:1px solid #30363d; padding:4px 6px;
}
QProgressBar {
    border:1px solid #30363d; border-radius:6px; text-align:center; background:#0b0f14;
    height:22px;
}
QProgressBar::chunk { background:#238636; border-radius:5px; }
QScrollArea { border:none; }
QSplitter::handle { background:#30363d; }
"""


class AppContext:
    """在各功能页之间共享的状态与便捷方法。"""

    def __init__(self) -> None:
        self.settings = config.load_settings()
        config.ensure_dirs()
        self.pages: dict[str, QWidget] = {}
        self.window: MainWindow | None = None
        self.last_frame = None
        self._dataset_summary = ""
        # “导入/采集”历史，用于撤销；只在本次运行内有效（重启即清空）
        self.history: list[dict] = []
        self._batch: dict | None = None
        self.max_history = 20

    # ------------------------------------------------------ 导入历史（撤销）
    def begin_batch(self, action: str, label: str) -> None:
        """开始记录一批新增图片（导入图片 / 采集保存）。"""
        self.flush_batch()
        self._batch = {"action": action, "label": label, "paths": []}

    def record_added(self, path: Path) -> None:
        if self._batch is not None:
            self._batch["paths"].append(Path(path))

    def flush_batch(self) -> None:
        """收尾当前批次：有内容才记进历史，并登记来源（重启后仍能区分引入/原有）。"""
        batch = self._batch
        self._batch = None
        if not batch or not batch["paths"]:
            return
        batch["time"] = time.time()
        self.history.append(batch)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]
        try:
            data_manager.record_arrivals(
                batch["paths"], str(batch["label"]), data_manager.ORIGIN_IMPORTED
            )
        except Exception:
            pass

    def record_trained(self, paths: list[Path], source: str) -> None:
        """登记训练/推理产生的文件（模型、训练输出目录）。"""
        try:
            data_manager.record_arrivals(paths, source, data_manager.ORIGIN_TRAINED)
        except Exception:
            pass

    def last_batch(self) -> dict | None:
        return self.history[-1] if self.history else None

    def undo_last(self, *, recycle: bool = True) -> dataset.RemoveReport | None:
        """撤销最近一批导入/采集：把图片（和标签）移出数据集。"""
        self.flush_batch()
        batch = self.last_batch()
        if batch is None:
            return None
        report = dataset.remove_images(batch["paths"], recycle=recycle)
        self.history.pop()
        return report

    def release_cache(self, *, unload_models: bool = True) -> dict[str, object]:
        """尽量把程序占用的内存/显存还给系统（笔记本降负载、长期运行后变卡时用）。

        做四件事：
          1. 让各页面先停掉正在跑的任务（推理/预览/训练），否则释放不掉；
          2. 卸载已加载的模型（ultralytics/torch 的模型对象占内存与显存最多）；
          3. 清空 torch / CUDA 的缓存分配器（torch.cuda.empty_cache()）；
          4. 触发 Python 垃圾回收，并统计各目录占用作为参考。
        """
        import gc

        from . import models as models_mod

        info: dict[str, object] = {"stopped": [], "before": {}, "after": {}}

        def rss_mb() -> float:
            # 优先用 psutil（打包环境里也有），拿不到就退回 Windows API
            try:
                import psutil

                return psutil.Process().memory_info().rss / 1024 / 1024
            except Exception:
                pass
            try:
                import ctypes
                import ctypes.wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.wintypes.DWORD),
                        ("PageFaultCount", ctypes.wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    return counters.WorkingSetSize / 1024 / 1024
            except Exception:
                pass
            return 0.0

        info["before"] = {"rss_mb": round(rss_mb(), 1)}

        # 1) 先停下正在跑的任务
        for key, page in self.pages.items():
            for name in ("stop", "stop_training"):
                handler = getattr(page, name, None)
                if callable(handler):
                    try:
                        handler()
                        info["stopped"].append(f"{key}.{name}")  # type: ignore[union-attr]
                    except Exception:
                        pass

        # 2) 卸载模型
        unloaded = 0
        if unload_models:
            unloaded = models_mod.unload_models()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
        info["models_unloaded"] = unloaded

        # 3) 垃圾回收
        collected = gc.collect()
        info["gc_collected"] = collected

        # 4) 目录占用（给用户一个“为什么程序占地方”的直观数字）
        try:
            from . import data_manager

            inventory = data_manager.inventory()
            info["disk_mb"] = round(
                sum(item.size_bytes for group in inventory for item in group.items) / 1024 / 1024,
                1,
            )
        except Exception:
            info["disk_mb"] = 0.0

        info["after"] = {"rss_mb": round(rss_mb(), 1)}
        return info

    def reset_module(self, module: str) -> str:
        """重置/清空某一个功能模块自己引入或产生的数据。

        各模块页面上的「重置本模块」按钮都走这里，保证行为一致：
          data     数据采集+数据处理：图片、标签、待整理
          runs     模型训练：训练输出目录
          models   选择模型：已归档模型
          captures 模型测试：保存的截图
        """
        import shutil

        actions: list[str] = []

        if module == "data":
            counts = self.reset_dataset()
            moved = sum(counts.values())
            actions.append(f"已清空数据集（{moved} 个文件进回收站）")
        elif module == "runs":
            actions.append(f"已清空 {self.reset_runs()} 个训练输出目录")
        elif module == "models":
            count = self.reset_models()
            self.settings["model"] = ""
            self.save()
            actions.append(f"已删除 {count} 个已归档模型，并清空当前模型设置")
        elif module == "captures":
            removed = 0
            if config.CAPTURES_DIR.exists():
                files = [p for p in config.CAPTURES_DIR.iterdir() if p.is_file()]
                moved = dataset.send_to_recycle_bin(files) if files else 0
                if files and not moved:
                    for path in files:
                        try:
                            path.unlink()
                        except OSError:
                            pass
                removed = len(files)
            actions.append(f"已清空 {removed} 个测试截图")
        else:
            raise ValueError(f"未知模块：{module}")

        # 让相关页面刷新
        for page in self.pages.values():
            for name in ("reload", "refresh_stats", "refresh_current_label", "refresh_models"):
                handler = getattr(page, name, None)
                if callable(handler):
                    try:
                        handler()
                    except Exception:
                        pass
        self.refresh_models()
        self.set_dataset_summary(dataset.dataset_stats(), config.read_classes())
        return "；".join(actions)

    # ------------------------------------------------------ 页面跳转
    def goto(self, key: str) -> None:
        if self.window is not None:
            self.window.show_page(key)

    def home_button(self, text: str = "返回主菜单") -> QPushButton:
        button = QPushButton(f"⌂ {text}")
        button.clicked.connect(lambda: self.goto("home"))
        return button

    def status(self, message: str) -> None:
        if self.window is not None:
            self.window.statusBar().showMessage(message, 8000)

    def save(self) -> None:
        config.save_settings(self.settings)

    def set_model(self, path: Path) -> None:
        self.settings["model"] = str(path)
        self.save()
        self.refresh_models(select=str(path))
        self.status(f"当前模型：{Path(path).name}")

    def refresh_models(self, select: str | None = None) -> None:
        page = self.pages.get("test")
        if page is not None:
            page.refresh_models(select)  # type: ignore[attr-defined]
        models_page = self.pages.get("models")
        if models_page is not None:
            models_page.refresh_current_label()  # type: ignore[attr-defined]
        self.refresh_status_bar()

    def set_dataset_summary(self, stats, classes: list[str]) -> None:
        self._dataset_summary = stats.describe(classes)
        self.refresh_status_bar()

    # ------------------------------------------------------ 重置
    def reset_settings(self, groups: set[str]) -> None:
        """把选定分组的设置恢复为默认值，并刷新各个页面。

        groups 取值："train"（训练参数）、"model"（当前模型）、
        "detect"（置信度/尺寸/采集设备）、"all"（以上全部）。
        """
        defaults = config.DEFAULT_SETTINGS
        if "all" in groups:
            groups = {"train", "model", "detect"}
        if "train" in groups:
            self.settings["train"] = json.loads(json.dumps(defaults["train"]))
            # 默认基础权重跟随当前实际存在的 yolo11n.pt
            bundled = config.bundled_pretrained()
            if bundled is not None:
                self.settings["train"]["base_model"] = str(bundled)
        if "model" in groups:
            self.settings["model"] = ""
        if "detect" in groups:
            for key in (
                "conf", "iou", "imgsz", "camera_index", "camera_width",
                "camera_height", "screen_region", "capture_interval",
                "capture_mode", "val_ratio",
            ):
                if key in defaults:
                    self.settings[key] = json.loads(json.dumps(defaults[key]))
        self.save()
        self._refresh_pages_after_reset()

    def _refresh_pages_after_reset(self) -> None:
        for key, page in self.pages.items():
            handler = getattr(page, "apply_settings", None)
            if callable(handler):
                try:
                    handler()
                except Exception:
                    pass
        self.refresh_models()
        # 数据集摘要重新统计（类别可能已重置）
        stats = dataset.dataset_stats()
        self.set_dataset_summary(stats, config.read_classes())

    def reset_dataset(self) -> dict[str, int]:
        """清空数据集（图片、标签、待整理），送回收站以便恢复。"""
        config.ensure_dirs()
        counts: dict[str, int] = {}
        for name, folder in (
            ("train_images", config.TRAIN_IMAGES),
            ("val_images", config.VAL_IMAGES),
            ("raw_images", config.RAW_IMAGES),
            ("train_labels", config.TRAIN_LABELS),
            ("val_labels", config.VAL_LABELS),
        ):
            files = [p for p in folder.glob("*") if p.is_file()] if folder.exists() else []
            moved = dataset.send_to_recycle_bin(files) if files else 0
            if files and not moved:  # 回收站不可用则硬删
                for path in files:
                    try:
                        path.unlink()
                    except OSError:
                        pass
            counts[name] = len(files)
        for cache in (config.LABELS_DIR / "train.cache", config.LABELS_DIR / "val.cache"):
            cache.unlink(missing_ok=True)
        self.history.clear()
        self._batch = None
        return counts

    def reset_runs(self) -> int:
        """清空训练输出目录 runs/detect。"""
        import shutil

        detect = config.RUNS_DIR / "detect"
        if not detect.exists():
            return 0
        count = len([p for p in detect.iterdir() if p.is_dir()])
        shutil.rmtree(detect, ignore_errors=True)
        return count

    def reset_models(self) -> int:
        """清空 models 目录里已归档的模型。"""
        if not config.MODELS_DIR.exists():
            return 0
        count = 0
        for path in config.MODELS_DIR.glob("*.pt"):
            try:
                path.unlink()
                count += 1
            except OSError:
                pass
        return count

    def refresh_status_bar(self) -> None:
        if self.window is None:
            return
        model_path = models.resolve_selected(self.settings)
        model_text = model_path.name if model_path else "未选择模型"
        if not self._dataset_summary:
            stats = dataset.dataset_stats()
            self._dataset_summary = stats.describe(config.read_classes())
        self.window.model_label.setText(f"🧠 模型：{model_text}")
        self.window.data_label.setText(f"📊 {self._dataset_summary}")


class HomePage(QWidget):
    """主菜单：五个功能入口。"""

    TILES = [
        ("数据采集", "相机采集 / 图片导入 / 屏幕截图\n采集训练用图片", "capture", "#1f6feb"),
        (
            "数据处理",
            "三类标注同一层级：\n"
            "图像（画框 + AI 预标注）\n"
            "文本（分类 / NER / 关系）\n"
            "音频（波形区间 / 转写）",
            "label",
            "#8957e5",
        ),
        ("模型训练", "YOLO 训练、进度与日志\n自动归档 best.pt", "train", "#238636"),
        ("模型测试", "相机测试 / 屏幕测试\n实时推理与结果保存", "test", "#bb8009"),
        ("选择模型", "查看训练出的模型\n自由切换当前模型", "models", "#a3342c"),
        ("数据管理", "看清哪些是引入的、哪些是\n程序产生的，自行选择删除", "data", "#0d7490"),
    ]

    def __init__(self, ctx: AppContext, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        title = QLabel(APP_TITLE)
        title.setStyleSheet("font-size:30px; font-weight:700; color:#e6edf3;")
        subtitle = QLabel(
            "一个程序完成 采集 → 标注 → 训练 → 测试 全流程　"
            f"v{VERSION}　项目目录：{config.PROJECT_ROOT}"
        )
        subtitle.setStyleSheet("color:#8b949e;")

        grid = QGridLayout()
        grid.setSpacing(16)
        for index, (name, desc, key, color) in enumerate(self.TILES):
            grid.addWidget(self._tile(name, desc, key, color), index // 3, index % 3)

        tips = QLabel(
            "使用顺序建议：\n"
            "1) 数据采集 →“相机采集”，对着目标按“保存当前帧”（或开自动连拍）几十张；也可以“图片导入”现成图片。\n"
            "2) 数据处理 → 先加类别名，再拖拽画框，Ctrl+S 保存；全部标完后点“按比例切分 train/val”。\n"
            "3) 模型训练 → 检查数据集通过后点“开始训练”，等进度条跑完（CPU 训练请把 epochs 调小些）。\n"
            "4) 模型测试 → 选“相机测试”或“屏幕测试”，实时查看检测效果，可用“保存标注结果”留证。\n"
            "5) 选择模型 → 训练好的模型都在这里，可自由切换、导入、删除。"
        )
        tips.setWordWrap(True)
        tips.setStyleSheet(
            "color:#8b949e; background:#111722; border:1px solid #30363d;"
            "border-radius:8px; padding:12px;"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 30, 36, 24)
        layout.setSpacing(14)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addLayout(grid)
        layout.addWidget(tips)
        layout.addStretch(1)

    def _tile(self, name: str, desc: str, key: str, color: str) -> QPushButton:
        button = QPushButton()
        button.setMinimumHeight(132)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet(
            "QPushButton{"
            f"background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {color},stop:1 #0d1117);"
            "border:1px solid #30363d; border-radius:12px; padding:16px; text-align:left;"
            "font-size:17px; font-weight:600; color:#ffffff;}"
            "QPushButton:hover{border:1px solid #58a6ff;}"
        )
        button.setText(f"{name}\n\n{desc}")
        button.clicked.connect(lambda: self.ctx.goto(key))
        return button


class MainWindow(QMainWindow):
    PAGE_TITLES = {
        "home": "主菜单",
        "capture": "数据采集",
        "label": "数据处理（标注）",
        "train": "模型训练",
        "test": "模型测试",
        "models": "选择模型",
        "data": "数据管理",
        "text": "文本标注",
        "audio": "音频标注",
    }

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        ctx.window = self
        title_suffix = "打包版" if config.is_frozen() else ""
        self.setWindowTitle(f"{APP_TITLE} v{VERSION} {title_suffix}".strip())
        self.resize(1480, 900)
        self.setStyleSheet(STYLE)

        # 启动时就提示数据目录与设备情况，避免用户找不到数据或误以为要用显卡
        QTimer.singleShot(300, self._startup_notice)

        self.stack = QStackedWidget()
        self.stack.addWidget(HomePage(ctx))

        self.breadcrumb = QLabel()
        self.breadcrumb.setStyleSheet("color:#8b949e; padding-left:8px;")

        nav = QFrame()
        nav.setStyleSheet("background:#111722; border-bottom:1px solid #30363d;")
        nav_layout = QHBoxLayout(nav)
        nav_layout.setContentsMargins(12, 8, 12, 8)
        nav_layout.setSpacing(8)
        for key, label in (
            ("home", "⌂ 主菜单"),
            ("capture", "数据采集"),
            ("label", "数据处理"),
            ("train", "模型训练"),
            ("test", "模型测试"),
            ("models", "选择模型"),
            ("data", "数据管理"),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, k=key: self.show_page(k))
            nav_layout.addWidget(button)
        nav_layout.addStretch(1)
        self.info_label = QLabel()
        self.info_label.setStyleSheet("color:#8b949e; padding-left:8px;")
        self.info_label.setWordWrap(False)
        nav_layout.addWidget(self.info_label)
        nav_layout.addWidget(self.breadcrumb)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(nav)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(container)

        bar = QStatusBar()
        self.model_label = QLabel()
        self.data_label = QLabel()
        self.data_label.setStyleSheet("color:#8b949e;")
        bar.addWidget(self.model_label)
        bar.addWidget(self.data_label)
        self.setStatusBar(bar)

        self._create_menu()
        ctx.refresh_status_bar()
        self.show_page("home")

    # ------------------------------------------------------ 菜单栏
    def _create_menu(self) -> None:
        file_menu = self.menuBar().addMenu("文件(&F)")
        for key, label in (
            ("capture", "数据采集"),
            ("label", "数据处理"),
            ("train", "模型训练"),
            ("test", "模型测试"),
            ("models", "选择模型"),
            ("data", "数据管理"),
        ):
            action = QAction(label, self)
            action.triggered.connect(lambda _checked=False, k=key: self.show_page(k))
            file_menu.addAction(action)
        file_menu.addSeparator()

        self.undo_action = QAction("撤销最近一次导入/采集", self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.triggered.connect(self._undo_last_import)
        file_menu.addAction(self.undo_action)
        self._update_undo_action()

        external_action = QAction("外部导入数据集…", self)
        external_action.setShortcut(QKeySequence("Ctrl+Shift+I"))
        external_action.triggered.connect(self._import_external_dataset)
        file_menu.addAction(external_action)

        reset_action = QAction("重置程序状态…", self)
        reset_action.triggered.connect(self._reset_dialog)
        file_menu.addAction(reset_action)

        cache_action = QAction("释放程序缓存（内存/显存）", self)
        cache_action.triggered.connect(self._release_cache)
        file_menu.addAction(cache_action)

        file_menu.addSeparator()
        quit_action = QAction("退出", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        help_menu = self.menuBar().addMenu("帮助(&H)")
        about = QAction("使用说明 / 关于", self)
        about.triggered.connect(self._about)
        help_menu.addAction(about)
        open_dir = QAction("打开项目目录", self)
        open_dir.triggered.connect(self._open_project)
        help_menu.addAction(open_dir)

    # ------------------------------------------------------ 撤销 / 重置
    def _update_undo_action(self) -> None:
        action = getattr(self, "undo_action", None)
        if action is None:
            return
        batch = self.ctx.last_batch()
        if batch is None:
            action.setEnabled(False)
            action.setText("撤销最近一次导入/采集")
        else:
            action.setEnabled(True)
            action.setText(
                f"撤销最近一次导入/采集（{batch['label']}，{len(batch['paths'])} 张）"
            )

    def _undo_last_import(self) -> None:
        batch = self.ctx.last_batch()
        if batch is None:
            QMessageBox.information(self, "没有可撤销的操作", "本次运行还没有导入或采集过图片。")
            return
        reply = QMessageBox.question(
            self,
            "撤销导入",
            f"将把最近一次「{batch['label']}」加入的 {len(batch['paths'])} 张图片"
            "（以及它们的标签）移出数据集。\n\n"
            "文件会被放进 Windows 回收站，可以随时恢复。是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        report = self.ctx.undo_last(recycle=True)
        self._update_undo_action()
        current = self.ctx.pages.get("label")
        if current is not None and hasattr(current, "reload"):
            current.reload()  # type: ignore[attr-defined]
        capture = self.ctx.pages.get("capture")
        if capture is not None and hasattr(capture, "refresh_stats"):
            capture.refresh_stats()  # type: ignore[attr-defined]
        if report is not None and report.failed:
            QMessageBox.warning(
                self,
                "部分文件未能移除",
                report.summary() + "\n\n失败的文件：\n" + "\n".join(report.failed[:5]),
            )
        else:
            QMessageBox.information(self, "已撤销", report.summary() if report else "已撤销。")

    def _import_external_dataset(self) -> None:
        """菜单入口：外部导入数据集（走数据处理页的同一套逻辑）。"""
        self.show_page("label")
        page = self.ctx.pages.get("label")
        if page is not None and hasattr(page, "import_external_dataset"):
            page.import_external_dataset()  # type: ignore[attr-defined]
        self._update_undo_action()
        self.ctx.set_dataset_summary(dataset.dataset_stats(), config.read_classes())

    def _release_cache(self) -> None:
        """菜单入口：完全释放程序缓存。"""
        self.show_page("data")
        page = self.ctx.pages.get("data")
        if page is not None and hasattr(page, "release_cache"):
            page.release_cache()  # type: ignore[attr-defined]
        else:
            info = self.ctx.release_cache()
            QMessageBox.information(self, "缓存已释放", str(info))

    def _reset_dialog(self) -> None:
        """重置程序状态：设置回默认、可选清理数据/训练输出。"""
        stats = dataset.dataset_stats()
        dialog = QDialog(self)
        dialog.setWindowTitle("重置程序状态")
        dialog.setMinimumWidth(520)
        layout = QVBoxLayout(dialog)

        intro = QLabel(
            "用于“像刚装好一样重新开始”。\n"
            "勾选要重置的内容；涉及删除的会被放进 Windows 回收站（可恢复）。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        settings_box = QGroupBox("设置（config.json）")
        settings_layout = QVBoxLayout(settings_box)
        check_train = QCheckBox("训练参数（轮数/批大小/设备/输出名等）")
        check_model = QCheckBox("当前选择的模型")
        check_detect = QCheckBox("推理与采集参数（置信度/尺寸/摄像头/屏幕范围/类别）")
        for box in (check_train, check_model, check_detect):
            box.setChecked(True)
            settings_layout.addWidget(box)
        layout.addWidget(settings_box)

        data_box = QGroupBox("数据（谨慎勾选）")
        data_layout = QVBoxLayout(data_box)
        check_dataset = QCheckBox(
            f"清空数据集图片与标签（当前 train {stats.train_images} / val {stats.val_images} 张）"
        )
        check_runs = QCheckBox("清空训练输出 runs/detect")
        check_models = QCheckBox("清空 models 目录里已归档的模型")
        for box in (check_dataset, check_runs, check_models):
            data_layout.addWidget(box)
        layout.addWidget(data_box)
        data_box.setStyleSheet("QGroupBox::title { color:#f5a524; }")

        buttons = QHBoxLayout()
        ok_button = QPushButton("执行重置")
        cancel_button = QPushButton("取消")
        ok_button.clicked.connect(dialog.accept)
        cancel_button.clicked.connect(dialog.reject)
        buttons.addStretch(1)
        buttons.addWidget(cancel_button)
        buttons.addWidget(ok_button)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        groups: set[str] = set()
        if check_train.isChecked():
            groups.add("train")
        if check_model.isChecked():
            groups.add("model")
        if check_detect.isChecked():
            groups.add("detect")

        actions: list[str] = []
        if groups:
            self.ctx.reset_settings(groups)
            actions.append("设置已恢复默认")
        if check_dataset.isChecked():
            counts = self.ctx.reset_dataset()
            moved = sum(counts.values())
            actions.append(f"数据集已清空（{moved} 个文件移入回收站）")
        if check_runs.isChecked():
            actions.append(f"已清空 {self.ctx.reset_runs()} 个训练输出目录")
        if check_models.isChecked():
            actions.append(f"已删除 {self.ctx.reset_models()} 个已归档模型")

        if not actions:
            actions.append("没有勾选任何内容，未做改动")

        # 让所有页面重新读取设置
        self._reload_all_pages()
        self.ctx.refresh_models()
        self.ctx.set_dataset_summary(dataset.dataset_stats(), config.read_classes())
        self._update_undo_action()
        QMessageBox.information(self, "重置完成", "；".join(actions) + "。")

    def _reload_all_pages(self) -> None:
        """重置后让已创建的页面刷新界面控件与列表。"""
        for key, page in self.ctx.pages.items():
            for name in ("apply_settings", "reload", "refresh_stats", "check_dataset"):
                handler = getattr(page, name, None)
                if callable(handler):
                    try:
                        handler()
                    except Exception:
                        pass

    def _about(self) -> None:
        info = config.runtime_info()
        mode = "打包版 exe" if info.get("frozen") else "源码运行"
        if info.get("cuda_available"):
            cuda_text = f"可用（CUDA {info.get('cuda_build')}｜{', '.join(info.get('gpu', []))}）"
        elif info.get("force_cpu"):
            cuda_text = "已用 --cpu 强制关闭"
        else:
            cuda_text = f"不可用（torch {info.get('torch')}，训练会自动用 CPU）"
        QMessageBox.information(
            self,
            "关于",
            f"{APP_TITLE} v{VERSION}（{mode}）\n\n"
            "整合了原项目里的 camera.py / collect.py / detect.py / screen_capture.py：\n"
            "· 数据采集：相机采集、屏幕采集、图片导入\n"
            "· 数据处理：内置画框标注器（YOLO txt），可调用 X-AnyLabeling\n"
            "· 模型训练：后台训练 YOLO，实时进度与日志，自动归档 best.pt\n"
            "· 模型测试：相机测试、屏幕测试、单图/文件夹/视频测试\n"
            "· 选择模型：扫描 runs/ 与 models/ 里的权重自由切换\n\n"
            f"程序目录：{info.get('app_dir')}\n"
            f"数据目录：{info.get('data_dir')}\n"
            f"torch：{info.get('torch')}（CUDA 编译版本：{info.get('cuda_build')}）\n"
            f"GPU：{cuda_text}\n\n"
            "提示：GPU 版 exe 在没有 NVIDIA 显卡的电脑上也能用，"
            "到「模型训练」把设备选成 CPU 即可；稳妥起见也可以用 --cpu 参数启动。",
        )

    def _open_project(self) -> None:
        import os

        os.startfile(str(config.PROJECT_ROOT))  # type: ignore[attr-defined]

    def _startup_notice(self) -> None:
        """启动提示：数据存哪里、是 GPU 版还是 CPU 版。"""
        info = config.runtime_info()
        if info.get("cuda_available"):
            device = f"GPU 可用（{', '.join(info.get('gpu', []))}）"
        elif info.get("force_cpu"):
            device = "已强制使用 CPU（--cpu）"
        else:
            device = "仅 CPU（本机未检测到可用的 NVIDIA CUDA）"
        self.statusBar().showMessage(
            f"数据目录：{info.get('data_dir')}　|　{device}", 20000
        )

    def cleanup_stale_state(self) -> None:
        """启动清理：模型文件被删了、基础权重路径失效等情况自动修正并提示。"""
        notes: list[str] = []
        ctx = self.ctx

        model_path = ctx.settings.get("model")
        if model_path and not Path(model_path).exists():
            ctx.settings["model"] = ""
            ctx.save()
            fallback = models.resolve_selected(ctx.settings)
            notes.append(
                "上次选择的模型文件已不存在，已自动清除"
                + (f"，改用 {fallback.name}" if fallback else "（当前没有可用模型）")
            )

        train_cfg = ctx.settings.get("train", {})
        base = train_cfg.get("base_model")
        if base and not Path(base).exists():
            bundled = config.bundled_pretrained()
            if bundled is not None:
                train_cfg["base_model"] = str(bundled)
                ctx.save()
                notes.append(f"训练基础权重已失效，已改回 {bundled.name}")

        ctx.refresh_models()
        self._update_undo_action()
        if notes:
            self.statusBar().showMessage("；".join(notes), 15000)
            self.info_label.setText("启动清理：" + "；".join(notes))
            self.info_label.setStyleSheet("color:#f5a524; padding-left:8px;")

    # ------------------------------------------------------ 页面切换
    def show_page(self, key: str) -> None:
        if key not in self.ctx.pages:
            page = self._build_page(key)
            if page is None:
                key = "home"
            else:
                self.ctx.pages[key] = page
                self.stack.addWidget(page)

        if key == "home":
            self.stack.setCurrentIndex(0)
        else:
            page = self.ctx.pages.get(key)
            if page is not None:
                self.stack.setCurrentWidget(page)
                self._on_enter(key)
        self.breadcrumb.setText(f"当前位置：{self.PAGE_TITLES.get(key, key)}")
        self.ctx.refresh_status_bar()

    def _build_page(self, key: str) -> QWidget | None:
        if key == "capture":
            from .gui.capture_page import CapturePage

            return CapturePage(self.ctx)
        if key == "label":
            from .gui.data_processing_page import DataProcessingPage

            return DataProcessingPage(self.ctx)
        if key == "train":
            from .gui.train_page import TrainPage

            return TrainPage(self.ctx)
        if key == "test":
            from .gui.test_page import TestPage

            return TestPage(self.ctx)
        if key == "models":
            from .gui.models_page import ModelsPage

            return ModelsPage(self.ctx)
        if key in ("text", "audio"):
            # 老的入口（磁贴/脚本）仍可用：进数据处理并切到对应标签。
            # 注意：不能再有单独的 if key == "audio" 分支放在前面，否则会把这里截胡，
            # 导致音频标注没被并进"数据处理"容器（踩过这个坑）。
            from .gui.data_processing_page import DataProcessingPage

            page = DataProcessingPage(self.ctx)
            page.show_tab("text" if key == "text" else "audio")
            return page
        if key == "data":
            from .gui.data_page import DataManagerPage

            return DataManagerPage(self.ctx)
        return None

    def set_breadcrumb(self, text: str) -> None:
        """让子页面（如数据处理里的标签）能更新"当前位置"。"""
        self.breadcrumb.setText(f"当前位置：{text}")

    def _on_enter(self, key: str) -> None:
        page = self.ctx.pages.get(key)
        if page is None:
            return
        if key == "label" and hasattr(page, "reload"):
            page.reload()  # type: ignore[attr-defined]
        if key == "train" and hasattr(page, "check_dataset"):
            page.check_dataset()  # type: ignore[attr-defined]
        if key == "models" and hasattr(page, "reload"):
            page.reload()  # type: ignore[attr-defined]

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        for key, page in self.ctx.pages.items():
            shutdown = getattr(page, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
        self.ctx.save()
        super().closeEvent(event)


def apply_app_icon(app) -> bool:
    """给程序设置窗口/任务栏图标（找不到图标文件就静默跳过）。

    图标来源见 config.icon_path()：`.ico` 优先，其次 `.png`。
    Windows 上还顺手设置 AppUserModelID，否则任务栏会把图标换成 python.exe 的，
    而不是我们平台的图标（这是 Windows 任务栏分组的老毛病）。
    """
    applied = False
    path = config.icon_path()
    if path is not None:
        try:
            icon = QIcon(str(path))
            if not icon.isNull():
                app.setWindowIcon(icon)
                applied = True
        except Exception:
            applied = False
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RobotTraining.MultiModalPlatform")
    except Exception:
        pass
    return applied


def main(argv: list[str] | None = None) -> int:
    from .frames import enable_dpi_awareness

    enable_dpi_awareness()
    config.ensure_dirs()

    # 首次运行时把历史类别文件纠正过来
    if not config.CLASSES_FILE.exists():
        legacy = config.read_classes()
        if legacy:
            config.write_classes(legacy)

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setStyle("Fusion")
    apply_app_icon(app)

    ctx = AppContext()
    if not ctx.settings.get("model"):
        found = models.default_model()
        if found is not None:
            ctx.settings["model"] = str(found)
            ctx.save()

    window = MainWindow(ctx)
    window.show()
    # 启动时清掉指向已删除文件的“幽灵设置”，避免测试页/训练页拿到失效路径
    window.cleanup_stale_state()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
