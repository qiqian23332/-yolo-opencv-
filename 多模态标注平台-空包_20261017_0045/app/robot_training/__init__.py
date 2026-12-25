"""多模态数据标注与训练平台（robot_training）。

把原项目里的 camera.py / collect.py / detect.py / screen_capture.py 等脚本
整合成一个 PyQt6 桌面程序：数据采集 → 数据处理（标注）→ 模型训练 → 模型测试 → 选择模型。
在图片（YOLO 画框 + AI 预标注 + SAM 分割）之外，另含文本标注（分类/NER/关系）
与音频标注（波形区间 + 转写）两个模块。
"""
from __future__ import annotations

from .app import APP_TITLE, VERSION, AppContext, MainWindow, main
from .config import PROJECT_ROOT, ensure_dirs, load_settings, read_classes, save_settings

__all__ = [
    "APP_TITLE",
    "VERSION",
    "AppContext",
    "MainWindow",
    "main",
    "PROJECT_ROOT",
    "ensure_dirs",
    "load_settings",
    "save_settings",
    "read_classes",
]

__version__ = VERSION
