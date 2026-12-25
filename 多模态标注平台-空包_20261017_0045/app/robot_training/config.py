"""全局配置：路径常量、持久化设置、数据集/类别读写。

所有模块统一从这里取路径，避免再出现各脚本各自写死相对路径的问题。

路径规则（源码运行 / 打包成 exe 两种形态都适用）：
  * 源码运行：数据放在项目目录（src/robot_training/config.py 往上两级）；
  * 打包成 exe：数据放在 **exe 所在目录**；如果那里不可写（例如装在
    C:\\Program Files 下），自动回退到 %LOCALAPPDATA%\\robot_training，
    避免出现“采集的图片/训练结果写进临时目录、关掉程序就丢”的问题。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


def is_frozen() -> bool:
    """是否运行在 PyInstaller 打包出来的 exe 里。"""
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    """程序本体所在目录：exe 所在目录，或源码项目根目录。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _usable(path: Path) -> bool:
    """目录（或它的最近存在祖先）是否可写。"""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return os.access(probe, os.W_OK)


def resolve_root() -> Path:
    """决定数据根目录。

    查找顺序：
      1. 环境变量 ROBOT_TRAINING_HOME（启动器或命令行显式指定；源码与打包版都生效）；
      2. 源码运行时：项目根目录（src/robot_training 往上两级）；
      3. 打包成 exe 时：exe 旁的 data 目录（存在即视为“便携模式”，数据跟着 exe 走）；
      4. 打包成 exe 时：exe 所在目录本身（前提是可写）；
      5. %LOCALAPPDATA%\\robot_training（兜底，永续可写）。
    """
    env_home = os.environ.get("ROBOT_TRAINING_HOME")
    if env_home and env_home.strip():
        return Path(env_home).expanduser().resolve()

    base = app_dir()
    if not is_frozen():
        return base

    portable = base / "data"
    if portable.is_dir():
        return portable
    if _usable(base):
        return base

    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(local) / "robot_training"


# ---------------------------------------------------------------- 路径常量
PROJECT_ROOT = resolve_root()
APP_DIR = app_dir()

DATASET_DIR = PROJECT_ROOT / "my_dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
TRAIN_IMAGES = IMAGES_DIR / "train"
VAL_IMAGES = IMAGES_DIR / "val"
TRAIN_LABELS = LABELS_DIR / "train"
VAL_LABELS = LABELS_DIR / "val"

# 类别文件（历史文件 calsses.txt 为拼写错误，首次写入时自动纠正）
CLASSES_FILE = DATASET_DIR / "classes.txt"
LEGACY_CLASSES_FILES = (DATASET_DIR / "calsses.txt",)

DATA_YAML = PROJECT_ROOT / "my_data.yaml"

# 导入（尚未切分）的图片暂存目录
RAW_IMAGES = DATASET_DIR / "images_raw"

MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
CAPTURES_DIR = PROJECT_ROOT / "captures"
PROJECTS_DIR = PROJECT_ROOT / "projects"

CONFIG_FILE = PROJECT_ROOT / "config.json"


def pretrained_candidates() -> list[Path]:
    """预训练权重的候选位置。

    PyInstaller 6 的 onedir 布局会把数据文件放进 _internal（即 sys._MEIPASS），
    所以这里优先看内置目录，再看数据目录和 exe 旁边。
    """
    found: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        found += [Path(meipass) / "yolo11n.pt", Path(meipass) / "models" / "yolo11n.pt"]
    found += [PROJECT_ROOT / "yolo11n.pt", APP_DIR / "yolo11n.pt", APP_DIR / "_internal" / "yolo11n.pt"]
    return found


# ---------------------------------------------------------------- 程序图标
ICON_STEM = "平台图标"


def bundled_icon_candidates() -> list[Path]:
    """图标文件可能的几个位置（`.ico` 优先，其次 `.png`）。

    三种运行方式下图标的位置不一样，所以都列出来：
      * 源码运行：项目根 / `src/robot_training`（本文件旁边）
      * 启动器运行：`<启动器>/app/robot_training/`（APP_DIR），以及项目根
      * 打包 exe：`sys._MEIPASS`（PyInstaller 6 的 _internal）
    """
    found: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    bases: list[Path] = []
    if meipass:
        bases.append(Path(meipass))
    bases += [APP_DIR, PROJECT_ROOT]
    for base in bases:
        for suffix in (".ico", ".png"):
            found.append(base / f"{ICON_STEM}{suffix}")
    return found


def icon_path() -> Path | None:
    """返回可用的图标文件；找不到返回 None（调用方要能容忍）。"""
    for path in bundled_icon_candidates():
        try:
            if path.is_file() and path.stat().st_size > 0:
                return path
        except OSError:
            continue
    return None


def build_variant() -> dict[str, Any]:
    """读取打包时写入的变体信息（GPU 版 / CPU 版）；源码运行时为空。"""
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "_build_variant.json")
    candidates += [APP_DIR / "_build_variant.json", APP_DIR / "_internal" / "_build_variant.json"]
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text("utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return {}


def variant_text() -> str:
    """给界面显示的版本描述，例如 “GPU 版（CUDA 12.8）”。"""
    variant = build_variant()
    kind = str(variant.get("id", "")).lower()
    if kind == "gpu":
        return f"GPU 版（内置 CUDA {variant.get('torch', '')}）"
    if kind == "cpu":
        return "CPU 版（内置纯 CPU PyTorch）"
    return ""


def bundled_pretrained() -> Path | None:
    """返回已存在的预训练权重路径；都没有则返回 None。"""
    for path in pretrained_candidates():
        if path.exists():
            return path
    return None


PRETRAINED_MODEL = bundled_pretrained() or (PROJECT_ROOT / "yolo11n.pt")
DEFAULT_MODEL = PRETRAINED_MODEL if PRETRAINED_MODEL.exists() else Path("yolo11n.pt")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ---------------------------------------------------------------- 默认设置
DEFAULT_SETTINGS: dict[str, Any] = {
    "model": str(DEFAULT_MODEL),
    "conf": 0.25,
    "iou": 0.45,
    "camera_index": 0,
    "camera_width": 1280,
    "camera_height": 720,
    "screen_region": [0, 0, 1, 1],   # 比例：左, 上, 宽, 高
    "capture_interval": 0.5,          # 自动连拍间隔（秒）
    "capture_mode": "dataset",        # dataset=直接进数据集并标注 / captures=先存待整理
    "val_ratio": 0.2,
    "imgsz": 640,
    "train": {
        "base_model": str(PRETRAINED_MODEL),
        "epochs": 100,
        "imgsz": 640,
        "batch": 8,
        "device": "0",
        "workers": 2,
        "run_name": "train",
        "patience": 50,
        # 算力/功耗配置：笔记本默认走 balanced，避免长时间满载导致高温
        "power_profile": "balanced",
        "threads": 0,           # 0 = 按预设；>0 时限制 torch 线程数（也是降温最有效的一招）
        "batch_delay": 0.0,     # 每个 batch 后额外等待的秒数（拖慢节奏，降低持续功耗）
        # AMP 混合精度：auto=空；True=启用；False=关闭
        "amp": "auto",
        # AMP 自检方式：
        #   skip  = 不做自检直接启用 AMP（默认：不联网、不拖时间）
        #   local = 用本地模型做一次对比自检（同样不联网，仅作提示）
        #   stock = ultralytics 官方行为（会尝试联网下载 yolo26n.pt，国内网络会卡住）
        "amp_check": "skip",
    },
}

# 算力/功耗预设：让用户自己选“效率 vs 温度”
#   threads: 限制 torch 使用的 CPU 线程数（0 表示不限制）
#   delay:   每个 batch 之后插入的等待秒数
#   workers: 数据加载进程数
POWER_PROFILES: dict[str, dict[str, object]] = {
    "max": {
        "label": "满速（最快，最热）",
        "threads": 0,
        "delay": 0.0,
        "workers": 4,
        "desc": "用满 CPU 与 GPU，训练最快，但笔记本长时间满载会明显发热",
    },
    "balanced": {
        "label": "均衡（推荐）",
        "threads": 4,
        "delay": 0.0,
        "workers": 2,
        "desc": "限制到 4 个 CPU 线程，速度基本不受影响，温度明显下降",
    },
    "cool": {
        "label": "低温优先（慢一些，最凉）",
        "threads": 2,
        "delay": 0.08,
        "workers": 0,
        "desc": "只用 2 个 CPU 线程并在批次间稍作等待，训练变慢但机器安静凉快",
    },
    "custom": {
        "label": "自定义",
        "threads": 0,
        "delay": 0.0,
        "workers": 2,
        "desc": "自己指定线程数与批次间隔",
    },
}


def power_profile(name: str) -> dict[str, object]:
    return dict(POWER_PROFILES.get(name, POWER_PROFILES["balanced"]))

_REGION_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "全屏": (0.0, 0.0, 1.0, 1.0),
    "上半屏": (0.0, 0.0, 1.0, 0.5),
    "下半屏": (0.0, 0.5, 1.0, 0.5),
    "左半屏": (0.0, 0.0, 0.5, 1.0),
    "右半屏": (0.5, 0.0, 0.5, 1.0),
    "居中1080P": (0.125, 0.1625, 0.75, 0.675),
    "右下区域": (0.5, 0.5, 0.5, 0.5),
}


def region_presets() -> dict[str, tuple[float, float, float, float]]:
    return dict(_REGION_PRESETS)


def ensure_dirs() -> None:
    """创建程序运行需要的全部目录。"""
    for d in (
        DATASET_DIR,
        TRAIN_IMAGES,
        VAL_IMAGES,
        TRAIN_LABELS,
        VAL_LABELS,
        RAW_IMAGES,
        MODELS_DIR,
        RUNS_DIR,
        CAPTURES_DIR,
        PROJECTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 设置读写
def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_settings() -> dict[str, Any]:
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))  # 深拷贝
    if CONFIG_FILE.exists():
        try:
            settings = _merge(settings, json.loads(CONFIG_FILE.read_text("utf-8")))
        except Exception:
            pass  # 配置损坏时回退到默认值
    return settings


def save_settings(settings: dict[str, Any]) -> None:
    CONFIG_FILE.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------- 类别文件
def read_classes() -> list[str]:
    for path in (CLASSES_FILE, *LEGACY_CLASSES_FILES):
        if path.exists():
            names = [
                line.strip()
                for line in path.read_text("utf-8", errors="ignore").splitlines()
                if line.strip()
            ]
            if names:
                return names
    return []


def write_classes(names: list[str]) -> None:
    cleaned = [n.strip() for n in names if n.strip()]
    CLASSES_FILE.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), "utf-8")
    for legacy in LEGACY_CLASSES_FILES:
        if legacy.exists():
            try:
                legacy.unlink()
            except OSError:
                pass


def class_index(name: str, classes: list[str]) -> int:
    """类别名 -> 索引；不存在时追加到列表末尾。"""
    if name in classes:
        return classes.index(name)
    classes.append(name)
    return len(classes) - 1


# ---------------------------------------------------------------- YAML / 设备
def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def write_data_yaml(extra_names: list[str] | None = None) -> Path:
    """生成训练用的 my_data.yaml，路径全部绝对化，避免多进程下相对路径失效。

    目录结构（由切分功能保证）：
        my_dataset/images/{train,val}
        my_dataset/labels/{train,val}
    """
    import yaml

    names = read_classes()
    for extra in extra_names or []:
        if extra not in names:
            names.append(extra)

    payload = {
        "path": _posix(DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(names)},
    }
    DATA_YAML.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return DATA_YAML


def force_cpu() -> bool:
    """是否被强制使用 CPU（--cpu 启动参数或 ROBOT_TRAINING_FORCE_CPU=1）。"""
    value = os.environ.get("ROBOT_TRAINING_FORCE_CPU", "").strip()
    return value not in ("", "0", "false", "False")


def available_devices() -> list[tuple[str, str]]:
    """返回 [(device 参数, 显示名), ...]，供训练页下拉框使用。

    打包出来的版本分两种：
      * 带 CUDA 的版本：有 N 卡就列出 GPU，没 N 卡自动只剩 CPU；
      * 纯 CPU 版本：这里只会返回 CPU。
    用 --cpu 启动时同理，只给 CPU 选项，避免选到不可用的设备。
    """
    if force_cpu():
        return [("cpu", "CPU（已用 --cpu 强制）")]
    try:
        import torch

        if not torch.cuda.is_available():
            version = getattr(torch, "__version__", "?")
            return [("cpu", f"CPU（当前为 torch {version}，无可用 CUDA）")]
        options: list[tuple[str, str]] = []
        for i in range(torch.cuda.device_count()):
            try:
                name = torch.cuda.get_device_name(i)
            except Exception:
                name = f"CUDA:{i}"
            options.append((str(i), f"GPU {i} · {name}"))
        options.append(("cpu", "CPU（最慢）"))
        return options
    except Exception as exc:
        return [("cpu", f"CPU（torch 加载失败：{exc}）")]


def runtime_info() -> dict[str, Any]:
    """运行环境摘要，给“关于”窗口和故障排查用。"""
    info: dict[str, Any] = {
        "frozen": is_frozen(),
        "app_dir": str(APP_DIR),
        "data_dir": str(PROJECT_ROOT),
        "python": sys.version.split()[0],
        "force_cpu": force_cpu(),
        "variant": variant_text() or ("源码运行" if not is_frozen() else "打包版"),
    }
    try:
        import torch

        info["torch"] = getattr(torch, "__version__", "?")
        info["cuda_build"] = torch.version.cuda or "无（CPU 版 torch）"
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        info["torch"] = f"加载失败：{exc}"
    return info
