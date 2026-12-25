"""模型注册表：扫描已训练/已导入的权重，供“选择模型”与推理使用。"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass
class ModelInfo:
    path: Path
    name: str
    size_mb: float
    mtime: float
    source: str          # 预训练 / 训练输出 / 模型库
    classes: int = 0
    note: str = ""

    @property
    def mtime_text(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.mtime))

    @property
    def size_text(self) -> str:
        return f"{self.size_mb:.1f} MB"


def _probe_classes(path: Path) -> tuple[int, str]:
    """读取权重里的类别数（失败不影响使用）。"""
    try:
        from ultralytics import YOLO
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = YOLO(str(path))
            names = getattr(model, "names", None) or {}
        return len(names), ""
    except Exception as exc:  # 权重损坏 / 版本不兼容
        return 0, f"无法读取权重信息：{exc}"


def _make(path: Path, source: str, probe: bool = False) -> ModelInfo:
    stat = path.stat()
    classes, note = _probe_classes(path) if probe else (0, "")
    return ModelInfo(
        path=path,
        name=path.name,
        size_mb=stat.st_size / 1024 / 1024,
        mtime=stat.st_mtime,
        source=source,
        classes=classes,
        note=note,
    )


def discover_models(probe: bool = False) -> list[ModelInfo]:
    """扫描所有可用权重：项目根目录、models/、runs/**/weights/。"""
    config.ensure_dirs()
    found: dict[Path, ModelInfo] = {}

    for path in sorted(config.PROJECT_ROOT.glob("*.pt")):
        found[path] = _make(path, "预训练", probe)

    for path in sorted(config.MODELS_DIR.glob("**/*.pt")):
        found[path] = _make(path, "模型库", probe)

    if config.RUNS_DIR.exists():
        for path in sorted(config.RUNS_DIR.glob("**/weights/*.pt")):
            found[path] = _make(path, "训练输出", probe)

    models = list(found.values())
    models.sort(key=lambda m: (m.source != "训练输出", -m.mtime))
    return models


def default_model() -> Path | None:
    models = discover_models()
    return models[0].path if models else None


def resolve_selected(settings: dict) -> Path | None:
    """取当前选中的模型；文件不存在时回退到发现到的第一个模型。"""
    raw = settings.get("model")
    if raw:
        path = Path(raw)
        if path.exists():
            return path
    return default_model()


def delete_model(path: Path) -> None:
    path = Path(path)
    if path.exists() and path.suffix.lower() == ".pt":
        os.remove(path)


def promote_best(run_dir: Path, target_name: str | None = None) -> Path | None:
    """把训练输出里的 best.pt 复制到 models/ 作为可选模型。"""
    best = Path(run_dir) / "weights" / "best.pt"
    if not best.exists():
        return None
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    name = target_name or f"{Path(run_dir).name}_{stamp}.pt"
    if not name.endswith(".pt"):
        name += ".pt"
    dest = unique_name(config.MODELS_DIR / name)
    shutil.copy2(best, dest)
    return dest


def unique_name(path: Path) -> Path:
    if not path.exists():
        return path
    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def latest_run_dir() -> Path | None:
    """最近一次训练的输出目录（runs/detect/<name>）。"""
    detect_dir = config.RUNS_DIR / "detect"
    if not detect_dir.exists():
        return None
    runs = [p for p in detect_dir.iterdir() if p.is_dir()]
    if not runs:
        return None
    return max(runs, key=lambda p: p.stat().st_mtime)


def find_best_weights(run_dir: Path | None = None) -> Path | None:
    run_dir = run_dir or latest_run_dir()
    if run_dir is None:
        return None
    best = Path(run_dir) / "weights" / "best.pt"
    if best.exists():
        return best
    last = Path(run_dir) / "weights" / "last.pt"
    return last if last.exists() else None


_EPOCH_RE = re.compile(r"^\s*(\d+)/(\d+)")


# ---------------------------------------------------------------- 模型缓存释放
_LOADED_MODELS: list = []


def remember_model(model) -> None:
    """把已加载的 YOLO 模型登记下来，供“释放缓存”时卸载。"""
    _LOADED_MODELS.append(model)


def unload_models() -> int:
    """卸载本进程里加载过的 YOLO 模型，释放其占用的内存/显存。

    只是丢掉引用让 GC 回收（ultralytics 的 YOLO 对象没有显式 close）。
    """
    global _LOADED_MODELS
    count = len(_LOADED_MODELS)
    _LOADED_MODELS = []
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    return count


def parse_epoch(line: str) -> tuple[int, int] | None:
    """从 ultralytics 输出行里解析 epoch 进度。"""
    match = _EPOCH_RE.match(line)
    if not match:
        return None
    current, total = int(match.group(1)), int(match.group(2))
    if total <= 0 or current > total:
        return None
    return current, total
