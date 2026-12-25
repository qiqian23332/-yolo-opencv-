"""数据来源登记与选择性删除：让用户能看清“哪些是引入的、哪些是原有的”，并自行挑选删除。

三个概念：
  * 来源登记（arrivals.json）：每次采集/导入/训练产出都会登记一次，重启后依然有效，
    所以能区分“你导进来的”与“程序产生的”。
  * 清单（inventory）：扫描各模块目录，把文件按模块 + 来源分类，供界面勾选。
  * 删除：支持硬删或送回收站，并记录到删除审计日志，避免误删后无从查证。
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, dataset

ARRIVALS_FILE = config.PROJECT_ROOT / "arrivals.json"
AUDIT_FILE = config.PROJECT_ROOT / "deleted_log.txt"

ORIGIN_IMPORTED = "imported"      # 采集 / 导入 / 外部数据集导入
ORIGIN_TRAINED = "trained"        # 训练与推理产生
ORIGIN_UNKNOWN = "unknown"        # 无法判断（通常是程序早期版本留下的）

ORIGIN_LABELS = {
    ORIGIN_IMPORTED: "引入的（采集/导入）",
    ORIGIN_TRAINED: "程序产生的（训练/推理）",
    ORIGIN_UNKNOWN: "来源未知",
}


# ---------------------------------------------------------------- 来源登记
def _load_arrivals() -> dict:
    if not ARRIVALS_FILE.exists():
        return {}
    try:
        data = json.loads(ARRIVALS_FILE.read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_arrivals(data: dict) -> None:
    try:
        ARRIVALS_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except OSError:
        pass


def record_arrivals(paths: list[Path], source: str, origin: str = ORIGIN_IMPORTED) -> int:
    """登记一批新增文件（图片、标签、模型、训练输出……）。"""
    data = _load_arrivals()
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    added = 0
    for path in paths:
        path = Path(path)
        key = str(path)
        if key in data:
            continue
        data[key] = {"source": source, "origin": origin, "time": stamp}
        added += 1
    if added:
        _save_arrivals(data)
    return added


def forget_arrivals(paths: list[Path]) -> int:
    """文件被删除后清掉登记（避免登记表无限膨胀）。"""
    data = _load_arrivals()
    removed = 0
    for path in paths:
        if data.pop(str(Path(path)), None) is not None:
            removed += 1
    if removed:
        _save_arrivals(data)
    return removed


def origin_of(path: Path, existing_meta: dict | None = None) -> tuple[str, str]:
    """返回 (origin, source 描述)。"""
    if existing_meta is not None:
        return (
            str(existing_meta.get("origin", ORIGIN_UNKNOWN)),
            str(existing_meta.get("source", "")),
        )
    meta = _load_arrivals().get(str(Path(path)))
    if meta:
        return str(meta.get("origin", ORIGIN_UNKNOWN)), str(meta.get("source", ""))
    return ORIGIN_UNKNOWN, ""


# ---------------------------------------------------------------- 清单
@dataclass
class Item:
    """清单里的一条（文件或目录）。"""

    path: Path
    origin: str = ORIGIN_UNKNOWN
    source: str = ""
    detail: str = ""

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def is_dir(self) -> bool:
        return self.path.is_dir()

    @property
    def size_bytes(self) -> int:
        try:
            if self.is_dir:
                return sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file())
            return self.path.stat().st_size
        except OSError:
            return 0

    @property
    def size_text(self) -> str:
        size = self.size_bytes
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} GB"

    @property
    def mtime_text(self) -> str:
        try:
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.path.stat().st_mtime))
        except OSError:
            return "-"

    @property
    def origin_text(self) -> str:
        label = ORIGIN_LABELS.get(self.origin, self.origin)
        return f"{label}｜{self.source}" if self.source else label


@dataclass
class ModuleGroup:
    """按模块分组的一组条目。"""

    key: str
    title: str
    description: str
    items: list[Item] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.items)

    def origin_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item.origin] = counts.get(item.origin, 0) + 1
        return counts


def _files(folder: Path, patterns: tuple[str, ...] = ("*",)) -> list[Path]:
    if not folder.exists():
        return []
    found: list[Path] = []
    for pattern in patterns:
        found += [p for p in folder.glob(pattern) if p.is_file()]
    return sorted(set(found), key=lambda p: p.name.lower())


def _tag_extra(image: Path) -> str:
    """给图片补一个来源线索：扩充产物、采集帧、导入图片等。"""
    name = image.stem.lower()
    if "_flip" in name or name.endswith("_flip"):
        return "疑似数据扩充产物（_flip）"
    if name.startswith("cap"):
        return "采集保存的帧"
    return ""


def inventory() -> list[ModuleGroup]:
    """扫描各模块目录，生成可勾选删除的清单。"""
    config.ensure_dirs()
    arrivals = _load_arrivals()

    def make(path: Path, extra: str = "") -> Item:
        meta = arrivals.get(str(path))
        origin, source = origin_of(path, meta)
        detail = extra or _tag_extra(path)
        return Item(path=path, origin=origin, source=source, detail=detail)

    groups: list[ModuleGroup] = []

    # 1) 数据采集 / 数据处理：图片与标签
    images: list[Item] = []
    for path in _files(config.TRAIN_IMAGES) + _files(config.VAL_IMAGES):
        split = "train" if path.parent == config.TRAIN_IMAGES else "val"
        item = make(path, _tag_extra(path))
        item.detail = f"[{split}] " + (item.detail or "")
        images.append(item)
    for path in _files(config.RAW_IMAGES):
        item = make(path, "待整理区（images_raw）")
        images.append(item)
    groups.append(
        ModuleGroup(
            key="images",
            title="数据集图片",
            description="数据采集、图片导入、外部导入得到；勾选后可删除（可送回回收站）",
            items=images,
        )
    )

    labels: list[Item] = []
    for folder, split in ((config.TRAIN_LABELS, "train"), (config.VAL_LABELS, "val")):
        for path in _files(folder, ("*.txt",)):
            item = make(path, f"[{split}] 标注标签")
            labels.append(item)
    raw_labels = config.RAW_IMAGES.parent / "labels_raw"
    for path in _files(raw_labels, ("*.txt",)):
        labels.append(make(path, "[待整理] 标注标签"))
    groups.append(
        ModuleGroup(
            key="labels",
            title="标注标签",
            description="画框标注产生的 YOLO txt；删掉图片后这些标签就没用了",
            items=labels,
        )
    )

    # 2) 选择模型 / 模型测试：模型文件与推理截图
    model_items: list[Item] = []
    for path in _files(config.MODELS_DIR, ("*.pt",)):
        model_items.append(make(path, "模型库（models/）"))
    if config.APP_DIR != config.PROJECT_ROOT:
        for path in _files(config.APP_DIR, ("*.pt",)):
            model_items.append(make(path, "程序目录下的权重"))
    runs_detect = config.RUNS_DIR / "detect"
    if runs_detect.exists():
        for run_dir in sorted(p for p in runs_detect.iterdir() if p.is_dir()):
            for weights in sorted((run_dir / "weights").glob("*.pt")) if (run_dir / "weights").is_dir() else []:
                model_items.append(make(weights, f"训练输出（{run_dir.name}）"))
    groups.append(
        ModuleGroup(
            key="models",
            title="模型文件",
            description="训练产出的 best/last.pt 与导入的 .pt；删除会同时影响「选择模型」「模型测试」",
            items=model_items,
        )
    )

    captures = [make(p, "测试/推理保存的截图") for p in _files(config.CAPTURES_DIR)]
    groups.append(
        ModuleGroup(
            key="captures",
            title="模型测试截图",
            description="「模型测试」里点「保存标注结果」产生的图片",
            items=captures,
        )
    )

    # 3) 模型训练：训练输出目录（按目录整体删除，避免只删一半）
    runs: list[Item] = []
    if runs_detect.exists():
        for run_dir in sorted(p for p in runs_detect.iterdir() if p.is_dir()):
            count = sum(1 for _ in run_dir.rglob("*") if _.is_file())
            has_best = (run_dir / "weights" / "best.pt").exists()
            runs.append(
                make(
                    run_dir,
                    f"{count} 个文件" + ("，含 best.pt（已被「选择模型」收录）" if has_best else ""),
                )
            )
    groups.append(
        ModuleGroup(
            key="runs",
            title="训练输出目录",
            description="每次训练一个目录（权重、图表、results.csv）；按目录整删最安全",
            items=runs,
        )
    )

    return groups


# ---------------------------------------------------------------- 删除
@dataclass
class DeleteReport:
    files: int = 0
    dirs: int = 0
    bytes_freed: int = 0
    failed: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.files + self.dirs

    def summary(self) -> str:
        size = self.bytes_freed
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                size_text = f"{size:.1f} {unit}"
                break
            size /= 1024
        text = f"已删除 {self.files} 个文件"
        if self.dirs:
            text += f"、{self.dirs} 个目录"
        text += f"，释放约 {size_text}"
        if self.failed:
            text += f"，{len(self.failed)} 项失败"
        return text


def _audit(message: str) -> None:
    try:
        with AUDIT_FILE.open("a", encoding="utf-8") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    except OSError:
        pass


def delete_items(paths: list[Path], *, recycle: bool = True, reason: str = "手动删除") -> DeleteReport:
    """删除选中的文件/目录。recycle=True 时文件优先送回收站；目录用 shutil 删除。"""
    report = DeleteReport()
    files_to_recycle: list[Path] = []
    dirs_to_remove: list[Path] = []

    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        try:
            report.bytes_freed += (
                sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
                if path.is_dir()
                else path.stat().st_size
            )
        except OSError:
            pass
        if path.is_dir():
            dirs_to_remove.append(path)
        else:
            files_to_recycle.append(path)

    # 文件：优先回收站
    remaining = list(files_to_recycle)
    if recycle and files_to_recycle:
        moved = dataset.send_to_recycle_bin(files_to_recycle)
        if moved:
            remaining = []
            report.files += moved
    for path in remaining:
        try:
            path.unlink()
            report.files += 1
        except OSError as exc:
            report.failed.append(f"{path.name}: {exc}")

    for path in dirs_to_remove:
        try:
            shutil.rmtree(path)
            report.dirs += 1
        except OSError as exc:
            report.failed.append(f"{path.name}: {exc}")

    forget_arrivals(list(paths))
    # 训练/数据变动后清掉可能失效的缓存与幽灵模型设置
    for cache in (config.LABELS_DIR / "train.cache", config.LABELS_DIR / "val.cache"):
        cache.unlink(missing_ok=True)
    settings = config.load_settings()
    model_path = settings.get("model")
    if model_path and not Path(model_path).exists():
        settings["model"] = ""
        config.save_settings(settings)
        _audit("当前模型指向的文件已删除，已清空该设置")

    _audit(f"{reason}：{report.summary()}")
    for path in paths:
        _audit(f"    - {path}")
    return report


def delete_by_origin(origin: str, *, modules: list[str] | None = None, recycle: bool = True) -> DeleteReport:
    """按来源批量删除（例如“把所有引入的图片删掉”）。"""
    picked: list[Path] = []
    for group in inventory():
        if modules is not None and group.key not in modules:
            continue
        for item in group.items:
            if item.origin == origin:
                picked.append(item.path)
    return delete_items(picked, recycle=recycle, reason=f"按来源删除({ORIGIN_LABELS.get(origin, origin)})")
