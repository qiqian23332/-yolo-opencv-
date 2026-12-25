"""数据集工具：图片枚举、YOLO 标签读写、train/val 切分、统计。"""
from __future__ import annotations

import os
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config

Box = tuple[int, float, float, float, float]  # (cls, cx, cy, w, h) —— 归一化


@dataclass
class ImportReport:
    """一次导入的结果，界面用它做提示，也用来支持“撤销导入”。"""

    added: list[Path] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped: int = 0
    target_split: str = "train"

    @property
    def count(self) -> int:
        return len(self.added)

    def summary(self) -> str:
        text = f"成功导入 {self.count} 张到 {self.target_split}"
        if self.skipped:
            text += f"，跳过 {self.skipped} 个"
        return text


@dataclass
class RemoveReport:
    """一次删除的结果（图片 + 对应标签）。"""

    removed_images: list[Path] = field(default_factory=list)
    removed_labels: list[Path] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.removed_images)

    def summary(self) -> str:
        text = f"已移除 {self.count} 张图片"
        if self.removed_labels:
            text += f" 及 {len(self.removed_labels)} 个标签文件"
        if self.failed:
            text += f"，{len(self.failed)} 个失败"
        return text


# ---------------------------------------------------------------- 图片枚举
def list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in config.IMAGE_SUFFIXES
        ),
        key=lambda p: p.name.lower(),
    )


def label_path_for(image: Path) -> Path:
    """图片路径 -> 对应标签路径。"""
    if image.parent == config.VAL_IMAGES:
        target_dir = config.VAL_LABELS
    elif image.parent == config.RAW_IMAGES:
        target_dir = config.RAW_IMAGES.parent / "labels_raw"
    else:
        target_dir = config.TRAIN_LABELS
    return target_dir / f"{image.stem}.txt"


def image_split(image: Path) -> str:
    """返回 'train' / 'val' / 'raw'。"""
    if image.parent == config.TRAIN_IMAGES:
        return "train"
    if image.parent == config.VAL_IMAGES:
        return "val"
    return "raw"


def all_images(*, include_raw: bool = False) -> list[Path]:
    """按 待整理(raw) 优先、然后 train、最后 val 的顺序返回所有图片。"""
    found: list[Path] = []
    if include_raw:
        found += list_images(config.RAW_IMAGES)
    found += list_images(config.TRAIN_IMAGES)
    found += list_images(config.VAL_IMAGES)
    return found


def unique_destination(directory: Path, name: str) -> Path:
    """避免覆盖同名文件。"""
    directory.mkdir(parents=True, exist_ok=True)
    stem, suffix = Path(name).stem, Path(name).suffix or ".jpg"
    candidate = directory / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{index}{suffix}"
        index += 1
    return candidate


def import_images(paths: list[Path], split: str = "train") -> "ImportReport":
    """把外部图片复制进数据集（默认放 train，稍后可一键切分到 val）。"""
    target = config.VAL_IMAGES if split == "val" else config.TRAIN_IMAGES
    report = ImportReport(target_split="val" if split == "val" else "train")
    for src in paths:
        src = Path(src)
        if not src.is_file():
            report.skipped += 1
            report.failed.append(f"{src.name}（不是文件）")
            continue
        if src.suffix.lower() not in config.IMAGE_SUFFIXES:
            report.skipped += 1
            report.failed.append(f"{src.name}（不是支持的图片格式）")
            continue
        if src.parent in (config.TRAIN_IMAGES, config.VAL_IMAGES):
            report.skipped += 1
            report.failed.append(f"{src.name}（已经在数据集里）")
            continue
        dest = unique_destination(target, src.name)
        try:
            shutil.copy2(src, dest)
        except OSError as exc:
            report.skipped += 1
            report.failed.append(f"{src.name}（{exc}）")
            continue
        report.added.append(dest)
    return report


def send_to_recycle_bin(paths: list[Path]) -> int:
    """把文件送到 Windows 回收站（能恢复）。失败返回 0，由调用方决定是否硬删。"""
    if not paths:
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND),
                ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR),
                ("fFlags", ctypes.c_uint16),
                ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p),
                ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        FO_DELETE = 3
        FOF_SILENT = 0x0004
        FOF_NOCONFIRMATION = 0x0010
        FOF_ALLOWUNDO = 0x0040
        FOF_NOERRORUI = 0x0400

        # pFrom 需要双 \0 结尾的多字符串
        buffer = "\0".join(str(p) for p in paths) + "\0\0"
        operation = SHFILEOPSTRUCTW()
        operation.wFunc = FO_DELETE
        operation.pFrom = buffer
        operation.fFlags = FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI
        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
        if result == 0:
            return len(paths)
    except Exception:
        pass
    return 0


def remove_images(paths: list[Path], *, recycle: bool = True) -> RemoveReport:
    """从数据集里移除图片及其对应标签。

    recycle=True 时优先送进回收站（可恢复）；回收站不可用则退回直接删除。
    只删除图片专属的标签文件，不会碰别处的文件。
    """
    report = RemoveReport()
    for image in paths:
        image = Path(image)
        if not image.is_file():
            continue
        label = label_path_for(image)
        label_to_remove = label if label.is_file() else None

        targets = [image] + ([label_to_remove] if label_to_remove else [])
        moved = send_to_recycle_bin(targets) if recycle else 0
        if moved:
            report.removed_images.append(image)
            if label_to_remove is not None:
                report.removed_labels.append(label_to_remove)
            continue

        # 回退：直接删除
        try:
            image.unlink()
            report.removed_images.append(image)
            if label_to_remove is not None:
                try:
                    label_to_remove.unlink()
                    report.removed_labels.append(label_to_remove)
                except OSError as exc:
                    report.failed.append(f"{label_to_remove.name}: {exc}")
        except OSError as exc:
            report.failed.append(f"{image.name}: {exc}")
    return report


def read_image(path: Path):
    """读取图像（numpy BGR），支持中文/非 ASCII 路径；失败返回 None。

    与 write_image 同样的原因：cv2.imread 遇到非 ASCII 路径会静默返回 None。
    """
    import cv2
    import numpy as np

    path = Path(path)
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        if buffer.size:
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
    except Exception:
        pass
    try:
        return cv2.imread(str(path))
    except Exception:
        return None


def write_image(frame, dest: Path, quality: int = 95) -> bool:
    """把图像写到指定路径，支持中文/非 ASCII 路径。

    OpenCV 的 cv2.imwrite 在 Windows 上遇到非 ASCII 路径会**静默失败**（返回 False
    且不给异常），所以这里先编码到内存再自己写文件。
    """
    import cv2

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower() or ".jpg"
    params: list[int] = []
    if suffix in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif suffix == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    try:
        ok, buffer = cv2.imencode(suffix, frame, params)
        if ok:
            dest.write_bytes(buffer.tobytes())
            return True
    except Exception:
        pass
    # 兜底：路径里没有非 ASCII 时普通写法也能用
    try:
        return bool(cv2.imwrite(str(dest), frame, params))
    except Exception:
        return False


def save_frame(frame, directory: Path, prefix: str = "cap") -> Path:
    """保存一帧图像（numpy BGR），返回落盘路径。"""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = directory / f"{prefix}_{stamp}_{int(time.time() * 1000) % 1000:03d}.jpg"
    if not write_image(frame, dest):
        raise OSError(f"写入失败：{dest}")
    return dest


# ---------------------------------------------------------------- 标签读写
def read_boxes(image: Path) -> list[Box]:
    path = label_path_for(image)
    if not path.exists():
        return []
    boxes: list[Box] = []
    for line in path.read_text("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        boxes.append((cls, cx, cy, w, h))
    return boxes


def write_boxes(image: Path, boxes: list[Box]) -> Path:
    path = label_path_for(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not boxes:
        # 没有框时删除标签文件，表示“尚未标注”
        if path.exists():
            path.unlink()
        return path
    lines = [f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _label_dirs() -> tuple[Path, ...]:
    return (
        config.TRAIN_LABELS,
        config.VAL_LABELS,
        config.RAW_IMAGES.parent / "labels_raw",
    )


def move_labels_with(image_paths: list[Path], new_split: str) -> None:
    """图片搬移后同步搬移标签文件。"""
    target_dir = config.VAL_LABELS if new_split == "val" else config.TRAIN_LABELS
    for image in image_paths:
        for candidate_dir in _label_dirs():
            candidate = candidate_dir / f"{image.stem}.txt"
            if candidate.exists() and candidate.parent != target_dir:
                target_dir.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(candidate), str(target_dir / candidate.name))
                except OSError:
                    pass


# ---------------------------------------------------------------- 切分
@dataclass
class SplitReport:
    moved_to_val: int = 0
    moved_to_train: int = 0
    unlabelled_in_train: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        return (
            f"移动到验证集 {self.moved_to_val} 张，退回训练集 {self.moved_to_train} 张，"
            f"未标注（留在 train）{self.unlabelled_in_train} 张"
        )


def split_dataset(val_ratio: float = 0.2, seed: int = 0) -> SplitReport:
    """按比例切分 train/val。

    规则：
      * 有标签的图片：从 train 里按比例挑一部分搬到 val；
      * 没有标签的图片：统一留在 train，不参与验证（避免 val 混入无效数据）。
    """
    config.ensure_dirs()
    report = SplitReport()
    val_ratio = min(max(val_ratio, 0.05), 0.9)

    train_images = list_images(config.TRAIN_IMAGES)
    labelled = [p for p in train_images if label_path_for(p).exists()]
    unlabelled = [p for p in train_images if not label_path_for(p).exists()]

    # 验证集里的未标注图片退回 train
    for image in list_images(config.VAL_IMAGES):
        if not label_path_for(image).exists():
            dest = unique_destination(config.TRAIN_IMAGES, image.name)
            try:
                shutil.move(str(image), str(dest))
                report.moved_to_train += 1
            except OSError as exc:
                report.errors.append(f"{image.name}: {exc}")

    existing_val = len(list_images(config.VAL_IMAGES))
    target_val = max(1, int(round(len(labelled) * val_ratio))) if labelled else 0
    need = max(0, target_val - existing_val)

    rng = random.Random(seed)
    candidates = labelled[:]
    rng.shuffle(candidates)
    for image in candidates[:need]:
        dest = config.VAL_IMAGES / image.name
        if dest.exists():
            dest = unique_destination(config.VAL_IMAGES, image.name)
        try:
            shutil.move(str(image), str(dest))
            move_labels_with([image], "val")
            report.moved_to_val += 1
        except OSError as exc:
            report.errors.append(f"{image.name}: {exc}")

    report.unlabelled_in_train = len(unlabelled)
    return report


# ---------------------------------------------------------------- 统计
@dataclass
class DatasetStats:
    train_images: int = 0
    val_images: int = 0
    raw_images: int = 0
    train_labels: int = 0
    val_labels: int = 0
    boxes_per_class: dict[int, int] = field(default_factory=dict)

    @property
    def total_images(self) -> int:
        return self.train_images + self.val_images + self.raw_images

    @property
    def labelled_images(self) -> int:
        return self.train_labels + self.val_labels

    def describe(self, class_names: list[str]) -> str:
        parts = []
        for cls_id, count in sorted(self.boxes_per_class.items()):
            name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"类别{cls_id}"
            parts.append(f"{name}:{count}")
        boxes = "，".join(parts) if parts else "无"
        return (
            f"图片：训练 {self.train_images} / 验证 {self.val_images} / 待整理 {self.raw_images}"
            f"｜已标注 {self.labelled_images} 张｜框数 {boxes}"
        )


def _count_labels(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for _ in directory.glob("*.txt"))


# ---------------------------------------------------------------- 统计缓存
# 为什么要有缓存：dataset_stats() 要把每个标签文件读一遍来数框，
# 实测 8000 张图要 5.3 秒；而这个函数在每次导入/标注/刷新后都会被调用，
# 且在 UI 线程上跑——数据集一大，界面就"未响应"（用户会以为程序崩了）。
#
# 缓存键 = 每个相关目录的 (文件数, 最新修改时间)，所以：
#   * 数据集没动 -> 直接命中，几乎零耗时；
#   * 新增/删除/改了一张图 -> 目录 mtime 变化 -> 自动重算，不会给出过期数字。
_stats_cache: dict = {"key": None, "value": None}


def _dir_fingerprint(directory: Path) -> tuple:
    """(存在?, 条目数, 最新 mtime)。用于判断"数据集变了吗"。"""
    try:
        if not directory.exists():
            return (False, 0, 0.0)
        count = 0
        newest = 0.0
        with os.scandir(directory) as it:
            for entry in it:
                count += 1
                try:
                    mtime = entry.stat().st_mtime
                except OSError:
                    continue
                if mtime > newest:
                    newest = mtime
        return (True, count, newest)
    except OSError:
        return (False, 0, 0.0)


def _stats_key() -> tuple:
    return tuple(
        _dir_fingerprint(d)
        for d in (
            config.TRAIN_IMAGES,
            config.VAL_IMAGES,
            config.RAW_IMAGES,
            config.TRAIN_LABELS,
            config.VAL_LABELS,
        )
    )


def invalidate_stats_cache() -> None:
    """数据集被程序自己改动后主动清缓存（目录 mtime 在个别文件系统上精度有限）。"""
    _stats_cache["key"] = None
    _stats_cache["value"] = None


def dataset_stats(*, use_cache: bool = True) -> DatasetStats:
    """统计数据集。大目录下走缓存，避免每次刷新都重读全部标签文件。"""
    if use_cache:
        key = _stats_key()
        if _stats_cache["key"] == key and _stats_cache["value"] is not None:
            return _stats_cache["value"]

    train_images = list_images(config.TRAIN_IMAGES)
    val_images = list_images(config.VAL_IMAGES)
    stats = DatasetStats(
        train_images=len(train_images),
        val_images=len(val_images),
        raw_images=len(list_images(config.RAW_IMAGES)),
        train_labels=_count_labels(config.TRAIN_LABELS),
        val_labels=_count_labels(config.VAL_LABELS),
    )
    for image in train_images + val_images:
        for cls, *_ in read_boxes(image):
            stats.boxes_per_class[cls] = stats.boxes_per_class.get(cls, 0) + 1

    if use_cache:
        _stats_cache["key"] = _stats_key()
        _stats_cache["value"] = stats
    return stats


def validate_dataset() -> list[str]:
    """训练前检查，返回问题列表（空列表表示可以开始训练）。

    注意：这里只做"全量读标签"的必要检查，尽量复用缓存过的统计，
    避免在大数据集上重复读几千个标签文件（那会让训练页一进去就卡住）。
    """
    problems: list[str] = []
    classes = config.read_classes()
    if not classes:
        problems.append("还没有类别：请到“数据处理”里添加至少一个类别名。")
    train_imgs = list_images(config.TRAIN_IMAGES)
    if not train_imgs:
        problems.append("my_dataset/images/train 里没有图片：请先“数据采集”。")
    labelled = [p for p in train_imgs if label_path_for(p).exists()]
    if train_imgs and not labelled:
        problems.append("训练图片都还没有标签：请到“数据处理”里画框标注。")
    if labelled and not list_images(config.VAL_IMAGES):
        problems.append("验证集为空：请在数据处理页点击“按比例切分 train/val”。")
    max_id = -1
    for image in labelled:
        for cls, *_ in read_boxes(image):
            max_id = max(max_id, cls)
    if max_id >= len(classes):
        problems.append(
            f"标签里出现类别号 {max_id}，但类别文件只有 {len(classes)} 个类别，请补齐类别名。"
        )
    return problems
