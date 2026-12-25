"""读取「外部数据集」：把别人给的/网上下的数据集解析成统一结构，再导入本程序。

支持的主流格式：
  1. YOLO txt 目录：images/ + labels/（可选 train/val 子目录）
  2. YOLO 数据配置文件：data.yaml / *.yaml（含 path、train、val、names）
  3. COCO 标注 JSON：annotations.json / instances_*.json + 图片目录
  4. 只有图片没有标注：提示用户去标注

设计要点：
  * 类别按**名字**对齐：外部类别名与本程序 classes.txt 同名则复用同一个编号，
    只有真正新增的类别才追加编号。这样绝大多数情况下标签里的类别号不用改写，
    撤销导入后也不会打乱已有标签。
  * 是否带标注、train/val 怎么分，都交给调用方（GUI）决定，这里只做解析与落盘。
"""
from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import config, dataset

SPLIT_NAMES = {
    "train": "train", "training": "train", "trainset": "train",
    "val": "val", "valid": "val", "validation": "val", "valset": "val",
    "test": "val", "eval": "val", "testing": "val",
}

YAML_CANDIDATES = ("data.yaml", "data.yml", "dataset.yaml", "dataset.yml", "my_data.yaml")
COCO_CANDIDATES = (
    "annotations.json", "instances.json", "instances_train.json", "instances_val.json",
    "labels.json", "coco.json", "train.json", "val.json",
)


@dataclass
class ExtItem:
    """外部数据集里的一张图。"""

    image: Path
    label: Path | None = None
    split: str | None = None          # train / val / None（未知）


@dataclass
class DetectResult:
    """识别结果。"""

    fmt: str = ""                     # yolo_dir / yolo_yaml / coco / images_only
    root: Path | None = None
    classes: list[str] = field(default_factory=list)
    items: list[ExtItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    format_label: str = ""

    @property
    def count(self) -> int:
        return len(self.items)

    @property
    def labelled(self) -> int:
        return sum(1 for item in self.items if item.label is not None)

    @property
    def split_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            key = item.split or "未指定"
            counts[key] = counts.get(key, 0) + 1
        return counts


@dataclass
class ImportPlan:
    """导入计划（GUI 里用户选好之后的参数）。"""

    target: str = "auto"              # train / val / auto
    val_ratio: float = 0.2
    only_labelled: bool = True
    copy_labels: bool = True


@dataclass
class ExternalImportReport:
    imported: list[Path] = field(default_factory=list)
    label_files: list[Path] = field(default_factory=list)
    added_classes: list[str] = field(default_factory=list)
    skipped_unlabelled: int = 0
    failed: list[str] = field(default_factory=list)
    detected: DetectResult | None = None
    cancelled: bool = False           # 用户中途取消
    remaining: int = 0                # 取消时还剩多少张没导

    @property
    def count(self) -> int:
        return len(self.imported)

    @property
    def train_count(self) -> int:
        return sum(1 for p in self.imported if p.parent == config.TRAIN_IMAGES)

    @property
    def val_count(self) -> int:
        return sum(1 for p in self.imported if p.parent == config.VAL_IMAGES)

    @property
    def class_names(self) -> list[str]:
        return config.read_classes()

    def class_mapping_text(self) -> str:
        """外部类别 -> 本程序编号的对照说明。"""
        if self.detected is None:
            return ""
        names = self.class_names
        lines = []
        for old_id, name in enumerate(self.detected.classes):
            new_id = names.index(name) if name in names else -1
            tag = "已存在" if name in self.added_classes else "复用"
            if name in self.added_classes:
                tag = "新增"
            lines.append(f"  {old_id} {name} → {new_id}（{tag}）")
        return "\n".join(lines)

    def summary(self) -> str:
        parts = [f"导入 {self.count} 张（训练 {self.train_count} / 验证 {self.val_count}）"]
        if self.label_files:
            parts.append(f"标签 {len(self.label_files)} 个")
        if self.added_classes:
            parts.append("新增类别：" + "、".join(self.added_classes))
        if self.skipped_unlabelled:
            parts.append(f"跳过无标注 {self.skipped_unlabelled} 张")
        if self.cancelled:
            parts.append(f"⚠ 已按你的要求中止，还有 {self.remaining} 张没导")
        if self.failed:
            parts.append(f"失败 {len(self.failed)} 个")
        return "；".join(parts)


# ---------------------------------------------------------------- 识别
def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in config.IMAGE_SUFFIXES),
        key=lambda p: p.name.lower(),
    )


def _labels_for(images: list[Path], label_dirs: list[Path]) -> dict[str, Path]:
    """按文件名主干给图片找标签文件。"""
    index: dict[str, Path] = {}
    for directory in label_dirs:
        if not directory.is_dir():
            continue
        for path in directory.glob("*.txt"):
            index.setdefault(path.stem.lower(), path)
    found: dict[str, Path] = {}
    for image in images:
        hit = index.get(image.stem.lower())
        if hit is not None:
            found[str(image)] = hit
    return found


def _yaml_load(path: Path) -> dict:
    import yaml

    try:
        data = yaml.safe_load(path.read_text("utf-8-sig", errors="ignore"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _names_from_yaml(data: dict) -> list[str]:
    names = data.get("names")
    if isinstance(names, dict):
        try:
            ordered = sorted(((int(k), str(v)) for k, v in names.items()), key=lambda kv: kv[0])
            return [v for _, v in ordered]
        except Exception:
            return [str(v) for _, v in sorted(names.items())]
    if isinstance(names, list):
        return [str(v) for v in names]
    return []


def _resolve_yaml_paths(root: Path, data: dict) -> tuple[Path, list[tuple[str, Path]]]:
    """解析 yaml 里的 path/train/val，返回 (数据集根, [(split, 目录)])。"""
    base = root
    raw_path = data.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path.strip())
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        if candidate.exists():
            base = candidate
    splits: list[tuple[str, Path]] = []
    for key, split in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "val")):
        value = data.get(key)
        if not value:
            continue
        candidates = value if isinstance(value, list) else [value]
        for item in candidates:
            folder = Path(str(item))
            if not folder.is_absolute():
                folder = (base / folder).resolve()
            if folder.exists():
                splits.append((split, folder))
    return base, splits


def _split_from_name(name: str) -> str | None:
    return SPLIT_NAMES.get(name.lower())


def _images_with_splits(root: Path) -> list[ExtItem]:
    """把 images/ 与 labels/ 结构（含 train/val 子目录）扫成条目。"""
    items: list[ExtItem] = []
    images_root = None
    labels_root = None
    for folder in root.iterdir() if root.is_dir() else []:
        if folder.is_dir() and folder.name.lower() in ("images", "image", "imgs"):
            images_root = folder
        elif folder.is_dir() and folder.name.lower() in ("labels", "label", "annotations"):
            labels_root = folder

    # 情形 A：images/ 下有 train、val 子目录
    if images_root is not None:
        subs = [d for d in images_root.iterdir() if d.is_dir()]
        sub_splits = [(d, _split_from_name(d.name)) for d in subs]
        has_split_dirs = any(split for _, split in sub_splits)
        if has_split_dirs:
            for folder, split in sub_splits:
                if split is None:
                    continue
                sibling = None
                if labels_root is not None:
                    candidate = labels_root / folder.name
                    if candidate.is_dir():
                        sibling = candidate
                imgs = _list_images(folder)
                mapping = _labels_for(imgs, [sibling] if sibling else [])
                for image in imgs:
                    items.append(ExtItem(image=image, label=mapping.get(str(image)), split=split))
            return items
        # 情形 B：images/ 直接放图，labels/ 直接放标签
        imgs = _list_images(images_root)
        mapping = _labels_for(imgs, [labels_root] if labels_root else [])
        for image in imgs:
            items.append(ExtItem(image=image, label=mapping.get(str(image)), split=None))
        return items

    # 情形 C：根目录直接是 train/ val/ 各自含图片
    for folder in root.iterdir() if root.is_dir() else []:
        if not folder.is_dir():
            continue
        split = _split_from_name(folder.name)
        if split is None:
            continue
        imgs = _list_images(folder)
        mapping = _labels_for(imgs, [folder, folder.parent / "labels" / folder.name])
        for image in imgs:
            items.append(ExtItem(image=image, label=mapping.get(str(image)), split=split))
    if items:
        return items

    # 情形 D：根目录平铺图片
    imgs = _list_images(root)
    mapping = _labels_for(imgs, [root, root / "labels"])
    for image in imgs:
        items.append(ExtItem(image=image, label=mapping.get(str(image)), split=None))
    return items


def detect(root: Path) -> DetectResult:
    """识别给定目录是什么格式的外部数据集。"""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"不是文件夹：{root}")

    # 0) 先按根目录自己的“权威标识”判断：data.yaml / COCO json / images+labels。
    #    只有这些都没有、而下一层又明显是多个数据集时，才认为是“父目录”。
    root_names = {p.name.lower() for p in root.iterdir()}
    has_root_marker = (
        {"images", "labels"} <= root_names
        or any(name in root_names for name in YAML_CANDIDATES)
        or any(name in root_names for name in COCO_CANDIDATES)
        or bool([p for p in root.glob("*.yaml")] + [p for p in root.glob("*.yml")])
    )
    if not has_root_marker:
        sub_datasets = [
            child for child in root.iterdir()
            if child.is_dir() and _looks_like_dataset(child)
        ]
        if len(sub_datasets) > 1:
            return DetectResult(
                fmt="",
                root=root,
                format_label="这是一个包含多个数据集的父目录",
                warnings=[
                    "该目录下有多个数据集子文件夹，请选择其中一个："
                    + "、".join(p.name for p in sub_datasets[:4])
                ],
            )

    # 1) YOLO 数据配置文件
    yaml_files = [root / name for name in YAML_CANDIDATES if (root / name).is_file()]
    yaml_files += [p for p in root.glob("*.yaml")] + [p for p in root.glob("*.yml")]
    seen: set[Path] = set()
    for yaml_path in yaml_files:
        if yaml_path in seen:
            continue
        seen.add(yaml_path)
        data = _yaml_load(yaml_path)
        if not data:
            continue
        classes = _names_from_yaml(data)
        base, splits = _resolve_yaml_paths(root, data)
        if not splits and not classes:
            continue
        items: list[ExtItem] = []
        for split, folder in splits:
            # folder 可能是 images/train 目录，也可能是一堆图片
            if folder.is_dir():
                imgs = _list_images(folder)
                if not imgs:
                    imgs = _list_images(folder / "images")
                label_dirs = []
                if folder.name in ("train", "val", "valid", "test"):
                    label_dirs.append(folder.parent.parent / "labels" / folder.name)
                label_dirs += [folder, folder / "labels", folder.parent / "labels"]
                mapping = _labels_for(imgs, label_dirs)
                for image in imgs:
                    items.append(ExtItem(image=image, label=mapping.get(str(image)), split=split))
        if items:
            return DetectResult(
                fmt="yolo_yaml",
                root=root,
                classes=classes,
                items=items,
                format_label=f"YOLO 配置 {yaml_path.name}",
            )

    # 2) COCO
    coco = _detect_coco_simple(root)
    if coco is not None:
        return coco

    # 3) YOLO 目录结构
    items = _images_with_splits(root)
    if items:
        classes = config.read_classes() if any(i.label for i in items) else []
        return DetectResult(
            fmt="yolo_dir",
            root=root,
            classes=classes,
            items=items,
            format_label="YOLO 目录（images/ + labels/）",
        )

    return DetectResult(fmt="", root=root, format_label="未识别出数据集格式")


def _detect_coco_simple(root: Path) -> DetectResult | None:
    """COCO：解析 JSON，并把框写成 YOLO txt 落到临时目录，返回带标注的条目。

    只在**本层和下一层**找标注 JSON，不做无限递归：否则把多个数据集放在同一个
    父目录下时，会误把子数据集的 json 当成父目录自己的数据集（已实测踩过）。
    """
    children = [c for c in root.iterdir() if c.is_dir()] if root.is_dir() else []

    def _collect(base: Path) -> list[Path]:
        found: list[Path] = []
        for pattern in COCO_CANDIDATES:
            found += [p for p in base.glob(pattern) if p.is_file()]
        return found

    candidates = _collect(root)
    if not candidates:
        for child in children:
            candidates += _collect(child)
    if not candidates:
        pool = list(root.glob("*.json"))
        for child in children:
            pool += list(child.glob("*.json"))
        candidates = [
            p for p in pool if "instance" in p.name.lower() or "annot" in p.name.lower()
        ]
    if not candidates:
        return None

    payload = None
    json_path = None
    for path in sorted(candidates, key=lambda p: p.stat().st_size, reverse=True):
        try:
            data = json.loads(path.read_text("utf-8-sig", errors="ignore"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("images") and data.get("annotations"):
            payload, json_path = data, path
            break
    if payload is None or json_path is None:
        return None

    categories = sorted(payload.get("categories") or [], key=lambda c: c.get("id", 0))
    classes = [str(c.get("name", f"class{i}")) for i, c in enumerate(categories)]
    cat_index = {int(c.get("id", i)): i for i, c in enumerate(categories)}

    # 图片：按 file_name 在本层与下一层找（同样不做无限递归）
    file_index: dict[str, Path] = {}
    search_bases = [root] + [c for c in root.iterdir() if c.is_dir()] if root.is_dir() else [root]
    for base in search_bases:
        for path in base.iterdir():
            if path.is_file() and path.suffix.lower() in config.IMAGE_SUFFIXES:
                file_index.setdefault(path.name.lower(), path)
        for sub in (p for p in base.iterdir() if p.is_dir()):
            for path in sub.iterdir():
                if path.is_file() and path.suffix.lower() in config.IMAGE_SUFFIXES:
                    file_index.setdefault(path.name.lower(), path)

    per_image: dict[int, list[dict]] = {}
    for annotation in payload["annotations"]:
        per_image.setdefault(int(annotation.get("image_id", -1)), []).append(annotation)

    temp = config.PROJECT_ROOT / "_external_coco_labels"
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True, exist_ok=True)

    items: list[ExtItem] = []
    warnings: list[str] = []
    for image_info in payload["images"]:
        name = str(image_info.get("file_name", ""))
        path = file_index.get(name.lower()) or file_index.get(Path(name).name.lower())
        if path is None:
            warnings.append(f"找不到图片：{name}")
            continue
        width = float(image_info.get("width") or 0)
        height = float(image_info.get("height") or 0)
        lines: list[str] = []
        for annotation in per_image.get(int(image_info.get("id", -1)), []):
            bbox = annotation.get("bbox")
            if not bbox or len(bbox) < 4 or not width or not height:
                continue
            x, y, w, h = (float(v) for v in bbox[:4])
            if w <= 0 or h <= 0:
                continue
            cls = cat_index.get(int(annotation.get("category_id", 0)), 0)
            cx = (x + w / 2) / width
            cy = (y + h / 2) / height
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")
        label_path = None
        if lines:
            # 用图片所在子目录名 + 文件名主干，避免不同子目录同名图片互相覆盖
            tag = f"{path.parent.name}_" if _split_from_name(path.parent.name) is None else ""
            label_path = temp / f"{tag}{path.stem}.txt"
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        split = _split_from_name(path.parent.name)
        items.append(ExtItem(image=path, label=label_path, split=split))

    if not items:
        return None
    return DetectResult(
        fmt="coco",
        root=root,
        classes=classes,
        items=items,
        warnings=warnings[:10],
        format_label=f"COCO JSON（{json_path.name}）",
    )


# ---------------------------------------------------------------- 导入
def import_external(
    detected: DetectResult,
    plan: ImportPlan,
    on_progress=None,
    should_cancel=None,
) -> ExternalImportReport:
    """按计划把外部数据集导入本程序的数据集目录。

    参数
    ----
    on_progress : callable(done, total, name) 或 None
        每导入若干张回调一次，供界面显示进度条。**必须很轻**：
        它可能在后台线程里被调用，不要在里面直接碰 Qt 控件。
    should_cancel : callable() -> bool 或 None
        返回 True 时尽快停止（已导入的部分保留，报告里记下 remaining）。
    """
    config.ensure_dirs()
    report = ExternalImportReport(detected=detected)

    items = detected.items
    if plan.only_labelled:
        labelled = [item for item in items if item.label is not None]
        report.skipped_unlabelled = len(items) - len(labelled)
        items = labelled
    if not items:
        return report

    # 1) 类别按名字对齐：同名复用编号，新的追加
    classes = config.read_classes()
    mapping: dict[int, int] = {}
    for old_id, name in enumerate(detected.classes):
        if name in classes:
            mapping[old_id] = classes.index(name)
        else:
            classes.append(name)
            mapping[old_id] = len(classes) - 1
            report.added_classes.append(name)
    if detected.classes:
        config.write_classes(classes)

    # 2) 决定每张图去 train 还是 val
    rng = random.Random(0)
    ordered = list(items)
    if plan.target == "auto":
        rng.shuffle(ordered)

    total = len(ordered)
    val_target = int(round(total * min(max(plan.val_ratio, 0.05), 0.9))) if plan.target == "auto" else 0

    for index, item in enumerate(ordered):
        # 每 25 张报一次进度：太频繁会拖慢（信号/重绘开销），太稀疏进度条会一顿一顿
        if on_progress is not None and (index % 25 == 0 or index == total - 1):
            try:
                on_progress(index, total, item.image.name)
            except Exception:
                pass
        if should_cancel is not None:
            try:
                if should_cancel():
                    report.cancelled = True
                    report.remaining = total - index
                    break
            except Exception:
                pass

        if plan.target == "train":
            split = "train"
        elif plan.target == "val":
            split = "val"
        else:
            # auto：优先尊重外部数据自带的 train/val 划分，其次按比例
            if item.split in ("train", "val"):
                split = item.split
            else:
                split = "val" if index < val_target else "train"

        image_dir = config.VAL_IMAGES if split == "val" else config.TRAIN_IMAGES
        label_dir = config.VAL_LABELS if split == "val" else config.TRAIN_LABELS
        try:
            dest_image = dataset.unique_destination(image_dir, item.image.name)
            shutil.copy2(item.image, dest_image)
        except OSError as exc:
            report.failed.append(f"{item.image.name}: {exc}")
            continue
        report.imported.append(dest_image)

        if plan.copy_labels and item.label is not None and item.label.is_file():
            try:
                lines = []
                for line in item.label.read_text("utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        old_cls = int(float(parts[0]))
                    except ValueError:
                        continue
                    new_cls = mapping.get(old_cls, old_cls)
                    lines.append(
                        f"{new_cls} " + " ".join(f"{float(v):.6f}" for v in parts[1:5])
                    )
                if lines:
                    label_dir.mkdir(parents=True, exist_ok=True)
                    dest_label = label_dir / f"{dest_image.stem}.txt"
                    dest_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    report.label_files.append(dest_label)
            except OSError as exc:
                report.failed.append(f"{item.label.name}: {exc}")

    # 清掉迁移过程中可能留下的缓存，避免 ultralytics 用到旧索引
    for cache in (config.LABELS_DIR / "train.cache", config.LABELS_DIR / "val.cache"):
        cache.unlink(missing_ok=True)
    return report


def scan_candidates(root: Path) -> list[Path]:
    """在给定目录里/下一层找像数据集的位置，供界面选择。"""
    root = Path(root)
    found: list[Path] = []
    if _looks_like_dataset(root):
        found.append(root)
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and _looks_like_dataset(child):
                found.append(child)
    return found


def _looks_like_dataset(path: Path) -> bool:
    """这个目录是否**像一个数据集的根**（而不是数据集内部的 images/labels 子目录）。

    判定必须严格，否则 images/、labels/ 这类子目录会被误当成独立数据集，
    导致父目录被误判成“含多个数据集”。
    """
    if not path.is_dir():
        return False
    names = {p.name.lower() for p in path.iterdir()}
    if {"images", "labels"} <= names:          # 标准 YOLO 目录结构
        return True
    if any(name in names for name in YAML_CANDIDATES):   # data.yaml 等
        return True
    if any(name in names for name in COCO_CANDIDATES):   # COCO 标注 json
        return True
    # train/ val/ 子目录：必须各自带 images+labels 才算独立数据集根，
    # 光有图片的 train/ 不算（否则 Roboflow 的 train/{images,labels} 结构会被
    # 误判成“父目录含多个数据集”）。
    split_dirs = [p for p in path.iterdir() if p.is_dir() and _split_from_name(p.name)]
    if not split_dirs:
        return False
    for directory in split_dirs:
        nested = {p.name.lower() for p in directory.iterdir()}
        if {"images", "labels"} <= nested:
            return True
    return False
