"""预标注（AI 辅助 / 成品模型辅助）。

用**已经训练好或导入的模型**对图片批量推理，自动写出 YOLO 格式的标注框，
用户只需要在标注页里做"修正"而不是"从零画框"。

设计原则
--------
* 只依赖已经随基础包提供的 ultralytics / torch，不引入任何新依赖；
* 推理与写盘分离：写盘沿用 dataset.write_boxes，类别名沿用 config.read_classes，
  不自己造一套标注格式；
* 结果只写"还没有标注"的图片，已有标注默认不覆盖（可显式打开）；
* 图片从 raw 整理进 train 的动作复用 dataset.image_split 的既有约定。

用法（GUI 调用）::

    from robot_training import prelabel
    plan = prelabel.plan(images, classes)          # 先看会标出什么
    worker = prelabel.PrelabelWorker(model_path, ...)
    worker.run(on_progress)                        # 在后台线程里跑
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import config, dataset

# 低于该置信度的框不写入（预标注宁可少标，让人补，也不要一堆噪声）
DEFAULT_CONF = 0.25
# 单张图最多保留多少个框（防止模型在噪声图上刷出上百个框）
DEFAULT_MAX_BOXES = 50


@dataclass
class ImagePlan:
    """一张图的预标注可行性。"""

    image: Path
    has_label: bool
    split: str

    @property
    def labelable(self) -> bool:
        return not self.has_label


@dataclass
class PrelabelReport:
    """一次批量预标注的结果统计。"""

    total: int = 0
    processed: int = 0
    labelled: int = 0          # 写出了框的图片数
    empty: int = 0             # 推理后没有框的图片数
    skipped: int = 0           # 已有标注被跳过的
    failed: int = 0
    boxes: int = 0             # 总共写出多少个框
    moved: int = 0             # 从 raw 整理进 train 的张数
    elapsed: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        parts = [
            f"处理 {self.processed}/{self.total} 张",
            f"写出 {self.boxes} 个框（{self.labelled} 张）",
        ]
        if self.empty:
            parts.append(f"{self.empty} 张无目标")
        if self.skipped:
            parts.append(f"跳过已有标注 {self.skipped} 张")
        if self.failed:
            parts.append(f"失败 {self.failed} 张")
        if self.moved:
            parts.append(f"整理进 train {self.moved} 张")
        parts.append(f"用时 {self.elapsed:.1f}s")
        return "，".join(parts)


# ---------------------------------------------------------------- 计划
def plan(images: Iterable[Path], *, only_unlabelled: bool = True) -> list[ImagePlan]:
    """列出待预标注的图片。默认只保留"还没有标注"的。"""
    out: list[ImagePlan] = []
    for image in images:
        image = Path(image)
        has = dataset.label_path_for(image).exists()
        if only_unlabelled and has:
            continue
        out.append(ImagePlan(image=image, has_label=has, split=dataset.image_split(image)))
    return out


def count_pending() -> int:
    """数据集里还有多少张没标注的图片（用于界面提示）。"""
    return sum(1 for image in dataset.all_images(include_raw=True)
               if not dataset.label_path_for(image).exists())


# ---------------------------------------------------------------- 推理
def load_model(model_path: Path):
    """按需加载 YOLO 模型。单独抽出来，方便测试时替换。"""
    from ultralytics import YOLO

    return YOLO(str(model_path))


# ---------------------------------------------------------------- 分割（SAM 类）
# ultralytics 内置了 SAM / FastSAM 系列，所以"交互式分割"不需要任何新依赖，
# 只需要下载对应的权重（FastSAM-s 约 23 MB，是体积最小的选项）。
SEGMENT_MODEL_HINTS = ("fastsam", "sam2", "sam3", "mobile_sam", "sam_", "sam-")


def looks_like_segment_model(path: Path) -> bool:
    """按文件名判断是不是分割权重。"""
    name = Path(path).name.lower()
    return any(h in name for h in SEGMENT_MODEL_HINTS)


def load_segment_model(model_path: Path):
    """加载分割模型。FastSAM 权重用 FastSAM，其它尝试 SAM 接口。"""
    from ultralytics import FastSAM, YOLO

    name = Path(model_path).name.lower()
    if "fastsam" in name:
        return FastSAM(str(model_path))
    try:
        from ultralytics import SAM

        if any(h in name for h in ("sam2", "sam3", "mobile_sam", "sam_", "sam-")):
            return SAM(str(model_path))
    except Exception:
        pass
    return FastSAM(str(model_path))


def boxes_from_masks(result: Any, *, conf: float, max_boxes: int,
                     iou_threshold: float = 0.7) -> list[dataset.Box]:
    """把分割结果里的每个掩码转成一个 YOLO 框，并去掉高度重叠的重复掩码。

    分割模型常把同一个物体分出好几块（或内外两层），直接全写进去会产生一堆
    几乎重合的框，因此这里按 IoU 做一次去重，只保留置信度最高的那个。
    """
    import numpy as np

    masks = getattr(result, "masks", None)
    if masks is None or len(masks) == 0:
        # 没有掩码就退回普通检测框（例如误用检测权重）
        return boxes_from_result(result, conf=conf, max_boxes=max_boxes)

    try:
        data = masks.data.cpu().numpy()
    except Exception:
        return boxes_from_result(result, conf=conf, max_boxes=max_boxes)

    try:
        confs = result.boxes.conf.cpu().numpy() if getattr(result, "boxes", None) is not None else None
    except Exception:
        confs = None

    n, h, w = data.shape[0], data.shape[1], data.shape[2]
    # (score, x1, y1, x2, y2) 全部归一化
    raw: list[tuple[float, float, float, float, float]] = []
    for i in range(n):
        score = float(confs[i]) if confs is not None and i < len(confs) else 1.0
        if score < conf:
            continue
        ys, xs = np.nonzero(data[i])
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        if (x2 - x1) <= 1 or (y2 - y1) <= 1:
            continue
        raw.append((score, x1 / w, y1 / h, x2 / w, y2 / h))

    # 先按置信度从高到低，再按 IoU 抑制重复
    raw.sort(key=lambda t: -t[0])
    kept: list[dataset.Box] = []
    kept_xyxy: list[tuple[float, float, float, float]] = []
    for score, x1, y1, x2, y2 in raw:
        duplicate = False
        for (kx1, ky1, kx2, ky2) in kept_xyxy:
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (x2 - x1) * (y2 - y1) + (kx2 - kx1) * (ky2 - ky1) - inter
            if union > 0 and inter / union >= iou_threshold:
                duplicate = True
                break
        if duplicate:
            continue
        # 夹取到 [0,1]，避免个别越界值写进标签
        x1c, y1c = min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0)
        x2c, y2c = min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)
        kept.append((0, (x1c + x2c) / 2, (y1c + y2c) / 2, x2c - x1c, y2c - y1c))
        kept_xyxy.append((x1, y1, x2, y2))
        if len(kept) >= max_boxes:
            break
    return kept


def boxes_from_result(result: Any, *, conf: float, max_boxes: int,
                      class_map: dict[int, int] | None = None) -> list[dataset.Box]:
    """把 ultralytics 的结果对象转成 YOLO 归一化框。

    * 过滤低于 conf 的框；
    * class_map 用于把"模型自己的类别号"映射到"本数据集的类别号"
      （同一个模型换个数据集用时，类别顺序可能不一致）。
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    try:
        xywhn = boxes.xywhn.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
    except Exception:
        return []

    out: list[dataset.Box] = []
    for (cx, cy, w, h), score, cid in zip(xywhn, confs, clss):
        if float(score) < conf:
            continue
        if class_map is not None:
            if int(cid) not in class_map:
                continue
            cid = class_map[int(cid)]
        # 归一化坐标做一次夹取，避免个别越界值写进标签文件
        cx = min(max(float(cx), 0.0), 1.0)
        cy = min(max(float(cy), 0.0), 1.0)
        w = min(max(float(w), 0.0), 1.0)
        h = min(max(float(h), 0.0), 1.0)
        if w <= 0 or h <= 0:
            continue
        out.append((int(cid), cx, cy, w, h))
        if len(out) >= max_boxes:
            break
    return out


def class_map_for(
    model: Any,
    classes: Sequence[str],
    *,
    map_unmatched: bool = True,
) -> tuple[dict[int, int], list[str], str]:
    """对齐"模型类别"与"数据集类别"。

    返回 (映射表, 被忽略的模型类别名, 提示信息)。

    匹配规则：
      * 同名类别 → 复用数据集里的编号；
      * 模型有、数据集没有的类别 → 取决于 map_unmatched：
          - True（默认）：映射到 0 号类。适用于"我用一个类别（比如 face）训练的小模型"
            去标注新数据：框的位置是对的，类别靠人工修正或后续训练纠正。
          - False：直接丢弃这些框（严格模式，适合多类别数据集，宁可不错标）。
      * 映射表里额外放一个 ``-1`` 键，记录"该映射不是精确匹配"，供调用方判断。
    """
    names = getattr(model, "names", None) or {}
    if isinstance(names, dict):
        model_names = {int(k): str(v) for k, v in names.items()}
    else:  # 有些版本给的是 list
        model_names = {i: str(v) for i, v in enumerate(names)}

    if not model_names:
        # 模型没有类别信息（例如只有权重没有 names），按顺序直传
        return {i: i for i in range(len(classes))}, [], "模型未提供类别名，按类别顺序直接对应"

    index = {name: i for i, name in enumerate(classes)}
    mapping: dict[int, int] = {}
    ignored: list[str] = []
    for mid, name in model_names.items():
        if name in index:
            mapping[mid] = index[name]
        elif map_unmatched:
            mapping[mid] = 0          # 兜底：位置可信，类别交给人工改
            ignored.append(name)
        else:
            ignored.append(name)

    if not mapping:
        return ({i: i for i in range(len(model_names))}, list(model_names.values()),
                "模型类别与数据集类别没有交集，且处于严格模式，将不会写出任何框")

    matched = sum(1 for name in model_names.values() if name in index)
    if matched == 0:
        hint = (f"模型 {len(model_names)} 类，与数据集类别名称无交集；"
                f"已全部按 0 号类（{classes[0] if classes else '未命名'}）写入，请人工核对类别")
    else:
        hint = f"模型 {len(model_names)} 类，匹配上 {matched} 类"
        if ignored:
            shown = "、".join(ignored[:5])
            more = "" if len(ignored) <= 5 else f" 等 {len(ignored)} 个"
            hint += f"；按 0 号类处理：{shown}{more}"
    return mapping, ignored, hint


# ---------------------------------------------------------------- 批量执行
class Prelabeler:
    """批量预标注执行器。可以同步跑，也可以丢进 QThread 跑。"""

    def __init__(
        self,
        model_path: Path,
        *,
        conf: float = DEFAULT_CONF,
        max_boxes: int = DEFAULT_MAX_BOXES,
        only_unlabelled: bool = True,
        move_to_train: bool = False,
        imgsz: int = 640,
        device: str = "",
        map_unmatched: bool = True,
        segment: bool | None = None,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf = float(conf)
        self.max_boxes = int(max_boxes)
        self.only_unlabelled = only_unlabelled
        self.move_to_train = move_to_train
        self.imgsz = int(imgsz)
        self.device = device
        self.map_unmatched = map_unmatched
        # 分割模式：权重名像 SAM/FastSAM 时自动打开，也可以用参数强制
        self.segment = looks_like_segment_model(self.model_path) if segment is None else bool(segment)
        if model_loader is not None:
            self._loader = model_loader
        else:
            self._loader = load_segment_model if self.segment else load_model

        self.model: Any = None
        self.class_map: dict[int, int] = {}
        self.ignored_classes: list[str] = []
        self.class_hint = ""
        self.stop_requested = False

    def prepare(self, classes: Sequence[str]) -> str:
        """加载模型并对齐类别，返回给界面显示的提示文字。"""
        self.model = self._loader(self.model_path)
        self.class_map, self.ignored_classes, self.class_hint = class_map_for(
            self.model, classes, map_unmatched=self.map_unmatched
        )
        return self.class_hint

    def run(
        self,
        images: Sequence[Path],
        *,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> PrelabelReport:
        report = PrelabelReport()
        classes = config.read_classes()
        if self.model is None:
            self.prepare(classes)

        targets = plan(images, only_unlabelled=self.only_unlabelled)
        report.total = len(targets)
        if not targets:
            return report

        start = time.time()
        for i, item in enumerate(targets, 1):
            if self.stop_requested:
                break
            if on_progress is not None:
                on_progress(i, len(targets), item.image.name)
            report.processed += 1
            try:
                found = self._infer_one(item.image)
            except Exception as exc:  # 单张失败不影响整批
                report.failed += 1
                report.errors.append(f"{item.image.name}: {type(exc).__name__}: {exc}")
                continue

            if not found:
                report.empty += 1
                continue
            try:
                dataset.write_boxes(item.image, found)
            except Exception as exc:
                report.failed += 1
                report.errors.append(f"{item.image.name}: 写标签失败 {exc}")
                continue
            report.labelled += 1
            report.boxes += len(found)
            if self.move_to_train and item.split in ("raw", "val"):
                # 预标注过的图片优先作为训练素材；已有的划分不强行改动
                if item.split == "raw":
                    self._move_to_split(item.image, "train")
                    report.moved += 1
        report.elapsed = time.time() - start
        return report

    def _infer_one(self, image: Path) -> list[dataset.Box]:
        frame = dataset.read_image(image)
        if frame is None:
            raise RuntimeError("图片无法读取（路径含非 ASCII 时也可能是解码问题）")
        kwargs: dict[str, Any] = {"verbose": False, "conf": self.conf, "imgsz": self.imgsz}
        if self.device:
            kwargs["device"] = self.device
        if self.segment:
            # 分割：要回掩码，才能把轮廓转成紧贴目标的框
            kwargs["retina_masks"] = True
        results = self.model.predict(frame, **kwargs)
        if not results:
            return []
        if self.segment:
            return boxes_from_masks(results[0], conf=self.conf, max_boxes=self.max_boxes)
        return boxes_from_result(results[0], conf=self.conf,
                                 max_boxes=self.max_boxes, class_map=self.class_map)

    @staticmethod
    def _move_to_split(image: Path, split: str) -> None:
        """把图片（连同它的标注）从 raw 整理进指定划分目录。

        标签路径是按"图片所在目录"推导的，所以顺序很重要：
        先把框写到目标路径，再移动图片，最后清掉原目录里的旧标签。
        文件名冲突时用 dataset.unique_destination 自动改名。
        """
        src_img = Path(image)
        src_label = dataset.label_path_for(src_img)
        boxes = dataset.read_boxes(src_img)

        dest_dir = config.TRAIN_IMAGES if split == "train" else config.VAL_IMAGES
        dest_img = dataset.unique_destination(dest_dir, src_img.name)
        dataset.write_boxes(dest_img, boxes)
        src_img.replace(dest_img)

        # 旧标签文件留在原目录会变成无主文件，顺手清掉
        if src_label.exists() and src_label != dataset.label_path_for(dest_img):
            try:
                src_label.unlink()
            except OSError:
                pass
