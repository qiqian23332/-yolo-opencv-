"""音频标注（以 Audino 为模板）。

任务类型
--------
* **区间标注**：在一段音频上框出时间段并打标签（Audino 的 segments）。
* **转写**：给整段音频或某个区间写文本（Audino 的 transcript）。

只依赖标准库 ``wave`` + 已有的 ``numpy``，**不引入任何新依赖**，所以音频标注
是"零下载"模块；只有语音识别（ASR）预标注才需要可选模型。

音频格式
--------
``wave`` 模块只支持 PCM WAV。mp3/m4a 等格式在"导入"时会被识别并给出明确提示，
需要用户先转成 wav（或以后启用可选模块走 ffmpeg）。这样做的原因：不引入
额外依赖，行为可预期，不会出现"装了一半解码器"的模糊状态。
"""

from __future__ import annotations

import json
import struct
import time
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import config

# ---------------------------------------------------------------- 路径
AUDIO_DIR_NAME = "audio_dataset"
CLIPS_DIR_NAME = "clips"
ANNOTATIONS_FILE = "annotations.jsonl"
LABELS_FILE = "labels.json"
IMPORTED_FILE = "imported.jsonl"

PALETTE = [
    "#1f6feb", "#238636", "#8957e5", "#bb8009", "#a3342c",
    "#0d7490", "#db6d28", "#6e7681", "#2ea043", "#8250df",
]

SUPPORTED_SUFFIXES = (".wav",)
KNOWN_UNSUPPORTED = (".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma")


def dataset_dir() -> Path:
    return config.PROJECT_ROOT / AUDIO_DIR_NAME


def clips_dir() -> Path:
    return dataset_dir() / CLIPS_DIR_NAME


def annotations_path() -> Path:
    return dataset_dir() / ANNOTATIONS_FILE


def labels_path() -> Path:
    return dataset_dir() / LABELS_FILE


def imported_path() -> Path:
    return dataset_dir() / IMPORTED_FILE


def ensure_dir() -> None:
    clips_dir().mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 数据模型
@dataclass
class AudioLabel:
    """音频标签定义。kind: segment（区间）/ event（瞬态事件）"""

    id: str
    name: str
    kind: str = "segment"
    color: str = "#1f6feb"
    hotkey: str = ""


@dataclass
class Segment:
    """一个时间段标注。start/end 单位是秒。"""

    id: str
    label: str
    start: float
    end: float
    note: str = ""          # 转写或备注

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlaps(self, start: float, end: float) -> bool:
        return not (self.end <= start or self.start >= end)


@dataclass
class AudioItem:
    """一段音频及其标注。"""

    id: str
    path: str                    # 相对 clips 目录的文件名
    duration: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    transcript: str = ""         # 整段转写
    segments: list[Segment] = field(default_factory=list)
    source: str = ""
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def labelled(self) -> bool:
        return bool(self.transcript) or bool(self.segments)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "transcript": self.transcript,
            "segments": [asdict(s) for s in self.segments],
            "source": self.source,
            "created": self.created,
            "updated": self.updated,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AudioItem":
        return cls(
            id=str(data.get("id") or new_id()),
            path=str(data.get("path") or ""),
            duration=float(data.get("duration") or 0.0),
            sample_rate=int(data.get("sample_rate") or 0),
            channels=int(data.get("channels") or 0),
            transcript=str(data.get("transcript") or ""),
            segments=[
                Segment(
                    id=str(s.get("id") or new_id()),
                    label=str(s.get("label") or ""),
                    start=float(s.get("start") or 0.0),
                    end=float(s.get("end") or 0.0),
                    note=str(s.get("note") or ""),
                )
                for s in data.get("segments") or []
            ],
            source=str(data.get("source") or ""),
            created=float(data.get("created") or time.time()),
            updated=float(data.get("updated") or time.time()),
        )


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------- WAV 读取
class AudioReadError(RuntimeError):
    pass


def probe(path: Path) -> dict:
    """只读文件头，得到时长 / 采样率 / 声道（不解码全部样本）。"""
    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        return {
            "duration": frames / rate if rate else 0.0,
            "sample_rate": rate,
            "channels": channels,
            "sample_width": width,
            "frames": frames,
        }


def read_mono(path: Path, *, max_seconds: float | None = None) -> tuple[Any, int]:
    """读成单声道 float32（-1..1），返回 (样本数组, 采样率)。

    多声道会被平均成单声道 —— 波形显示和区间标注只需要一条包络。
    ``max_seconds`` 用于只读前几秒（超大文件预览时省内存）。
    """
    import numpy as np

    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.getnframes()
        if max_seconds is not None:
            frames = min(frames, int(rate * max_seconds))
        raw = wf.readframes(frames)

    if width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioReadError(f"不支持的采样位宽：{width * 8} 位（仅支持 8/16/32 位 PCM）")

    if channels > 1:
        n = (len(data) // channels) * channels
        data = data[:n].reshape(-1, channels).mean(axis=1)
    return data, rate


def waveform_peaks(path: Path, buckets: int = 2000) -> tuple[Any, Any, int, float]:
    """把波形压缩成 ``buckets`` 个 (min, max) 峰值，用于绘制。

    返回 ``(mins, maxs, sample_rate, duration)``。比原样画几百万个采样点多快得多，
    也是各种音频标注工具的标准做法。
    """
    import numpy as np

    data, rate = read_mono(path)
    total = len(data)
    duration = total / rate if rate else 0.0
    if total == 0:
        return np.zeros(buckets, "float32"), np.zeros(buckets, "float32"), rate, 0.0
    buckets = max(1, min(buckets, total))
    edges = np.linspace(0, total, buckets + 1).astype(int)
    mins = np.zeros(buckets, "float32")
    maxs = np.zeros(buckets, "float32")
    for i in range(buckets):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            b = min(a + 1, total)
        chunk = data[a:b]
        mins[i] = float(chunk.min()) if len(chunk) else 0.0
        maxs[i] = float(chunk.max()) if len(chunk) else 0.0
    return mins, maxs, rate, duration


def inspect_audio(path: Path) -> tuple[bool, str]:
    """判断一个文件能不能直接标注。返回 (可用, 说明)。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_SUFFIXES:
        try:
            info = probe(path)
        except Exception as exc:
            return False, f"{path.name}: 不是有效的 WAV（{exc}）"
        if info["sample_width"] not in (1, 2, 4):
            return False, f"{path.name}: 位宽 {info['sample_width'] * 8} 位暂不支持"
        return True, f"{info['duration']:.1f}s / {info['sample_rate']}Hz / {info['channels']}ch"
    if suffix in KNOWN_UNSUPPORTED:
        return False, (f"{path.name}: {suffix} 需要先转成 WAV"
                       "（本模块只用标准库解码，不引入额外解码器）")
    return False, f"{path.name}: 不认识的音频格式 {suffix or '(无扩展名)'}"


# ---------------------------------------------------------------- 存储
def default_labels() -> list[AudioLabel]:
    return [
        AudioLabel(id="seg_speech", name="语音", color="#1f6feb", hotkey="1"),
        AudioLabel(id="seg_noise", name="噪声", color="#bb8009", hotkey="2"),
        AudioLabel(id="seg_silence", name="静音", color="#6e7681", hotkey="3"),
        AudioLabel(id="seg_event", name="事件", color="#a3342c", hotkey="4"),
    ]


def load_labels() -> list[AudioLabel]:
    path = labels_path()
    if not path.exists():
        return default_labels()
    try:
        raw = json.loads(path.read_text("utf-8"))
    except Exception:
        return default_labels()
    out: list[AudioLabel] = []
    for item in raw.get("labels", []):
        try:
            out.append(
                AudioLabel(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    kind=str(item.get("kind") or "segment"),
                    color=str(item.get("color") or PALETTE[len(out) % len(PALETTE)]),
                    hotkey=str(item.get("hotkey") or ""),
                )
            )
        except Exception:
            continue
    return out or default_labels()


def save_labels(labels: list[AudioLabel]) -> None:
    dataset_dir().mkdir(parents=True, exist_ok=True)
    labels_path().write_text(
        json.dumps({"labels": [asdict(l) for l in labels]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def ensure_label(labels: list[AudioLabel], name: str, kind: str = "segment") -> AudioLabel:
    for lb in labels:
        if lb.name == name and lb.kind == kind:
            return lb
    lb = AudioLabel(
        id=f"{kind[:3]}_{new_id()[:6]}", name=name, kind=kind,
        color=PALETTE[len([x for x in labels if x.kind == kind]) % len(PALETTE)],
    )
    labels.append(lb)
    return lb


def load_items() -> list[AudioItem]:
    path = annotations_path()
    if not path.exists():
        return []
    items: list[AudioItem] = []
    for line in path.read_text("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(AudioItem.from_dict(json.loads(line)))
        except Exception:
            continue
    return items


def save_items(items: list[AudioItem]) -> None:
    dataset_dir().mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(i.to_dict(), ensure_ascii=False) for i in items]
    annotations_path().write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def add_audio(paths: list[Path], *, copy: bool = True) -> dict:
    """把音频加入数据集。

    ``copy=True`` 时把文件复制进 ``audio_dataset/clips/``（默认，保证数据集自包含）；
    否则只登记绝对路径。
    """
    import shutil

    ensure_dir()
    items = load_items()
    existing_paths = {i.path for i in items}
    added: list[AudioItem] = []
    skipped: list[str] = []
    for src in paths:
        src = Path(src)
        ok, why = inspect_audio(src)
        if not ok:
            skipped.append(why)
            continue
        try:
            info = probe(src)
        except Exception as exc:
            skipped.append(f"{src.name}: 读取失败 {exc}")
            continue
        rel = str(src)
        if copy:
            dest = clips_dir() / src.name
            index = 1
            while dest.exists() and str(dest.name) not in existing_paths:
                dest = clips_dir() / f"{src.stem}_{index}{src.suffix}"
                index += 1
            if not dest.exists():
                try:
                    shutil.copy2(src, dest)
                except Exception as exc:
                    skipped.append(f"{src.name}: 复制失败 {exc}")
                    continue
            rel = dest.name
        if rel in existing_paths:
            skipped.append(f"{src.name}: 已在数据集中")
            continue
        item = AudioItem(
            id=new_id(), path=rel, duration=info["duration"],
            sample_rate=info["sample_rate"], channels=info["channels"],
            source=str(src.parent),
        )
        items.append(item)
        added.append(item)
        existing_paths.add(rel)
    if added:
        save_items(items)
    return {"added": len(added), "items": added, "skipped": skipped}


def remove_items(ids: list[str], *, delete_files: bool = True) -> int:
    items = load_items()
    gone = [i for i in items if i.id in set(ids)]
    keep = [i for i in items if i.id not in set(ids)]
    if delete_files:
        for item in gone:
            f = clips_dir() / item.path
            try:
                if f.exists() and f.parent == clips_dir():
                    f.unlink()
            except OSError:
                pass
    if gone:
        save_items(keep)
    return len(gone)


def resolve_audio(item: AudioItem) -> Path:
    """定位音频文件：先按 clips 目录，再按登记的原始路径。"""
    name = Path(item.path).name
    candidate = clips_dir() / name
    if candidate.exists():
        return candidate
    raw = Path(item.path)
    return raw


def stats(items: list[AudioItem] | None = None) -> dict:
    items = load_items() if items is None else items
    return {
        "items": len(items),
        "labelled": sum(1 for i in items if i.labelled),
        "segments": sum(len(i.segments) for i in items),
        "transcripts": sum(1 for i in items if i.transcript),
        "duration": sum(i.duration for i in items),
    }


# ---------------------------------------------------------------- 导入
def read_annotations_jsonl(path: Path) -> tuple[list[AudioItem], list[str]]:
    """读标注 JSONL（我们自己的导出格式），按 path 字段定位音频。"""
    items: list[AudioItem] = []
    errors: list[str] = []
    for lineno, line in enumerate(Path(path).read_text("utf-8", errors="ignore").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(AudioItem.from_dict(json.loads(line)))
        except Exception as exc:
            errors.append(f"第 {lineno} 行解析失败: {exc}")
    return items, errors


# ---------------------------------------------------------------- 导出
def export_jsonl(items: list[AudioItem], path: Path, *, labelled_only: bool = False) -> int:
    """我们自己的格式（含全部字段，可回灌）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            if labelled_only and not item.labelled:
                continue
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def export_audino(items: list[AudioItem], path: Path, *, labelled_only: bool = False) -> int:
    """Audino 风格：每段音频一条记录，segments 里带 label / start / end / text。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            if labelled_only and not item.labelled:
                continue
            record = {
                "audio": item.name,
                "duration": round(item.duration, 4),
                "transcript": item.transcript,
                "segments": [
                    {
                        "label": s.label,
                        "start": round(s.start, 4),
                        "end": round(s.end, 4),
                        "text": s.note,
                    }
                    for s in sorted(item.segments, key=lambda x: x.start)
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_textgrid(items: list[AudioItem], target: Path, *, labelled_only: bool = False) -> int:
    """导出 Praat TextGrid。

    TextGrid 的约定是**一个音频对应一个文件**，所以 ``target`` 传目录时，
    每段音频写成 ``<音频名>.TextGrid``；传单个 ``.TextGrid`` 路径时只导出第一段。
    每个区间是 IntervalTier 的一个 interval（空隙用空标记补齐，保证覆盖完整时间轴），
    整段转写单独放在第二层 tier。
    """
    target = Path(target)
    pairs: list[tuple[AudioItem, Path]] = []
    for item in items:
        if labelled_only and not item.labelled:
            continue
        if target.suffix.lower() == ".textgrid":
            pairs.append((item, target))
            break
        target.mkdir(parents=True, exist_ok=True)
        pairs.append((item, target / f"{Path(item.name).stem}.TextGrid"))

    count = 0
    for item, path in pairs:
        path.parent.mkdir(parents=True, exist_ok=True)
        segments = sorted(item.segments, key=lambda s: s.start)
        xmax = max(item.duration, 0.001)
        # 先把区间序列算出来（含空隙），再按实际条数写 size——避免声明与实际不符
        intervals: list[tuple[float, float, str]] = []
        prev = 0.0
        for seg in segments:
            if seg.start > prev + 1e-9:
                intervals.append((prev, seg.start, ""))
            intervals.append((seg.start, seg.end, seg.note or seg.label))
            prev = max(prev, seg.end)
        if prev < xmax - 1e-9 or not intervals:
            intervals.append((prev, xmax, ""))

        with path.open("w", encoding="utf-8") as fh:
            fh.write('File type = "ooTextFile"\n')
            fh.write('Object class = "TextGrid"\n\n')
            fh.write("xmin = 0\n")
            fh.write(f"xmax = {xmax:.4f}\n")
            fh.write("tiers? <exists>\n")
            fh.write(f"size = {2 if item.transcript else 1}\n")
            fh.write("item []:\n")
            fh.write("    item [1]:\n")
            fh.write('        class = "IntervalTier"\n')
            fh.write('        name = "segments"\n')
            fh.write("        xmin = 0\n")
            fh.write(f"        xmax = {xmax:.4f}\n")
            fh.write(f"        intervals: size = {len(intervals)}\n")
            for i, (a, b, text) in enumerate(intervals, 1):
                fh.write(f"        intervals [{i}]:\n")
                fh.write(f"            xmin = {a:.4f}\n")
                fh.write(f"            xmax = {b:.4f}\n")
                fh.write(f'            text = "{text}"\n')
            if item.transcript:
                fh.write("    item [2]:\n")
                fh.write('        class = "IntervalTier"\n')
                fh.write('        name = "transcript"\n')
                fh.write("        xmin = 0\n")
                fh.write(f"        xmax = {xmax:.4f}\n")
                fh.write("        intervals: size = 1\n")
                fh.write("        intervals [1]:\n")
                fh.write("            xmin = 0.0000\n")
                fh.write(f"            xmax = {xmax:.4f}\n")
                fh.write(f'            text = "{item.transcript}"\n')
        count += 1
    return count


def export_transcripts(items: list[AudioItem], path: Path, *, labelled_only: bool = False) -> int:
    """导出 plain text 转写：``<文件名>\\t<转写>`` 每行一条（含区间文字）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for item in items:
        if labelled_only and not item.labelled:
            continue
        parts = [item.transcript] if item.transcript else []
        parts += [s.note for s in sorted(item.segments, key=lambda x: x.start) if s.note]
        lines.append(f"{item.name}\t{' '.join(parts)}".rstrip())
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


# ---------------------------------------------------------------- 工具
def format_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:05.2f}"
    return f"{minutes:02d}:{sec:05.2f}"


def parse_time(text: str) -> float:
    """支持 ``12.5`` / ``1:23.4`` / ``0:01:23.4`` 三种写法。"""
    text = text.strip()
    if not text:
        raise ValueError("空时间")
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return total
