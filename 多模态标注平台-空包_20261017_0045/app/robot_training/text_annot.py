"""文本标注（以 doccano 为模板）。

任务类型
--------
* **分类**：整篇文档打一个或多个类别标签（doccano 的 ``category``）。
* **实体（NER）**：选中文字片段打标签（doccano 的 ``spans``）。
* **关系**：把两个实体连起来并打标签（doccano 的 ``relations``）。

存储
----
    <数据根>/text_dataset/
        documents.jsonl   每行一篇文档（含它的标签）
        labels.json       类别 / 实体 / 关系 标签集合

导出格式
--------
    * doccano JSONL（分类 category / 实体 spans / 关系 relations 都支持，可回灌）
    * CoNLL-2003（仅实体，BIO 标记，可给 BERT 类模型用）
    * 纯文本（仅正文）

设计原则：不引入任何第三方依赖（用标准库 json），所以文本标注可以做成
"零下载"模块；只有 NER 预标注这类需要模型的功能才走可选模块。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config

# ---------------------------------------------------------------- 路径
TEXT_DIR_NAME = "text_dataset"
DOCUMENTS_FILE = "documents.jsonl"
LABELS_FILE = "labels.json"

# 标签用色（按顺序分配给新标签，够用且区分度高）
PALETTE = [
    "#1f6feb", "#238636", "#8957e5", "#bb8009", "#a3342c",
    "#0d7490", "#db6d28", "#6e7681", "#2ea043", "#8250df",
    "#cf222e", "#0969da",
]


def dataset_dir() -> Path:
    return config.PROJECT_ROOT / TEXT_DIR_NAME


def documents_path() -> Path:
    return dataset_dir() / DOCUMENTS_FILE


def labels_path() -> Path:
    return dataset_dir() / LABELS_FILE


def ensure_dir() -> None:
    dataset_dir().mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- 数据模型
@dataclass
class LabelDef:
    """一个标签定义。kind: category / span / relation"""

    id: str
    name: str
    kind: str
    color: str = "#1f6feb"
    hotkey: str = ""


@dataclass
class Span:
    """实体片段：用字符下标记录（与 doccano 的 start_offset/end_offset 一致）。"""

    id: str
    label: str
    start: int
    end: int
    text: str = ""

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


@dataclass
class Relation:
    """两个实体之间的关系。"""

    id: str
    label: str
    from_id: str
    to_id: str


@dataclass
class Document:
    """一篇待标注文本。"""

    id: str
    text: str
    categories: list[str] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    source: str = ""
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    # -------------------------------------------------- 便捷属性
    @property
    def labelled(self) -> bool:
        return bool(self.categories or self.spans)

    @property
    def preview(self) -> str:
        one = " ".join(self.text.split())
        return one[:60] + ("…" if len(one) > 60 else "")

    def span_at(self, index: int) -> Span | None:
        """返回覆盖某个字符位置的实体（用于点击选中）。"""
        for span in self.spans:
            if span.start <= index < span.end:
                return span
        return None

    def overlapping(self, start: int, end: int) -> list[Span]:
        return [s for s in self.spans if not (s.end <= start or s.start >= end)]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "categories": list(self.categories),
            "spans": [asdict(s) for s in self.spans],
            "relations": [asdict(r) for r in self.relations],
            "source": self.source,
            "created": self.created,
            "updated": self.updated,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        return cls(
            id=str(data.get("id") or new_id()),
            text=str(data.get("text") or ""),
            categories=[str(x) for x in data.get("categories") or []],
            spans=[
                Span(
                    id=str(s.get("id") or new_id()),
                    label=str(s.get("label") or ""),
                    start=int(s.get("start") or 0),
                    end=int(s.get("end") or 0),
                    text=str(s.get("text") or ""),
                )
                for s in data.get("spans") or []
            ],
            relations=[
                Relation(
                    id=str(r.get("id") or new_id()),
                    label=str(r.get("label") or ""),
                    from_id=str(r.get("from_id") or ""),
                    to_id=str(r.get("to_id") or ""),
                )
                for r in data.get("relations") or []
            ],
            source=str(data.get("source") or ""),
            created=float(data.get("created") or time.time()),
            updated=float(data.get("updated") or time.time()),
        )


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------- 存储
def load_labels() -> list[LabelDef]:
    path = labels_path()
    if not path.exists():
        return default_labels()
    try:
        raw = json.loads(path.read_text("utf-8"))
    except Exception:
        return default_labels()
    out: list[LabelDef] = []
    for item in raw.get("labels", []):
        try:
            out.append(
                LabelDef(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    kind=str(item.get("kind") or "span"),
                    color=str(item.get("color") or PALETTE[len(out) % len(PALETTE)]),
                    hotkey=str(item.get("hotkey") or ""),
                )
            )
        except Exception:
            continue
    return out or default_labels()


def default_labels() -> list[LabelDef]:
    return [
        LabelDef(id="cat_pos", name="正面", kind="category", color="#238636"),
        LabelDef(id="cat_neg", name="负面", kind="category", color="#cf222e"),
        LabelDef(id="sp_per", name="人名", kind="span", color="#1f6feb", hotkey="1"),
        LabelDef(id="sp_loc", name="地点", kind="span", color="#8957e5", hotkey="2"),
        LabelDef(id="sp_org", name="机构", kind="span", color="#bb8009", hotkey="3"),
        LabelDef(id="rel_work", name="任职于", kind="relation", color="#0d7490"),
    ]


def save_labels(labels: list[LabelDef]) -> None:
    ensure_dir()
    payload = {"labels": [asdict(item) for item in labels]}
    labels_path().write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_documents() -> list[Document]:
    path = documents_path()
    if not path.exists():
        return []
    docs: list[Document] = []
    for line in path.read_text("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            docs.append(Document.from_dict(json.loads(line)))
        except Exception:
            continue
    return docs


def save_documents(docs: list[Document]) -> None:
    ensure_dir()
    lines = [json.dumps(d.to_dict(), ensure_ascii=False) for d in docs]
    documents_path().write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def add_documents(texts: list[str], *, source: str = "") -> list[Document]:
    """追加文档并落盘，返回新加的那些。重复正文默认也会加入（同一句话多轮标注是正常的）。"""
    docs = load_documents()
    added: list[Document] = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        doc = Document(id=new_id(), text=text, source=source)
        docs.append(doc)
        added.append(doc)
    if added:
        save_documents(docs)
    return added


def remove_documents(ids: list[str]) -> int:
    docs = load_documents()
    keep = [d for d in docs if d.id not in set(ids)]
    removed = len(docs) - len(keep)
    if removed:
        save_documents(keep)
    return removed


def stats(docs: list[Document] | None = None) -> dict:
    docs = load_documents() if docs is None else docs
    spans = sum(len(d.spans) for d in docs)
    rels = sum(len(d.relations) for d in docs)
    cats = sum(len(d.categories) for d in docs)
    return {
        "documents": len(docs),
        "labelled": sum(1 for d in docs if d.labelled),
        "spans": spans,
        "relations": rels,
        "categories": cats,
        "chars": sum(len(d.text) for d in docs),
    }


# ---------------------------------------------------------------- 导入
def read_text_files(paths: list[Path]) -> tuple[list[str], list[str]]:
    """从 .txt/.md 等纯文本文件读取正文；返回 (文本列表, 报错列表)。"""
    texts: list[str] = []
    errors: list[str] = []
    for path in paths:
        path = Path(path)
        try:
            texts.append(path.read_text("utf-8", errors="replace"))
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return texts, errors


def read_jsonl(path: Path) -> tuple[list[Document], list[str]]:
    """读 doccano 风格 JSONL（也兼容我们自己的导出）。

    支持的字段：
      * text            —— 正文（必需）
      * label / labels  —— 分类标签（doccano 用 label 存分类）
      * category / categories
      * entities / spans —— 实体列表，元素含 start_offset/end_offset/label
      * relations       —— 关系列表
    """
    docs: list[Document] = []
    errors: list[str] = []
    for lineno, line in enumerate(Path(path).read_text("utf-8", errors="ignore").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except Exception as exc:
            errors.append(f"第 {lineno} 行 JSON 解析失败: {exc}")
            continue
        text = str(raw.get("text") or "")
        if not text:
            errors.append(f"第 {lineno} 行缺少 text 字段")
            continue

        cats: list[str] = []
        label = raw.get("label")
        if isinstance(label, str) and label:
            cats.append(label)
        for key in ("labels", "category", "categories"):
            value = raw.get(key)
            if isinstance(value, str) and value:
                cats.append(value)
            elif isinstance(value, list):
                cats.extend(str(v) for v in value if v)

        spans: list[Span] = []
        for item in (raw.get("entities") or raw.get("spans") or []):
            if not isinstance(item, dict):
                continue
            try:
                start = int(item.get("start_offset", item.get("start", 0)))
                end = int(item.get("end_offset", item.get("end", 0)))
            except Exception:
                continue
            if end <= start:
                continue
            spans.append(
                Span(
                    id=new_id(),
                    label=str(item.get("label") or "实体"),
                    start=start,
                    end=end,
                    text=text[start:end],
                )
            )

        rels: list[Relation] = []
        for item in (raw.get("relations") or []):
            if not isinstance(item, dict):
                continue
            rels.append(
                Relation(
                    id=new_id(),
                    label=str(item.get("label") or item.get("type") or "关系"),
                    from_id=str(item.get("from_id") or item.get("head") or ""),
                    to_id=str(item.get("to_id") or item.get("tail") or ""),
                )
            )

        docs.append(
            Document(
                id=str(raw.get("id") or new_id()),
                text=text,
                categories=sorted(set(cats)),
                spans=spans,
                relations=rels,
                source=Path(path).name,
            )
        )
    return docs, errors


def import_documents(path: Path) -> dict:
    """按扩展名自动识别格式导入，追加到现有数据集。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json", ".ndjson"):
        incoming, errors = read_jsonl(path)
    else:
        texts, errors = read_text_files([path])
        incoming = [Document(id=new_id(), text=t, source=path.name) for t in texts if t.strip()]

    existing = load_documents()
    existing.extend(incoming)
    if incoming:
        save_documents(existing)
    return {"added": len(incoming), "errors": errors, "path": str(path)}


# ---------------------------------------------------------------- 导出
def export_doccano(docs: list[Document], path: Path, *, labelled_only: bool = False) -> int:
    """导出 doccano 风格 JSONL（可被 doccano / 本程序再导入）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            if labelled_only and not doc.labelled:
                continue
            item: dict = {"text": doc.text}
            if len(doc.categories) == 1:
                item["label"] = doc.categories[0]
            elif doc.categories:
                item["labels"] = list(doc.categories)
            if doc.spans:
                item["entities"] = [
                    {"id": s.id, "label": s.label, "start_offset": s.start, "end_offset": s.end}
                    for s in sorted(doc.spans, key=lambda x: x.start)
                ]
            if doc.relations:
                item["relations"] = [
                    {"id": r.id, "label": r.label, "from_id": r.from_id, "to_id": r.to_id}
                    for r in doc.relations
                ]
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def _tag_seq(tags: list[str], start: int, end: int) -> list[str]:
    """取出 [start,end) 的标签，并把序列首位的 I- 规范成 B-（CoNLL 要求）。"""
    seq = list(tags[start:end])
    if seq and seq[0].startswith("I-"):
        seq[0] = "B-" + seq[0][2:]
    return seq


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF        # 中日韩统一表意文字
        or 0x3400 <= code <= 0x4DBF     # 扩展 A
        or 0x3040 <= code <= 0x30FF     # 日文假名
        or 0xAC00 <= code <= 0xD7AF     # 韩文音节
        or 0xF900 <= code <= 0xFAFF     # 兼容表意文字
    )


def _token_spans(text: str, tags: list[str] | None = None) -> list[tuple[int, int]]:
    """把正文切成 token，并让 token 边界与标注边界对齐。

    规则：
      * 空白是天然分隔；
      * 拉丁/数字词整体成 token；
      * **CJK 连续段**：不看标签，先把整段按"最大同类实体"切开 ——
        连续且标签相同的字符合并成一个 token（"李四" 一个 token、"上海" 一个 token），
        标签为 O 的字符各自成 token（标点不会被带进实体）。
        这样中文实体是整词，标点是独立 token，符合 CoNLL 的常规期望。
    """
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace() and not _is_cjk(text[j]):
            j += 1
        if j > i:
            spans.append((i, j))        # 拉丁词
            i = j
            continue
        # CJK 连续段：按"去掉 B-/I- 前缀后的标签"合并同类实体
        j = i
        while j < n and not text[j].isspace() and _is_cjk(text[j]):
            j += 1

        def base(k: int) -> str:
            if tags is None:
                return "O"
            t = tags[k]
            return t[2:] if (t.startswith("B-") or t.startswith("I-")) else t

        k = i
        while k < j:
            b = base(k)
            if b == "O":
                spans.append((k, k + 1))
                k += 1
                continue
            m = k + 1
            while m < j and base(m) == b:
                m += 1
            spans.append((k, m))
            k = m
        i = j
    return spans


def export_conll(docs: list[Document], path: Path, *, labelled_only: bool = False) -> int:
    """导出 CoNLL-2003 风格（仅实体，BIO 标记，每行 ``token<TAB>标签``，句子用空行分隔）。

    标注边界与 token 边界对齐：连续同类实体合并成一个 token 并正确使用 B-/I-，
    标点单独成 token 并标 O。这是给 BERT 类 NER 模型最通用的输入格式。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            if labelled_only and not doc.labelled:
                continue
            text = doc.text
            tags = ["O"] * len(text)
            for span in sorted(doc.spans, key=lambda s: s.start):
                for i in range(max(0, span.start), min(len(text), span.end)):
                    tags[i] = ("B-" if i == span.start else "I-") + span.label
            for start, end in _token_spans(text, tags):
                token = text[start:end]
                seq = _tag_seq(tags, start, end)
                if len(seq) == 1:
                    tag = seq[0]
                elif all(t == seq[0] for t in seq):
                    tag = seq[0]          # 整段同一个标：取首个（B-）
                else:
                    tag = seq[0]
                if tag.startswith("I-"):
                    tag = "B-" + tag[2:]
                fh.write(f"{token}\t{tag}\n")
            fh.write("\n")
            count += 1
    return count


def export_plain(docs: list[Document], path: Path, *, labelled_only: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [d.text for d in docs if not (labelled_only and not d.labelled)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def label_names(labels: list[LabelDef], kind: str) -> list[str]:
    return [lb.name for lb in labels if lb.kind == kind]


def ensure_label(labels: list[LabelDef], name: str, kind: str) -> LabelDef:
    """按名字取标签，没有就新建一个并分配颜色。"""
    for lb in labels:
        if lb.name == name and lb.kind == kind:
            return lb
    used = {lb.name for lb in labels if lb.kind == kind}
    lb = LabelDef(
        id=f"{kind[:3]}_{new_id()[:6]}",
        name=name,
        kind=kind,
        color=PALETTE[len(used) % len(PALETTE)],
    )
    labels.append(lb)
    return lb
