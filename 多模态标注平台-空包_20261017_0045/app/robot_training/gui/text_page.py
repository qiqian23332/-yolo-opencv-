"""文本标注页（以 doccano 为模板）。

界面分三栏：
    左：文档列表（✅ 已标注 / ⬜ 未标注）
    中：正文编辑区 + 实体高亮（选中文字即可打实体标签）
    右：分类标签 / 实体标签 / 关系 / 导出 四个页签

支持：分类、命名实体（NER）、实体间关系；导入 txt / jsonl；导出 doccano JSONL、
CoNLL-2003、纯文本。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import (
    QAction,
    QColor,
    QFont,
    QKeySequence,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import text_annot as ta


class TextAnnotPage(QWidget):
    """文本标注主页面。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.labels: list[ta.LabelDef] = ta.load_labels()
        self.documents: list[ta.Document] = []
        self.current: ta.Document | None = None
        self._dirty = False
        self._pending_relation_from: str | None = None

        # ---------------- 左：文档列表
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list_widget.currentRowChanged.connect(self._on_row_changed)
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color:#8b949e;")

        add_paste_btn = QPushButton("＋ 添加文本（粘贴）")
        add_paste_btn.clicked.connect(self.add_pasted)
        add_file_btn = QPushButton("📂 导入文本文件")
        add_file_btn.setToolTip("支持 .txt / .md 纯文本，以及 doccano 风格的 .jsonl")
        add_file_btn.clicked.connect(self.import_files)
        del_btn = QPushButton("🗑 删除选中文档")
        del_btn.clicked.connect(self.delete_selected)

        # ---------------- 选择工具（批量删除时最常用）
        self.sel_count_label = QLabel()
        self.sel_count_label.setStyleSheet("color:#8b949e;")
        self.delete_btn = del_btn          # 提成属性，方便更新按钮文案与计数
        select_all_btn = QPushButton("全选")
        select_all_btn.setToolTip("选中列表里全部文档")
        select_all_btn.clicked.connect(self.select_all_items)
        invert_btn = QPushButton("反选")
        invert_btn.setToolTip("把已选与未选的互换")
        invert_btn.clicked.connect(self.invert_selection)
        clear_sel_btn = QPushButton("清空选择")
        clear_sel_btn.setToolTip("取消所有选中（不会删除任何东西）")
        clear_sel_btn.clicked.connect(self.clear_selection)
        pick_unlabelled_btn = QPushButton("选中未标注")
        pick_unlabelled_btn.setToolTip("一次选中所有还没有标注的文档")
        pick_unlabelled_btn.clicked.connect(lambda: self.select_by_state("unlabelled"))
        pick_labelled_btn = QPushButton("选中已标注")
        pick_labelled_btn.setToolTip("一次选中所有已标注的文档")
        pick_labelled_btn.clicked.connect(lambda: self.select_by_state("labelled"))
        self.list_widget.itemSelectionChanged.connect(self._update_sel_count)


        left_box = QGroupBox("文档")
        left = QVBoxLayout(left_box)
        left.addWidget(self.list_widget, 1)
        left.addWidget(add_paste_btn)
        left.addWidget(add_file_btn)
        left.addWidget(del_btn)
        left.addWidget(select_all_btn)
        left.addWidget(invert_btn)
        left.addWidget(clear_sel_btn)
        left.addWidget(pick_unlabelled_btn)
        left.addWidget(pick_labelled_btn)
        left.addWidget(self.sel_count_label)
        left.addWidget(self.stats_label)

        # ---------------- 中：正文
        self.editor = QTextEdit()
        self.editor.setPlaceholderText("选中一段文字，再点右侧的实体标签，即可打上实体标注")
        self.editor.setFont(QFont("Microsoft YaHei UI", 11))
        self.editor.setStyleSheet(
            "QTextEdit { background:#0d1117; color:#c9d1d9; border:1px solid #30363d;"
            " border-radius:6px; padding:8px; }"
        )
        self.editor.selectionChanged.connect(self._on_selection_changed)
        self.editor.textChanged.connect(self._on_text_changed)

        self.selection_label = QLabel("未选中文字")
        self.selection_label.setStyleSheet("color:#8b949e;")

        self.entity_list = QListWidget()
        self.entity_list.setMaximumHeight(120)
        self.entity_list.itemDoubleClicked.connect(self._on_entity_double_clicked)

        center = QVBoxLayout()
        center.addWidget(self.editor, 1)
        center.addWidget(self.selection_label)
        center.addWidget(QLabel("本篇实体（双击可跳转）"))
        center.addWidget(self.entity_list)

        # ---------------- 右：标签与导出
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_category_tab(), "分类")
        self.tabs.addTab(self._build_span_tab(), "实体")
        self.tabs.addTab(self._build_relation_tab(), "关系")
        self.tabs.addTab(self._build_export_tab(), "导入导出")
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.addWidget(self.tabs, 1)
        right.addWidget(self._build_label_admin())
        right_widget.setMaximumWidth(360)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_w = QWidget()
        left_w.setLayout(left)
        center_w = QWidget()
        center_w.setLayout(center)
        splitter.addWidget(left_w)
        splitter.addWidget(center_w)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 700, 340])

        nav = QHBoxLayout()
        self.prev_btn = QPushButton("◀ 上一篇")
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = QPushButton("下一篇 ▶")
        self.next_btn.clicked.connect(lambda: self.step(1))
        save_btn = QPushButton("💾 保存（Ctrl+S）")
        save_btn.clicked.connect(lambda: self.save(silent=False))
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        nav.addWidget(save_btn)
        nav.addStretch(1)
        nav.addWidget(self.ctx.home_button("返回主菜单"))

        root = QVBoxLayout(self)
        root.addLayout(nav)
        root.addWidget(splitter, 1)
        # 明确本模块的能力边界：只做标注与导出，不训模型（避免用户以为是程序坏了）
        scope = QLabel(
            "本页只负责<b>标注与导出</b>：标完后导出成通用格式，"
            "再用你熟悉的框架去训模型。<br>"
            "平台内置的「模型训练 / 模型测试」目前只针对<b>图像</b>（YOLO）——"
            "文本与音频的模型训练还没有内置。"
        )
        scope.setWordWrap(True)
        scope.setStyleSheet("color:#8b949e; background:#161b22; border:1px solid #30363d;"
                            " border-radius:4px; padding:6px 8px;")
        root.addWidget(scope)

        # 快捷键：Ctrl+1..9 快速打实体标签
        for i in range(9):
            act = QAction(self)
            act.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            act.triggered.connect(lambda _checked=False, idx=i: self._hotkey_span(idx))
            self.addAction(act)
        save_act = QAction(self)
        save_act.setShortcut(QKeySequence("Ctrl+S"))
        save_act.triggered.connect(lambda: self.save(silent=False))
        self.addAction(save_act)

        self.reload()

    # ------------------------------------------------------------ 右栏构建
    def _build_category_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("整篇文档的类别（可多选）"))
        self.category_list = QListWidget()
        self.category_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.category_list.itemChanged.connect(self._on_category_toggled)
        layout.addWidget(self.category_list, 1)
        return widget

    def _build_span_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("先在正文里选中文字，再点下面的标签"))
        self.span_combo = QComboBox()
        layout.addWidget(self.span_combo)
        apply_btn = QPushButton("给选中的文字打标签")
        apply_btn.clicked.connect(self.apply_span)
        layout.addWidget(apply_btn)
        hint = QLabel("快捷键：把正文点一下，然后 Ctrl+1…Ctrl+9 对应下拉里的第 1…9 个实体标签")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8b949e;")
        layout.addWidget(hint)
        self.new_span_edit = QLineEdit()
        self.new_span_edit.setPlaceholderText("新建实体标签名…")
        layout.addWidget(self.new_span_edit)
        new_btn = QPushButton("＋ 新建并应用")
        new_btn.clicked.connect(self.apply_new_span)
        layout.addWidget(new_btn)
        layout.addStretch(1)
        return widget

    def _build_relation_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.rel_hint = QLabel()
        self.rel_hint.setWordWrap(True)
        layout.addWidget(self.rel_hint)
        self.rel_combo = QComboBox()
        layout.addWidget(self.rel_combo)
        pick_btn = QPushButton("① 从本篇实体里选起点")
        pick_btn.clicked.connect(lambda: self._pick_relation_endpoint("from"))
        layout.addWidget(pick_btn)
        pick2_btn = QPushButton("② 选终点并建立关系")
        pick2_btn.clicked.connect(lambda: self._pick_relation_endpoint("to"))
        layout.addWidget(pick2_btn)
        self.relation_list = QListWidget()
        layout.addWidget(self.relation_list, 1)
        del_rel_btn = QPushButton("删除选中关系")
        del_rel_btn.clicked.connect(self.delete_relation)
        layout.addWidget(del_rel_btn)
        return widget

    def _build_export_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("导出（未标注的文档可单独选择是否导出）"))
        self.only_labelled = QCheckBox("只导出已标注的文档")
        layout.addWidget(self.only_labelled)
        for text, fmt in (
            ("导出 doccano JSONL（推荐，可回灌）", "jsonl"),
            ("导出 CoNLL-2003（给 BERT 类 NER 用）", "conll"),
            ("导出纯文本", "txt"),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _checked=False, f=fmt: self.export(f))
            layout.addWidget(btn)
        layout.addStretch(1)
        return widget

    def _build_label_admin(self) -> QWidget:
        box = QGroupBox("标签管理")
        layout = QVBoxLayout(box)
        add_btn = QPushButton("＋ 新建标签…")
        add_btn.clicked.connect(self.add_label)
        del_btn = QPushButton("删除选中的标签")
        del_btn.clicked.connect(self.delete_label)
        self.label_list = QListWidget()
        self.label_list.setMaximumHeight(150)
        layout.addWidget(self.label_list)
        layout.addWidget(add_btn)
        layout.addWidget(del_btn)
        return box

    # ------------------------------------------------------------ 数据加载

    # ------------------------------------------------------------ 选择工具
    def _update_sel_count(self) -> None:
        """实时显示"已选 N / 共 M"，让用户清楚将要操作多少文档。"""
        total = len(self.documents)
        picked = len(self.list_widget.selectedItems())
        if picked:
            self.sel_count_label.setText(f"已选 {picked} / 共 {total} 条")
            self.delete_btn.setText(f"🗑 删除选中的 {picked} 条")
        else:
            self.sel_count_label.setText(f"共 {total} 条（未选择）")
            self.delete_btn.setText("🗑 删除选中文档")

    def select_all_items(self) -> None:
        self.list_widget.selectAll()
        self._update_sel_count()

    def clear_selection(self) -> None:
        self.list_widget.clearSelection()
        self.list_widget.setCurrentItem(None)
        self._update_sel_count()

    def invert_selection(self) -> None:
        # QListWidgetItem 不可哈希，用行号判断
        selected_rows = {self.list_widget.row(it) for it in self.list_widget.selectedItems()}
        self.list_widget.blockSignals(True)
        try:
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item is not None:
                    item.setSelected(row not in selected_rows)
        finally:
            self.list_widget.blockSignals(False)
        self._update_sel_count()

    def select_by_state(self, state: str) -> None:
        """按标注状态批量选择：unlabelled / labelled。"""
        self.list_widget.blockSignals(True)
        matched = 0
        try:
            self.list_widget.clearSelection()
            for row, entry in enumerate(self.documents):
                hit = (not entry.labelled) if state == "unlabelled" else bool(entry.labelled)
                if hit:
                    item = self.list_widget.item(row)
                    if item is not None:
                        item.setSelected(True)
                    matched += 1
        finally:
            self.list_widget.blockSignals(False)
        self._update_sel_count()
        if matched == 0:
            name = "未标注" if state == "unlabelled" else "已标注"
            QMessageBox.information(self, "没有匹配的条目",
                                    f"当前列表里没有「{name}」的{noun}。")

    def reload(self) -> None:
        self.labels = ta.load_labels()
        self.documents = ta.load_documents()
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for doc in self.documents:
            mark = "✅" if doc.labelled else "⬜"
            item = QListWidgetItem(f"{mark} {doc.preview}")
            item.setToolTip(doc.text[:300])
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)
        self.refresh_labels()
        self.refresh_stats()
        self._update_sel_count()
        if self.documents:
            row = 0
            if self.current is not None and self.current.id in [d.id for d in self.documents]:
                row = [d.id for d in self.documents].index(self.current.id)
            self.list_widget.setCurrentRow(row)
            self.list_widget.clearSelection()
            self.list_widget.setCurrentItem(None)
            self.load_document(self.documents[row])
        else:
            self.current = None
            self.editor.clear()
            self.editor.setPlaceholderText("还没有文档：点左边“添加文本”或“导入文本文件”")
            self.entity_list.clear()
            self.category_list.clear()
            self.relation_list.clear()

    def refresh_stats(self) -> None:
        st = ta.stats(self.documents)
        self.stats_label.setText(
            f"文档 {st['documents']} 篇（已标注 {st['labelled']}）\n"
            f"实体 {st['spans']} 个｜关系 {st['relations']} 条｜分类 {st['categories']} 个\n"
            f"共 {st['chars']} 字"
        )

    def refresh_labels(self) -> None:
        # 实体下拉
        keep = self.span_combo.currentText()
        self.span_combo.clear()
        for lb in self.labels:
            if lb.kind == "span":
                self.span_combo.addItem(lb.name)
        if keep:
            idx = self.span_combo.findText(keep)
            if idx >= 0:
                self.span_combo.setCurrentIndex(idx)
        # 关系下拉
        keep2 = self.rel_combo.currentText()
        self.rel_combo.clear()
        for lb in self.labels:
            if lb.kind == "relation":
                self.rel_combo.addItem(lb.name)
        if keep2:
            idx = self.rel_combo.findText(keep2)
            if idx >= 0:
                self.rel_combo.setCurrentIndex(idx)
        # 标签管理列表
        self.label_list.clear()
        for lb in self.labels:
            kind = {"category": "分类", "span": "实体", "relation": "关系"}.get(lb.kind, lb.kind)
            item = QListWidgetItem(f"[{kind}] {lb.name}")
            item.setForeground(QColor(lb.color))
            item.setData(Qt.ItemDataRole.UserRole, lb.id)
            self.label_list.addItem(item)

    def load_document(self, doc: ta.Document) -> None:
        self.current = doc
        self.editor.blockSignals(True)
        self.editor.setPlainText(doc.text)
        self.editor.blockSignals(False)
        self._dirty = False
        self._pending_relation_from = None
        self.highlight_spans()
        self.refresh_category_checks()
        self.refresh_entity_list()
        self.refresh_relation_list()
        self.update_rel_hint()

    # ------------------------------------------------------------ 高亮
    def highlight_spans(self) -> None:
        """把实体以背景色画在正文上。"""
        selections: list[QTextEdit.ExtraSelection] = []
        doc = self.current
        if doc is None:
            self.editor.setExtraSelections([])
            return
        colors = {lb.name: lb.color for lb in self.labels if lb.kind == "span"}
        for span in doc.spans:
            cursor = QTextCursor(self.editor.document())
            cursor.setPosition(max(0, min(span.start, len(doc.text))))
            cursor.setPosition(max(0, min(span.end, len(doc.text))), QTextCursor.MoveMode.KeepAnchor)
            fmt = QTextCharFormat()
            color = QColor(colors.get(span.label, "#1f6feb"))
            color.setAlpha(90)
            fmt.setBackground(color)
            fmt.setFontWeight(QFont.Weight.Bold)
            prop = QTextFormat.Property.UserProperty
            fmt.setProperty(prop, span.id)
            sel = QTextEdit.ExtraSelection()
            sel.cursor = cursor
            sel.format = fmt
            selections.append(sel)
        self.editor.setExtraSelections(selections)

    def refresh_category_checks(self) -> None:
        self.category_list.blockSignals(True)
        self.category_list.clear()
        cats = {lb.name for lb in self.labels if lb.kind == "category"}
        current = set(self.current.categories) if self.current else set()
        for name in sorted(cats) + sorted(current - cats):
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if name in current else Qt.CheckState.Unchecked
            )
            for lb in self.labels:
                if lb.name == name and lb.kind == "category":
                    item.setForeground(QColor(lb.color))
            self.category_list.addItem(item)
        self.category_list.blockSignals(False)

    def refresh_entity_list(self) -> None:
        self.entity_list.clear()
        if self.current is None:
            return
        colors = {lb.name: lb.color for lb in self.labels if lb.kind == "span"}
        for span in sorted(self.current.spans, key=lambda s: s.start):
            item = QListWidgetItem(f"{span.label}: {span.text}")
            item.setForeground(QColor(colors.get(span.label, "#1f6feb")))
            item.setData(Qt.ItemDataRole.UserRole, span.id)
            self.entity_list.addItem(item)

    def refresh_relation_list(self) -> None:
        self.relation_list.clear()
        if self.current is None:
            return
        by_id = {s.id: s for s in self.current.spans}
        for rel in self.current.relations:
            a = by_id.get(rel.from_id)
            b = by_id.get(rel.to_id)
            if a is None or b is None:
                continue
            item = QListWidgetItem(f"{a.text} —[{rel.label}]→ {b.text}")
            item.setData(Qt.ItemDataRole.UserRole, rel.id)
            self.relation_list.addItem(item)

    def update_rel_hint(self) -> None:
        if self._pending_relation_from:
            by_id = {s.id: s for s in (self.current.spans if self.current else [])}
            name = by_id[self._pending_relation_from].text if self._pending_relation_from in by_id else "?"
            self.rel_hint.setText(f"起点：<b>{name}</b>　→ 现在点「② 选终点并建立关系」")
        else:
            self.rel_hint.setText("先点「①」选起点实体，再点「②」选终点实体")

    # ------------------------------------------------------------ 编辑事件
    def _on_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self.documents):
            return
        target = self.documents[row]
        if self.current is not None and target.id == self.current.id:
            return
        self.save(silent=True)
        self.load_document(target)

    def _on_selection_changed(self) -> None:
        text = self.editor.textCursor().selectedText()
        if text:
            self.selection_label.setText(f"已选中 {len(text)} 个字符：{text[:40]}")
        else:
            self.selection_label.setText("未选中文字")

    def _on_text_changed(self) -> None:
        if self.current is None or self._dirty:
            return
        self._dirty = True

    def _on_category_toggled(self, item: QListWidgetItem) -> None:
        if self.current is None:
            return
        name = item.text()
        checked = item.checkState() == Qt.CheckState.Checked
        cats = set(self.current.categories)
        cats.add(name) if checked else cats.discard(name)
        self.current.categories = sorted(cats)
        self._mark_dirty()

    def _on_entity_double_clicked(self, item: QListWidgetItem) -> None:
        if self.current is None:
            return
        span_id = item.data(Qt.ItemDataRole.UserRole)
        for span in self.current.spans:
            if span.id == span_id:
                cursor = QTextCursor(self.editor.document())
                cursor.setPosition(max(0, min(span.start, len(self.current.text))))
                cursor.setPosition(max(0, min(span.end, len(self.current.text))),
                                   QTextCursor.MoveMode.KeepAnchor)
                self.editor.setTextCursor(cursor)
                self.editor.setFocus()
                break

    # ------------------------------------------------------------ 标注动作
    def apply_span(self) -> None:
        text = self.editor.textCursor().selectedText()
        if not text:
            QMessageBox.information(self, "没有选中文字", "先在正文里选中要标注的文字。")
            return
        name = self.span_combo.currentText()
        if not name:
            QMessageBox.information(self, "没有实体标签", "先在右侧「标签管理」里新建一个实体标签。")
            return
        self._add_span(name)

    def apply_new_span(self) -> None:
        name = self.new_span_edit.text().strip()
        if not name:
            QMessageBox.information(self, "请输入标签名", "在文本框里输入新的实体标签名。")
            return
        ta.ensure_label(self.labels, name, "span")
        ta.save_labels(self.labels)
        self.refresh_labels()
        self.new_span_edit.clear()
        self._add_span(name)

    def _hotkey_span(self, index: int) -> None:
        names = [lb.name for lb in self.labels if lb.kind == "span"]
        if index < len(names):
            self.editor.setFocus()
            self._add_span(names[index])

    def _add_span(self, label_name: str) -> None:
        if self.current is None:
            return
        cursor = self.editor.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        if end <= start:
            return
        # 正文被手工改过时，字符下标会错位——提示先保存/重载
        if self.editor.toPlainText() != self.current.text:
            QMessageBox.warning(
                self, "正文已修改",
                "正文内容与记录不一致。请先点“保存”再标注（或重新选中该文档），"
                "否则实体位置会错位。",
            )
            return
        overlaps = self.current.overlapping(start, end)
        if overlaps:
            answer = QMessageBox.question(
                self, "与已有实体重叠",
                f"选中的区间与 {len(overlaps)} 个已有实体重叠，仍要添加吗？",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        span = ta.Span(
            id=ta.new_id(), label=label_name, start=start, end=end,
            text=self.current.text[start:end],
        )
        self.current.spans.append(span)
        self._mark_dirty()
        self.highlight_spans()
        self.refresh_entity_list()

    def _pick_relation_endpoint(self, which: str) -> None:
        if self.current is None or not self.current.spans:
            QMessageBox.information(self, "没有实体", "先给这篇文档标注至少两个实体，再建关系。")
            return
        names = [f"{s.label}: {s.text}" for s in self.current.spans]
        choice, ok = QInputDialog.getItem(self, "选择实体", f"选择关系的{'起点' if which == 'from' else '终点'}",
                                          names, 0, False)
        if not ok:
            return
        span = self.current.spans[names.index(choice)]
        if which == "from":
            self._pending_relation_from = span.id
            self.update_rel_hint()
            return
        if not self._pending_relation_from:
            QMessageBox.information(self, "还没选起点", "请先点「① 从本篇实体里选起点」。")
            return
        if self._pending_relation_from == span.id:
            QMessageBox.information(self, "起点与终点相同", "请选择另一个实体作为终点。")
            return
        label = self.rel_combo.currentText()
        if not label:
            label, ok = QInputDialog.getText(self, "关系标签", "输入关系名称（例如：任职于）")
            if not ok or not label.strip():
                return
            ta.ensure_label(self.labels, label.strip(), "relation")
            ta.save_labels(self.labels)
            self.refresh_labels()
            label = label.strip()
        self.current.relations.append(
            ta.Relation(id=ta.new_id(), label=label,
                        from_id=self._pending_relation_from, to_id=span.id)
        )
        self._pending_relation_from = None
        self._mark_dirty()
        self.refresh_relation_list()
        self.update_rel_hint()

    def delete_relation(self) -> None:
        if self.current is None:
            return
        item = self.relation_list.currentItem()
        if item is None:
            return
        rel_id = item.data(Qt.ItemDataRole.UserRole)
        self.current.relations = [r for r in self.current.relations if r.id != rel_id]
        self._mark_dirty()
        self.refresh_relation_list()

    # ------------------------------------------------------------ 标签管理
    def add_label(self) -> None:
        kinds = ["分类", "实体", "关系"]
        kind, ok = QInputDialog.getItem(self, "新建标签", "标签类型：", kinds, 1, False)
        if not ok:
            return
        name, ok2 = QInputDialog.getText(self, "新建标签", "标签名：")
        if not ok2 or not name.strip():
            return
        mapping = {"分类": "category", "实体": "span", "关系": "relation"}
        ta.ensure_label(self.labels, name.strip(), mapping[kind])
        ta.save_labels(self.labels)
        self.refresh_labels()
        self.refresh_category_checks()

    def delete_label(self) -> None:
        item = self.label_list.currentItem()
        if item is None:
            return
        label_id = item.data(Qt.ItemDataRole.UserRole)
        target = next((lb for lb in self.labels if lb.id == label_id), None)
        if target is None:
            return
        answer = QMessageBox.question(
            self, "删除标签",
            f"删除标签「{target.name}」？\n（已经用它标注的内容不会被删除，只是标签定义消失）",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.labels = [lb for lb in self.labels if lb.id != label_id]
        ta.save_labels(self.labels)
        self.refresh_labels()
        self.refresh_category_checks()

    # ------------------------------------------------------------ 文档增删
    def add_pasted(self) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "添加文本", "粘贴或输入正文（每行作为一篇文档）：")
        if not ok or not text.strip():
            return
        lines = [l for l in text.splitlines() if l.strip()]
        added = ta.add_documents(lines, source="手动粘贴")
        self.current = None
        self.reload()
        if added:
            self.list_widget.setCurrentRow(len(self.documents) - len(added))

    def import_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "导入文本", "", "文本/标注文件 (*.txt *.md *.jsonl *.json);;所有文件 (*)"
        )
        if not files:
            return
        total = 0
        errors: list[str] = []
        for name in files:
            report = ta.import_documents(Path(name))
            total += report["added"]
            errors.extend(report["errors"])
        self.current = None
        self.reload()
        msg = f"导入 {total} 篇文档。"
        if errors:
            msg += f"\n\n{len(errors)} 条问题：\n" + "\n".join(errors[:6])
        QMessageBox.information(self, "导入完成", msg)

    def delete_selected(self) -> None:
        items = self.list_widget.selectedItems()
        if not items:
            QMessageBox.information(self, "没有选中", "在左侧列表里选中要删除的文档（可 Ctrl/Shift 多选）。")
            return
        ids = [self.documents[self.list_widget.row(i)].id for i in items]
        answer = QMessageBox.question(self, "删除文档", f"删除选中的 {len(ids)} 篇文档及其标注？")
        if answer != QMessageBox.StandardButton.Yes:
            return
        ta.remove_documents(ids)
        self.current = None
        self.reload()

    # ------------------------------------------------------------ 导出
    def export(self, fmt: str) -> None:
        self.save(silent=True)
        docs = ta.load_documents()
        filters = {
            "jsonl": ("doccano JSONL (*.jsonl)", ".jsonl", ta.export_doccano),
            "conll": ("CoNLL-2003 (*.txt)", ".txt", ta.export_conll),
            "txt": ("纯文本 (*.txt)", ".txt", ta.export_plain),
        }
        caption, suffix, func = filters[fmt]
        path, _ = QFileDialog.getSaveFileName(self, "导出到", f"export{suffix}", caption)
        if not path:
            return
        only = self.only_labelled.isChecked()
        count = func(docs, Path(path), labelled_only=only)
        QMessageBox.information(self, "导出完成", f"已导出 {count} 篇文档到：\n{path}")

    # ------------------------------------------------------------ 保存与导航
    def _mark_dirty(self) -> None:
        self._dirty = True

    def save(self, *, silent: bool = True) -> None:
        if self.current is None:
            return
        text = self.editor.toPlainText()
        changed_text = text != self.current.text
        self.current.text = text
        if changed_text:
            # 正文变了，原有的实体位置很可能失效，给出明确提示
            stale = [s for s in self.current.spans if s.end > len(text)]
            if stale and not silent:
                QMessageBox.warning(
                    self, "正文改动影响实体",
                    f"有 {len(stale)} 个实体超出了新的正文长度，已自动裁掉。",
                )
            self.current.spans = [s for s in self.current.spans if s.end <= len(text)]
        doc = next((d for d in self.documents if d.id == self.current.id), None)
        if doc is not None:
            doc.text = self.current.text
            doc.categories = list(self.current.categories)
            doc.spans = list(self.current.spans)
            doc.relations = list(self.current.relations)
            import time as _time
            doc.updated = _time.time()
        ta.save_documents(self.documents)
        self._dirty = False
        # 无论静默还是显式保存都刷新列表行与统计：
        # 否则标完一篇后左侧仍显示 ⬜，用户会以为没标上
        self.refresh_row_for_current()

    def _save_if_dirty(self) -> None:
        if self._dirty:
            self.save(silent=True)

    def refresh_row_for_current(self) -> None:
        if self.current is None:
            return
        for row, doc in enumerate(self.documents):
            if doc.id == self.current.id:
                mark = "✅" if doc.labelled else "⬜"
                self.list_widget.blockSignals(True)
                item = self.list_widget.item(row)
                if item is not None:
                    item.setText(f"{mark} {doc.preview}")
                self.list_widget.blockSignals(False)
                break
        self.refresh_stats()

    def step(self, delta: int) -> None:
        if not self.documents:
            return
        row = self.list_widget.currentRow()
        if row < 0:
            row = 0
        target = max(0, min(len(self.documents) - 1, row + delta))
        self.save(silent=True)
        self.list_widget.setCurrentRow(target)
        if target == row:
            self.load_document(self.documents[target])

    def shutdown(self) -> None:
        self._save_if_dirty()
