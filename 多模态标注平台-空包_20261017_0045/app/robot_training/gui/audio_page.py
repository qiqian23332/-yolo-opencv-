"""音频标注页（以 Audino 为模板）。

布局：
    左：音频列表（✅ 已标注 / ⬜ 未标注）+ 导入/删除
    中：波形画布（拖拽框选区间、滚轮缩放、点击跳转）+ 播放控制 + 区间列表
    右：区间标签 / 转写 / 导入导出 / 标签管理

播放用 QtMultimedia（Qt6Multimedia 已随 PyQt6-Qt6 一起分发，无需额外依赖），
播放失败时给出明确提示而不是静默失效。
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl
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
    QSlider,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import audio_annot as aa
from .waveform import WaveformCanvas

try:      # 播放能力：QtMultimedia 缺失时降级为"只能标注、不能播放"
    from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

    PLAYBACK_AVAILABLE = True
    PLAYBACK_WHY = ""
except Exception as exc:      # pragma: no cover
    QAudioOutput = QMediaPlayer = None      # type: ignore[assignment]
    PLAYBACK_AVAILABLE = False
    PLAYBACK_WHY = f"{type(exc).__name__}: {exc}"


class AudioAnnotPage(QWidget):
    """音频标注主页面。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.labels: list[aa.AudioLabel] = aa.load_labels()
        self.items: list[aa.AudioItem] = []
        self.current: aa.AudioItem | None = None
        self._dirty = False
        self._seeking = False

        # ---------------- 播放器
        self._player = None
        self._audio_out = None
        if PLAYBACK_AVAILABLE:
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)
            self._audio_out.setVolume(0.9)
            self._player.positionChanged.connect(self._on_position)
            self._player.errorOccurred.connect(self._on_play_error)
        self._ticker = QTimer(self)
        self._ticker.setInterval(50)
        self._ticker.timeout.connect(self._tick)

        # ---------------- 左：音频列表
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list_widget.currentRowChanged.connect(self._on_row_changed)
        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet("color:#8b949e;")

        import_btn = QPushButton("📂 导入音频（wav）")
        import_btn.setToolTip("支持 PCM WAV（8/16/32 位，单/多声道）。mp3 等格式会提示先转成 wav。")
        import_btn.clicked.connect(self.import_audio)
        del_btn = QPushButton("🗑 删除选中音频")
        del_btn.clicked.connect(self.delete_selected)

        # ---------------- 选择工具（批量删除时最常用）
        self.sel_count_label = QLabel()
        self.sel_count_label.setStyleSheet("color:#8b949e;")
        self.delete_btn = del_btn          # 提成属性，方便更新按钮文案与计数
        select_all_btn = QPushButton("全选")
        select_all_btn.setToolTip("选中列表里全部音频")
        select_all_btn.clicked.connect(self.select_all_items)
        invert_btn = QPushButton("反选")
        invert_btn.setToolTip("把已选与未选的互换")
        invert_btn.clicked.connect(self.invert_selection)
        clear_sel_btn = QPushButton("清空选择")
        clear_sel_btn.setToolTip("取消所有选中（不会删除任何东西）")
        clear_sel_btn.clicked.connect(self.clear_selection)
        pick_unlabelled_btn = QPushButton("选中未标注")
        pick_unlabelled_btn.setToolTip("一次选中所有还没有标注的音频")
        pick_unlabelled_btn.clicked.connect(lambda: self.select_by_state("unlabelled"))
        pick_labelled_btn = QPushButton("选中已标注")
        pick_labelled_btn.setToolTip("一次选中所有已标注的音频")
        pick_labelled_btn.clicked.connect(lambda: self.select_by_state("labelled"))
        self.list_widget.itemSelectionChanged.connect(self._update_sel_count)


        left_box = QGroupBox("音频")
        left = QVBoxLayout(left_box)
        left.addWidget(self.list_widget, 1)
        left.addWidget(import_btn)
        left.addWidget(del_btn)
        left.addWidget(select_all_btn)
        left.addWidget(invert_btn)
        left.addWidget(clear_sel_btn)
        left.addWidget(pick_unlabelled_btn)
        left.addWidget(pick_labelled_btn)
        left.addWidget(self.sel_count_label)
        left.addWidget(self.stats_label)

        # ---------------- 中：波形 + 控制
        self.canvas = WaveformCanvas()
        self.canvas.seek_requested.connect(self.seek)
        self.canvas.segment_created.connect(self.on_segment_created)
        self.canvas.segment_moved.connect(self.on_segment_moved)
        self.canvas.segment_clicked.connect(self.on_segment_clicked)

        self.play_btn = QPushButton("▶ 播放")
        self.play_btn.clicked.connect(self.toggle_play)
        self.stop_btn = QPushButton("⏹ 停止")
        self.stop_btn.clicked.connect(self.stop_play)
        self.back_btn = QPushButton("⏪ 2s")
        self.back_btn.clicked.connect(lambda: self.seek(max(0.0, self.position() - 2.0)))
        self.fwd_btn = QPushButton("⏩ 2s")
        self.fwd_btn.clicked.connect(lambda: self.seek(self.position() + 2.0))
        self.play_span_btn = QPushButton("▶ 播放选中区间")
        self.play_span_btn.clicked.connect(self.play_selected_span)
        self.zoom_out_btn = QPushButton("🔍 全览")
        self.zoom_out_btn.clicked.connect(self.reset_zoom)

        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(0, 100)
        volume.setValue(90)
        volume.setMaximumWidth(110)
        volume.valueChanged.connect(self._on_volume)

        self.time_label = QLabel("00:00.00 / 00:00.00")
        self.time_label.setStyleSheet("color:#8b949e;")

        controls = QHBoxLayout()
        for widget in (self.play_btn, self.stop_btn, self.back_btn, self.fwd_btn,
                       self.play_span_btn, self.zoom_out_btn):
            controls.addWidget(widget)
        controls.addWidget(QLabel("音量"))
        controls.addWidget(volume)
        controls.addWidget(self.time_label)
        controls.addStretch(1)

        self.segment_list = QListWidget()
        self.segment_list.setMaximumHeight(130)
        self.segment_list.currentRowChanged.connect(self._on_segment_row_changed)

        center = QVBoxLayout()
        center.addWidget(self.canvas, 1)
        center.addLayout(controls)
        center.addWidget(QLabel("区间列表（点一下选中，可编辑起止与文字）"))
        center.addWidget(self.segment_list)

        # ---------------- 右：标签与导出
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_segment_tab(), "区间")
        self.tabs.addTab(self._build_transcript_tab(), "转写")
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
        splitter.setSizes([240, 720, 340])

        nav = QHBoxLayout()
        self.prev_btn = QPushButton("◀ 上一段")
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = QPushButton("下一段 ▶")
        self.next_btn.clicked.connect(lambda: self.step(1))
        save_btn = QPushButton("💾 保存（Ctrl+S）")
        save_btn.clicked.connect(lambda: self.save(silent=False))
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        nav.addWidget(save_btn)
        if not PLAYBACK_AVAILABLE:
            warn = QLabel(f"⚠ 播放不可用：{PLAYBACK_WHY}")
            warn.setStyleSheet("color:#bb8009;")
            nav.addWidget(warn)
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

        self.reload()

    # ------------------------------------------------------------ 右栏
    def _build_segment_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("先在波形上拖出一段，再选标签"))
        self.segment_combo = QComboBox()
        layout.addWidget(self.segment_combo)
        apply_btn = QPushButton("给选中区间打这个标签")
        apply_btn.clicked.connect(self.apply_label_to_selected)
        layout.addWidget(apply_btn)

        row = QHBoxLayout()
        row.addWidget(QLabel("起点"))
        self.start_edit = QLineEdit()
        self.start_edit.setPlaceholderText("0:01.20")
        row.addWidget(self.start_edit)
        row.addWidget(QLabel("终点"))
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("0:03.40")
        row.addWidget(self.end_edit)
        layout.addLayout(row)
        set_btn = QPushButton("应用起止时间")
        set_btn.clicked.connect(self.apply_times)
        layout.addWidget(set_btn)
        play_sel = QPushButton("▶ 试听这个区间")
        play_sel.clicked.connect(self.play_selected_span)
        layout.addWidget(play_sel)

        self.note_edit = QLineEdit()
        self.note_edit.setPlaceholderText("这个区间的文字（可选，用于转写）")
        self.note_edit.editingFinished.connect(self.apply_note)
        layout.addWidget(self.note_edit)

        del_btn = QPushButton("删除选中区间")
        del_btn.clicked.connect(self.delete_selected_segment)
        layout.addWidget(del_btn)

        hint = QLabel("快捷键：空格 播放/暂停｜Delete 删除区间｜滚轮缩放波形")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8b949e;")
        layout.addWidget(hint)
        layout.addStretch(1)
        return widget

    def _build_transcript_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("整段音频的转写"))
        self.transcript_edit = QTextEdit()
        self.transcript_edit.setPlaceholderText("输入或粘贴这段音频的完整文字…")
        self.transcript_edit.textChanged.connect(self._on_transcript_changed)
        layout.addWidget(self.transcript_edit, 1)
        save_btn = QPushButton("保存转写")
        save_btn.clicked.connect(self.apply_transcript)
        layout.addWidget(save_btn)
        auto_btn = QPushButton("用区间文字拼出转写")
        auto_btn.setToolTip("把各区间 note 按时间顺序拼起来，填进上面的转写框")
        auto_btn.clicked.connect(self.build_transcript_from_segments)
        layout.addWidget(auto_btn)
        return widget

    def _build_export_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("导出（每次导出全部音频）"))
        self.only_labelled_cb = QCheckBox("只导出已标注的音频")
        self.only_labelled_cb.setChecked(False)
        layout.addWidget(self.only_labelled_cb)
        for text, fmt in (
            ("导出 Audino JSONL（推荐）", "audino"),
            ("导出完整 JSONL（可回灌）", "jsonl"),
            ("导出 Praat TextGrid（每段一个文件）", "textgrid"),
            ("导出转写文本", "text"),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(lambda _checked=False, f=fmt: self.export(f))
            layout.addWidget(btn)
        layout.addStretch(1)
        return widget

    def _build_label_admin(self) -> QWidget:
        box = QGroupBox("标签管理")
        layout = QVBoxLayout(box)
        self.label_list = QListWidget()
        self.label_list.setMaximumHeight(120)
        add_btn = QPushButton("＋ 新建标签…")
        add_btn.clicked.connect(self.add_label)
        del_btn = QPushButton("删除选中标签")
        del_btn.clicked.connect(self.delete_label)
        layout.addWidget(self.label_list)
        layout.addWidget(add_btn)
        layout.addWidget(del_btn)
        return box

    # ------------------------------------------------------------ 加载

    # ------------------------------------------------------------ 选择工具
    def _update_sel_count(self) -> None:
        """实时显示"已选 N / 共 M"，让用户清楚将要操作多少音频。"""
        total = len(self.items)
        picked = len(self.list_widget.selectedItems())
        if picked:
            self.sel_count_label.setText(f"已选 {picked} / 共 {total} 段")
            self.delete_btn.setText(f"🗑 删除选中的 {picked} 段")
        else:
            self.sel_count_label.setText(f"共 {total} 段（未选择）")
            self.delete_btn.setText("🗑 删除选中音频")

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
            for row, entry in enumerate(self.items):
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
        self.labels = aa.load_labels()
        self.items = aa.load_items()
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for item in self.items:
            mark = "✅" if item.labelled else "⬜"
            duration = aa.format_time(item.duration)
            item_w = QListWidgetItem(f"{mark} {item.name}  ({duration})")
            item_w.setToolTip(f"{item.sample_rate}Hz {item.channels}ch\n{item.path}")
            self.list_widget.addItem(item_w)
        self.list_widget.blockSignals(False)
        self.refresh_labels()
        self.refresh_stats()
        self._update_sel_count()
        if self.items:
            row = 0
            if self.current is not None:
                ids = [i.id for i in self.items]
                if self.current.id in ids:
                    row = ids.index(self.current.id)
            self.list_widget.setCurrentRow(row)
            self.list_widget.clearSelection()
            self.list_widget.setCurrentItem(None)
            self.load_item(self.items[row])
        else:
            self.current = None
            self.canvas.clear()
            self.segment_list.clear()
            self.transcript_edit.blockSignals(True)
            self.transcript_edit.clear()
            self.transcript_edit.blockSignals(False)

    def refresh_stats(self) -> None:
        st = aa.stats(self.items)
        self.stats_label.setText(
            f"音频 {st['items']} 段（已标注 {st['labelled']}）\n"
            f"区间 {st['segments']} 个｜转写 {st['transcripts']} 条\n"
            f"总时长 {aa.format_time(st['duration'])}"
        )

    def refresh_labels(self) -> None:
        keep = self.segment_combo.currentText()
        self.segment_combo.clear()
        for lb in self.labels:
            self.segment_combo.addItem(lb.name)
        if keep:
            idx = self.segment_combo.findText(keep)
            if idx >= 0:
                self.segment_combo.setCurrentIndex(idx)
        self.label_list.clear()
        for lb in self.labels:
            w = QListWidgetItem(lb.name)
            w.setData(Qt.ItemDataRole.UserRole, lb.id)
            self.label_list.addItem(w)

    def load_item(self, item: aa.AudioItem) -> None:
        self.stop_play()
        self.current = item
        path = aa.resolve_audio(item)
        if not path.exists():
            self.canvas.clear()
            QMessageBox.warning(self, "找不到音频文件", f"文件不存在：\n{path}")
        else:
            try:
                mins, maxs, _, duration = aa.waveform_peaks(path, buckets=2400)
                if item.duration <= 0:
                    item.duration = duration
                self.canvas.set_waveform(mins, maxs, item.duration or duration)
            except Exception as exc:
                self.canvas.clear()
                QMessageBox.warning(self, "读取波形失败", f"{type(exc).__name__}: {exc}")
            if self._player is not None:
                self._player.setSource(QUrl.fromLocalFile(str(path.resolve())))
        self.refresh_canvas_segments()
        self.refresh_segment_list()
        self.transcript_edit.blockSignals(True)
        self.transcript_edit.setPlainText(item.transcript)
        self.transcript_edit.blockSignals(False)
        self._dirty = False
        self.update_time_label()

    def refresh_canvas_segments(self) -> None:
        colors = {lb.name: lb.color for lb in self.labels}
        self.canvas.set_segments(self.current.segments if self.current else [], colors)

    def refresh_segment_list(self) -> None:
        # 重建列表会丢掉选中状态，导致"改起止时间/文字"这类连续操作失效，
        # 所以先记住当前选中的区间 id，重建后恢复选中并回填输入框。
        keep_id = None
        row = self.segment_list.currentRow()
        if row >= 0 and self.segment_list.item(row) is not None:
            keep_id = self.segment_list.item(row).data(Qt.ItemDataRole.UserRole)
        self.segment_list.blockSignals(True)
        self.segment_list.clear()
        restore_row = -1
        if self.current is not None:
            for seg in sorted(self.current.segments, key=lambda s: s.start):
                text = f"[{aa.format_time(seg.start)} → {aa.format_time(seg.end)}] {seg.label}"
                if seg.note:
                    text += f"　{seg.note}"
                w = QListWidgetItem(text)
                w.setData(Qt.ItemDataRole.UserRole, seg.id)
                self.segment_list.addItem(w)
                if seg.id == keep_id:
                    restore_row = self.segment_list.count() - 1
        if restore_row >= 0:
            self.segment_list.setCurrentRow(restore_row)
        self.segment_list.blockSignals(False)
        if restore_row >= 0:
            self._on_segment_row_changed(restore_row)
        else:
            self.canvas.selected_id = None
            self.canvas.update()

    # ------------------------------------------------------------ 播放
    def _on_volume(self, value: int) -> None:
        if self._audio_out is not None:
            self._audio_out.setVolume(value / 100.0)

    def position(self) -> float:
        if self._player is None:
            return self.canvas.playhead
        return self._player.position() / 1000.0

    def duration(self) -> float:
        if self.current is not None and self.current.duration > 0:
            return self.current.duration
        if self._player is not None and self._player.duration() > 0:
            return self._player.duration() / 1000.0
        return 0.0

    def toggle_play(self) -> None:
        if self._player is None:
            QMessageBox.information(self, "播放不可用",
                                    f"当前运行环境缺少 QtMultimedia：\n{PLAYBACK_WHY}\n\n"
                                    "仍然可以正常标注（波形、区间、导出都不受影响）。")
            return
        if self.current is None:
            return
        state = self._player.playbackState()
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
            self.play_btn.setText("▶ 播放")
            self._ticker.stop()
        else:
            self._player.play()
            self.play_btn.setText("⏸ 暂停")
            self._ticker.start()
            self._play_limit = None

    def stop_play(self) -> None:
        if self._player is not None:
            self._player.stop()
        self.play_btn.setText("▶ 播放")
        self._ticker.stop()
        self.canvas.set_playhead(0.0)
        self.update_time_label()

    def seek(self, seconds: float) -> None:
        seconds = max(0.0, min(seconds, max(self.duration(), 0.0)))
        if self._player is not None:
            self._player.setPosition(int(seconds * 1000))
        self.canvas.set_playhead(seconds)
        self.update_time_label()

    def play_selected_span(self) -> None:
        seg = self.selected_segment()
        if seg is None:
            QMessageBox.information(self, "没有选中区间", "先在下面列表或波形上选中一个区间。")
            return
        if self._player is None:
            QMessageBox.information(self, "播放不可用", PLAYBACK_WHY or "缺少 QtMultimedia")
            return
        self._player.setPosition(int(seg.start * 1000))
        self._player.play()
        self.play_btn.setText("⏸ 暂停")
        self._ticker.start()
        self._play_limit = seg.end

    def reset_zoom(self) -> None:
        self.canvas.zoom = 1.0
        self.canvas.view_start = 0.0
        self.canvas.update()

    def _tick(self) -> None:
        pos = self.position()
        self.canvas.set_playhead(pos)
        self.update_time_label()
        limit = getattr(self, "_play_limit", None)
        if limit is not None and pos >= limit - 0.01:
            self._player.pause()
            self.play_btn.setText("▶ 播放")
            self._ticker.stop()

    def _on_position(self, ms: int) -> None:
        if self._ticker.isActive():
            self.canvas.set_playhead(ms / 1000.0)
            self.update_time_label()

    def _on_play_error(self, *_args) -> None:
        if self._player is not None and self._player.errorString():
            self.play_btn.setText("▶ 播放")
            self._ticker.stop()

    def update_time_label(self) -> None:
        self.time_label.setText(f"{aa.format_time(self.position())} / "
                                f"{aa.format_time(self.duration())}")

    # ------------------------------------------------------------ 区间操作
    def selected_segment(self):
        if self.current is None:
            return None
        row = self.segment_list.currentRow()
        if row < 0:
            return None
        seg_id = self.segment_list.item(row).data(Qt.ItemDataRole.UserRole)
        return next((s for s in self.current.segments if s.id == seg_id), None)

    def _on_segment_row_changed(self, row: int) -> None:
        seg = self.selected_segment()
        if seg is None:
            return
        self.canvas.selected_id = seg.id
        self.start_edit.setText(aa.format_time(seg.start))
        self.end_edit.setText(aa.format_time(seg.end))
        self.note_edit.setText(seg.note)
        self.canvas.update()

    def on_segment_clicked(self, seg_id: str) -> None:
        for row in range(self.segment_list.count()):
            if self.segment_list.item(row).data(Qt.ItemDataRole.UserRole) == seg_id:
                self.segment_list.setCurrentRow(row)
                break

    def on_segment_created(self, start: float, end: float) -> None:
        if self.current is None:
            return
        label = self.segment_combo.currentText()
        if not label:
            QMessageBox.information(self, "没有标签", "先在右侧「标签管理」里新建一个音频标签。")
            return
        seg = aa.Segment(id=aa.new_id(), label=label, start=start, end=end)
        self.current.segments.append(seg)
        self._mark_dirty()
        self.refresh_canvas_segments()
        self.refresh_segment_list()
        self.on_segment_clicked(seg.id)

    def on_segment_moved(self, seg_id: str, start: float, end: float) -> None:
        if self.current is None:
            return
        seg = next((s for s in self.current.segments if s.id == seg_id), None)
        if seg is None:
            return
        seg.start, seg.end = start, end
        self._mark_dirty()
        self.refresh_canvas_segments()
        self.refresh_segment_list()
        self.on_segment_clicked(seg_id)

    def apply_label_to_selected(self) -> None:
        seg = self.selected_segment()
        if seg is None:
            QMessageBox.information(self, "没有选中区间", "先选中一个区间。")
            return
        seg.label = self.segment_combo.currentText()
        self._mark_dirty()
        self.refresh_canvas_segments()
        self.refresh_segment_list()

    def apply_times(self) -> None:
        seg = self.selected_segment()
        if seg is None:
            QMessageBox.information(self, "没有选中区间", "先选中一个区间。")
            return
        try:
            start = aa.parse_time(self.start_edit.text())
            end = aa.parse_time(self.end_edit.text())
        except Exception:
            QMessageBox.warning(self, "时间格式不对",
                                "请用 12.5 或 0:12.50 或 0:00:12.50 这样的写法。")
            return
        if end <= start:
            QMessageBox.warning(self, "终点早于起点", "终点必须大于起点。")
            return
        seg.start, seg.end = start, end
        self._mark_dirty()
        self.refresh_canvas_segments()
        self.refresh_segment_list()

    def apply_note(self) -> None:
        seg = self.selected_segment()
        if seg is None:
            return
        if seg.note != self.note_edit.text():
            seg.note = self.note_edit.text()
            self._mark_dirty()
            self.refresh_segment_list()

    def delete_selected_segment(self) -> None:
        seg = self.selected_segment()
        if seg is None or self.current is None:
            return
        self.current.segments = [s for s in self.current.segments if s.id != seg.id]
        self.canvas.selected_id = None
        self._mark_dirty()
        self.refresh_canvas_segments()
        self.refresh_segment_list()

    # ------------------------------------------------------------ 转写
    def _on_transcript_changed(self) -> None:
        if self.current is None:
            return
        self._mark_dirty()

    def apply_transcript(self) -> None:
        if self.current is None:
            return
        self.current.transcript = self.transcript_edit.toPlainText().strip()
        self._mark_dirty()
        self.save(silent=True)

    def build_transcript_from_segments(self) -> None:
        if self.current is None:
            return
        parts = [s.note for s in sorted(self.current.segments, key=lambda x: x.start) if s.note]
        if not parts:
            QMessageBox.information(self, "区间里还没有文字",
                                    "先给区间填上文字（在「区间」页签的输入框里）。")
            return
        self.transcript_edit.setPlainText(" ".join(parts))
        self.apply_transcript()

    # ------------------------------------------------------------ 标签
    def add_label(self) -> None:
        name, ok = QInputDialog.getText(self, "新建音频标签", "标签名：")
        if not ok or not name.strip():
            return
        aa.ensure_label(self.labels, name.strip())
        aa.save_labels(self.labels)
        self.refresh_labels()
        self.refresh_canvas_segments()

    def delete_label(self) -> None:
        w = self.label_list.currentItem()
        if w is None:
            return
        label_id = w.data(Qt.ItemDataRole.UserRole)
        target = next((lb for lb in self.labels if lb.id == label_id), None)
        if target is None:
            return
        if QMessageBox.question(self, "删除标签",
                                f"删除标签「{target.name}」？（已标注的内容不会被删除）"
                                ) != QMessageBox.StandardButton.Yes:
            return
        self.labels = [lb for lb in self.labels if lb.id != label_id]
        aa.save_labels(self.labels)
        self.refresh_labels()

    # ------------------------------------------------------------ 导入删除
    def import_audio(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "导入音频", "", "音频 (*.wav);;所有文件 (*)"
        )
        if not files:
            return
        report = aa.add_audio([Path(f) for f in files])
        self.current = None
        self.reload()
        msg = f"成功加入 {report['added']} 段音频。"
        if report["skipped"]:
            msg += f"\n\n{len(report['skipped'])} 个未加入：\n" + "\n".join(report["skipped"][:8])
        QMessageBox.information(self, "导入完成", msg)

    def delete_selected(self) -> None:
        rows = self.list_widget.selectedItems()
        if not rows:
            QMessageBox.information(self, "没有选中", "在左侧列表里选中音频（可多选）。")
            return
        ids = [self.items[self.list_widget.row(i)].id for i in rows]
        if QMessageBox.question(self, "删除音频",
                                f"删除选中的 {len(ids)} 段音频及其标注？"
                                "（clips 目录里的音频文件也会一起删除）"
                                ) != QMessageBox.StandardButton.Yes:
            return
        aa.remove_items(ids, delete_files=True)
        self.stop_play()
        self.current = None
        self.reload()

    # ------------------------------------------------------------ 导出
    def export(self, fmt: str) -> None:
        self.save(silent=True)
        items = aa.load_items()
        only = self.only_labelled_cb.isChecked()
        if fmt == "textgrid":
            path = QFileDialog.getExistingDirectory(self, "选择导出目录（每段音频一个 .TextGrid）")
            if not path:
                return
            count = aa.export_textgrid(items, Path(path), labelled_only=only)
            QMessageBox.information(self, "导出完成", f"已导出 {count} 个 TextGrid 到：\n{path}")
            return
        filters = {
            "audino": ("Audino JSONL (*.jsonl)", ".jsonl", aa.export_audino),
            "jsonl": ("完整 JSONL (*.jsonl)", ".jsonl", aa.export_jsonl),
            "text": ("转写文本 (*.txt)", ".txt", aa.export_transcripts),
        }
        caption, suffix, func = filters[fmt]
        path, _ = QFileDialog.getSaveFileName(self, "导出到", f"audio_export{suffix}", caption)
        if not path:
            return
        count = func(items, Path(path), labelled_only=only)
        QMessageBox.information(self, "导出完成", f"已导出 {count} 段音频的标注到：\n{path}")

    # ------------------------------------------------------------ 保存导航
    def _mark_dirty(self) -> None:
        self._dirty = True

    def save(self, *, silent: bool = True) -> None:
        if self.current is None:
            return
        self.current.transcript = self.transcript_edit.toPlainText().strip()
        import time as _time
        self.current.updated = _time.time()
        target = next((i for i in self.items if i.id == self.current.id), None)
        if target is not None:
            target.transcript = self.current.transcript
            target.segments = list(self.current.segments)
        aa.save_items(self.items)
        self._dirty = False
        self.refresh_row_for_current()

    def _save_if_dirty(self) -> None:
        if self._dirty:
            self.save(silent=True)

    def refresh_row_for_current(self) -> None:
        if self.current is None:
            return
        for row, item in enumerate(self.items):
            if item.id == self.current.id:
                mark = "✅" if item.labelled else "⬜"
                text = f"{mark} {item.name}  ({aa.format_time(item.duration)})"
                self.list_widget.blockSignals(True)
                w = self.list_widget.item(row)
                if w is not None:
                    w.setText(text)
                self.list_widget.blockSignals(False)
                break
        self.refresh_stats()

    def _on_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self.items):
            return
        target = self.items[row]
        if self.current is not None and target.id == self.current.id:
            return
        self.save(silent=True)
        self.load_item(target)

    def step(self, delta: int) -> None:
        if not self.items:
            return
        row = self.list_widget.currentRow()
        if row < 0:
            row = 0
        target = max(0, min(len(self.items) - 1, row + delta))
        self.save(silent=True)
        self.list_widget.setCurrentRow(target)
        if target == row:
            self.load_item(self.items[target])

    def shutdown(self) -> None:
        self._save_if_dirty()
        self.stop_play()
