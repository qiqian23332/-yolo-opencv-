"""模型训练页：一键生成 my_data.yaml、后台训练、进度与日志、自动归档 best.pt。"""
from __future__ import annotations

import os
import re
from pathlib import Path

from PyQt6.QtCore import QProcess, QProcessEnvironment, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config, dataset, models
from .widgets import danger_button, primary_button

_EPOCH_RE = re.compile(r"^\s*(\d+)/(\d+)\s")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class TrainPage(QWidget):
    """训练：参数配置 + 实时日志 + 进度条 + 结果归档。"""

    model_ready = pyqtSignal(str)   # 训练产出的模型路径

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.process: QProcess | None = None
        self.total_epochs = 1
        self.last_save_dir: Path | None = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(900)
        self._refresh_timer.timeout.connect(self._poll_results)
        # 兜底：子进程报告训练结束后若迟迟不退出，强制收尾，避免界面一直“训练中”
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.setInterval(30000)
        self._watchdog.timeout.connect(self._on_watchdog)

        # ---------------- 参数
        self.base_combo = QComboBox()
        self.base_combo.setEditable(True)
        self.base_combo.setMinimumWidth(220)
        self._fill_base_models()
        browse_base = QPushButton("浏览…")
        browse_base.clicked.connect(self._browse_base)

        train_cfg = self.ctx.settings.get("train", {})
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 5000)
        self.epochs_spin.setValue(int(train_cfg.get("epochs", 100)))
        self.imgsz_combo = QComboBox()
        for size in (320, 416, 512, 640, 768, 960, 1280):
            self.imgsz_combo.addItem(str(size), size)
        self.imgsz_combo.setCurrentText(str(train_cfg.get("imgsz", 640)))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 256)
        self.batch_spin.setValue(int(train_cfg.get("batch", 8)))
        self.device_combo = QComboBox()
        self._fill_devices()
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, 16)
        self.workers_spin.setValue(int(train_cfg.get("workers", 2)))
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(0, 1000)
        self.patience_spin.setValue(int(train_cfg.get("patience", 50)))
        self.name_edit = QLineEdit(str(train_cfg.get("run_name", "train")))
        self.pretrained_check = QCheckBox("使用预训练权重（推荐）")
        self.pretrained_check.setChecked(True)

        # ---------------- 校验与按钮
        self.scope_label = QLabel(
            "训练范围：本页只训练<b>图像</b>目标检测模型（YOLO）。"
            "文本 / 音频标注的数据在「数据处理」里导出成 doccano / CoNLL / TextGrid 等格式后，"
            "需要用对应框架另行训练——平台暂未内置这两类模型的训练。"
        )
        self.scope_label.setWordWrap(True)
        self.scope_label.setStyleSheet("color:#8b949e; padding:2px 4px;")
        self.check_label = QLabel()
        self.check_label.setWordWrap(True)
        self.check_btn = QPushButton("检查数据集")
        self.check_btn.clicked.connect(self.check_dataset)
        self.start_btn = primary_button("▶ 开始训练")
        self.start_btn.clicked.connect(self.start_training)
        self.stop_btn = danger_button("■ 中断训练")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        self.interrupted = False
        self.open_runs_btn = QPushButton("打开 runs 目录")
        self.open_runs_btn.clicked.connect(lambda: self._open_dir(config.RUNS_DIR))
        self.reset_module_btn = QPushButton("♻ 重置本模块（清空训练输出）")
        self.reset_module_btn.setToolTip("清空 runs/detect 下的训练输出目录（含权重与图表）")
        self.reset_module_btn.clicked.connect(self.reset_module_data)
        self.goto_test_btn = primary_button("下一步：模型测试")
        self.goto_test_btn.setEnabled(False)
        self.goto_test_btn.clicked.connect(lambda: self.ctx.goto("test"))

        # ---------------- 进度与日志
        self.progress = QProgressBar()
        self.progress.setFormat("就绪")
        self.status_label = QLabel("尚未开始")
        self.status_label.setStyleSheet("color:#8b949e;")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        self.log.setStyleSheet("font-family:Consolas,monospace; font-size:12px;")

        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["指标", "数值"])
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        # ---------------- 布局
        param_box = QGroupBox("训练参数")
        param_layout = QVBoxLayout(param_box)
        base_row = QHBoxLayout()
        base_row.addWidget(QLabel("基础权重："))
        base_row.addWidget(self.base_combo, 1)
        base_row.addWidget(browse_base)
        param_layout.addLayout(base_row)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("轮数 epochs："))
        row1.addWidget(self.epochs_spin)
        row1.addWidget(QLabel("图像尺寸："))
        row1.addWidget(self.imgsz_combo)
        row1.addStretch(1)
        param_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("批大小 batch："))
        row2.addWidget(self.batch_spin)
        row2.addWidget(QLabel("设备："))
        row2.addWidget(self.device_combo, 1)
        param_layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("数据加载进程："))
        row3.addWidget(self.workers_spin)
        row3.addWidget(QLabel("早停耐心："))
        row3.addWidget(self.patience_spin)
        row3.addWidget(QLabel("输出名："))
        row3.addWidget(self.name_edit, 1)
        param_layout.addLayout(row3)

        # ---------------- 算力 / 功耗（笔记本降温）
        self.power_combo = QComboBox()
        for key, preset in config.POWER_PROFILES.items():
            self.power_combo.addItem(str(preset["label"]), key)
        self.power_combo.currentIndexChanged.connect(self._on_power_changed)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 64)
        self.threads_spin.setSpecialValueText("不限制")
        self.delay_spin = QDoubleSpinBox()
        self.delay_spin.setRange(0.0, 2.0)
        self.delay_spin.setSingleStep(0.02)
        self.delay_spin.setDecimals(2)
        self.delay_spin.setSuffix(" 秒")
        self.power_hint = QLabel()
        self.power_hint.setWordWrap(True)
        self.power_hint.setStyleSheet("color:#8b949e;")

        power_box = QGroupBox("算力 / 功耗（笔记本怕热就调这里）")
        power_layout = QVBoxLayout(power_box)
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("效率模式："))
        profile_row.addWidget(self.power_combo, 1)
        power_layout.addLayout(profile_row)
        limit_row = QHBoxLayout()
        limit_row.addWidget(QLabel("CPU 线程数："))
        limit_row.addWidget(self.threads_spin)
        limit_row.addWidget(QLabel("批次间隔："))
        limit_row.addWidget(self.delay_spin)
        limit_row.addStretch(1)
        power_layout.addLayout(limit_row)

        # AMP 混合精度：默认用本地模型自检，避免官方行为去 GitHub 下载 yolo26n.pt
        self.amp_check_combo = QComboBox()
        self.amp_check_combo.addItem("跳过自检，直接开 AMP（推荐，不联网、最快）", "skip")
        self.amp_check_combo.addItem("用本地模型做一次自检（不联网，仅提示）", "local")
        self.amp_check_combo.addItem("官方自检（会联网下载 yolo26n.pt，卡住别选）", "stock")
        self.amp_combo = QComboBox()
        self.amp_combo.addItem("自动（按自检结果）", "auto")
        self.amp_combo.addItem("强制开启", "on")
        self.amp_combo.addItem("关闭（出现 NaN/零 mAP 时用）", "off")
        amp_row = QHBoxLayout()
        amp_row.addWidget(QLabel("AMP 自检："))
        amp_row.addWidget(self.amp_check_combo, 1)
        amp_row.addWidget(QLabel("混合精度："))
        amp_row.addWidget(self.amp_combo, 1)
        power_layout.addLayout(amp_row)
        power_layout.addWidget(self.power_hint)
        param_layout.addWidget(self.pretrained_check)
        param_layout.addWidget(self.scope_label)
        param_layout.addWidget(self.check_label)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.check_btn)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.goto_test_btn)
        btn_row.addWidget(self.open_runs_btn)
        btn_row.addWidget(self.reset_module_btn)
        param_layout.addLayout(btn_row)

        progress_box = QGroupBox("训练进度")
        progress_layout = QVBoxLayout(progress_box)
        progress_layout.addWidget(self.progress)
        progress_layout.addWidget(self.status_label)

        log_box = QGroupBox("训练日志")
        log_layout = QVBoxLayout(log_box)
        log_layout.addWidget(self.log)

        metrics_box = QGroupBox("最终指标（来自 results.csv）")
        metrics_layout = QVBoxLayout(metrics_box)
        metrics_layout.addWidget(self.metrics_table)

        left = QVBoxLayout()
        left.addWidget(param_box)
        left.addWidget(power_box)
        left.addWidget(progress_box)
        left.addWidget(metrics_box)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(log_box, 1)
        right.addWidget(self.ctx.home_button("返回主菜单"))

        root = QHBoxLayout(self)
        root.addLayout(left, 3)
        root.addLayout(right, 4)

        self.check_dataset()

        # 恢复上次的效率模式，并按预设填好线程数 / 批次间隔
        saved_profile = str(train_cfg.get("power_profile", "balanced"))
        profile_index = self.power_combo.findData(saved_profile)
        self.power_combo.setCurrentIndex(max(profile_index, 0))
        self._on_power_changed()
        if saved_profile == "custom":
            self.threads_spin.setValue(int(train_cfg.get("threads", 0)))
            self.delay_spin.setValue(float(train_cfg.get("batch_delay", 0.0)))
        for combo, key, fallback in (
            (self.amp_check_combo, "amp_check", "local"),
            (self.amp_combo, "amp", "auto"),
        ):
            index2 = combo.findData(str(train_cfg.get(key, fallback)))
            combo.setCurrentIndex(max(index2, 0))

    # ------------------------------------------------------------ 初始化辅助
    def _fill_base_models(self) -> None:
        self.base_combo.clear()
        for info in models.discover_models():
            self.base_combo.addItem(f"{info.name}（{info.source}）", str(info.path))
        current = self.ctx.settings.get("train", {}).get("base_model") or str(config.PRETRAINED_MODEL)
        index = self.base_combo.findData(current)
        if index >= 0:
            self.base_combo.setCurrentIndex(index)
        elif config.PRETRAINED_MODEL.exists():
            self.base_combo.setCurrentIndex(0)

    def _fill_devices(self) -> None:
        self.device_combo.clear()
        for value, label in config.available_devices():
            self.device_combo.addItem(label, value)
        wanted = str(self.ctx.settings.get("train", {}).get("device", "0"))
        index = self.device_combo.findData(wanted)
        self.device_combo.setCurrentIndex(max(index, 0))

    def _browse_base(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择基础权重", str(config.PROJECT_ROOT), "PyTorch 权重 (*.pt)"
        )
        if path:
            self.base_combo.setEditText(path)
            if self.base_combo.findData(path) < 0:
                self.base_combo.addItem(Path(path).name, path)
                self.base_combo.setCurrentIndex(self.base_combo.count() - 1)

    # ------------------------------------------------------------ 数据集检查
    def check_dataset(self) -> bool:
        problems = dataset.validate_dataset()
        stats = dataset.dataset_stats()
        summary = stats.describe(config.read_classes())
        if problems:
            self.check_label.setText(
                "⚠ 数据集还需要处理：\n" + "\n".join(f"· {p}" for p in problems)
            )
            self.check_label.setStyleSheet("color:#f5a524;")
            self.start_btn.setEnabled(False)
            self.status_label.setText(summary)
            return False
        self.check_label.setText("✅ 数据集检查通过，可以开始训练。\n" + summary)
        self.check_label.setStyleSheet("color:#3fb950;")
        self.start_btn.setEnabled(True)
        self.status_label.setText(summary)
        return True

    # ------------------------------------------------------------ 训练流程
    def apply_settings(self) -> None:
        """重置设置后把界面控件同步成默认值。"""
        train_cfg = self.ctx.settings.get("train", {})
        self.epochs_spin.setValue(int(train_cfg.get("epochs", 100)))
        self.imgsz_combo.setCurrentText(str(train_cfg.get("imgsz", 640)))
        self.batch_spin.setValue(int(train_cfg.get("batch", 8)))
        self.workers_spin.setValue(int(train_cfg.get("workers", 2)))
        self.patience_spin.setValue(int(train_cfg.get("patience", 50)))
        self.name_edit.setText(str(train_cfg.get("run_name", "train")))
        profile = str(train_cfg.get("power_profile", "balanced"))
        index = self.power_combo.findData(profile)
        self.power_combo.setCurrentIndex(max(index, 0))
        self._on_power_changed()
        self.threads_spin.setValue(int(train_cfg.get("threads", 0)))
        self.delay_spin.setValue(float(train_cfg.get("batch_delay", 0.0)))
        self.amp_check_combo.setCurrentIndex(
            max(self.amp_check_combo.findData(str(train_cfg.get("amp_check", "local"))), 0)
        )
        self.amp_combo.setCurrentIndex(
            max(self.amp_combo.findData(str(train_cfg.get("amp", "auto"))), 0)
        )
        self._fill_base_models()
        self._fill_devices()
        self.check_dataset()

    def _collect_settings(self) -> dict:
        return {
            "base_model": self.base_combo.currentData() or self.base_combo.currentText().strip(),
            "epochs": int(self.epochs_spin.value()),
            "imgsz": int(self.imgsz_combo.currentData() or 640),
            "batch": int(self.batch_spin.value()),
            "device": self.device_combo.currentData() or "cpu",
            "workers": int(self.workers_spin.value()),
            "patience": int(self.patience_spin.value()),
            "run_name": self.name_edit.text().strip() or "train",
            "power_profile": str(self.power_combo.currentData() or "balanced"),
            "threads": int(self.threads_spin.value()),
            "batch_delay": round(float(self.delay_spin.value()), 3),
            "amp_check": str(self.amp_check_combo.currentData() or "local"),
            "amp": str(self.amp_combo.currentData() or "auto"),
        }

    def _on_power_changed(self) -> None:
        """选择效率模式后，把预设值填进“线程数/批次间隔”，并给出说明。"""
        key = str(self.power_combo.currentData())
        preset = config.power_profile(key)
        if key != "custom":
            self.threads_spin.setValue(int(preset.get("threads", 0)))
            self.delay_spin.setValue(float(preset.get("delay", 0.0)))
            self.workers_spin.setValue(int(preset.get("workers", 2)))
        custom = key == "custom"
        self.threads_spin.setEnabled(custom)
        self.delay_spin.setEnabled(custom)
        hint = str(preset.get("desc", ""))
        if key != "custom":
            threads = int(preset.get("threads", 0))
            cores = os.cpu_count() or 0
            hint += f"　→ 将使用 {threads or cores} 个 CPU 线程"
            delay = float(preset.get("delay", 0.0))
            if delay > 0:
                hint += f"，并在每批之间等待 {delay:.2f} 秒"
        self.power_hint.setText(hint)

    def start_training(self) -> None:
        if self.process is not None:
            return
        if not self.check_dataset():
            QMessageBox.warning(
                self,
                "还不能训练",
                self.check_label.text() + "\n\n请先完成数据采集与标注。",
            )
            return

        cfg = self._collect_settings()
        self.ctx.settings["train"] = cfg
        self.ctx.save()

        data_yaml = config.write_data_yaml()
        run_name = cfg["run_name"]

        # 避免覆盖已有训练结果
        while (config.RUNS_DIR / "detect" / run_name).exists():
            match = re.match(r"^(.*?)(\d+)$", run_name)
            if match:
                run_name = f"{match.group(1)}{int(match.group(2)) + 1}"
            else:
                run_name = f"{run_name}2"
        self.name_edit.setText(run_name)

        args = [
            "--model", cfg["base_model"],
            "--data", str(data_yaml),
            "--epochs", str(cfg["epochs"]),
            "--imgsz", str(cfg["imgsz"]),
            "--batch", str(cfg["batch"]),
            "--device", str(cfg["device"]),
            "--workers", str(cfg["workers"]),
            "--patience", str(cfg["patience"]),
            "--project", str(config.RUNS_DIR / "detect"),
            "--name", run_name,
            "--threads", str(cfg.get("threads", 0)),
            "--batch-delay", str(cfg.get("batch_delay", 0.0)),
            "--amp-check", str(cfg.get("amp_check", "local")),
            "--amp", str(cfg.get("amp", "auto")),
        ]
        if self.pretrained_check.isChecked():
            args.append("--pretrained")

        program, args = build_worker_command(args)

        env = QProcessEnvironment.systemEnvironment()
        if not config.is_frozen():
            src_path = str(config.APP_DIR / "src")
            env.insert("PYTHONPATH", src_path + os.pathsep + env.value("PYTHONPATH"))
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        env.insert("YOLO_CONFIG_DIR", str(config.PROJECT_ROOT / ".ultralytics"))
        if config.force_cpu():
            env.insert("ROBOT_TRAINING_FORCE_CPU", "1")

        self.process = QProcess(self)
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(config.PROJECT_ROOT))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._on_finished)
        self.process.errorOccurred.connect(self._on_process_error)

        self.total_epochs = max(cfg["epochs"], 1)
        self.progress.setRange(0, self.total_epochs)
        self.progress.setValue(0)
        self.progress.setFormat("训练中… %p%")
        self.log.clear()
        self.metrics_table.setRowCount(0)
        self.last_save_dir = None
        self.interrupted = False
        self._watchdog.stop()
        self.goto_test_btn.setEnabled(False)
        self._append_log(f"命令：{Path(program).name} {' '.join(args)}")
        self._append_log(f"数据配置：{data_yaml}")
        self._append_log(f"数据目录：{config.PROJECT_ROOT}")
        self.status_label.setText("训练已启动…")

        self.process.start(program, args)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._refresh_timer.start()

    def stop_training(self) -> None:
        if self.process is None:
            return
        reply = QMessageBox.question(self, "确认中断", "确定要中断当前训练吗？（已保存的权重仍会保留）")
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._append_log("⏹ 正在中断训练…")
        self.interrupted = True
        self.process.kill()
        self.process.waitForFinished(5000)

    def _read_stdout(self) -> None:
        if self.process is None:
            return
        raw = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in raw.splitlines():
            self._handle_line(line)

    def _read_stderr(self) -> None:
        if self.process is None:
            return
        raw = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in raw.splitlines():
            text = _ANSI_RE.sub("", line)
            if text.strip():
                self._append_log(text)

    def _handle_line(self, line: str) -> None:
        text = _ANSI_RE.sub("", line)
        stripped = text.strip()
        if not stripped:
            return
        # 子进程用 JSON 行输出结构化事件
        if stripped.startswith("{"):
            try:
                import json

                payload = json.loads(stripped)
            except Exception:
                payload = None
            if isinstance(payload, dict):
                kind = payload.get("type")
                if kind == "log":
                    self._append_log(str(payload.get("message", "")))
                    return
                if kind == "error":
                    self._append_log("❌ " + str(payload.get("message", "训练失败")))
                    self.status_label.setText("训练失败")
                    return
                if kind == "done":
                    self.last_save_dir = Path(payload["save_dir"]) if payload.get("save_dir") else None
                    self._append_log("训练结束，正在收尾（保存权重与图表）…")
                    self._watchdog.start()
                    return
        self._append_log(text)
        match = _EPOCH_RE.match(text)
        if match:
            current, total = int(match.group(1)), int(match.group(2))
            self.total_epochs = max(total, 1)
            if self.progress.maximum() != self.total_epochs:
                self.progress.setRange(0, self.total_epochs)
            self.progress.setValue(min(current, self.total_epochs))
            self.progress.setFormat(f"第 {current}/{self.total_epochs} 轮 · %p%")

    def _append_log(self, line: str) -> None:
        if line:
            self.log.appendPlainText(line)

    def _poll_results(self) -> None:
        """训练过程中每 ~1 秒刷新一次指标表。"""
        run_dir = models.latest_run_dir()
        if run_dir is not None:
            self._load_metrics(run_dir / "results.csv")

    def _load_metrics(self, csv_path: Path) -> None:
        if not csv_path.exists():
            return
        try:
            import csv

            with csv_path.open("r", encoding="utf-8", errors="ignore") as handle:
                rows = list(csv.reader(handle))
        except Exception:
            return
        if len(rows) < 2:
            return
        header = [h.strip() for h in rows[0]]
        last = rows[-1]
        keys = ("epoch", "train/box_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)")
        self.metrics_table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            value = ""
            if key in header:
                index = header.index(key)
                if index < len(last):
                    value = last[index].strip()
            self.metrics_table.setItem(row, 0, QTableWidgetItem(key))
            self.metrics_table.setItem(row, 1, QTableWidgetItem(value))

    def _on_watchdog(self) -> None:
        """训练早就报完，但子进程 30 秒还没退出——直接结束它，按成功处理。"""
        if self.process is None:
            return
        self._append_log("⚠ 训练已完成，但子进程收尾超时，已强制结束（结果不受影响）")
        self._read_stdout()
        self._read_stderr()
        self.process.kill()
        self.process.waitForFinished(5000)

    def _on_process_error(self, error) -> None:
        self._append_log(f"❌ 进程错误：{error}")
        self._finish_ui("训练进程启动失败")

    def _on_finished(self, code: int, _status) -> None:
        self._refresh_timer.stop()
        self._watchdog.stop()
        # 收尾：把子进程最后的输出读干净，避免丢掉错误信息
        self._read_stdout()
        self._read_stderr()
        self.process = None
        if code == 0:
            self.progress.setValue(self.progress.maximum())
            self.progress.setFormat("训练完成 100%")
            run_dir = self.last_save_dir or models.latest_run_dir()
            if run_dir is not None:
                self._load_metrics(Path(run_dir) / "results.csv")
                best = models.find_best_weights(Path(run_dir))
                if best is not None:
                    archived = models.promote_best(Path(run_dir))
                    target = archived or best
                    self.ctx.settings["model"] = str(target)
                    self.ctx.save()
                    self.ctx.record_trained(
                        [Path(run_dir), target], f"训练产出（{Path(run_dir).name}）"
                    )
                    self._append_log(f"✅ 最佳权重已归档：{target}")
                    self.status_label.setText(f"训练完成，当前模型已切换为 {Path(target).name}")
                    self.model_ready.emit(str(target))
                    self.goto_test_btn.setEnabled(True)
                    QMessageBox.information(
                        self,
                        "训练完成",
                        f"训练完成，最佳权重：\n{target}\n\n"
                        "已自动设为当前模型，可直接到“模型测试”使用。",
                    )
                else:
                    self.status_label.setText("训练结束，但没有找到 best.pt")
            else:
                self.status_label.setText("训练结束，但未找到输出目录")
        elif self.interrupted:
            self.status_label.setText("训练已中断（已完成的权重仍保留在 runs/detect 下）")
            self._append_log("⏹ 训练已中断")
        else:
            self.status_label.setText(f"训练异常结束（退出码 {code}），请查看上方日志")
            self._append_log(f"❌ 训练异常结束，退出码 {code}")
        self._finish_ui(self.status_label.text())
        self.check_dataset()

    def _finish_ui(self, status: str) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText(status)
        self.ctx.refresh_models()
        self.ctx.status(status)

    def reset_module_data(self) -> None:
        """只重置“模型训练”这一个模块产生的东西：runs/detect 下的训练输出。"""
        detect = config.RUNS_DIR / "detect"
        runs = [p for p in detect.iterdir() if p.is_dir()] if detect.exists() else []
        if not runs:
            QMessageBox.information(self, "没有可重置的内容", "runs/detect 下还没有训练输出。")
            return
        reply = QMessageBox.question(
            self,
            "重置模型训练模块",
            f"将删除 {len(runs)} 个训练输出目录：\n"
            + "\n".join(f"  · {p.name}" for p in runs[:8])
            + ("\n  …" if len(runs) > 8 else "")
            + "\n\n包含各次训练的权重、图表与日志。\n"
            "注意：已归档到 models/ 的模型不受影响，需要的话请到「数据管理」页处理。\n"
            "是否继续？",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if self.process is not None:
            QMessageBox.warning(self, "正在训练", "请先中断当前训练，再重置。")
            return
        message = self.ctx.reset_module("runs")
        self.check_dataset()
        QMessageBox.information(self, "已重置", message)

    def _open_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))  # type: ignore[attr-defined]

    def shutdown(self) -> None:
        self._refresh_timer.stop()
        self._watchdog.stop()
        if self.process is not None:
            self.process.kill()
            self.process.waitForFinished(3000)
            self.process = None


def build_worker_command(args: list[str]) -> tuple[str, list[str]]:
    """构造训练子进程的启动命令。

    * 源码运行：<python.exe> -m robot_training.train_worker --model ...
    * exe 运行：<robot_training.exe> --worker --model ...（复用同一个 exe，
      因为打包后没有 python.exe 可以用）
    两种情况都会带上 --data-dir，保证子进程和界面用同一个数据目录。
    """
    import sys

    data_args = ["--data-dir", str(config.PROJECT_ROOT)]
    if config.is_frozen():
        return sys.executable, ["--worker", *args, *data_args]
    return sys.executable, ["-m", "robot_training.train_worker", *args, *data_args]
