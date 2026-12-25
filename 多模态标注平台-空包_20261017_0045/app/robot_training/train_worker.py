"""训练子进程入口：由 GUI 以 `python -m robot_training.train_worker --args` 方式启动。

用独立进程训练的原因：
  * 训练是长任务，放进程里可以不阻塞界面，而且 Ctrl+C/关窗口都能干净结束；
  * ultralytics 会自己解析命令行参数，独立进程最安全。
输出约定：每行 JSON（{"type": "progress"|"log"|"done"|"error", ...}），
GUI 逐行读取即可更新进度条与日志。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def emit(payload: dict) -> None:
    """把一条事件写成 JSON 行输出。

    打包成 windowed exe 运行时，标准输出有可能没有被接上（此时 sys.stdout 为
    None），这里做一次检查，顺便留一份日志到数据目录，方便排查。
    """
    line = json.dumps(payload, ensure_ascii=False)
    stream = sys.__stdout__
    if stream is None:
        # 没有可用的标准输出：把事件积累到日志文件，界面看不到也不会崩
        try:
            fallback = _fallback_log()
            with fallback.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            pass
        return
    try:
        stream.write(line + "\n")
        stream.flush()
    except Exception:
        pass


def _fallback_log() -> Path:
    from . import config

    config.ensure_dirs()
    return config.PROJECT_ROOT / "train_worker.log"


def install_offline_amp_check(model) -> None:
    """替换 ultralytics 的 AMP 自检，避免它连 GitHub 下 yolo26n.pt。

    背景：ultralytics 8.4 的 check_amp() 会去 WEIGHTS_DIR 找 yolo26n.pt，没有就联网
    从 GitHub 下载；国内网络下会重试 3 次、每次超时 30 秒，然后才放过（期间界面像是卡住）。
    这里改为**用你正在训练的这个模型**做 FP32 与 AMP 的对比自检：
      · 不需要联网；
      · 结论更贴近实际（测的就是你要训的模型）；
      · 显存不够或出错时，退回“保留 AMP”的保守策略，不会让训练失败。
    """
    try:
        import torch
        from ultralytics.utils import checks as uchecks
        from ultralytics.utils import colorstr

        def check_amp_local(curr_model) -> bool:  # noqa: ANN001 - 与官方签名一致
            from ultralytics.utils.torch_utils import autocast

            device = next(curr_model.parameters()).device
            prefix = colorstr("AMP: ")
            if device.type in {"cpu", "mps"}:
                return False  # 只有加速器上才用 AMP
            if device.type == "cuda":
                gpu = torch.cuda.get_device_name(device)
                pattern = __import__("re").compile(
                    r"(nvidia|geforce|quadro|tesla).*?(1660|1650|1630|t400|t550|t600|t1000|t1200|t2000|k40m)",
                    __import__("re").IGNORECASE,
                )
                if pattern.search(gpu):
                    emit(
                        {
                            "type": "log",
                            "message": f"{prefix}{gpu} 上 AMP 可能产生 NaN，已自动关闭 AMP",
                        }
                    )
                    return False

            emit({"type": "log", "message": f"{prefix}使用本地模型做 AMP 自检（不联网）…"})
            try:
                # DetectionModel.predict(x) 只接受张量/列表（不做预处理、不加 batch 维），
                # 直接前向拿到的是原始输出张量（不是 Results 对象），所以直接比对张量。
                imgsz = 640
                base = torch.rand(4, 3, imgsz, imgsz, device=device)
                with torch.no_grad():
                    a = curr_model(base)
                    with autocast(enabled=True, device=device.type):
                        b = curr_model(base)
                a = a[0] if isinstance(a, (list, tuple)) else a
                b = b[0] if isinstance(b, (list, tuple)) else b
                ok = a.shape == b.shape and torch.allclose(
                    a.float().reshape(a.shape[0], -1),
                    b.float().reshape(b.shape[0], -1),
                    atol=0.5,
                )
                if ok:
                    emit({"type": "log", "message": f"{prefix}自检通过，启用 AMP 混合精度训练"})
                else:
                    # 用随机图做对比本来就不如官方用真实图片可靠，结果不一致时
                    # 不直接关掉 AMP（否则白白变慢），只给出提示并保留 AMP。
                    emit(
                        {
                            "type": "log",
                            "message": (
                                f"{prefix}自检结果不一致（随机图对比不精确），按稳妥策略保留 AMP。"
                                "若训练出现 NaN 或 mAP 为 0，请在训练页把混合精度设为“关闭”。"
                            ),
                        }
                    )
                return True
            except Exception as exc:
                import traceback as _tb

                emit(
                    {
                        "type": "log",
                        "message": (
                            f"{prefix}自检跳过（{type(exc).__name__}: {exc}），保留 AMP。"
                            "如训练出现 NaN 或 mAP 为 0，可在训练页把混合精度设为“关闭”。"
                        ),
                    }
                )
                emit({"type": "log", "message": _tb.format_exc()})
                return True  # 保守：保持官方默认行为

        uchecks.check_amp = check_amp_local
        try:
            from ultralytics.engine import trainer as _trainer

            if hasattr(_trainer, "check_amp"):
                _trainer.check_amp = check_amp_local
        except Exception:
            pass
    except Exception as exc:
        emit({"type": "log", "message": f"未能安装离线 AMP 自检（不影响训练）：{exc}"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO 训练子进程")
    parser.add_argument("--model", required=True, help="基础权重，例如 yolo11n.pt")
    parser.add_argument("--data", required=True, help="数据集 yaml 路径")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--project", default=None, help="输出根目录，默认 <项目>/runs/detect")
    parser.add_argument("--name", default="train", help="本次训练输出目录名")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained", action="store_true", help="使用预训练权重")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="数据根目录（打包成 exe 运行时由界面传入，保证父子进程用同一个目录）",
    )
    parser.add_argument("--threads", type=int, default=0, help="限制 torch/CPU 线程数，0=不限制")
    parser.add_argument(
        "--batch-delay", type=float, default=0.0, help="每个 batch 后额外等待秒数，用于降低持续功耗"
    )
    parser.add_argument(
        "--amp-check",
        default="local",
        choices=("local", "skip", "stock"),
        help="AMP 自检方式：local=用本地模型自检(不联网)；skip=跳过；stock=官方(会联网下载)",
    )
    parser.add_argument(
        "--amp", default="auto", choices=("auto", "on", "off"), help="是否使用 AMP 混合精度"
    )
    return parser.parse_args(argv)


def apply_resource_limits(args: argparse.Namespace) -> None:
    """在导入 torch 之前限制线程数（环境变量最可靠），必要时注册批次间隔回调。

    线程数限制是笔记本降温最有效的一招：默认 torch 会吃满所有核心。
    """
    if args.threads and args.threads > 0:
        value = str(int(args.threads))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = value
        os.environ["TORCH_NUM_THREADS"] = value
        try:
            import torch

            torch.set_num_threads(int(args.threads))
            emit({"type": "log", "message": f"已限制 CPU 线程数为 {args.threads}（降低发热）"})
        except Exception as exc:
            emit({"type": "log", "message": f"未能限制线程数：{exc}"})

    if args.batch_delay and args.batch_delay > 0:
        os.environ["ROBOT_TRAINING_BATCH_DELAY"] = str(args.batch_delay)
        emit(
            {
                "type": "log",
                "message": f"已在批次之间加入 {args.batch_delay:.2f} 秒间隔（降低持续功耗）",
            }
        )


def apply_data_dir(args: argparse.Namespace) -> None:
    """在导入 ultralytics 之前把数据目录固定下来（config 在导入时读环境变量）。"""
    if not args.data_dir:
        return
    os.environ["ROBOT_TRAINING_HOME"] = str(Path(args.data_dir).expanduser())


def apply_batch_delay(model) -> None:
    """把“每个 batch 之间等待一会儿”挂到训练回调上（用于降低持续功耗/温度）。"""
    raw = os.environ.get("ROBOT_TRAINING_BATCH_DELAY", "0")
    try:
        delay = float(raw)
    except ValueError:
        return
    if delay <= 0:
        return
    import time

    def _on_train_batch_end(trainer):
        time.sleep(delay)

    try:
        model.add_callback("on_train_batch_end", _on_train_batch_end)
    except Exception:
        # 不同 ultralytics 版本回调名不同，退一步用 on_train_batch_start
        try:
            model.add_callback("on_train_batch_start", _on_train_batch_end)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_data_dir(args)
    apply_resource_limits(args)
    try:
        from ultralytics import YOLO
    except Exception as exc:
        emit({"type": "error", "message": f"无法导入 ultralytics：{exc}"})
        return 2

    # 基础权重不存在时，若给的是常见官方权重名（如 yolo11n.pt），ultralytics 会自动下载
    model_path = Path(args.model)
    if not model_path.exists() and ("/" in args.model or "\\" in args.model or ":" in args.model):
        emit({"type": "error", "message": f"基础权重不存在：{args.model}"})
        return 2
    if not model_path.exists():
        emit({"type": "log", "message": f"本地没有 {args.model}，将尝试联网下载官方权重…"})

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        pretrained=args.pretrained,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    if args.device:
        train_kwargs["device"] = args.device
    if args.project:
        train_kwargs["project"] = args.project
    if args.name:
        train_kwargs["name"] = args.name
    if args.resume:
        train_kwargs["resume"] = True
    if args.amp == "on":
        train_kwargs["amp"] = True
    elif args.amp == "off":
        train_kwargs["amp"] = False

    emit({"type": "log", "message": f"开始训练：{args.model} → {args.name}（{args.epochs} epochs，device={args.device}）"})
    model = YOLO(args.model)
    if args.amp_check == "local":
        install_offline_amp_check(model)
    elif args.amp_check == "skip":
        emit({"type": "log", "message": "已按设置跳过 AMP 自检（不联网、直接开始训练）"})
        try:
            import ultralytics.engine.trainer as _trainer

            _trainer.check_amp = lambda _model: True  # 直接放行
        except Exception:
            pass
    else:
        emit({"type": "log", "message": "使用官方 AMP 自检（可能需要联网下载 yolo26n.pt）"})
    apply_batch_delay(model)
    results = model.train(**train_kwargs)

    save_dir = None
    for attr in ("save_dir", "save_path"):
        value = getattr(results, attr, None) if results is not None else None
        if value:
            save_dir = str(value)
            break
    if save_dir is None:
        trainer = getattr(model, "trainer", None)
        save_dir = str(getattr(trainer, "save_dir", "")) or None

    metrics: dict[str, float] = {}
    try:
        if results is not None:
            box = getattr(results, "box", None)
            if box is not None:
                for key in ("map50", "map", "mp", "mr"):
                    value = getattr(box, key, None)
                    if value is not None:
                        metrics[key] = float(value)
    except Exception:
        pass

    emit({"type": "done", "save_dir": save_dir, "metrics": metrics})
    return 0


def _run(argv: list[str] | None) -> int:
    try:
        return main(argv)
    except KeyboardInterrupt:
        emit({"type": "error", "message": "训练被用户中断"})
        return 130
    except Exception as exc:
        emit({"type": "error", "message": f"训练进程异常：{exc}"})
        emit({"type": "log", "message": traceback.format_exc()})
        return 1


if __name__ == "__main__":
    code = _run(sys.argv[1:])
    # 关键：训练结束后 Python/torch/multiprocessing 的清理有时会卡住不退出，
    # 导致界面永远等不到“训练结束”。这里在输出刷新之后强制退出进程。
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)
