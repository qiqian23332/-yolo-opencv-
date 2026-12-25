"""启动器入口：准备好路径与环境，然后调用程序的 main()。

路径来源（都由启动器写进 runtime\\python311._pth，这里不用手工拼）：
  * ..\\app           程序源码（随启动器分发）
  * ..\\lib-<mode>    当前模式（cpu / gpu）的依赖
  * ..\\mod-<name>    已安装的可选功能模块（文本标注 / 音频标注 / 分割…）

开发调试时可用环境变量 ROBOT_TRAINING_SRC 指向源码目录，覆盖 app\\ 里的副本。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_dev_src = os.environ.get("ROBOT_TRAINING_SRC")
if _dev_src and Path(_dev_src).is_dir():
    # 开发模式：优先用源码目录，改完立刻生效
    sys.path.insert(0, _dev_src)

from robot_training.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
