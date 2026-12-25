"""数据处理容器页：把三类标注放在同一层级。

标签页：
    * 图像标注 —— LabelPage（画框、类别、预标注、切分、外部导入）
    * 文本标注 —— TextAnnotPage（分类 / NER / 关系）
    * 音频标注 —— AudioAnnotPage（波形区间 / 转写）

设计要点：
* **懒加载**：某个标签第一次被打开时才构建对应页面，避免一进"数据处理"就
  把三个模块（含音频波形、文本列表）全部初始化，启动更快、内存更省；
* **对外兼容**：容器实现了 ``reload`` / ``import_external_dataset`` / ``shutdown``
  等转发方法，主窗口的菜单与撤销逻辑不必知道内部结构；
* 主窗口的 ``text`` / ``audio`` 两个 key 仍可用（会切到对应标签），
  方便老的快捷入口与脚本。
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

# 标签顺序与显示名
TABS: tuple[tuple[str, str], ...] = (
    ("image", "图像标注"),
    ("text", "文本标注"),
    ("audio", "音频标注"),
)


class DataProcessingPage(QWidget):
    """数据处理：图像 / 文本 / 音频 三类标注的容器。"""

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._built: dict[str, QWidget] = {}
        self._building: set[str] = set()   # 正在构建中的标签，防重入

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        hint = QLabel(
            "三类标注在同一层级：<b>图像</b>（画框，YOLO 用）、"
            "<b>文本</b>（分类 / 命名实体 / 关系）、<b>音频</b>（波形区间 / 转写）。"
            "每类标注的数据与导出格式互不影响。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8b949e; padding:2px 4px;")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(hint)
        root.addWidget(self.tabs, 1)

        # 先建图像标注（最常用），另外两个先放占位页：
        # 标签**必须一开始就都摆出来**，否则用户看不到"文本/音频标注"这两项，
        # 会以为功能不见了；内容则等点到该标签时才真正构建（省启动时间与内存）。
        self.ensure_tab("image")
        for name, label in TABS:
            if name == "image":
                continue
            self.tabs.addTab(self._placeholder(label), label)
        self.tabs.setCurrentIndex(0)

    @staticmethod
    def _placeholder(label: str) -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        tip = QLabel(f"正在准备「{label}」…")
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tip.setStyleSheet("color:#8b949e;")
        layout.addWidget(tip)
        return holder

    # ------------------------------------------------------------ 懒加载
    def ensure_tab(self, name: str) -> QWidget | None:
        """按需构建某个标签页；name 取 image / text / audio。

        第一次调用时把该标签下的**占位页**替换成真正的页面。
        注意：要在构造期间（还没进事件循环）调用也没问题——此时没有信号，
        _swap_in 会走"直接替换"那条安全路径。
        """
        if name in self._built:
            return self._built[name]
        page = self._create(name)
        if page is None:
            return None
        self._built[name] = page
        self.ctx.pages[f"label:{name}"] = page
        label = dict(TABS).get(name, name)
        self._swap_in(name, page, label)
        return page

    def _placeholder_index(self, label: str) -> int:
        """找"还是占位页"的那个标签下标（已构建的页面不算）。"""
        built = {id(p) for p in self._built.values()}
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) != label:
                continue
            if id(self.tabs.widget(i)) not in built:
                return i
        return -1

    def _swap_in(self, name: str, page: QWidget, label: str) -> None:
        """把标签下的占位页替换成真页面。

        难点：本方法常在 QTabWidget.currentChanged 信号里被调用，此时**动标签会再次
        触发 currentChanged**，递归折腾会让状态错乱（实测：点一次"文本标注"会把音频
        也建出来，且切不回图像页）。

        做法：
          1. 若当前正停在这个占位标签上，先切到别的标签并清空 currentWidget，
             避免"当前页被删"；
          2. 屏蔽 currentChanged，删除占位页、插入真页面；
          3. 恢复信号，并以 singleShot(0) 延后切到新页面（不在信号里直接改信号源）。
        """
        index = self._placeholder_index(label)
        if index < 0:
            self.tabs.addTab(page, label)
            QTimer.singleShot(0, lambda p=page: self.tabs.setCurrentWidget(p))
            return

        was_current = (self.tabs.widget(index) is not None
                       and self.tabs.widget(index) is self.tabs.currentWidget())
        blocked = self.tabs.blockSignals(True)
        try:
            if was_current:
                # 先挪到任意其它标签（或清空当前页），这样删掉当前页时不会出问题
                if self.tabs.count() > 1:
                    other = 0 if index != 0 else self.tabs.count() - 1
                    self.tabs.setCurrentIndex(other)
                else:
                    self.tabs.setCurrentIndex(-1)
            old = self.tabs.widget(index)
            self.tabs.removeTab(index)
            self.tabs.insertTab(index, page, label)
        finally:
            self.tabs.blockSignals(blocked)
        if old is not None:
            old.deleteLater()
        QTimer.singleShot(0, lambda p=page: self.tabs.setCurrentWidget(p))

    def _create(self, name: str) -> QWidget | None:
        if name == "image":
            from .label_page import LabelPage

            return LabelPage(self.ctx)
        if name == "text":
            from .text_page import TextAnnotPage

            return TextAnnotPage(self.ctx)
        if name == "audio":
            from .audio_page import AudioAnnotPage

            return AudioAnnotPage(self.ctx)
        return None

    def tab_index(self, name: str) -> int:
        """某个标签的下标（真页面与占位页都能找到；找不到返回 -1）。

        注意：以前只查 self._built，导致**还没构建**的标签（例如音频）返回 -1，
        调用方 setCurrentIndex(-1) 等于什么都没做——用户点音频标签就会毫无反应、
        一直停在"准备中"。
        """
        built = self._built.get(name)
        if built is not None:
            for i in range(self.tabs.count()):
                if self.tabs.widget(i) is built:
                    return i
        label = dict(TABS).get(name, name)
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == label:
                return i
        return -1

    def show_tab(self, name: str) -> bool:
        """切到某个标签（并保证它已构建）。"""
        if self.ensure_tab(name) is None:
            return False
        idx = self.tab_index(name)
        if idx < 0:
            return False
        self.tabs.setCurrentIndex(idx)
        return True

    def current_tab_name(self) -> str:
        page = self.tabs.currentWidget()
        for name, built in self._built.items():
            if built is page:
                return name
        return ""

    def _tab_name_at(self, index: int) -> str:
        """某个标签下标对应哪一类（image / text / audio）；不认识返回空串。"""
        page = self.tabs.widget(index)
        if page is None:
            return ""
        for name, built in self._built.items():
            if built is page:
                return name
        # 还是占位页：按标签文字反查
        label = self.tabs.tabText(index)
        for name, text in TABS:
            if text == label:
                return name
        return ""

    def _on_tab_changed(self, index: int) -> None:
        page = self.tabs.widget(index)
        if page is None:
            return
        name = self._tab_name_at(index)

        # 关键：用户直接点标签栏时，这里必须把**占位页**换成真正的页面。
        # 之前只刷新"已构建"的页面，导致点"文本标注 / 音频标注"永远停在"准备中"。
        if name and name not in self._built:
            self._build_placeholder(name)
            return

        if name:
            if hasattr(page, "reload"):
                try:
                    page.reload()  # type: ignore[attr-defined]
                except Exception:
                    pass
            try:
                if self.ctx.window is not None:
                    self.ctx.window.set_breadcrumb(
                        f"数据处理 · {dict(TABS).get(name, name)}"
                    )
            except Exception:
                pass

    def _build_placeholder(self, name: str) -> None:
        """把占位页换成真页面（真正的替换逻辑在 _swap_in 里）。

        用 singleShot(0) 延后切页：本函数是在 currentChanged 信号里被调用的，
        直接 setCurrentIndex 属于"在信号里改信号源"，容易出重入问题。
        """
        if name in self._building or name in self._built:
            return
        self._building.add(name)
        try:
            idx = self._placeholder_index(dict(TABS).get(name, name))
            if idx >= 0:
                holder = self.tabs.widget(idx)
                if holder is not None:
                    holder.setCursor(Qt.CursorShape.BusyCursor)
            self.ensure_tab(name)      # 内部会 _swap_in，必要时延后切页
        except Exception:
            pass  # 构建失败也要继续，不能把界面卡在忙碌状态
        finally:
            self._building.discard(name)

    # ------------------------------------------------------------ 对外兼容
    def reload(self) -> None:
        """刷新当前标签页（主窗口进入本页时会调用）。"""
        name = self.current_tab_name()
        page = self._built.get(name)
        if page is not None and hasattr(page, "reload"):
            try:
                page.reload()  # type: ignore[attr-defined]
            except Exception:
                pass

    def import_external_dataset(self) -> None:
        """转发给图像标注页（菜单"外部导入数据集"走这里）。"""
        page = self.ensure_tab("image")
        self.show_tab("image")
        if page is not None and hasattr(page, "import_external_dataset"):
            page.import_external_dataset()  # type: ignore[attr-defined]

    def delete_selected_images(self) -> None:
        """转发给图像标注页（菜单里的删除入口）。"""
        page = self.ensure_tab("image")
        self.show_tab("image")
        if page is not None and hasattr(page, "delete_selected_images"):
            page.delete_selected_images()  # type: ignore[attr-defined]

    def refresh_stats(self) -> None:
        """转发给图像标注页（采集页会调它刷新统计）。"""
        page = self._built.get("image")
        if page is not None and hasattr(page, "refresh_stats"):
            page.refresh_stats()  # type: ignore[attr-defined]

    def shutdown(self) -> None:
        """退出时让每个已构建的标签页各自收尾（保存未落盘的内容、停止播放等）。"""
        for page in list(self._built.values()):
            shutdown = getattr(page, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
