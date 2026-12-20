"""
Step 2: Desktop Web Browser with Multi-Tab Support (PyQt6 + PyQt6-WebEngine)
---------------------------------------------------------------------------
Modular foundation structured for adding bookmarks, history, and downloads
in Step 3.

UI Theme: Warm paper light theme (#F5F3EF / #FFFFFF / #22252A / #1E6F5C).
"""

from __future__ import annotations

import sys
from typing import Callable
from urllib.parse import quote_plus

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QFont
from PyQt6.QtWebEngineCore import QWebEnginePage
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
APP_TITLE = "Paper Browser"
HOME_URL = "https://www.google.com"
SEARCH_URL_TEMPLATE = "https://www.google.com/search?q={query}"
TOOLBAR_HEIGHT = 44
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 800
MAX_TAB_TITLE_LEN = 24

# ---------------------------------------------------------------------------
# Theme Stylesheet (Warm Paper Light Theme)
# ---------------------------------------------------------------------------
APP_STYLESHEET = """
QMainWindow, QWidget#rootWidget {
    background-color: #F5F3EF;
    color: #22252A;
    font-family: "Segoe UI";
    font-size: 13px;
}

QWidget#navBar {
    background-color: #F5F3EF;
    border-bottom: 1px solid #DCD9D2;
}

QPushButton#navButton {
    background-color: transparent;
    color: #22252A;
    border: 1px solid transparent;
    border-radius: 6px;
    font-family: "Segoe UI";
    font-size: 14px;
    padding: 0px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
}

QPushButton#navButton:hover:enabled {
    background-color: #EAE7E0;
    border: 1px solid #DCD9D2;
}

QPushButton#navButton:pressed:enabled {
    background-color: #E0DDD5;
    border: 1px solid #1E6F5C;
}

QPushButton#navButton:disabled {
    color: #A4A29C;
}

QLineEdit#addressBar {
    background-color: #FFFFFF;
    color: #22252A;
    border: 1px solid #DCD9D2;
    border-radius: 7px;
    font-family: "Segoe UI";
    font-size: 13px;
    padding: 0px 10px;
    min-height: 30px;
    max-height: 30px;
    selection-background-color: #1E6F5C;
    selection-color: #FFFFFF;
}

QLineEdit#addressBar:hover {
    border: 1px solid #BFC0BA;
}

QLineEdit#addressBar:focus {
    border: 1px solid #1E6F5C;
}

QTabWidget#tabWidget::pane {
    border: none;
    border-top: 1px solid #DCD9D2;
    background-color: #FFFFFF;
}

QTabWidget#tabWidget::tab-bar {
    alignment: left;
}

QTabBar {
    background-color: #F5F3EF;
}

QTabBar::tab {
    background-color: #EAE7E0;
    color: #4A4D52;
    border: 1px solid #DCD9D2;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 6px 12px;
    margin-right: 3px;
    margin-top: 4px;
    min-width: 110px;
    max-width: 210px;
    font-family: "Segoe UI";
    font-size: 13px;
}

QTabBar::tab:hover:!selected {
    background-color: #F0EDE7;
    color: #22252A;
}

QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #22252A;
    border-top: 2px solid #1E6F5C;
    border-left: 1px solid #DCD9D2;
    border-right: 1px solid #DCD9D2;
    font-weight: 500;
}

QTabBar::close-button {
    subcontrol-position: right;
    border-radius: 4px;
    padding: 1px;
    margin-left: 4px;
}

QTabBar::close-button:hover {
    background-color: #EAE7E0;
}

QPushButton#newTabButton {
    background-color: transparent;
    color: #22252A;
    border: 1px solid transparent;
    border-radius: 6px;
    font-family: "Segoe UI";
    font-size: 16px;
    min-width: 28px;
    max-width: 28px;
    min-height: 26px;
    max-height: 26px;
    margin: 4px 6px 2px 4px;
    padding: 0px;
}

QPushButton#newTabButton:hover {
    background-color: #EAE7E0;
    border: 1px solid #DCD9D2;
}

QPushButton#newTabButton:pressed {
    background-color: #E0DDD5;
    border: 1px solid #1E6F5C;
}
"""


# ---------------------------------------------------------------------------
# Navigation & Label Helpers
# ---------------------------------------------------------------------------
def resolve_url_or_search(raw_text: str) -> QUrl:
    """
    Convert user input into a navigable QUrl.
    - Valid URLs or domain-like strings (containing '.' with no spaces) open directly,
      auto-prepending 'https://' when a scheme is missing.
    - Plain text queries fall back to Google Search.
    """
    text = raw_text.strip()
    if not text:
        return QUrl(HOME_URL)

    if text.startswith(("http://", "https://", "file://", "about:")):
        return QUrl(text)

    is_localhost = text == "localhost" or text.startswith(("localhost:", "localhost/"))
    if " " not in text and ("." in text or is_localhost):
        return QUrl(f"https://{text}")

    encoded_query = quote_plus(text)
    return QUrl(SEARCH_URL_TEMPLATE.format(query=encoded_query))


def format_tab_label(title: str, url: QUrl, max_len: int = MAX_TAB_TITLE_LEN) -> str:
    """Return a clean, truncated tab title falling back to host/URL while loading."""
    text = (title or "").strip()
    if not text:
        text = url.host() or url.toString() or "New Tab"
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


# ---------------------------------------------------------------------------
# Web View with Managed New-Tab / Popup Handling
# ---------------------------------------------------------------------------
class BrowserWebView(QWebEngineView):
    """QWebEngineView subclass that routes target=_blank and popup requests into tabs."""

    def __init__(
        self,
        new_tab_factory: Callable[[], "BrowserWebView"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._new_tab_factory = new_tab_factory

    def createWindow(self, _window_type: QWebEnginePage.WebWindowType) -> QWebEngineView:
        """Open links targeting a new tab or popup inside a managed browser tab."""
        return self._new_tab_factory()


# ---------------------------------------------------------------------------
# Navigation Toolbar Component
# ---------------------------------------------------------------------------
class NavigationBar(QWidget):
    """Compact 44px top toolbar housing navigation controls and the smart URL bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("navBar")
        self.setFixedHeight(TOOLBAR_HEIGHT)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(6)

        self.back_btn = self._make_button("←", "Back")
        self.forward_btn = self._make_button("→", "Forward")
        self.reload_btn = self._make_button("↻", "Reload")
        self.home_btn = self._make_button("⌂", "Home")

        self.address_bar = QLineEdit(self)
        self.address_bar.setObjectName("addressBar")
        self.address_bar.setPlaceholderText("Search Google or enter a web address")
        self.address_bar.setClearButtonEnabled(True)

        layout.addWidget(self.back_btn)
        layout.addWidget(self.forward_btn)
        layout.addWidget(self.reload_btn)
        layout.addWidget(self.home_btn)
        layout.addWidget(self.address_bar, stretch=1)

    def _make_button(self, symbol: str, tooltip: str) -> QPushButton:
        btn = QPushButton(symbol, self)
        btn.setObjectName("navButton")
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return btn

    def set_url_text(self, url: QUrl) -> None:
        """Update the address bar without interrupting active user typing."""
        if not self.address_bar.hasFocus():
            self.address_bar.setText(url.toString())
            self.address_bar.setCursorPosition(0)

    def update_history_buttons(self, can_back: bool, can_forward: bool) -> None:
        self.back_btn.setEnabled(can_back)
        self.forward_btn.setEnabled(can_forward)


# ---------------------------------------------------------------------------
# Main Browser Window (Multi-Tab)
# ---------------------------------------------------------------------------
class BrowserWindow(QMainWindow):
    """Main multi-tab browser window ready for Step 3 (bookmarks, history, downloads)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(DEFAULT_WIDTH, DEFAULT_HEIGHT)

        root = QWidget(self)
        root.setObjectName("rootWidget")
        self.setCentralWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.nav_bar = NavigationBar(root)

        self.tabs = QTabWidget(root)
        self.tabs.setObjectName("tabWidget")
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)

        # Compact '+' button mounted in the tab bar top-right corner
        self.new_tab_btn = QPushButton("+", self.tabs)
        self.new_tab_btn.setObjectName("newTabButton")
        self.new_tab_btn.setToolTip("New Tab")
        self.new_tab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_tab_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tabs.setCornerWidget(self.new_tab_btn, Qt.Corner.TopRightCorner)

        layout.addWidget(self.nav_bar)
        layout.addWidget(self.tabs, stretch=1)

        self._connect_signals()
        self.add_new_tab(QUrl(HOME_URL), switch_to=True)

    def _connect_signals(self) -> None:
        # Toolbar actions routed to the currently active tab
        self.nav_bar.back_btn.clicked.connect(lambda: self._with_active_view(lambda v: v.back()))
        self.nav_bar.forward_btn.clicked.connect(lambda: self._with_active_view(lambda v: v.forward()))
        self.nav_bar.reload_btn.clicked.connect(lambda: self._with_active_view(lambda v: v.reload()))
        self.nav_bar.home_btn.clicked.connect(self.go_home)
        self.nav_bar.address_bar.returnPressed.connect(self._on_address_submitted)

        # Tab lifecycle signals
        self.new_tab_btn.clicked.connect(lambda: self.add_new_tab(QUrl(HOME_URL), switch_to=True))
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self._on_current_tab_changed)

    def _with_active_view(self, action: Callable[[BrowserWebView], None]) -> None:
        view = self.current_view()
        if view is not None:
            action(view)

    def current_view(self) -> BrowserWebView | None:
        """Return the QWebEngineView belonging to the currently active tab."""
        widget = self.tabs.currentWidget()
        return widget if isinstance(widget, BrowserWebView) else None

    def add_new_tab(self, url: QUrl | None = None, switch_to: bool = True) -> BrowserWebView:
        """Create a new browser tab and wire its signals for title/URL/history sync."""
        view = BrowserWebView(new_tab_factory=self._open_blank_tab_for_popup, parent=self.tabs)
        target_url = url if url is not None else QUrl(HOME_URL)

        index = self.tabs.addTab(view, format_tab_label("", target_url))
        view.urlChanged.connect(lambda new_url, v=view: self._on_tab_url_changed(v, new_url))
        view.titleChanged.connect(lambda title, v=view: self._on_tab_title_changed(v, title))
        view.loadStarted.connect(lambda v=view: self._on_tab_load_started(v))
        view.loadFinished.connect(lambda _ok, v=view: self._on_tab_load_finished(v))

        if url is not None:
            view.setUrl(target_url)

        if switch_to:
            self.tabs.setCurrentIndex(index)
        return view

    def _open_blank_tab_for_popup(self) -> BrowserWebView:
        """Factory passed to BrowserWebView.createWindow for target=_blank/popup links."""
        return self.add_new_tab(url=None, switch_to=True)

    def close_tab(self, index: int) -> None:
        """Close the requested tab; keep at least one tab alive by opening a fresh home tab."""
        if self.tabs.count() <= 1:
            self.add_new_tab(QUrl(HOME_URL), switch_to=True)

        widget = self.tabs.widget(index)
        self.tabs.removeTab(index)
        if widget is not None:
            widget.deleteLater()

    def navigate_to(self, url: QUrl) -> None:
        view = self.current_view()
        if view is None:
            self.add_new_tab(url, switch_to=True)
        else:
            view.setUrl(url)

    def go_home(self) -> None:
        self.navigate_to(QUrl(HOME_URL))

    def _on_address_submitted(self) -> None:
        target = resolve_url_or_search(self.nav_bar.address_bar.text())
        self.navigate_to(target)
        self.nav_bar.address_bar.clearFocus()

    def _on_current_tab_changed(self, _index: int) -> None:
        view = self.current_view()
        if view is None:
            self.nav_bar.update_history_buttons(False, False)
            self.setWindowTitle(APP_TITLE)
            return

        self.nav_bar.set_url_text(view.url())
        self._sync_history_state()
        self._update_window_title(view.title())

    def _on_tab_url_changed(self, view: BrowserWebView, url: QUrl) -> None:
        idx = self.tabs.indexOf(view)
        if idx != -1 and not view.title().strip():
            self.tabs.setTabText(idx, format_tab_label("", url))

        if view is self.current_view():
            self.nav_bar.set_url_text(url)
            self._sync_history_state()

    def _on_tab_title_changed(self, view: BrowserWebView, title: str) -> None:
        idx = self.tabs.indexOf(view)
        if idx != -1:
            label = format_tab_label(title, view.url())
            self.tabs.setTabText(idx, label)
            self.tabs.setTabToolTip(idx, title or view.url().toString())

        if view is self.current_view():
            self._update_window_title(title)

    def _on_tab_load_started(self, view: BrowserWebView) -> None:
        if view is self.current_view():
            self._sync_history_state()

    def _on_tab_load_finished(self, view: BrowserWebView, _ok: bool = True) -> None:
        idx = self.tabs.indexOf(view)
        if idx != -1:
            self.tabs.setTabText(idx, format_tab_label(view.title(), view.url()))

        if view is self.current_view():
            self._sync_history_state()

    def _update_window_title(self, title: str) -> None:
        self.setWindowTitle(f"{title} — {APP_TITLE}" if title else APP_TITLE)

    def _sync_history_state(self) -> None:
        view = self.current_view()
        if view is None:
            self.nav_bar.update_history_buttons(False, False)
            return
        history = view.history()
        self.nav_bar.update_history_buttons(history.canGoBack(), history.canGoForward())


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(APP_STYLESHEET)

    window = BrowserWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
