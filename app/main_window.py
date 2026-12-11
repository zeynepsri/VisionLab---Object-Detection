"""Main window: sidebar navigation, page stack, toasts and clean shutdown."""

from __future__ import annotations

from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QMainWindow, QStackedWidget, QVBoxLayout, QWidget

from app.app_context import AppContext
from app.views.about import AboutPage
from app.views.dashboard import DashboardPage
from app.views.history import HistoryPage
from app.views.image_detection import ImageDetectionPage
from app.views.live_detection import LiveDetectionPage
from app.views.settings import SettingsPage
from app.views.video_detection import VideoDetectionPage
from app.widgets.sidebar import Sidebar
from app.widgets.toast import ToastManager
from utils.config import APP_TITLE
from utils.logger import get_logger

logger = get_logger("main_window")


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(APP_TITLE)
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)

        central = QWidget()
        central.setObjectName("Central")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(16, 12, 16, 0)  # the bar floats on the page background
        layout.setSpacing(0)
        self.sidebar = Sidebar()
        layout.addWidget(self.sidebar)

        self.pages = QStackedWidget()
        self.pages.setObjectName("Pages")
        self.dashboard = DashboardPage(ctx)
        self.image_page = ImageDetectionPage(ctx)
        self.video_page = VideoDetectionPage(ctx)
        self.live_page = LiveDetectionPage(ctx)
        self.history_page = HistoryPage(ctx)
        self.settings_page = SettingsPage(ctx)
        self.about_page = AboutPage()
        for page in (self.dashboard, self.image_page, self.video_page, self.live_page,
                     self.history_page, self.settings_page, self.about_page):
            self.pages.addWidget(page)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self.toasts = ToastManager(central)
        ctx.notify.connect(self.toasts.show)
        ctx.modelStatusChanged.connect(self._update_model_status)
        ctx.settingsChanged.connect(self._on_settings_changed)
        self.sidebar.pageRequested.connect(self.show_page)
        self.dashboard.navigate.connect(self.show_page)
        for i in range(self.pages.count()):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda i=i: self.show_page(i))
        self._update_model_status(ctx.model_state, ctx.model_message)

    def show_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.sidebar.set_current(index)

    def _on_settings_changed(self) -> None:
        self._update_model_status(self.ctx.model_state, self.ctx.model_message)

    def _update_model_status(self, state: str, message: str) -> None:
        self.sidebar.set_model_status(self.ctx.model_display_name, state, message)

    def closeEvent(self, event) -> None:  # noqa: N802
        logger.info("Shutting down")
        for page in (self.image_page, self.video_page, self.live_page):
            try:
                page.shutdown()
            except Exception:  # never block closing the window
                logger.exception("Error while stopping %s", type(page).__name__)
        self.ctx.shutdown()
        super().closeEvent(event)
