"""The covered live picture on screen: in the main window, and alone in a window for OBS."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..live import card
from .theme import DEEP, MUTED

WINDOW_TITLE = "PrivCensored Live"


class Newest:
    """Keeps only the last picture, for whoever looks next. An output of `Live`."""

    def __init__(self):
        self.picture: np.ndarray | None = None
        self.count = 0

    def send(self, picture: np.ndarray, time: float) -> None:
        self.picture = picture
        self.count += 1

    def close(self) -> None:
        self.picture = None


class Feed(QWidget):
    def __init__(self, message: str = "", back: str = DEEP):
        super().__init__()
        self.setMinimumSize(300, 160)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("The live picture, with covers")
        self.message, self.back = message, back
        self.image: QImage | None = None

    def show_picture(self, picture: np.ndarray | None) -> None:
        if picture is None:
            self.image = None
        else:
            height, width = picture.shape[:2]
            self.image = QImage(picture.data, width, height, picture.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(self.back))
        if self.image is None:
            painter.setPen(QColor(MUTED))
            painter.drawText(self.rect().adjusted(30, 30, -30, -30),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        size = self.image.size()
        k = min(self.width() / size.width(), self.height() / size.height())
        w, h = size.width() * k, size.height() * k
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.image)


class FeedWindow(QWidget):
    """Nothing but the picture, so a program that captures windows gets a clean image."""

    closed = Signal()

    def __init__(self, parent: QWidget | None = None):
        # No minimise button: Windows stops drawing minimised windows, and OBS would show an old picture.
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.CustomizeWindowHint
                         | Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint)
        self.setWindowTitle(WINDOW_TITLE)
        self.feed = Feed(back="#000000")
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.feed)
        self.show_off()

    def show_size(self, width: int, height: int) -> None:
        """One picture dot is one screen dot, if the screen is large enough for that."""
        ratio = self.devicePixelRatioF()
        size = QSize(round(width / ratio), round(height / ratio))
        room = self.screen().availableSize() * 0.9
        self.resize(size if size.width() <= room.width() and size.height() <= room.height()
                    else size.scaled(room, Qt.AspectRatioMode.KeepAspectRatio))

    def show_off(self) -> None:
        self.feed.show_picture(card(1280, 720, "Camera is off"))

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
