"""The window that shows errors and crashes in words, with the log below."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from .. import report
from .app_icon import set_app_icon
from .theme import apply_theme
from .widgets import ComboBox


class ReportWindow(QDialog):
    def __init__(self, title: str, text: str, log: str, action: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("PrivCensored")
        self.resize(760, 520)
        box = QVBoxLayout(self)
        box.setContentsMargins(16, 16, 16, 16)
        box.addWidget(QLabel(title, objectName="heading"))
        words = QLabel(text)
        words.setWordWrap(True)
        words.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(words)
        self.log = QPlainTextEdit(log)
        self.log.setReadOnly(True)
        self.log.setAccessibleName("Error log")
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        box.addWidget(self.log, 1)
        hint = QLabel(
            "The log holds steps and technical details, no pictures. It stays on this PC unless you send it. "
            "An error message can contain a file name, so have a look before you share it.", objectName="hint"
        )
        hint.setWordWrap(True)
        box.addWidget(hint)
        row = QHBoxLayout()
        self.copy = QPushButton("Copy log")
        self.copy.clicked.connect(self._copy)
        place = QPushButton("Open log folder")
        place.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(report.folder()))))
        row.addWidget(self.copy)
        row.addWidget(place)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        if action:
            go = QPushButton(action, objectName="primary")
            go.setDefault(True)
            go.clicked.connect(self.accept)
            row.addWidget(go)
        box.addLayout(row)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.log.toPlainText())
        self.copy.setText("Copied")


def show_crash(reason: str, log: str, work_kept: bool = True) -> bool:
    """After the app is gone. True to start it again."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    set_app_icon(app)
    apply_theme(app)
    window = ReportWindow(
        "PrivCensored closed unexpectedly",
        f"{reason}\n\nYour original files are safe, because the app never changes them. "
        + ("\"Start again\" brings back your files, what was found and your changes. " if work_kept else
           "It crashed again while bringing back your work, so it starts empty this time. ")
        + "To get this fixed, press \"Copy log\" and send the text.", log, "Start again",
    )
    return window.exec() == QDialog.DialogCode.Accepted


class PastReports(ReportWindow):
    """Earlier reports, opened from the options page."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__("Error log", "Problems of the past, newest first, and the log of this session.", "", "", parent)
        self.choice = ComboBox()
        self.choice.setAccessibleName("Report")
        self.choice.addItem("This session", None)
        for path in report.reports():
            self.choice.addItem(path.stem, path)
        self.choice.currentIndexChanged.connect(self._show_one)
        self.layout().insertWidget(2, self.choice)
        self._show_one()

    def _show_one(self, _index: int = 0) -> None:
        path = self.choice.currentData()
        try:
            text = path.read_text("utf-8", errors="replace") if path else report.read_log()
        except OSError as error:
            text = str(error)
        self.log.setPlainText(text)
        self.copy.setText("Copy log")
