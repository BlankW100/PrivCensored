"""The list of keyboard shortcuts, as a window."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

GROUPS = {
    "Cover": [
        ("C", "Cover what is chosen"),
        ("V", "Leave it visible"),
        ("D", "Draw a missed one"),
        ("B", "Before, without covers"),
        ("Delete", "Remove a box that you drew, or a diamond"),
        ("Up  Down", "The one above or below in the list"),
        ("Ctrl+A", "Choose all in the list"),
        ("Esc", "Choose nothing, or go back"),
    ],
    "Video": [
        ("Space", "Play or pause"),
        ("Left  Right", "5 seconds back or forward"),
        (",  .", "One frame back or forward"),
        ("Home  End", "Start or end"),
        ("N", "Next moment to check"),
        ("M", "Mark it as checked"),
        ("[  ]", "Part of a lane starts here, ends here"),
        ("Ctrl+Scroll", "Zoom the timeline, with the mouse on it"),
    ],
    "Picture": [
        ("+  -", "Zoom in or out"),
        ("0", "Show the whole picture"),
        ("F  F11", "Only the picture"),
        ("Left  Right", "Photos: the file before or after"),
    ],
    "Everything": [
        ("Ctrl+Z", "Undo"),
        ("Ctrl+Shift+Z  Ctrl+Y", "Redo"),
        ("Ctrl+E", "Export"),
        ("Delete", "In the row of files: take the file off the list"),
        ("Ctrl+1  Ctrl+2", "Files, live camera"),
        ("?", "This list"),
    ],
    "Live camera": [
        ("H", "Hide everything, or show it again"),
        ("R", "Record, or stop"),
    ],
}


class ShortcutSheet(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 16, 20, 16)
        box.setSpacing(12)
        box.addWidget(QLabel("They do nothing while you type in a field.", objectName="hint"))
        columns = QHBoxLayout()
        columns.setSpacing(32)
        for names in (("Cover", "Picture"), ("Video", "Everything", "Live camera")):
            column = QVBoxLayout()
            column.setSpacing(6)
            for name in names:
                column.addWidget(QLabel(name, objectName="keygroup"))
                grid = QGridLayout()
                grid.setHorizontalSpacing(12)
                grid.setVerticalSpacing(5)
                grid.setColumnStretch(2, 1)
                for line, (keys, text) in enumerate(GROUPS[name]):
                    row = QHBoxLayout()
                    row.setSpacing(4)
                    for key in keys.split("  "):
                        row.addWidget(QLabel(key, objectName="key"))
                    row.addStretch(1)
                    grid.addLayout(row, line, 0)
                    grid.addWidget(QLabel(text), line, 1, Qt.AlignmentFlag.AlignVCenter)
                column.addLayout(grid)
                column.addSpacing(8)
            column.addStretch(1)
            columns.addLayout(column)
        box.addLayout(columns)
        close = QPushButton("Close", objectName="primary")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        box.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
