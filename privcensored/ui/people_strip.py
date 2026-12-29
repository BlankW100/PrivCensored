"""A row with everyone found in a video. Click a person to cover or uncover them."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..tracking import Analysis


def _icon(picture: np.ndarray | None) -> QIcon:
    if picture is None:
        return QIcon()
    picture = np.ascontiguousarray(picture)
    h, w = picture.shape[:2]
    return QIcon(QPixmap.fromImage(QImage(picture.data, w, h, picture.strides[0], QImage.Format.Format_BGR888)))


class PeopleStrip(QWidget):
    toggled = Signal(int)
    all_set = Signal(bool)  # True covers everyone

    def __init__(self):
        super().__init__()
        self.buttons: dict[int, QToolButton] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        top = QHBoxLayout()
        self.title = QLabel(objectName="heading")
        top.addWidget(self.title, 1)
        self.cover = QPushButton("Cover all")
        self.cover.clicked.connect(lambda: self.all_set.emit(True))
        self.uncover = QPushButton("Uncover all")
        self.uncover.clicked.connect(lambda: self.all_set.emit(False))
        top.addWidget(self.cover)
        top.addWidget(self.uncover)
        root.addLayout(top)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFixedHeight(104)
        self.area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(self.area)

    def show_people(self, analysis: Analysis | None, waiting: str = "") -> None:
        ready = analysis is not None
        self.cover.setVisible(ready)
        self.uncover.setVisible(ready)
        self.area.setVisible(ready)
        self.buttons = {}
        if not ready:
            self.title.setText(waiting)
            return
        count = len(analysis.people)
        self.title.setText(f"{count} found. Click a person to cover or uncover them." if count else "Nobody was found.")
        self.cover.setEnabled(bool(count))
        self.uncover.setEnabled(bool(count))
        self.area.setVisible(bool(count))
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for person in analysis.people:
            button = QToolButton()
            button.setObjectName("person")
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIcon(_icon(person.thumb))
            button.setIconSize(QSize(56, 56))
            button.setFixedSize(76, 86)
            start, end = (analysis.times[i] for i in (person.first, person.last))
            name = "Drawn box" if person.drawn else f"Person {person.number}"
            button.setToolTip(f"{name}, {_clock(start)} to {_clock(end)}")
            button.setAccessibleName(name)
            button.clicked.connect(lambda _=False, n=person.number: self.toggled.emit(n))
            self.buttons[person.number] = button
            row.addWidget(button)
        row.addStretch(1)
        self.area.setWidget(page)
        self.refresh(analysis)

    def refresh(self, analysis: Analysis) -> None:
        for number, button in self.buttons.items():
            shown = number in analysis.visible
            button.setChecked(shown)
            button.setText("Visible" if shown else "Covered")


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
