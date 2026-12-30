"""A row with everything found in the photo or video.

Clicking a card shows where it is in the picture. The button under it covers or
uncovers it, or removes a box that was drawn by hand.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..body import PARTS
from .widgets import ComboBox, keep_focus

KINDS = {"face": "Faces", **PARTS}


@dataclass
class Card:
    person: int
    name: str
    thumb: np.ndarray | None  # BGR
    covered: bool
    drawn: bool
    tip: str = ""
    kind: str = "face"
    left_out: bool = False  # the look does not cover this kind
    time: str = ""  # videos: when they are seen, such as "0:02 - 0:05"


def _icon(picture: np.ndarray | None) -> QIcon:
    if picture is None:
        return QIcon()
    picture = np.ascontiguousarray(picture)
    h, w = picture.shape[:2]
    return QIcon(QPixmap.fromImage(QImage(picture.data, w, h, picture.strides[0], QImage.Format.Format_BGR888)))


class PeopleStrip(QWidget):
    picked = Signal(int)
    toggled = Signal(int)
    time_clicked = Signal(int)
    details_wanted = Signal(int)
    all_set = Signal(bool, object)  # cover or not, the numbers of the cards shown

    def __init__(self):
        super().__init__()
        self.pictures: dict[int, QToolButton] = {}
        self.switches: dict[int, QPushButton] = {}
        self._shown: list = []
        self._cards: list[Card] = []
        self._selected, self._note = -1, ""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        top = QHBoxLayout()
        self.title = QLabel(objectName="heading")
        top.addWidget(self.title, 1)
        self.filter = ComboBox()
        self.filter.setAccessibleName("Show only")
        self.filter.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToContents)
        self.filter.setToolTip("Show only one kind in this row. The covers in the picture do not change")
        self.filter.activated.connect(lambda _index: self._show())
        self.cover = QPushButton()
        self.cover.clicked.connect(lambda: self.all_set.emit(True, list(self.pictures)))
        self.uncover = QPushButton()
        self.uncover.clicked.connect(lambda: self.all_set.emit(False, list(self.pictures)))
        top.addWidget(self.filter)
        top.addWidget(self.cover)
        top.addWidget(self.uncover)
        root.addLayout(top)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFixedHeight(144)
        self.area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(self.area)

    def show_text(self, text: str) -> None:
        """Only a line of text, while there is nothing to list yet."""
        self.title.setText(text)
        for widget in (self.filter, self.cover, self.uncover, self.area):
            widget.setVisible(False)
        self._shown, self._cards = [], []

    def show_cards(self, cards: list[Card], selected: int, note: str = "") -> None:
        self._cards, self._selected, self._note = cards, selected, note
        wanted = self.filter.currentData() or ""
        counts = {kind: sum(card.kind == kind for card in cards) for kind in KINDS}
        self.filter.clear()
        self.filter.addItem(f"Show all ({len(cards)})", "")
        for kind, count in counts.items():
            if count:
                self.filter.addItem(f"{KINDS[kind]} ({count})", kind)
        self.filter.setCurrentIndex(max(0, self.filter.findData(wanted)))
        self._show()

    def show_everything(self) -> None:
        """Stop filtering, for example because another file was opened."""
        self.filter.setCurrentIndex(0)

    def _show(self) -> None:
        kind, selected = self.filter.currentData(), self._selected
        cards = [card for card in self._cards if not kind or card.kind == kind]
        text = f"{len(cards)} found. Click one to see where it is." if cards else "Nothing was found."
        self.title.setText(f"{text}  {self._note}".strip())
        self.filter.setVisible(self.filter.count() > 2)  # not for one kind only
        self.cover.setText("Cover these" if kind else "Cover all")
        self.uncover.setText("Uncover these" if kind else "Uncover all")
        for widget in (self.cover, self.uncover, self.area):
            widget.setVisible(bool(cards))
        shown = [(card.person, id(card.thumb), card.time) for card in cards]
        if shown != self._shown:
            self._shown = shown
            self._build(cards)
        for card in cards:
            switch = self.switches[card.person]
            switch.setText("Remove" if card.drawn else "Covered" if card.covered else "Visible")
            switch.setToolTip("" if card.covered or not card.left_out else
                              "The cover chosen on the right leaves this kind out. Click to cover it anyway")
            switch.setProperty("off", not card.covered)
            switch.style().unpolish(switch)
            switch.style().polish(switch)
        self.select(selected)

    def _build(self, cards: list[Card]) -> None:
        self.pictures, self.switches = {}, {}
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for card in cards:
            picture = QToolButton(objectName="person")
            picture.setCheckable(True)
            picture.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            picture.setIcon(_icon(card.thumb))
            picture.setIconSize(QSize(52, 52))
            picture.setFixedSize(84, 78)
            picture.setText(card.name)
            picture.setToolTip(card.tip or card.name)
            picture.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
            details = QAction("Copy details for a bug report", picture)
            details.triggered.connect(lambda _=False, n=card.person: self.details_wanted.emit(n))
            picture.addAction(details)
            picture.clicked.connect(lambda _=False, n=card.person: self.picked.emit(n))
            switch = QPushButton(objectName="switch")
            switch.setFixedSize(84, 24)
            switch.setAccessibleName(f"Cover {card.name}")
            switch.clicked.connect(lambda _=False, n=card.person: self.toggled.emit(n))
            self.pictures[card.person], self.switches[card.person] = picture, switch
            box = QFrame()
            column = QVBoxLayout(box)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(3)
            column.addWidget(picture)
            if card.time:
                time = QPushButton(card.time, objectName="time")
                time.setFixedSize(84, 18)
                time.setCursor(Qt.CursorShape.PointingHandCursor)
                time.setToolTip("Go to the moment they first appear")
                time.setAccessibleName(f"{card.name} seen {card.time}")
                time.clicked.connect(lambda _=False, n=card.person: self.time_clicked.emit(n))
                column.addWidget(time)
            column.addWidget(switch)
            column.addStretch(1)
            row.addWidget(box)
        row.addStretch(1)
        keep_focus(page)
        self.area.setWidget(page)

    def select(self, person: int) -> None:
        self._selected = person
        if person not in self.pictures and any(card.person == person for card in self._cards):
            self.show_everything()  # it was filtered out
            self._show()
            return
        for number, picture in self.pictures.items():
            picture.setChecked(number == person)
        if person in self.pictures:
            self.area.ensureWidgetVisible(self.pictures[person].parentWidget(), 40, 0)
