"""Left side: everything found in the open photo or video.

The list is painted by one delegate instead of holding many small controls, so
it stays quick with many people.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu, QStyle, QStyledItemDelegate, QToolTip,
    QVBoxLayout, QWidget,
)

from .icons import paint_icon
from .model import Card
from .theme import AMBER, CHECK, EDGE, MUTED, RAISED, TEAL, TEXT_COLOR
from .widgets import Segments, button, keep_focus

CARD = Qt.ItemDataRole.UserRole
ROW, PICTURE = 46, 36
SIDE = 8  # room on the right that only the scroll bar uses
STATES = {"covered": ("Covered", "hide"), "visible": ("Visible", "eye"), "partly": ("Partly", "half"),
          "check": ("Check", "ask")}


def thumb_pixmap(picture: np.ndarray | None, side: int = 96) -> QPixmap:
    """The middle of a small picture, as a square."""
    if picture is None:
        return QPixmap()
    h, w = picture.shape[:2]
    cut = min(h, w)
    picture = np.ascontiguousarray(picture[(h - cut) // 2 : (h + cut) // 2, (w - cut) // 2 : (w + cut) // 2])
    image = QImage(picture.data, cut, cut, picture.strides[0], QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image).scaled(side, side, mode=Qt.TransformationMode.SmoothTransformation)


def state_color(card: Card) -> str:
    if card.state in ("visible", "check"):
        return "#c9cfd2" if card.state == "visible" else CHECK
    return AMBER if card.body else TEAL


def paint_switch(painter: QPainter, card: Card, right: float, middle: float, hot: bool) -> QRectF:
    """The button that covers or uncovers. Returns where it is."""
    word, picture = STATES[card.state]
    width = painter.fontMetrics().horizontalAdvance(word) + 31
    box = QRectF(right - width, middle - 13, width, 26)
    color = QColor(state_color(card))
    edge = QColor(color)
    edge.setAlphaF(1.0 if hot else 0.5)
    painter.setPen(QPen(edge, 1))
    painter.setBrush(QColor("#2c3235") if hot else Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 13, 13)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    paint_icon(painter, picture, QRectF(box.x() + 7, middle - 7, 14, 14), color.name())
    painter.setPen(color)
    painter.drawText(box.adjusted(24, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, word)
    return box


def switch_tip(card: Card) -> str:
    if card.state == "check":
        return f"{card.name} is covered, but the app lost it for a moment. Click to look at that moment"
    if card.state == "partly":
        return f"{card.name} is covered only in a part of the video. Click to cover all of it (C)"
    if card.state == "covered":
        return f"{card.name} is covered. Click to leave it visible (V)"
    if card.left_out:
        return "The settings on the right leave this kind out. Click to cover it anyway (C)"
    return f"{card.name} is visible. Click to cover it (C)"


def paint_name(painter: QPainter, card: Card, room: QRectF) -> None:
    """The name, and a brush for those with a look of their own."""
    if card.own:
        room = room.adjusted(0, 0, -17, 0)
    painter.setPen(QColor(TEXT_COLOR))
    name = painter.fontMetrics().elidedText(card.name, Qt.TextElideMode.ElideRight, int(room.width()))
    painter.drawText(room, Qt.AlignmentFlag.AlignVCenter, name)
    if card.own:
        x = room.x() + painter.fontMetrics().horizontalAdvance(name) + 4
        paint_icon(painter, "own", QRectF(x, room.center().y() - 6.5, 13, 13), AMBER if card.body else TEAL)


class _Row(QStyledItemDelegate):
    def __init__(self, view: "_List"):
        super().__init__(view)
        self.view = view
        self.pictures: dict[int, tuple] = {}  # person -> (small picture, pixmap)

    def sizeHint(self, _option, _index) -> QSize:
        return QSize(100, ROW + 3)

    def picture(self, card: Card) -> QPixmap:
        known = self.pictures.get(card.person)
        if not known or known[0] is not card.thumb:
            known = self.pictures[card.person] = card.thumb, thumb_pixmap(card.thumb)
        return known[1]

    def switch_box(self, rect, card: Card, metrics) -> QRectF:
        width = metrics.horizontalAdvance(STATES[card.state][0]) + 31
        return QRectF(rect.right() - self.view.inset - 4 - width, rect.top() + ROW / 2 - 13, width, 26)

    def time_box(self, rect, card: Card, metrics) -> QRectF:
        if not card.time:
            return QRectF()
        return QRectF(rect.left() + PICTURE + 12, rect.top() + 23, metrics.horizontalAdvance(card.time) + 2, 18)

    def paint(self, painter: QPainter, option, index) -> None:
        card: Card = index.data(CARD)
        rect = QRectF(option.rect).adjusted(0.5, 0.5, -0.5 - self.view.inset, -3.5)
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        if chosen:
            painter.setBrush(QColor("#372d1d" if card.body else "#263431"))
            painter.setPen(QColor("#75592b" if card.body else "#3d6a62"))
            painter.drawRoundedRect(rect, 8, 8)
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(RAISED))
            painter.drawRoundedRect(rect, 8, 8)
        if option.state & QStyle.StateFlag.State_HasFocus and self.view.by_keyboard:
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 7, 7)
        place = QRectF(rect.x() + 5, rect.y() + (ROW - PICTURE) / 2, PICTURE, PICTURE)
        picture = self.picture(card)
        if picture.isNull():
            painter.fillRect(place, QColor(EDGE))
        else:
            painter.drawPixmap(place, picture, QRectF(picture.rect()))
        font = self.view.small_font
        painter.setFont(font)
        spot = self.view.hot
        hot = spot == (card.person, "switch")
        switch = paint_switch(painter, card, option.rect.right() - self.view.inset - 4, option.rect.top() + ROW / 2, hot)
        room = QRectF(place.right() + 7, rect.y(), switch.x() - place.right() - 11, ROW)
        second = card.time or ("Drawn by you" if card.drawn else "")
        if second:
            painter.setPen(QColor(MUTED))
            time = self.time_box(option.rect, card, painter.fontMetrics())
            if spot == (card.person, "time"):
                painter.setPen(QColor(TEXT_COLOR))
                painter.drawLine(time.bottomLeft(), time.bottomRight())
            painter.drawText(room.adjusted(0, ROW / 2 - 1, 0, -4), Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(second, Qt.TextElideMode.ElideRight, int(room.width())))
            room = room.adjusted(0, 4, 0, -ROW / 2)
        painter.setFont(self.view.font())
        paint_name(painter, card, room)
        painter.restore()


class _List(QListWidget):
    toggled = Signal(int)
    time_clicked = Signal(int)
    menu_wanted = Signal(int, object)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Found")
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumHeight(ROW)
        self.setMouseTracking(True)
        self.hot = (-1, "")  # what is under the mouse: whose, and "switch" or "time"
        self.by_keyboard = False
        self.row = _Row(self)
        self.setItemDelegate(self.row)

    @property
    def inset(self) -> int:
        """Without a scroll bar the rows end where the buttons above them end."""
        return 0 if self.verticalScrollBar().isVisible() else SIDE

    @property
    def small_font(self):
        font = self.font()
        font.setPixelSize(12)
        return font

    def _at(self, pos) -> tuple[int, str]:
        item = self.itemAt(pos)
        if not item:
            return -1, ""
        card, rect = item.data(CARD), self.visualItemRect(item)
        metrics = QFontMetrics(self.small_font)
        if self.row.switch_box(rect, card, metrics).contains(pos):
            return card.person, "switch"
        if self.row.time_box(rect, card, metrics).contains(pos):
            return card.person, "time"
        return card.person, ""

    def mousePressEvent(self, event) -> None:
        self.by_keyboard = False
        person, part = self._at(event.position().toPoint())
        if event.button() == Qt.MouseButton.RightButton:
            if person >= 0:
                self.menu_wanted.emit(person, event.globalPosition().toPoint())
        elif part == "switch":
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.toggled.emit(person)
        elif part == "time" and not event.modifiers():
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.time_clicked.emit(person)
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.mousePressEvent(event)  # fast clicks on a switch all count

    def mouseMoveEvent(self, event) -> None:
        if event.buttons():
            return  # dragging would choose more and more rows
        hot = self._at(event.position().toPoint())
        if hot != self.hot:
            self.hot = hot
            self.setCursor(Qt.CursorShape.PointingHandCursor if hot[1] else Qt.CursorShape.ArrowCursor)
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.hot = (-1, "")
        self.viewport().update()
        super().leaveEvent(event)

    def viewportEvent(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            item, part = self.itemAt(event.pos()), self._at(event.pos())[1]
            if item:
                card = item.data(CARD)
                text = {"switch": switch_tip(card), "time": "Go to the moment they first appear"}.get(
                    part, f"{card.name}{', has its own look' if card.own else ''}. Click to see where it is. Hold Ctrl or Shift to choose several")
                QToolTip.showText(event.globalPos(), text, self)
            return True
        return super().viewportEvent(event)

    def keyPressEvent(self, event) -> None:
        """Only keys that move or choose. The others belong to the window."""
        self.by_keyboard = True
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem():
            self.toggled.emit(self.currentItem().data(CARD).person)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            super().keyPressEvent(event)
        else:
            event.ignore()


class FoundList(QWidget):
    chosen = Signal(object, int)  # everyone that is chosen, and the one clicked last or -1
    toggled = Signal(int)
    time_clicked = Signal(int)
    details_wanted = Signal(int)
    remove_wanted = Signal(int)
    cover_wanted = Signal(bool, object)  # cover or not, whom

    def __init__(self):
        super().__init__()
        self.cards: list[Card] = []
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.title = QLabel(objectName="heading")
        self.filter = Segments({"": "All", "face": "Faces", "body": "18+"}, "Show")
        self.filter.setToolTip("Show only one kind in this list. The covers in the picture do not change")
        self.filter.chosen.connect(lambda _: self._show())
        self.list = _List()
        self.note = QLabel(objectName="hint")
        self.note.setWordWrap(True)
        self.cover, self.uncover = button("Cover all"), button("Uncover all")
        for one, on in ((self.cover, True), (self.uncover, False)):
            one.setObjectName("tight")
            one.clicked.connect(lambda _=False, on=on: self.cover_wanted.emit(on, self._meant()))
        self.both = QWidget()
        row = QHBoxLayout(self.both)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(self.cover, 1)
        row.addWidget(self.uncover, 1)
        top, bottom = QVBoxLayout(), QVBoxLayout()
        for part, widgets in ((top, (self.title, self.filter, self.note)), (bottom, (self.both,))):
            part.setContentsMargins(0, 0, SIDE, 0)
            part.setSpacing(8)
            for widget in widgets:
                part.addWidget(widget)
        box.addLayout(top)
        box.addWidget(self.list, 1)
        box.addLayout(bottom)
        self.filter.show_value("")
        self.list.itemSelectionChanged.connect(self._selection_changed)
        self.list.toggled.connect(self.toggled)
        self.list.time_clicked.connect(self.time_clicked)
        self.list.menu_wanted.connect(self._menu)
        keep_focus(self)
        self.low = False
        self.show_cards([], "", "")

    # --- what is shown ---

    @property
    def shown(self) -> list[int]:
        return [self.list.item(i).data(CARD).person for i in range(self.list.count())]

    @property
    def chosen_people(self) -> list[int]:
        return [item.data(CARD).person for item in self._items() if item.isSelected()]

    def _items(self) -> list[QListWidgetItem]:
        return [self.list.item(i) for i in range(self.list.count())]

    def show_cards(self, cards: list[Card], title: str, note: str) -> None:
        self.cards = cards
        self.title.setText(title)
        self.title.setVisible(bool(title))
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self._show()

    def show_everything(self) -> None:
        """Stop filtering, for example because another file was opened."""
        self.filter.show_value("")

    def _show(self) -> None:
        kind = self.filter.value
        bodies = sum(card.body for card in self.cards)
        for value, count in (("", len(self.cards)), ("face", len(self.cards) - bodies), ("body", bodies)):
            one = self.filter.buttons[value]
            one.setText(f"{ {'': 'All', 'face': 'Faces', 'body': '18+'}[value]} {count}")
        cards = [card for card in self.cards if not kind or card.body == (kind == "body")]
        chosen = set(self.chosen_people)
        self.list.blockSignals(True)
        if [card.person for card in cards] != self.shown:
            self.list.clear()
            for card in cards:
                item = QListWidgetItem()
                item.setData(CARD, card)
                self.list.addItem(item)
                item.setSelected(card.person in chosen)
        for item, card in zip(self._items(), cards):
            item.setData(CARD, card)
            words = [card.name, STATES[card.state][0].lower(), card.time and f"seen {card.time}", card.drawn and "drawn", card.own and "own look"]
            words = [word for word in words if word]
            item.setData(Qt.ItemDataRole.AccessibleTextRole, ", ".join(words))
        self.list.blockSignals(False)
        self.list.viewport().update()
        self._name_buttons()

    def _meant(self) -> list[int]:
        """Whom the two buttons under the list are for."""
        chosen = self.chosen_people
        return chosen if len(chosen) > 1 else self.shown

    def _name_buttons(self) -> None:
        count = len(self.chosen_people)
        which = str(count) if count > 1 else "these" if self.filter.value else "all"
        self.cover.setText(f"Cover {which}")
        self.uncover.setText(f"Uncover {which}")
        for one in (self.cover, self.uncover):
            one.setAccessibleName(one.text())
        # On a low window the list needs the room. Ctrl+A chooses all.
        self.both.setVisible(self.list.count() > 0 and (count > 1 or not self.low))

    def set_low(self, low: bool) -> None:
        if low != self.low:
            self.low = low
            self._name_buttons()

    # --- choosing ---

    def _selection_changed(self) -> None:
        people, current = self.chosen_people, self.list.currentItem()
        last = current.data(CARD).person if current and current.isSelected() else people[-1] if people else -1
        self._name_buttons()
        self.chosen.emit(people, last)

    def choose(self, people, last: int = -1) -> None:
        """Mark these, without telling anyone."""
        if last >= 0 and last not in self.shown and any(card.person == last for card in self.cards):
            self.show_everything()  # it was filtered out
            self._show()
        self.list.blockSignals(True)
        self.list.clearSelection()
        for item in self._items():
            person = item.data(CARD).person
            item.setSelected(person in people)
            if person == last:  # Shift and click counts from here
                keep = QItemSelectionModel.SelectionFlag.NoUpdate
                self.list.selectionModel().setCurrentIndex(self.list.indexFromItem(item), keep)
                self.list.scrollToItem(item)
        self.list.blockSignals(False)
        self.list.viewport().update()
        self._name_buttons()

    def _menu(self, person: int, place) -> None:
        card = next(card for card in self.cards if card.person == person)
        menu = QMenu(self)
        covered = card.state in ("covered", "check")
        turn = menu.addAction("Leave visible" if covered else "Cover")
        remove = menu.addAction("Remove this drawn box") if card.drawn else None
        menu.addSeparator()
        details = menu.addAction("Copy details for a bug report")
        picked = menu.exec(place)
        if picked is None:
            return
        if picked is turn:
            self.cover_wanted.emit(not covered, [person])
        elif picked is remove:
            self.remove_wanted.emit(person)
        elif picked is details:
            self.details_wanted.emit(person)
