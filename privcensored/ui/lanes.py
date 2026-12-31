"""The area "Who and when" under a video: a ruler and one lane for everyone.

All of it is painted by one widget, and only what is on screen, so it stays
quick with many people and long videos. It knows nothing about searching: it
gets lanes with parts in seconds and tells what was clicked.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractScrollArea, QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget,
)

from .found_list import STATES, paint_switch, switch_tip, thumb_pixmap
from .icons import icon, paint_icon
from .model import Lane, clock
from .theme import EDGE, LINE, MUTED, TEXT_COLOR
from .widgets import button, keep_focus

RULER = 22
LEAST_LANE, MOST_LANE = 34, 56
GRIP = 8
HEADER = 36 + GRIP
FIRST_HEIGHT = HEADER + RULER + 4 * LEAST_LANE + 2
CLOSEST = 2.0  # seconds across the whole width when zoomed in fully
STEPS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 36000)
GROUND = "#16191a"
COLORS = {("covered", False): "#5cc7b8", ("covered", True): "#efb556", ("visible", False): "#566066",
          ("visible", True): "#566066"}


class Lanes(QAbstractScrollArea):
    seek = Signal(float)  # go to this moment
    grabbed = Signal()  # the playhead is held
    dropped = Signal()
    picked = Signal(int)
    toggled = Signal(int)
    zoomed = Signal()

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the window's keys and the list do all of it
        self.setAccessibleName("Who and when")
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setMinimumHeight(RULER)
        self.lanes: list[Lane] = []
        self.chosen: set[int] = set()
        self.duration = 0.0
        self.time = 0.0
        self.left = 236  # width of the names, the same as the list above
        self.message = ""  # while there are no lanes yet
        self.zoom = 1.0  # 1 shows the whole video
        self.held = False
        self._pictures: dict[int, tuple] = {}
        self._hot = -1  # whose switch is under the mouse
        self.horizontalScrollBar().valueChanged.connect(self.viewport().update)
        self.verticalScrollBar().valueChanged.connect(self.viewport().update)

    # --- content ---

    def show_video(self, duration: float) -> None:
        self.duration, self.zoom, self.time, self.held = duration, 1.0, 0.0, False
        self._pictures.clear()
        self._measure()

    def show_lanes(self, lanes: list[Lane], message: str = "") -> None:
        self.lanes, self.message = lanes, message
        self._measure()

    def choose(self, people) -> None:
        people = set(people)
        if people != self.chosen:
            self.chosen = people
            for row, lane in enumerate(self.lanes):
                if lane.card.person in people and len(people) == 1:
                    top = row * self.lane_height
                    bar, room = self.verticalScrollBar(), self.viewport().height() - RULER
                    if top < bar.value():
                        bar.setValue(top)
                    elif top + self.lane_height > bar.value() + room:
                        bar.setValue(top + self.lane_height - room)
            self.viewport().update()

    def show_time(self, time: float) -> None:
        """Move the playhead. Paints only the two narrow strips that change."""
        before, self.time = self._x(self.time), time
        if self.zoom > 1 and not self.held:
            x = self._x(time)
            if not self.left <= x <= self.viewport().width() - 8:
                self.horizontalScrollBar().setValue(round(time * self._scale) - 20)
        for x in (before, self._x(time)):
            self.viewport().update(QRect(round(x) - 9, 0, 18, self.viewport().height()))

    # --- positions ---

    @property
    def lane_height(self) -> int:
        room = self.viewport().height() - RULER
        return min(MOST_LANE, max(LEAST_LANE, room // max(1, len(self.lanes))))

    @property
    def track(self) -> float:
        """Room for the lanes, without the names."""
        return max(50.0, self.viewport().width() - self.left - 12)

    @property
    def _scale(self) -> float:
        """Pixels for one second."""
        return self.track * self.zoom / max(self.duration, 0.1)

    def _x(self, time: float) -> float:
        return self.left + time * self._scale - self.horizontalScrollBar().value()

    def _time_at(self, x: float) -> float:
        time = (x - self.left + self.horizontalScrollBar().value()) / self._scale
        return min(max(0.0, time), self.duration)

    def _measure(self) -> None:
        across, down = self.horizontalScrollBar(), self.verticalScrollBar()
        across.setRange(0, round(self.track * (self.zoom - 1)))
        across.setPageStep(round(self.track))
        across.setSingleStep(40)
        room = self.viewport().height() - RULER
        down.setRange(0, max(0, len(self.lanes) * self.lane_height - room))
        down.setPageStep(max(1, room))
        down.setSingleStep(LEAST_LANE)
        self.viewport().update()

    def resizeEvent(self, event) -> None:
        self._measure()
        super().resizeEvent(event)

    @property
    def most_zoom(self) -> float:
        return max(1.0, self.duration / CLOSEST)

    def set_zoom(self, zoom: float, x: float | None = None) -> None:
        """Zoom, and keep the moment at `x` where it is. Without `x`, the playhead."""
        if x is None:
            x = self._x(self.time)
            if not self.left <= x <= self.viewport().width():
                x = self.left + self.track / 2
        x = max(x, self.left)
        time = self._time_at(x)
        self.zoom = min(self.most_zoom, max(1.0, zoom))
        self._measure()
        self.horizontalScrollBar().setValue(round(time * self._scale - (x - self.left)))
        self.viewport().update()
        self.zoomed.emit()

    # --- painting ---

    def paintEvent(self, event) -> None:
        painter = QPainter(self.viewport())
        area = event.rect()
        painter.fillRect(area, QColor(GROUND))
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        font = self.font()
        font.setPixelSize(12)
        painter.setFont(font)
        width, height = self.viewport().width(), self.viewport().height()
        tall, shift = self.lane_height, self.verticalScrollBar().value()
        painter.setClipRect(QRect(0, RULER, width, height - RULER))
        for row in range(shift // tall, min(len(self.lanes), (shift + height - RULER) // tall + 1)):
            self._paint_lane(painter, self.lanes[row], RULER + row * tall - shift, tall, area)
        if self.message:
            painter.setPen(QColor(MUTED))
            top = RULER + len(self.lanes) * tall - shift
            painter.drawText(QRectF(self.left + 12, top, width - self.left - 24, max(34, height - top if not self.lanes else 34)),
                             Qt.AlignmentFlag.AlignVCenter, self.message)
        painter.setClipping(False)
        self._paint_ruler(painter, width, area)
        painter.setPen(QColor(LINE))
        painter.drawLine(QPointF(self.left - 0.5, 0), QPointF(self.left - 0.5, height))
        self._paint_playhead(painter, height)

    def _paint_lane(self, painter: QPainter, lane: Lane, top: float, tall: int, area: QRect) -> None:
        card, right = lane.card, self.viewport().width()
        chosen = card.person in self.chosen
        if chosen:
            painter.fillRect(QRectF(0, top, right, tall), QColor("#29241b" if card.body else "#1f2829"))
        if area.right() >= self.left:
            painter.save()
            painter.setClipRect(QRectF(self.left, max(top, RULER), right - self.left, tall))
            painter.setPen(QPen(QColor("#3b4246"), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(self.left, top + tall / 2), QPointF(right, top + tall / 2))
            for part in lane.parts:
                x, end = self._x(part.start), self._x(part.end)
                if end >= area.left() and x <= area.right():
                    self._paint_part(painter, card, part.state, QRectF(x, top + 4, max(3.0, end - x), tall - 9), area)
            painter.restore()
        if area.left() < self.left:
            self._paint_name(painter, card, top, tall, chosen)
        painter.setPen(QColor("#24282a"))
        painter.drawLine(QPointF(0, top + tall - 0.5), QPointF(right, top + tall - 0.5))

    def _paint_part(self, painter: QPainter, card, state: str, box: QRectF, area: QRect) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS[state, card.body]))
        painter.drawRoundedRect(box, 4, 4)
        if state == "visible":  # stripes, so it is not told by colour alone
            painter.setBrush(QBrush(QColor(255, 255, 255, 34), Qt.BrushStyle.BDiagPattern))
            painter.drawRoundedRect(box, 4, 4)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        start = max(box.x(), self.left)  # the word stays in view when the start is scrolled away
        word, picture = STATES[state]
        room, ink = box.right() - start, "#e3e7e9" if state == "visible" else "#0e1413"
        if room > 28:
            paint_icon(painter, picture, QRectF(start + 7, box.center().y() - 6.5, 13, 13), ink)
        if room > 34 + painter.fontMetrics().horizontalAdvance(word):
            painter.setPen(QColor(ink))
            painter.drawText(QRectF(start + 26, box.y(), room - 26, box.height()), Qt.AlignmentFlag.AlignVCenter, word)

    def _paint_name(self, painter: QPainter, card, top: float, tall: int, chosen: bool) -> None:
        painter.fillRect(QRectF(0, top, self.left - 1, tall - 1),
                         QColor(("#33291a" if card.body else "#223230") if chosen else GROUND))
        side = min(tall, 44) - 8
        known = self._pictures.get(card.person)
        if not known or known[0] is not card.thumb:
            known = self._pictures[card.person] = card.thumb, thumb_pixmap(card.thumb)
        place = QRectF(10, top + (tall - side) / 2, side, side)
        if known[1].isNull():
            painter.fillRect(place, QColor(EDGE))
        else:
            painter.drawPixmap(place, known[1], QRectF(known[1].rect()))
        switch = paint_switch(painter, card, self.left - 9, top + tall / 2, self._hot == card.person)
        painter.setPen(QColor(TEXT_COLOR))
        room = switch.x() - place.right() - 12
        painter.drawText(QRectF(place.right() + 7, top, room, tall), Qt.AlignmentFlag.AlignVCenter,
                         painter.fontMetrics().elidedText(card.name, Qt.TextElideMode.ElideRight, int(room)))

    def _paint_ruler(self, painter: QPainter, width: int, area: QRect) -> None:
        painter.fillRect(QRect(0, 0, width, RULER), QColor(GROUND))
        painter.setPen(QColor(LINE))
        painter.drawLine(QPointF(0, RULER - 0.5), QPointF(width, RULER - 0.5))
        painter.setPen(QColor(MUTED))
        painter.drawText(QRectF(12, 0, self.left - 20, RULER), Qt.AlignmentFlag.AlignVCenter, "Time")
        if not self.duration:
            return
        painter.save()
        painter.setClipRect(QRect(self.left, 0, width - self.left, RULER))
        step = next((step for step in STEPS if step * self._scale >= 68), STEPS[-1])
        small = 2 if step in (0.2, 1, 2, 120, 1800, 7200) else 5
        first = max(0, int(self._time_at(max(self.left, area.left() - 80)) / step) - 1)
        last = min(int(self.duration / step), int(self._time_at(area.right() + 2) / step) + 1)
        for number in range(first, last + 1):
            x = self._x(number * step)
            for part in range(small):
                at = x + part * step * self._scale / small
                if number * step + part * step / small <= self.duration + 1e-6:
                    painter.setPen(QColor("#5b6368"))
                    painter.drawLine(QPointF(at, RULER - (9 if part == 0 else 5)), QPointF(at, RULER - 1))
            painter.setPen(QColor(MUTED))
            text = clock(number * step, step < 1)
            if x + 9 + painter.fontMetrics().horizontalAdvance(text) < width:
                painter.drawText(QRectF(x + 9, 0, 80, RULER - 4), Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()

    def _paint_playhead(self, painter: QPainter, height: int) -> None:
        x = self._x(self.time)
        if not self.duration or x < self.left - 1:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawRect(QRectF(x - 1, 2, 2, height - 2))
        painter.drawRoundedRect(QRectF(x - 7, 2, 14, 13), 4, 4)

    # --- mouse ---

    def _lane_at(self, y: float) -> Lane | None:
        if y < RULER:
            return None
        row = int((y - RULER + self.verticalScrollBar().value()) // self.lane_height)
        return self.lanes[row] if row < len(self.lanes) else None

    def _on_switch(self, pos) -> Lane | None:
        """The lane whose switch is here."""
        lane = self._lane_at(pos.y())
        if not lane or pos.x() > self.left - 9:
            return None
        font = self.font()
        font.setPixelSize(12)
        width = QFontMetrics(font).horizontalAdvance(STATES[lane.card.state][0]) + 31
        return lane if pos.x() >= self.left - 9 - width else None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if lane := self._on_switch(pos):
            self.toggled.emit(lane.card.person)
            return
        lane = self._lane_at(pos.y())
        if pos.x() >= self.left and self.duration:
            self.held = True  # from here the playhead follows the mouse
            self.grabbed.emit()
            self._drag_to(pos.x())
        if lane:
            self.picked.emit(lane.card.person)

    def _drag_to(self, x: float) -> None:
        time = self._time_at(x)
        self.show_time(time)
        self.seek.emit(time)

    def mouseDoubleClickEvent(self, event) -> None:
        self.mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self.held:
            bar, edge = self.horizontalScrollBar(), self.viewport().width()
            if self.zoom > 1 and not self.left <= pos.x() <= edge:  # go on beyond the edge
                bar.setValue(bar.value() + (20 if pos.x() > edge else -20))
            self._drag_to(min(max(pos.x(), self.left), edge))
            return
        lane = self._on_switch(pos)
        hot = lane.card.person if lane else -1
        if hot != self._hot:
            self._hot = hot
            self.viewport().update()
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor if lane or pos.x() >= self.left
                                  else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, _event) -> None:
        if self.held:
            self.held = False
            self.dropped.emit()

    def leaveEvent(self, _event) -> None:
        self._hot = -1
        self.viewport().update()

    def viewportEvent(self, event) -> bool:
        if event.type() == event.Type.ToolTip:
            lane = self._lane_at(event.pos().y())
            text = ""
            if self._on_switch(event.pos()):
                text = switch_tip(lane.card)
            elif lane:
                text = f"{lane.card.name}, seen {lane.card.time}"
            elif event.pos().y() < RULER:
                text = "Click or drag to any moment. Ctrl and scroll to zoom"
            QToolTip.showText(event.globalPos(), text, self)
            return True
        return super().viewportEvent(event)

    def wheelEvent(self, event) -> None:
        turn, sideways = event.angleDelta().y(), event.angleDelta().x()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self.zoom * 1.0015 ** turn, event.position().x())
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier or sideways:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - (sideways or turn))
        else:
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() - turn // 2)
        event.accept()


class _Grip(QWidget):
    """Drag it to make the lanes higher or lower."""

    moved = Signal(int)  # by how much higher

    def __init__(self):
        super().__init__()
        self.setFixedHeight(GRIP)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Height of the timeline. Use the Up and Down keys")
        self.setToolTip("Drag to make the lanes higher or lower")
        self._from = None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff" if self.hasFocus() or self.underMouse() else "#50575b"))
        painter.drawRoundedRect(QRectF(self.width() / 2 - 22, 2, 44, 4), 2, 2)

    def enterEvent(self, _event) -> None:
        self.update()

    leaveEvent = focusInEvent = focusOutEvent = enterEvent

    def mousePressEvent(self, event) -> None:
        self._from = event.globalPosition().y()

    def mouseMoveEvent(self, event) -> None:
        if self._from is not None:
            now = event.globalPosition().y()
            self.moved.emit(round(self._from - now))
            self._from = now

    def mouseReleaseEvent(self, _event) -> None:
        self._from = None

    def keyPressEvent(self, event) -> None:
        way = {Qt.Key.Key_Up: 16, Qt.Key.Key_Down: -16}.get(event.key())
        if way:
            self.moved.emit(way)
        else:
            event.ignore()


class WhoAndWhen(QFrame):
    """The lanes with their header, which folds them and changes the zoom."""

    height_changed = Signal()

    def __init__(self, is_open: bool, tall: int):
        super().__init__(objectName="time")
        self.is_open, self.tall = is_open, max(HEADER + RULER + LEAST_LANE, tall)
        self.room = 2000  # the most the window can spare
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.grip = _Grip()
        self.grip.moved.connect(self._stretch)
        box.addWidget(self.grip)
        head = QHBoxLayout()
        head.setContentsMargins(6, 0, 10, 3)
        head.setSpacing(6)
        self.fold_button = button("Who and when", "open")
        self.fold_button.setObjectName("flat")
        self.fold_button.clicked.connect(lambda: self.fold(not self.is_open))
        self.text = QLabel(objectName="hint")
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.less = button(picture="minus", tip="See more time (Ctrl and scroll)", name="Timeline: see more time")
        self.more = button(picture="plus", tip="See more detail (Ctrl and scroll)", name="Timeline: see more detail")
        self.fit = button("Fit all", tip="Show the whole video")
        self.lanes = Lanes()
        self.less.clicked.connect(lambda: self.lanes.set_zoom(self.lanes.zoom / 1.6))
        self.more.clicked.connect(lambda: self.lanes.set_zoom(self.lanes.zoom * 1.6))
        self.fit.clicked.connect(lambda: self.lanes.set_zoom(1.0))
        self.lanes.zoomed.connect(self._zoomed)
        head.addWidget(self.fold_button)
        head.addWidget(self.text, 1)
        for one in (self.less, self.more, self.fit):
            head.addWidget(one)
        box.addLayout(head)
        box.addWidget(self.lanes, 1)
        keep_focus(self)
        self._zoomed()
        self.fold(is_open)

    def fold(self, is_open: bool, remember: bool = True) -> None:
        """Folded, only the ruler stays, to move through the video."""
        if remember:
            self.is_open = is_open
        self.shown_open = is_open
        self.grip.setVisible(is_open)
        self.fold_button.setIcon(icon("open" if is_open else "closed"))
        self.fold_button.setToolTip("Hide the lanes" if is_open else "Show a lane for everyone")
        policy = Qt.ScrollBarPolicy.ScrollBarAsNeeded if is_open else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        self.lanes.setVerticalScrollBarPolicy(policy)
        self.lanes.setHorizontalScrollBarPolicy(policy)
        self.set_room(self.room)
        self.height_changed.emit()

    def set_room(self, room: int) -> None:
        self.room = room
        least = HEADER + RULER + LEAST_LANE
        self.setFixedHeight(max(least, min(self.tall, room)) if self.shown_open else HEADER - GRIP + RULER)

    def _stretch(self, by: int) -> None:
        least = HEADER + RULER + LEAST_LANE
        self.tall = max(least, min(self.room, self.height() + by))
        self.set_room(self.room)
        self.height_changed.emit()

    def _zoomed(self) -> None:
        self.less.setEnabled(self.lanes.zoom > 1)
        self.fit.setEnabled(self.lanes.zoom > 1)
        self.more.setEnabled(self.lanes.zoom < self.lanes.most_zoom)

    def show_video(self, duration: float) -> None:
        self.lanes.show_video(duration)
        self._zoomed()
