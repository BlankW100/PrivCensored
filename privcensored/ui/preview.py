"""Preview area: shows the picture and lets the user adjust covers by hand."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..detector import Face, Nudge
from ..effects import Area

ACCENT, OFF = QColor("#4cc2b2"), QColor("#f2b85c")
MAX_ZOOM = 10.0
GRIP = 5  # half the size of a handle, in screen pixels
# Handle positions on a cover, in halves of its size.
GRIPS = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]


@dataclass
class Cover:
    """One drawn cover: whose it is and where."""

    person: int
    region: str
    area: Area
    nudge: Nudge


@dataclass
class _Drag:
    cover: Cover
    grip: tuple[int, int] | str  # a handle, "move" or "turn"
    start: QPointF  # in the picture
    moved: bool = False


def _local(area: Area, point: QPointF, angle: float | None = None) -> tuple[float, float]:
    """A point seen from the middle of the cover, along its own direction."""
    angle = area.angle if angle is None else angle
    dx, dy = point.x() - area.cx, point.y() - area.cy
    cos, sin = np.cos(angle), np.sin(angle)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def _global(area: Area, x: float, y: float) -> QPointF:
    cos, sin = np.cos(area.angle), np.sin(area.angle)
    return QPointF(area.cx + x * cos - y * sin, area.cy + x * sin + y * cos)


class Preview(QWidget):
    selected_changed = Signal(int)  # person, or -1
    toggled = Signal(int)
    drag_started = Signal()
    nudged = Signal(int, str, object)  # person, region, Nudge
    box_drawn = Signal(float, float, float, float)
    fullscreen_wanted = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 260)
        self.setMouseTracking(True)
        self.image: QImage | None = None
        self.faces: list[Face] = []
        self.covers: list[Cover] = []
        self.editable = False
        self.drawing = False
        self.selected = -1
        self.message = "Drop photos, videos or a folder here"
        self._start: QPointF | None = None
        self._end: QPointF | None = None
        self._drag: _Drag | None = None
        self._hover = -1
        self.zoom = 1.0  # 1 fits the whole picture
        self._middle = (0.5, 0.5)  # what is in the middle when zoomed in, as parts of the picture
        self._pan: QPointF | None = None  # last mouse position while moving the picture

    def set_frame(self, frame: np.ndarray | None, faces: list[Face], covers: list[Cover], editable: bool) -> None:
        if frame is None:
            self.image = None
        else:
            frame = np.ascontiguousarray(frame)
            h, w = frame.shape[:2]
            self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.faces, self.covers, self.editable = faces, covers, editable
        if not editable:
            self._drag = self._start = None
        self.update()

    def fit(self) -> None:
        """Show the whole picture again."""
        self.zoom, self._middle, self._pan = 1.0, (0.5, 0.5), None
        self.update()

    def select(self, person: int) -> None:
        self.selected = person
        self.update()

    # --- positions ---

    def _view(self) -> tuple[QRectF, float]:
        size = self.image.size()
        scale = min(self.width() / size.width(), self.height() / size.height(), 4.0) * self.zoom
        w, h = size.width() * scale, size.height() * scale

        def start(room: float, length: float, middle: float) -> float:
            if length <= room:
                return (room - length) / 2
            return min(0.0, max(room - length, room / 2 - middle * length))  # no gaps at the edges

        x, y = start(self.width(), w, self._middle[0]), start(self.height(), h, self._middle[1])
        return QRectF(x, y, w, h), scale

    def _place(self, spot: QPointF, pos: QPointF) -> None:
        """Move the picture so that `spot` in it is at `pos` on the screen."""
        _, scale = self._view()
        size = self.image.size()
        self._middle = (
            (spot.x() + (self.width() / 2 - pos.x()) / scale) / size.width(),
            (spot.y() + (self.height() / 2 - pos.y()) / scale) / size.height(),
        )
        rect, _ = self._view()  # remember where it stopped at an edge
        self._middle = (
            (self.width() / 2 - rect.x()) / rect.width(), (self.height() / 2 - rect.y()) / rect.height()
        )
        self.update()

    def wheelEvent(self, event):
        if self.image is None or self._drag or self._start or not event.angleDelta().y():
            return
        pos = event.position()
        spot = self._to_image(pos)
        self.zoom = float(np.clip(self.zoom * 1.0015 ** event.angleDelta().y(), 1.0, MAX_ZOOM))
        if self.zoom < 1.03:
            self.zoom = 1.0
        self._place(spot, pos)
        event.accept()

    def _to_image(self, pos: QPointF, clamp: bool = False) -> QPointF:
        rect, scale = self._view()
        x, y = (pos.x() - rect.x()) / scale, (pos.y() - rect.y()) / scale
        if clamp:
            x, y = min(max(x, 0), self.image.width()), min(max(y, 0), self.image.height())
        return QPointF(x, y)

    def _to_screen(self, point: QPointF) -> QPointF:
        rect, scale = self._view()
        return QPointF(rect.x() + point.x() * scale, rect.y() + point.y() * scale)

    def _turn_grip(self, area: Area) -> QPointF:
        _, scale = self._view()
        return _global(area, 0, -area.h / 2 - 22 / scale)

    def _grips(self, area: Area) -> list[tuple[int, int]]:
        """Corners always, and sides only where there is room for them."""
        _, scale = self._view()
        wide, tall = area.w * scale > 44, area.h * scale > 34
        return [(x, y) for x, y in GRIPS if (x and y) or (wide if y else tall)]

    def _hit(self, pos: QPointF) -> tuple[Cover | None, tuple[int, int] | str, int]:
        """What is under the mouse: (cover, part of it, person)."""
        spot = self._to_image(pos)
        near = GRIP + 4

        def close(point):
            screen = self._to_screen(point)
            return abs(screen.x() - pos.x()) <= near and abs(screen.y() - pos.y()) <= near

        mine = [c for c in self.covers if c.person == self.selected]
        for cover in reversed(mine):
            a = cover.area
            if close(self._turn_grip(a)):
                return cover, "turn", cover.person
            x, y = _local(a, spot)
            if abs(x) <= a.w / 4 and abs(y) <= a.h / 4:  # the middle always moves it
                return cover, "move", cover.person
            for gx, gy in self._grips(a):
                if close(_global(a, gx * a.w / 2, gy * a.h / 2)):
                    return cover, (gx, gy), cover.person
        inside = []
        for order, cover in enumerate(self.covers):
            x, y = _local(cover.area, spot)
            if abs(x) <= cover.area.w / 2 and abs(y) <= cover.area.h / 2:
                inside.append((cover.person != self.selected, cover.area.w * cover.area.h, -order, cover))
        if inside:
            cover = min(inside, key=lambda item: item[:3])[3]
            return cover, "move", cover.person
        faces = [f for f in self.faces if f.contains(spot.x(), spot.y())]
        face = min(faces, key=lambda f: f.w * f.h, default=None)
        return None, "", face.person if face else -1

    # --- painting ---

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#131517"))
        if self.image is None:
            painter.setPen(QColor("#a3abb2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        rect, _ = self._view()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.zoom > 1:
            painter.setPen(QColor("#ffffff"))
            label = QRectF(10, 10, 64, 24)
            painter.fillRect(label, QColor(0, 0, 0, 150))
            painter.drawText(label, Qt.AlignmentFlag.AlignCenter, f"{self.zoom * 100:.0f}%")
        painter.setClipRect(rect.adjusted(-30, -30, 30, 30))
        for face in self.faces:
            if face.person == self.selected:
                self._outline(painter, face, 3)
            elif self.editable and (face.person == self._hover or not face.enabled):
                self._outline(painter, face, 1.5)
        if self.editable and not self.drawing:
            for cover in self.covers:
                if cover.person == self.selected:
                    self._paint_grips(painter, cover.area)
        if self._start and self._end:
            painter.setPen(QPen(ACCENT, 2))
            painter.drawRect(QRectF(self._to_screen(self._start), self._to_screen(self._end)).normalized())

    def _outline(self, painter: QPainter, face: Face, width: float) -> None:
        box = QRectF(
            self._to_screen(QPointF(face.x, face.y)), self._to_screen(QPointF(face.x + face.w, face.y + face.h))
        )
        style = Qt.PenStyle.SolidLine if face.enabled else Qt.PenStyle.DashLine
        if width > 2:  # a dark edge keeps it visible on bright pictures
            painter.setPen(QPen(QColor(0, 0, 0, 160), width + 3))
            painter.drawRect(box)
        painter.setPen(QPen(ACCENT if face.enabled else OFF, width, style))
        painter.drawRect(box)

    def _paint_grips(self, painter: QPainter, area: Area) -> None:
        corners = [self._to_screen(_global(area, x * area.w / 2, y * area.h / 2)) for x, y in GRIPS]
        top, turn = corners[1], self._to_screen(self._turn_grip(area))
        painter.setPen(QPen(QColor("#ffffff"), 1.5, Qt.PenStyle.DashLine))
        painter.drawPolygon(QPolygonF([corners[0], corners[2], corners[4], corners[6]]))
        painter.setPen(QPen(QColor("#ffffff"), 1.5))
        painter.drawLine(top, turn)
        painter.setPen(QPen(QColor("#0f2f2b"), 1))
        painter.setBrush(QColor("#ffffff"))
        shown = self._grips(area)
        for corner in (c for c, grip in zip(corners, GRIPS) if grip in shown):
            painter.drawRect(QRectF(corner.x() - GRIP, corner.y() - GRIP, GRIP * 2, GRIP * 2))
        painter.setBrush(ACCENT)
        painter.drawEllipse(turn, GRIP + 1, GRIP + 1)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    # --- mouse ---

    def mousePressEvent(self, event):
        if self.image is None:
            return
        left = event.button() == Qt.MouseButton.LeftButton
        if self.zoom > 1 and (event.button() == Qt.MouseButton.MiddleButton or (left and not self.editable)):
            self._pan = event.position()
        if not self.editable or not left:
            return
        if self.drawing:
            self._start = self._end = self._to_image(event.position(), clamp=True)
            return
        cover, grip, person = self._hit(event.position())
        if person != self.selected:
            self.select(person)
            self.selected_changed.emit(person)
        if cover:
            self._drag = _Drag(cover, grip, self._to_image(event.position()))
        elif self.zoom > 1:
            self._pan = event.position()

    def mouseDoubleClickEvent(self, event):
        if self.image is not None and self.editable and not self.drawing:
            person = self._hit(event.position())[2]
            if person >= 0:
                self._drag = None
                self.toggled.emit(person)
                return
        if self.image is not None and not self.drawing:
            self._drag = None
            self.fullscreen_wanted.emit()

    def mouseMoveEvent(self, event):
        if self.image is None:
            return
        if self._pan:
            before, self._pan = self._pan, event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._place(self._to_image(before), self._pan)
            return
        if not self.editable:
            return
        if self._start:
            self._end = self._to_image(event.position(), clamp=True)
            self.update()
        elif self._drag:
            self._dragged(self._to_image(event.position()), event.modifiers())
        elif self.drawing:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            cover, grip, person = self._hit(event.position())
            self.setCursor(self._cursor(cover, grip, person))
            if person != self._hover:
                self._hover = person
                self.update()

    @staticmethod
    def _cursor(cover, grip, person) -> Qt.CursorShape:
        if grip == "turn":
            return Qt.CursorShape.CrossCursor
        if grip == "move":
            return Qt.CursorShape.SizeAllCursor
        if cover:
            return Qt.CursorShape.SizeHorCursor if grip[1] == 0 else (
                Qt.CursorShape.SizeVerCursor if grip[0] == 0 else Qt.CursorShape.SizeFDiagCursor
            )
        return Qt.CursorShape.PointingHandCursor if person >= 0 else Qt.CursorShape.ArrowCursor

    def _dragged(self, spot: QPointF, modifiers) -> None:
        drag, (_, scale) = self._drag, self._view()
        far = np.hypot(spot.x() - drag.start.x(), spot.y() - drag.start.y()) * scale
        if not drag.moved:
            if far < 4:  # a click, not a drag
                return
            drag.moved = True
            self.drag_started.emit()
        area, old = drag.cover.area, drag.cover.nudge
        if drag.grip == "move":
            x0, y0 = _local(area, drag.start, area.tilt)
            x1, y1 = _local(area, spot, area.tilt)
            new = old._replace(dx=old.dx + (x1 - x0) / area.unit, dy=old.dy + (y1 - y0) / area.unit)
        elif drag.grip == "turn":
            angle = float(np.arctan2(spot.y() - area.cy, spot.x() - area.cx)) + np.pi / 2
            change = (angle - area.angle + np.pi) % (2 * np.pi) - np.pi
            new = old._replace(turn=old.turn + change)
        else:
            x, y = _local(area, spot)
            sx = max(abs(x) * 2, 8) / area.w if drag.grip[0] else 1.0
            sy = max(abs(y) * 2, 8) / area.h if drag.grip[1] else 1.0
            new = old._replace(sx=float(np.clip(old.sx * sx, 0.1, 10)), sy=float(np.clip(old.sy * sy, 0.1, 10)))
        self.nudged.emit(drag.cover.person, drag.cover.region, new)

    def leaveEvent(self, _event):
        self._hover = -1
        self.update()

    def mouseReleaseEvent(self, _event):
        self._drag = None
        if self._pan:
            self._pan = None
            self.unsetCursor()
        if not self._start:
            return
        box = QRectF(self._start, self._end).normalized()
        self._start = self._end = None
        if box.width() >= 8 and box.height() >= 8:
            self.box_drawn.emit(box.x(), box.y(), box.width(), box.height())
        self.update()
