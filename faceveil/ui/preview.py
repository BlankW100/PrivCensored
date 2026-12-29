"""Preview area: shows the picture, toggles faces, draws extra boxes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..detector import Face


class Preview(QWidget):
    face_clicked = Signal(int)
    box_drawn = Signal(float, float, float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self.image: QImage | None = None
        self.faces: list[Face] = []
        self.editable = False
        self.drawing = False
        self.message = "Drop photos, videos or a folder here"
        self._start: QPointF | None = None
        self._end: QPointF | None = None
        self._hover = -1

    def set_frame(self, frame: np.ndarray | None, faces: list[Face], editable: bool) -> None:
        if frame is None:
            self.image = None
        else:
            h, w = frame.shape[:2]
            self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.faces, self.editable = faces, editable
        self.update()

    def _view(self) -> tuple[QRectF, float]:
        size = self.image.size()
        scale = min(self.width() / size.width(), self.height() / size.height(), 4.0)
        w, h = size.width() * scale, size.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), scale

    def _to_image(self, pos: QPointF) -> QPointF:
        rect, scale = self._view()
        x = min(max((pos.x() - rect.x()) / scale, 0), self.image.width())
        y = min(max((pos.y() - rect.y()) / scale, 0), self.image.height())
        return QPointF(x, y)

    def _face_at(self, pos: QPointF) -> int:
        spot = self._to_image(pos)
        hits = [i for i, f in enumerate(self.faces) if f.contains(spot.x(), spot.y())]
        return min(hits, key=lambda i: self.faces[i].w * self.faces[i].h, default=-1)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#131517"))
        if self.image is None:
            painter.setPen(QColor("#a3abb2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        rect, scale = self._view()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.editable:
            for i, face in enumerate(self.faces):
                if face.enabled and i != self._hover:
                    continue
                color = QColor("#4cc2b2" if face.enabled else "#f2b85c")
                pen = QPen(color, 2)
                if not face.enabled:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(
                    QRectF(rect.x() + face.x * scale, rect.y() + face.y * scale, face.w * scale, face.h * scale)
                )
        if self._start and self._end:
            painter.setPen(QPen(QColor("#4cc2b2"), 2))
            a, b = self._start, self._end
            painter.drawRect(
                QRectF(
                    QPointF(rect.x() + a.x() * scale, rect.y() + a.y() * scale),
                    QPointF(rect.x() + b.x() * scale, rect.y() + b.y() * scale),
                ).normalized()
            )

    def mousePressEvent(self, event):
        if self.image is None or not self.editable or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.drawing:
            self._start = self._end = self._to_image(event.position())
        else:
            index = self._face_at(event.position())
            if index >= 0:
                self.face_clicked.emit(index)

    def mouseMoveEvent(self, event):
        if self.image is None or not self.editable:
            return
        if self._start:
            self._end = self._to_image(event.position())
            self.update()
            return
        hover = -1 if self.drawing else self._face_at(event.position())
        if self.drawing:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor if hover >= 0 else Qt.CursorShape.ArrowCursor)
        if hover != self._hover:
            self._hover = hover
            self.update()

    def leaveEvent(self, _event):
        self._hover = -1
        self.update()

    def mouseReleaseEvent(self, _event):
        if not self._start:
            return
        box = QRectF(self._start, self._end).normalized()
        self._start = self._end = None
        if box.width() >= 8 and box.height() >= 8:
            self.box_drawn.emit(box.x(), box.y(), box.width(), box.height())
        self.update()
