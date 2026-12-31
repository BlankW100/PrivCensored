"""The files along the bottom, with a small picture of each.

The small pictures are made in the background and kept only in memory. They show
the covers as the export will draw them. While something is still searched, the
picture is so coarse that nobody can be recognised, because the app does not
know yet what to cover.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QListView, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from ..detector import Face
from ..effects import Layer, apply_layers
from ..media import VideoReader, is_image, load_image, shrink
from ..report import note
from .icons import paint_icon
from .model import clock
from .photo_workers import PhotoLoader, _QueueWorker
from .theme import AMBER, CHECK, MUTED, TEAL, TEXT_COLOR

FILE = Qt.ItemDataRole.UserRole
CELL = QSize(142, 92)
SIDE = 320  # of the pictures kept to draw the covers on
COARSE = 9  # squares across a picture that is not searched yet


@dataclass
class FileInfo:
    """What the strip shows of one file."""

    path: Path
    state: str = "wait"  # "wait", "ready", "bare" (something stays visible), "check" or "failed"
    percent: int | None = None  # while a video is searched
    words: str = ""  # the same for the tooltip and for screen readers
    length: float | None = None
    picture: QPixmap | None = None


@dataclass(frozen=True)
class PictureTask:
    path: Path
    layers: tuple[Layer, ...] = field(compare=False)
    faces: tuple[Face, ...] | object = field(compare=False)  # or Analysis.faces_at
    known: bool  # was it searched for everything?
    number: int  # goes up with every change


class StripPainter(_QueueWorker):
    """Makes the small pictures."""

    made = Signal(object, int, object, object)  # path, number, BGR picture or None, seconds or None

    def __init__(self, loader: PhotoLoader):
        super().__init__()
        self._loader = loader
        self._bare: dict[Path, tuple] = {}  # small picture, scale, time, length

    def forget(self, path: Path) -> None:
        self._bare.pop(path, None)

    def _open(self, path: Path) -> tuple:
        if path not in self._bare:
            if is_image(path):
                picture = self._loader.get(path)
                pixels, time, length = picture.pixels if picture else load_image(path)[0], 0.0, None
            else:
                reader = VideoReader(path)
                try:
                    length = reader.duration
                    pixels = reader.frame_at(min(2.0, length / 3))  # the very first one is often black
                    time = reader.position
                finally:
                    reader.close()
            small = shrink(pixels, [], SIDE)[0]
            self._bare[path] = small, small.shape[1] / pixels.shape[1], time, length
        return self._bare[path]

    def work(self, task: PictureTask) -> None:
        try:
            small, scale, time, length = self._open(task.path)
            if task.known:
                faces = task.faces(time) if callable(task.faces) else task.faces
                picture = apply_layers(small, [face.scaled(scale) for face in faces], list(task.layers), time)
            else:
                picture = coarse(small)
            self.made.emit(task.path, task.number, picture, length)
        except Exception as error:
            note(f"small picture not made: {type(error).__name__}")
            bare = self._bare.get(task.path)
            self.made.emit(task.path, task.number, coarse(bare[0]) if bare else None, bare[3] if bare else None)


def coarse(picture: np.ndarray) -> np.ndarray:
    """Only a few soft spots of colour, so no face can be recognised."""
    h, w = picture.shape[:2]
    scale = COARSE / max(h, w)
    tiny = cv2.resize(picture, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)


class _Cell(QStyledItemDelegate):
    def sizeHint(self, _option, _index) -> QSize:
        return CELL

    def paint(self, painter: QPainter, option, index) -> None:
        info: FileInfo = index.data(FILE)
        box = QRectF(option.rect).adjusted(1, 1, -9, -1)
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        shape = QPainterPath()
        shape.addRoundedRect(box, 8, 8)
        painter.setClipPath(shape)
        painter.fillRect(box, QColor("#23272a"))
        view = box.adjusted(0, 0, 0, -24)
        if info.picture and not info.picture.isNull():
            size = info.picture.size()
            scale = max(view.width() / size.width(), view.height() / size.height())
            part = QRectF(0, 0, view.width() / scale, view.height() / scale)
            part.moveCenter(QRectF(info.picture.rect()).center())
            painter.drawPixmap(view, info.picture, part)
        font = option.widget.font()
        font.setPixelSize(12)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        if info.length is not None:
            text = clock(info.length)
            tag = QRectF(view.x() + 6, view.y() + 5, metrics.horizontalAdvance(text) + 26, 18)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(16, 17, 18, 216))
            painter.drawRoundedRect(tag, 4, 4)
            paint_icon(painter, "play", QRectF(tag.x() + 5, tag.y() + 3.5, 11, 11), TEXT_COLOR)
            painter.setPen(QColor(TEXT_COLOR))
            painter.drawText(tag.adjusted(20, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, text)
        foot = QRectF(box.x() + 8, view.bottom(), box.width() - 15, 24)
        if info.state == "wait":
            text = "..." if info.percent is None else f"{info.percent}%"
            painter.setPen(QColor(MUTED))
            painter.drawText(foot, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, text)
            used = metrics.horizontalAdvance(text) + 6
            if info.percent is not None:
                painter.fillRect(QRectF(view.x(), view.bottom() - 3, view.width() * info.percent / 100, 3),
                                 QColor(TEAL))
        else:
            picture, color = {"ready": ("ok", TEAL), "bare": ("eye", AMBER), "check": ("ask", CHECK), "failed": ("warn", CHECK)}[info.state]
            paint_icon(painter, picture, QRectF(foot.right() - 14, foot.center().y() - 7, 14, 14), color)
            used = 20
        painter.setPen(QColor(TEXT_COLOR))
        room = foot.adjusted(0, 0, -used, 0)
        painter.drawText(room, Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(info.path.name, Qt.TextElideMode.ElideMiddle, int(room.width())))
        painter.setClipping(False)
        chosen = option.state & QStyle.StateFlag.State_Selected
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffffff" if chosen else "#5b6469"), 2))
            painter.drawRoundedRect(box.adjusted(1, 1, -1, -1), 7, 7)
        if chosen and option.state & QStyle.StateFlag.State_HasFocus and option.widget.by_keyboard:
            painter.setPen(QPen(QColor(TEAL), 2))
            painter.drawRoundedRect(box.adjusted(3.5, 3.5, -3.5, -3.5), 5, 5)
        painter.restore()


class FileStrip(QListWidget):
    remove_wanted = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("files")
        self.setAccessibleName("Files")
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setItemDelegate(_Cell(self))
        self.setFixedHeight(CELL.height() + 10)
        self.by_keyboard = False

    def info(self, row: int) -> FileInfo:
        return self.item(row).data(FILE)

    def add(self, path: Path) -> None:
        item = QListWidgetItem()
        item.setData(FILE, FileInfo(path))
        self.addItem(item)

    def show_state(self, row: int, state: str, percent: int | None, words: str) -> None:
        self._change(row, state=state, percent=percent, words=words)

    def show_picture(self, row: int, picture: np.ndarray | None, length: float | None) -> None:
        pixmap = None
        if picture is not None:
            picture = np.ascontiguousarray(picture)
            h, w = picture.shape[:2]
            pixmap = QPixmap.fromImage(QImage(picture.data, w, h, picture.strides[0], QImage.Format.Format_BGR888))
        self._change(row, picture=pixmap, length=length)

    def _change(self, row: int, **changes) -> None:
        item, info = self.item(row), self.info(row)
        new = replace(info, **changes)
        item.setData(FILE, new)
        if new.words != info.words:
            item.setToolTip(f"{new.path}\n{new.words}")
            item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{new.path.name}, {new.words}")

    # --- mouse and keys ---

    def mousePressEvent(self, event) -> None:
        self.by_keyboard = False
        if event.button() == Qt.MouseButton.LeftButton and self.itemAt(event.position().toPoint()):
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if not event.buttons():  # else dragging would open one file after another
            super().mouseMoveEvent(event)

    def focusInEvent(self, event) -> None:
        self.by_keyboard = event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(event)

    def keyPressEvent(self, event) -> None:
        """After a click the arrows still move through the video. Reached with Tab, they choose a file."""
        key = event.key()
        if key == Qt.Key.Key_Delete:
            self.remove_wanted.emit()
        elif self.by_keyboard and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            super().keyPressEvent(event)
        else:
            event.ignore()

    def wheelEvent(self, event) -> None:
        bar, turn = self.horizontalScrollBar(), event.angleDelta()
        bar.setValue(bar.value() - (turn.x() or turn.y()))
        event.accept()
