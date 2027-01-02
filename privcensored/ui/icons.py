"""Small line pictures for buttons, drawn from code so nothing has to be loaded."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

TEXT, MUTE, DARK = "#e6e8e9", "#6f777b", "#17191b"

# On a field of 16 x 16. {c} becomes the colour.
SHAPES = {
    "eye": '<path d="M1 8c3-5 11-5 14 0-3 5-11 5-14 0z"/><circle cx="8" cy="8" r="2"/>',
    "hide": '<path d="M1 8c3-5 11-5 14 0-3 5-11 5-14 0z"/><path d="M2.5 14 13.5 2"/>',
    "half": '<circle cx="8" cy="8" r="6"/><path d="M8 2v12M8 5h4.6M8 8h6M8 11h4.6"/>',
    "play": '<path d="M4.5 2.5v11l8.5-5.5z" fill="{c}"/>',
    "pause": '<path d="M5 3v10M11 3v10" stroke-width="3"/>',
    "frame_back": '<path d="M11.5 3.5v9L5.5 8zM3.5 3.5v9"/>',
    "frame_next": '<path d="M4.5 3.5v9L10.5 8zM12.5 3.5v9"/>',
    "skip_back": '<path d="M8 3.5v9L2.5 8zM14 3.5v9L8.5 8z"/>',
    "skip_next": '<path d="M8 3.5v9L13.5 8zM2 3.5v9L7.5 8z"/>',
    "undo": '<path d="M5.5 2.5 2.5 5.5l3 3M2.5 5.5H9a4 4 0 0 1 0 8H5"/>',
    "redo": '<path d="m10.5 2.5 3 3-3 3M13.5 5.5H7a4 4 0 0 0 0 8h4"/>',
    "reset": '<path d="M13 8a5 5 0 1 1-1.6-3.7M13 2v3h-3"/>',
    "ask": '<path d="M5.5 6a2.5 2.5 0 1 1 3.7 2.2C8.4 8.7 8 9 8 10M8 12.6v.1" stroke-width="2"/>',
    "join": '<path d="M6.5 9.5 9.5 6.5M7.5 4.5 9 3a2.8 2.8 0 0 1 4 4l-1.5 1.5M8.5 11.5 7 13a2.8 2.8 0 0 1-4-4l1.5-1.5"/>',
    "own": '<path d="M3 13c0-2.5 1-3.5 2.5-3.5S8 10.7 7 12s-2.5 1-4 1zM7 9l5.5-6.5 1 1L8.5 10.2"/>',
    "cross": '<path d="m4 4 8 8M12 4l-8 8"/>',
    "record": '<circle cx="8" cy="8" r="4.5" fill="{c}"/>',
    "camera": '<rect x="1.5" y="4" width="9" height="8" rx="1.5"/><path d="m10.5 7 4-2.5v7l-4-2.5z"/>',
    "plus": '<path d="M8 3v10M3 8h10"/>',
    "minus": '<path d="M3 8h10"/>',
    "full": '<path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/>',
    "draw": '<path d="M2.5 5V2.5H5M8 2.5h2M13.5 2.5V6M2.5 8v2M2.5 13.5H6M11 8.5v5M8.5 11h5"/>',
    "closed": '<path d="m6 3.5 4.5 4.5L6 12.5"/>',
    "open": '<path d="M3.5 6 8 10.5 12.5 6"/>',
    "ok": '<path d="m3 8.5 3.5 3.5L13 4.5"/>',
    "warn": '<path d="M8 2 14.5 13.5H1.5zM8 6.5v3.2M8 11.6v.1"/>',
    "keys": '<rect x="1.5" y="4" width="13" height="8.5" rx="1.5"/>'
            '<path d="M4 6.7h.1M6.7 6.7h.1M9.4 6.7h.1M12 6.7h.1M5 10h6"/>',
    "options": '<path d="M2 4.5h6M12 4.5h2M2 11.5h2M8 11.5h6"/><circle cx="10" cy="4.5" r="2"/>'
               '<circle cx="6" cy="11.5" r="2"/>',
    "mosaic": '<path d="M2 2h4v4H2zM10 2h4v4h-4zM6 6h4v4H6zM2 10h4v4H2zM10 10h4v4h-4z" fill="{c}" stroke="none"/>',
    "cover": '<circle cx="8" cy="8" r="6.2"/><path d="M0 5.5h16v4.5H0z" fill="{c}" stroke="none"/>',
    "glitch": '<path d="M2 3h8M6 5.5h9M1 8h11M5 10.5h10M2 13h7"/>',
    "emoji": '<circle cx="8" cy="8" r="6.2"/><path d="M5.8 6.2v.2M10.2 6.2v.2M5.3 9.7c1.3 1.8 4 1.8 5.4 0"/>',
    "image": '<rect x="1.8" y="2.8" width="12.4" height="10.4" rx="1.3"/>'
             '<path d="m2 11.5 4-4 3 3 2.2-2.2 3 3"/>',
    "blur": '<circle cx="8" cy="8" r="6.2" opacity=".35"/><circle cx="8" cy="8" r="4" opacity=".65"/>'
            '<circle cx="8" cy="8" r="1.6" fill="{c}"/>',
}


@lru_cache(maxsize=None)
def _renderer(name: str, color: str) -> QSvgRenderer:
    shape = SHAPES[name].replace("{c}", color)
    return QSvgRenderer(QByteArray((
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><g fill="none" stroke="{color}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{shape}</g></svg>'
    ).encode()))


def paint_icon(painter: QPainter, name: str, box: QRectF, color: str = TEXT) -> None:
    _renderer(name, color).render(painter, box)


def _pixmap(name: str, color: str, side: int) -> QPixmap:
    picture = QPixmap(side, side)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint_icon(painter, name, QRectF(0, 0, side, side), color)
    painter.end()
    return picture


@lru_cache(maxsize=None)
def icon(name: str, color: str = TEXT, checked: str = "") -> QIcon:
    """`checked` is the colour while a button is switched on."""
    result = QIcon()
    for side in (16, 24, 32, 48):  # sharp also on scaled screens
        for state, ink in ((QIcon.State.Off, color), (QIcon.State.On, checked or color)):
            result.addPixmap(_pixmap(name, ink, side), QIcon.Mode.Normal, state)
            result.addPixmap(_pixmap(name, MUTE, side), QIcon.Mode.Disabled, state)
    return result
