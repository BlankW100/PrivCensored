"""Dropdowns and sliders that ignore the mouse wheel.

Qt changes their value when the wheel turns over them, so scrolling the page
changed settings by accident. Ignored events go on to the page, which scrolls.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractButton, QComboBox, QSlider, QWidget


def keep_focus(inside: QWidget) -> None:
    """Buttons take the keyboard only with Tab, not when clicked. Otherwise Space
    would press the last clicked button again instead of playing the video."""
    for button in inside.findChildren(QAbstractButton):
        if button.focusPolicy() != Qt.FocusPolicy.NoFocus:
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)


class ComboBox(QComboBox):
    def wheelEvent(self, event) -> None:
        event.ignore()


class Slider(QSlider):
    def wheelEvent(self, event) -> None:
        event.ignore()
