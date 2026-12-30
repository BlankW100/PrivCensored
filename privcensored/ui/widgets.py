"""Dropdowns and sliders that ignore the mouse wheel.

Qt changes their value when the wheel turns over them, so scrolling the page
changed settings by accident. Ignored events go on to the page, which scrolls.
"""
from PySide6.QtWidgets import QComboBox, QSlider


class ComboBox(QComboBox):
    def wheelEvent(self, event) -> None:
        event.ignore()


class Slider(QSlider):
    def wheelEvent(self, event) -> None:
        event.ignore()
