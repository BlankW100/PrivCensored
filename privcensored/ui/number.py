"""A slider with a field next to it, where the number can be typed."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QWidget

from .widgets import Slider


def read_number(text: str, unit: str) -> float | None:
    text = text.strip().lower().replace(",", ".").replace("\u2212", "-")
    if unit and text.endswith(unit.lower()):
        text = text[: -len(unit)].strip()
    return float(text) if re.fullmatch(r"[+-]?(\d{1,9}(\.\d*)?|\.\d+)", text) else None


class NumberField(QLineEdit):
    """Enter or leaving applies. Too much or too little is limited, and what is
    not a number brings the old one back."""

    typed = Signal(int)
    stepped = Signal(int)  # 1 or -1, or 10 or -10 with Shift

    def __init__(self, low: int, high: int, unit: str):
        super().__init__()
        self.low, self.high, self.unit = low, high, unit
        self.value = low
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setObjectName("number")
        self.setFixedWidth(62)
        self.editingFinished.connect(self.apply)

    def show_value(self, value: int) -> None:
        self.value = value
        self.setText(f"{value}{self.unit}")
        self.setModified(False)

    def apply(self) -> None:
        if not self.isModified():
            return
        number, before = read_number(self.text(), self.unit), self.value
        self.show_value(before if number is None else min(self.high, max(self.low, round(number))))
        if self.value != before:
            self.typed.emit(self.value)

    def keyPressEvent(self, event) -> None:
        key, much = event.key(), event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.apply()
            self.stepped.emit((1 if key == Qt.Key.Key_Up else -1) * (10 if much else 1))
            self.selectAll()
        elif key == Qt.Key.Key_Escape:
            self.show_value(self.value)
            self.clearFocus()
        else:
            super().keyPressEvent(event)
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.selectAll()


class NumberSlider(QWidget):
    valueChanged = Signal(int)
    settled = Signal()  # what follows is a new change, not more of the last one

    def __init__(self, name: str, low: int, high: int, value: int, unit: str = "%", tip: str = "", big: int = 10):
        super().__init__()
        self.slider = Slider(Qt.Orientation.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setPageStep(big)
        self.slider.setAccessibleName(name)
        self.slider.setToolTip(tip)
        self.field = NumberField(low, high, unit)
        self.field.setAccessibleName(f"{name}, {low} to {high}{unit}")
        self.field.setToolTip(f"Type a number from {low} to {high} and press Enter. Up and Down change it")
        self.show_value(value)
        self.slider.valueChanged.connect(self._moved)
        self.slider.sliderPressed.connect(self.settled)
        self.slider.sliderReleased.connect(self.settled)
        self.field.typed.connect(self.settled)
        self.field.typed.connect(self.slider.setValue)
        self.field.stepped.connect(lambda step: self.slider.setValue(
            self.slider.value() + (step if abs(step) == 1 else step // 10 * big)))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(9)
        row.addWidget(self.slider, 1)
        row.addWidget(self.field)

    def _moved(self, value: int) -> None:
        self.field.show_value(value)
        self.valueChanged.emit(value)

    def value(self) -> int:
        return self.slider.value()

    @property
    def held(self) -> bool:
        return self.slider.isSliderDown()

    def setValue(self, value: int) -> None:
        self.slider.setValue(value)

    def show_value(self, value: int) -> None:
        """Show it without telling anyone."""
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.field.show_value(value)
