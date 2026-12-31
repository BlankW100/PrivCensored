"""How to search: how much to find, which models, and how much of the PC to use."""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..power import POWER_LEVELS, slots, threads_for
from .look_panel import form_page
from .model import DEFAULT_SENSITIVITY
from .number import NumberSlider
from .options import CHECK_TEXTS, DETECTOR_TEXTS, Options
from .widgets import ComboBox, Segments, button

LEAST, MOST = 20, 80
AMOUNTS = {
    25: ("Less", "finds clear faces, but may miss small or unclear ones."),
    40: ("Normal", "good for most files."),
    65: ("More", "also finds small or unclear faces, but may cover wrong things."),
}


class HowMuch(QWidget):
    """Three buttons for how much to find, and one line that says what it means."""

    chosen = Signal(int)

    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(5)
        box.addWidget(QLabel("How much to find", objectName="heading"))
        self.buttons = Segments({value: name for value, (name, _) in AMOUNTS.items()}, "How much to find")
        self.buttons.chosen.connect(self._clicked)
        self.text = QLabel(objectName="hint")
        self.text.setWordWrap(True)
        box.addWidget(self.buttons)
        box.addWidget(self.text)
        self.show_value(DEFAULT_SENSITIVITY)

    def set_low(self, low: bool) -> None:
        self.text.setMinimumHeight(16 if low else 46)  # if there is room, nothing jumps when the text is longer

    def _clicked(self, value: int) -> None:
        self.show_value(value)
        self.chosen.emit(value)

    def show_value(self, value: int) -> None:
        self.buttons.show_value(value)
        if value in AMOUNTS:
            self.text.setText("{}: {}".format(*AMOUNTS[value]))
        else:
            self.text.setText(f"Own number: {value}. Normal is {DEFAULT_SENSITIVITY}, and a higher number finds more.")


class SearchPage(QWidget):
    """The page of the panel "Search and speed"."""

    power_changed = Signal()
    summary_changed = Signal(str)

    def __init__(self, settings: QSettings, options: Options):
        super().__init__()
        self.settings, self.options = settings, options
        page, form = form_page()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(page)

        self.sensitivity = NumberSlider(
            "How much to find", LEAST, MOST, DEFAULT_SENSITIVITY, "",
            "Higher finds more, but may cover things that are not faces. Counts for this file",
        )
        form.addRow(QLabel("How much to find, exactly"))
        form.addRow(self.sensitivity)
        self.detector = self._models(form, "Faces", DETECTOR_TEXTS, options.set_detector)
        self.check = self._models(form, "18+ parts", CHECK_TEXTS, options.set_check)
        self.again = button("Search this file again",
                            tip="With the models chosen above. Your choices are kept where they still fit")
        form.addRow(self.again)

        saved = str(settings.value("power", ""))
        self.power = Segments({name: name for name in POWER_LEVELS}, "Power")
        self.power.setToolTip(
            "How much of the processor the search may use. More is faster, but warmer and\n"
            "louder, and other programs get slower. You can change it during a search"
        )
        self.power.show_value(saved if saved in POWER_LEVELS else "Medium")
        self.power.chosen.connect(self._power_chosen)
        self.power_text = self._hint()
        form.addRow(QLabel("Power"))
        form.addRow(self.power)
        form.addRow(self.power_text)
        slots.set_limit(threads_for(self.power.value))
        options.changed.connect(self.refresh)
        self.refresh()

    @staticmethod
    def _hint() -> QLabel:
        label = QLabel(objectName="hint")
        label.setWordWrap(True)
        return label

    def _models(self, form, label: str, texts: dict, choose) -> tuple[ComboBox, QLabel, dict]:
        box, hint = ComboBox(), self._hint()
        box.setAccessibleName(f"Model for {label}")
        for name in texts:
            box.addItem(name)
        box.activated.connect(lambda _: choose(box.currentText()))
        form.addRow(label, box)
        form.addRow(hint)
        return box, hint, texts

    def _power_chosen(self, level: str) -> None:
        self.settings.setValue("power", level)
        slots.set_limit(threads_for(level))
        self.refresh()
        self.power_changed.emit()

    @property
    def summary(self) -> str:
        return f"{self.power.value} power, {slots.limit} of {os.cpu_count() or slots.limit} threads"

    def refresh(self) -> None:
        for (box, hint, texts), name in ((self.detector, self.options.detector), (self.check, self.options.check)):
            box.setCurrentText(name)
            hint.setText(texts[name][1])
        self.power_text.setText(
            f"Up to {slots.limit} of {os.cpu_count() or slots.limit} threads. More is faster, but other programs "
            "may slow down."
        )
        self.summary_changed.emit(self.summary)
