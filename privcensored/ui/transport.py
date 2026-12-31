"""The bar under the picture: moving through a video, undo, before/after and zoom."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QWidget

from .icons import icon
from .model import clock, read_clock
from .widgets import ComboBox, button, keep_focus

SPEEDS = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}


class TimeField(QLineEdit):
    """Shows the time, and takes a typed one such as 0:14.2"""

    typed = Signal(float)

    def __init__(self):
        super().__init__("0:00.0", objectName="clock")
        self.time = 0.0
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedWidth(74)
        self.setAccessibleName("Time. Type a time such as 0:14.2 and press Enter")
        self.setToolTip("Click and type a time such as 0:14.2")
        self.editingFinished.connect(self._apply)

    def show_time(self, time: float) -> None:
        self.time = time
        if not (self.hasFocus() and self.isModified()):  # not while someone types
            self.setText(clock(time, True))

    def _apply(self) -> None:
        if self.isModified():
            time = read_clock(self.text())
            self.setText(clock(self.time, True))
            self.setModified(False)
            if time is not None:
                self.typed.emit(time)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.setText(clock(self.time, True))
            self.setModified(False)
            self.clearFocus()
        else:
            super().keyPressEvent(event)
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.clearFocus()  # so that Space plays from here


class Transport(QFrame):
    def __init__(self):
        super().__init__(objectName="transport")
        self.video = QWidget()
        row = QHBoxLayout(self.video)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.skip_back = button(picture="skip_back", tip="5 seconds back (Left)", name="5 seconds back")
        self.frame_back = button(picture="frame_back", tip="One frame back (,)", name="One frame back")
        self.play = button("Play", "play", "Play or pause (Space). Without sound, the export keeps it")
        self.play.setFixedWidth(86)
        self.frame_next = button(picture="frame_next", tip="One frame forward (.)", name="One frame forward")
        self.skip_next = button(picture="skip_next", tip="5 seconds forward (Right)", name="5 seconds forward")
        self.clock = TimeField()
        self.length = QLabel(objectName="hint")
        self.speed = ComboBox()
        self.speed.setFixedWidth(66)
        self.speed.setAccessibleName("Playback speed")
        self.speed.setToolTip("Playback speed for the preview. Exports are not changed")
        for name, value in SPEEDS.items():
            self.speed.addItem(name, value)
        self.speed.setCurrentText("1x")
        for one in (self.skip_back, self.frame_back, self.play, self.frame_next, self.skip_next, self.clock,
                    self.length, self.speed):
            row.addWidget(one)

        self.undo = button(picture="undo", tip="Take back the last change (Ctrl+Z)", name="Undo")
        self.redo = button(picture="redo", tip="Do it again (Ctrl+Shift+Z)", name="Redo")
        self.reset = button("Reset cover", "reset", "Put the chosen cover back where it was found")
        self.before = button("Before", "eye", "Show the picture without covers (B)", checkable=True)
        self.smaller = button(picture="minus", tip="Smaller (-)", name="Zoom out")
        self.fit = button("Fit", tip="Show the whole picture (0)")
        self.fit.setObjectName("flat")
        self.fit.setFixedWidth(56)
        self.larger = button(picture="plus", tip="Larger (+). Or scroll over the picture", name="Zoom in")
        self.full = button("Full screen", "full", "Only the picture (F). Esc goes back")

        bar = QHBoxLayout(self)
        bar.setContentsMargins(8, 7, 8, 7)
        bar.setSpacing(6)
        bar.addStretch(1)
        bar.addWidget(self.video)
        bar.addSpacing(8)
        for one in (self.undo, self.redo, self.reset, self.before):
            bar.addWidget(one)
        bar.addSpacing(8)
        for one in (self.smaller, self.fit, self.larger, self.full):
            bar.addWidget(one)
        bar.addStretch(1)
        self.words = {self.before: "Before", self.full: "Full screen", self.reset: "Reset cover"}
        self.setMinimumWidth(100)
        self.reset.hide()
        keep_focus(self)

    def show_video(self, on: bool) -> None:
        self.video.setVisible(on)
        self._make_room()

    def show_length(self, seconds: float) -> None:
        self.length.setText(f"/ {clock(seconds, True)}")

    def show_reset(self, on: bool) -> None:
        if on != self.reset.isVisibleTo(self):
            self.reset.setVisible(on)
            self._make_room()

    def show_playing(self, on: bool) -> None:
        self.play.setText("Pause" if on else "Play")
        self.play.setIcon(icon("pause" if on else "play"))
        self.play.setAccessibleName(self.play.text())

    def show_zoom(self, zoom: float) -> None:
        self.fit.setText("Fit" if zoom <= 1 else f"{zoom * 100:.0f}%")
        self.smaller.setEnabled(zoom > 1)

    def show_full(self, on: bool) -> None:
        self.words[self.full] = "Go back" if on else "Full screen"
        self.full.setToolTip("Show everything again (Esc)" if on else "Only the picture (F). Esc goes back")
        self.full.setAccessibleName("Leave full screen" if on else "Full screen")
        self._make_room()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._make_room()

    def _make_room(self) -> None:
        """On a small window some buttons show only their picture, and what is
        left out can still be done with a key or the mouse wheel."""
        for less in range(6):
            for one, words in self.words.items():
                one.setText(words if less < 2 else "")
                one.setFixedWidth(one.sizeHint().width() if less < 2 else 32)
            for one in (self.skip_back, self.skip_next):
                one.setVisible(less < 1)
            self.play.setFixedWidth(86 if less < 3 else 76)
            self.clock.setFixedWidth(74 if less < 3 else 64)
            for row in (self.video.layout(), self.layout()):
                row.setSpacing(6 if less < 3 else 4)
            self.length.setVisible(less < 4)
            for one in (self.smaller, self.fit, self.larger):
                one.setVisible(less < 5)
            self.video.layout().invalidate()
            self.video.updateGeometry()
            self.layout().invalidate()
            if self.layout().minimumSize().width() <= self.width():
                break
