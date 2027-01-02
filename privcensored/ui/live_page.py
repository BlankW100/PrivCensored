"""The live camera page: the camera on the left, the picture in the middle, the look on the
right, and where the picture goes along the bottom."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..camera import QUALITIES, Camera, CameraInfo, cameras
from ..effects import Layer, privacy_level
from ..live import DELAYS, Live
from ..outputs import NoVirtualCamera, Recorder, virtual_camera
from ..report import note
from .icons import DARK, icon
from .live_feed import Feed, FeedWindow, Newest
from .live_guide import LiveGuide
from .look_panel import LookPanel
from .model import DEFAULT_SENSITIVITY, clock
from .search_panel import HowMuch
from .widgets import ComboBox, Segments, button, keep_focus, restyle

OFF_TEXT = ("The camera is off.\n\nPress Turn camera on. Nothing leaves this PC, "
            "and you see exactly what others would see.")
HIDDEN = {
    "user": "Hidden. Others see only a plain card. Press H to show the picture again.",
    "no face": "No face found, so the whole picture is hidden.",
    "waiting": "Searching the first pictures. Nothing is shown before that.",
    "problem": "The picture could not be covered, so it is hidden.",
}


class _Goal(QFrame):
    """One place the picture can go: its name, what happens there, and its button."""

    def __init__(self, title: str, text: str, action: str, picture: str):
        super().__init__(objectName="panel")
        self.text = text
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(10)
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(QLabel(title, objectName="heading"))
        self.hint = QLabel(text, objectName="hint")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.hint.setMinimumHeight(32)
        words.addWidget(self.hint, 1)
        row.addLayout(words, 1)
        self.button = button(action, picture, name=f"{title}: {action}", checkable=True)
        self.button.setMinimumWidth(104)
        side = QVBoxLayout()
        side.setSpacing(4)
        side.addWidget(self.button)
        self.side = side
        row.addLayout(side)

    def say(self, text: str = "", problem: bool = False) -> None:
        self.hint.setText(text or self.text)
        restyle(self.hint, look="warn" if problem else "")


class LivePage(QWidget):
    changed = Signal()  # the camera was turned on or off
    _found = Signal(list)
    _stopped = Signal()
    _output_closed = Signal(str, str)

    def __init__(self, settings: QSettings, open_camera=None):
        super().__init__()
        self.settings = settings
        self._camera_of = open_camera or (lambda info, quality: Camera(info, quality))
        self.live: Live | None = None
        self.newest = Newest()
        self.painted = 0
        self.stopping = False
        self.window_for_obs = FeedWindow()
        self.window_for_obs.closed.connect(lambda: self._window_closed())
        self.recorder: Recorder | None = None
        self.last_recording: Path | None = None
        self.layers = self._saved_look()
        self._build()
        self._found.connect(self._show_cameras)
        self._stopped.connect(self._is_off)
        self._output_closed.connect(self._output_done)
        self.picture_timer = QTimer(self, interval=33)
        self.picture_timer.timeout.connect(self._paint)
        self.state_timer = QTimer(self, interval=250)
        self.state_timer.timeout.connect(self._show_state)
        self._show_state()

    @property
    def on(self) -> bool:
        return self.live is not None

    # --- layout ---

    def _build(self) -> None:
        self.left = self._left()
        self.panel = LookPanel(self.settings, QWidget())
        self.panel.search.hide()
        self.panel.everywhere.hide()
        for look in (self.panel.face_look, self.panel.body_look):
            look.people = False
        self.panel.open("face")
        self.panel.show_look(self.layers)
        self.panel.changed.connect(self._look_changed)
        top = QHBoxLayout()
        top.setSpacing(0)
        top.addWidget(self.left)
        top.addWidget(self._stage(), 1)
        top.addWidget(self.panel)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(top, 1)
        root.addWidget(self._goals())
        keep_focus(self)

    def _segments(self, box, title: str, choices: dict, key: str, first, hint: str = "") -> Segments:
        box.addWidget(QLabel(title, objectName="heading"))
        row = Segments(choices, title)
        value = self.settings.value(f"live_{key}", first, type=type(first))
        row.show_value(value if value in choices else first)
        row.chosen.connect(lambda value: self._setting(key, value))
        box.addWidget(row)
        if hint:
            label = QLabel(hint, objectName="hint")
            label.setWordWrap(True)
            box.addWidget(label)
            row.hint = label
        return row

    def _left(self) -> QFrame:
        left = QFrame(objectName="left")
        page = QWidget()
        scroll = QScrollArea()  # for small windows
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(page)
        around = QVBoxLayout(left)
        around.setContentsMargins(0, 0, 0, 0)
        around.addWidget(scroll)
        box = QVBoxLayout(page)
        box.setContentsMargins(12, 12, 12, 10)
        box.setSpacing(6)
        box.addWidget(QLabel("Camera", objectName="heading"))
        row = QHBoxLayout()
        self.camera = ComboBox()
        self.camera.setAccessibleName("Camera")
        self.camera.addItem("Looking for cameras...")
        self.camera.setEnabled(False)
        self.camera.activated.connect(lambda _: self.settings.setValue("live_camera", self.camera.currentText()))
        self.again = button(picture="reset", tip="Look for cameras again", name="Look for cameras again")
        self.again.clicked.connect(self.look_for_cameras)
        row.addWidget(self.camera, 1)
        row.addWidget(self.again)
        box.addLayout(row)
        self.quality = Segments({quality: f"{quality}p" for quality in QUALITIES}, "Picture size")
        self.quality.show_value(self.settings.value("live_quality", 720, type=int))
        self.quality.chosen.connect(lambda value: self._setting("quality", value))
        box.addWidget(self.quality)
        self.mirror = QCheckBox("Mirror the picture")
        self.mirror.setChecked(self.settings.value("live_mirror", False, type=bool))
        self.mirror.toggled.connect(lambda on: self._setting("mirror", on))
        box.addWidget(self.mirror)
        box.addSpacing(6)
        self.delay = self._segments(box, "Safety delay", DELAYS, "delay", 0.8, " ")
        box.addSpacing(6)
        self.without = self._segments(
            box, "When no face is found", {1: "Hide all", 0: "Show"}, "hide_without_face", 1, " ")
        box.addSpacing(6)
        self.how_much = HowMuch()
        self.how_much.set_low(False)
        self.how_much.show_value(self.settings.value("live_sensitivity", DEFAULT_SENSITIVITY, type=int))
        self.how_much.chosen.connect(lambda value: self._setting("sensitivity", value))
        box.addWidget(self.how_much)
        box.addStretch(1)
        self._show_hints()
        return left

    def _stage(self) -> QFrame:
        stage = QFrame(objectName="stage")
        box = QVBoxLayout(stage)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.feed = Feed(OFF_TEXT)
        inside = QVBoxLayout()
        inside.setContentsMargins(12, 12, 12, 0)
        inside.addWidget(self.feed, 1)
        box.addLayout(inside, 1)
        self.info = QLabel(objectName="info")
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(28)
        box.addWidget(self.info)
        bar = QFrame(objectName="transport")
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 7, 12, 7)
        row.setSpacing(8)
        self.power = QPushButton("Turn camera on", objectName="primary")
        self.power.setMinimumWidth(150)
        self.power.clicked.connect(self.turn)
        self.hide_button = button("Hide everything", "hide", "Others see only a plain card, at once (H)", checkable=True)
        self.hide_button.setIcon(icon("hide", checked=DARK))
        self.hide_button.setMinimumWidth(140)
        self.hide_button.toggled.connect(self._hide_all)
        row.addStretch(1)
        row.addWidget(self.power)
        row.addWidget(self.hide_button)
        row.addStretch(1)
        box.addWidget(bar)
        return stage

    def _goals(self) -> QFrame:
        strip = QFrame(objectName="strip")
        row = QHBoxLayout(strip)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        self.record = _Goal("Record", "Save an MP4 on this PC, without sound.", "Record", "record")
        self.folder = button("Folder", tip="Where recordings are saved", name="Folder for recordings")
        self.folder.clicked.connect(self._folder_clicked)
        self.record.side.addWidget(self.folder)
        self.obs = _Goal("Window for OBS", "A clean window with only the picture, for OBS and Live2D scenes.",
                         "Open window", "full")
        self.virtual = _Goal("Virtual camera", "Be a webcam for Zoom, Discord and browsers.", "Turn on", "camera")
        for goal, page in ((self.obs, "OBS"), (self.virtual, "Zoom, Discord, browser")):
            how = QPushButton("How to", objectName="link")
            how.setAccessibleName(f"How to use {page}")
            how.clicked.connect(lambda _=False, page=page: LiveGuide(page, self.window()).exec())
            goal.side.addWidget(how, 0, Qt.AlignmentFlag.AlignCenter)
        self.record.button.clicked.connect(self._record_clicked)
        self.obs.button.clicked.connect(self._window_clicked)
        self.virtual.button.clicked.connect(self._virtual_clicked)
        for goal in (self.record, self.obs, self.virtual):
            row.addWidget(goal, 1)
        return strip

    def set_room(self, left: int, right: int) -> None:
        self.left.setFixedWidth(left)
        self.panel.setFixedWidth(right)

    # --- settings ---

    def _saved_look(self) -> list[Layer]:
        try:
            layers = [Layer.from_dict(one) for one in json.loads(str(self.settings.value("live_look", "")))]
            return layers or [Layer(effect="cover")]
        except (ValueError, TypeError, AttributeError):
            return [Layer(effect="cover")]  # the safest: nothing of the face is left

    def _look_changed(self) -> None:
        self.settings.setValue("live_look", json.dumps([layer.to_dict() for layer in self.layers]))
        if self.live:
            self.live.set_layers(self.layers)
        self._show_state()

    def _setting(self, key: str, value) -> None:
        self.settings.setValue(f"live_{key}", value)
        self._show_hints()
        if not self.live:
            return
        if key == "delay":
            self.live.delay = value
        elif key == "hide_without_face":
            self.live.hide_without_face = bool(value)
        elif key == "mirror":
            self.live.mirror = value
        elif key == "sensitivity":
            self.live.threshold = self._threshold()
        elif key == "quality":
            self.info.setText("The new picture size counts from the next time you turn the camera on.")

    def _threshold(self) -> float:
        return 1 - self.how_much.buttons.value / 100

    def _show_hints(self) -> None:
        self.delay.hint.setText(
            f"The picture goes out {self.delay.value:g} seconds late, so a cover is there before the face is.")
        self.without.hint.setText(
            "Safest. Turn your head away, and others see a plain card." if self.without.value else
            "If the search misses your face, others can see it.")

    def look_for_cameras(self) -> None:
        self.again.setEnabled(False)
        threading.Thread(target=lambda: self._found.emit(cameras()), name="list cameras", daemon=True).start()

    def _show_cameras(self, found: list[CameraInfo]) -> None:
        self.again.setEnabled(True)
        wanted = str(self.settings.value("live_camera", ""))
        self.camera.clear()
        for one in found:
            self.camera.addItem(one.name, one)
        if not found:
            self.camera.addItem("No camera found")
        self.camera.setCurrentIndex(max(0, self.camera.findText(wanted)))
        self._show_state()

    # --- on and off ---

    def turn(self) -> None:
        self.turn_off() if self.live else self.turn_on()

    def turn_on(self) -> None:
        info = self.camera.currentData()
        if self.live or self.stopping or info is None:
            return
        quality = self.quality.value or 720
        note(f"live camera: {quality}p, delay {self.delay.value}, hide without face {self.without.value}")
        self.live = Live(
            lambda: self._camera_of(info, quality), self.layers, self.delay.value, self._threshold(),
            bool(self.without.value), self.mirror.isChecked(),
        )
        self.live.hide_all = self.hide_button.isChecked()
        self.live.add_output("window", self.newest)
        self.live.start()
        self.picture_timer.start()
        self.state_timer.start()
        self._show_state()
        self.changed.emit()

    def turn_off(self) -> None:
        """A camera driver can take seconds to close, so the window does not wait for it."""
        if not self.live or self.stopping:
            return
        self.stopping = True
        self._show_state()
        live = self.live
        threading.Thread(target=lambda: (live.stop(), self._stopped.emit()), name="turn camera off", daemon=True).start()

    def _is_off(self) -> None:
        if self.recorder:
            self._output_done("record", self.live.failed_outputs.get("record", ""))
        self._ended()

    def _ended(self) -> None:
        self.live, self.stopping = None, False
        self.picture_timer.stop()
        self.state_timer.stop()
        self.feed.show_picture(None)
        self.window_for_obs.show_off()
        self.virtual.button.setChecked(False)
        self.virtual.say()
        self._show_state()
        self.changed.emit()

    def end(self) -> None:
        """The program closes: wait until the camera is off and the recording is complete."""
        if self.live:
            self.live.stop()
            self.recorder = None
            self._ended()
        self.window_for_obs.close()

    def _hide_all(self, on: bool) -> None:
        if self.live:
            self.live.hide_all = on
        self.hide_button.setText("Show the picture" if on else "Hide everything")
        self._show_state()

    def key(self, key) -> bool:
        if key == Qt.Key.Key_H:
            self.hide_button.toggle()
        elif key == Qt.Key.Key_R and self.record.button.isEnabled():
            self.record.button.click()
        else:
            return False
        return True

    # --- what is shown ---

    def _paint(self) -> None:
        if self.newest.count == self.painted or self.newest.picture is None:
            return
        self.painted = self.newest.count
        if self.feed.isVisible():
            self.feed.show_picture(self.newest.picture)
        if self.window_for_obs.isVisible():
            self.window_for_obs.feed.show_picture(self.newest.picture)

    def _show_state(self) -> None:
        live, has_camera = self.live, self.camera.currentData() is not None
        running = live is not None and not self.stopping
        self.power.setText("Turning off..." if self.stopping else "Turn camera off" if live else "Turn camera on")
        self.power.setObjectName("" if live else "primary")
        restyle(self.power, running=bool(live))
        self.power.setEnabled(not self.stopping and (live is not None or has_camera))
        self.camera.setEnabled(live is None and has_camera)
        self.again.setEnabled(live is None)
        ready = running and live.state.camera == "on"
        for goal in (self.record, self.virtual):
            goal.button.setEnabled(ready or (running and goal.button.isChecked()))
        text, look = self._words()
        self.info.setText(text)
        restyle(self.info, look=look)
        if live:
            for name, problem in list(live.failed_outputs.items()):
                if name != "record" and live.failed_outputs.pop(name, None) is not None:
                    self._output_done(name, problem)
            if self.recorder and "record" in live.failed_outputs and "record" not in live.outputs:
                self._output_done("record", live.failed_outputs.pop("record"))
            elif self.recorder:
                left_out = f", {self.recorder.skipped} pictures left out" if self.recorder.skipped > 30 else ""
                self.record.say(f"Recording {clock(self.recorder.seconds)}{left_out}")

    def _words(self) -> tuple[str, str]:
        if self.stopping:
            return "Turning the camera off...", ""
        if not self.live:
            if self.camera.currentData() is None and self.again.isEnabled():
                return "Connect a camera, and press the round arrow.", ""
            return "", ""
        state = self.live.state
        if state.camera == "starting" or (state.camera == "on" and state.hidden == "waiting"):
            return ("Starting the camera..." if state.camera == "starting" else HIDDEN["waiting"]), ""
        if state.camera == "lost":
            return f"The camera is gone. Trying again... {state.problem}", "warn"
        if state.hidden:
            more = f" {state.problem}" if state.hidden == "problem" else ""
            return HIDDEN[state.hidden] + more, "check" if state.hidden == "user" else "warn"
        if privacy_level(self.layers) == 0:
            return "Nothing is covered. Turn on Faces on the right.", "warn"
        text = f"{state.faces} covered.  {state.fps:.0f} pictures a second, {state.delay:.1f} seconds late."
        if state.slow:
            return text + " This PC needs longer to search. Try a smaller picture.", "warn"
        return text, ""

    # --- where the picture goes ---

    def _recordings(self) -> Path:
        videos = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation) or str(Path.home())
        return Path(str(self.settings.value("live_folder", "")) or Path(videos) / "PrivCensored")

    def _folder_clicked(self) -> None:
        if self.last_recording and self.last_recording.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_recording.parent)))
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for recordings", str(self._recordings().parent))
        if folder:
            self.settings.setValue("live_folder", folder)
            self.record.say(f"Recordings are saved in {folder}")

    def _record_clicked(self) -> None:
        if self.recorder:
            self._close_output("record")
            self.record.button.setEnabled(False)
            self.record.say("Saving...")
            return
        try:
            self.recorder = Recorder(self._recordings(), self.live.size)
        except OSError as error:
            self.record.button.setChecked(False)
            self.record.say(f"Cannot record here: {error}", problem=True)
            return
        self.last_recording = None
        self.folder.setEnabled(False)
        self.live.add_output("record", self.recorder)
        self.record.button.setText("Stop")
        note("recording started")

    def _close_output(self, name: str) -> None:
        live = self.live

        def close():
            live.remove_output(name)
            self._output_closed.emit(name, live.failed_outputs.pop(name, ""))

        threading.Thread(target=close, name=f"close {name}", daemon=True).start()

    def _output_done(self, name: str, problem: str) -> None:
        if name == "record" and self.recorder:
            path, self.recorder = self.recorder.path, None
            self.last_recording = path if path and path.exists() else None
            self.record.button.setChecked(False)
            self.record.button.setText("Record")
            self.folder.setEnabled(True)
            self.folder.setText("Show folder" if self.last_recording else "Folder")
            saved = f"Saved: {path.name}" if self.last_recording else "Nothing was recorded."
            self.record.say(f"{problem} {saved if self.last_recording else ''}" if problem else saved, bool(problem))
            note(f"recording ended {problem}")
        elif name == "virtual":
            self.virtual.button.setChecked(False)
            self.virtual.button.setText("Turn on")
            self.virtual.say(problem, bool(problem))
        if self.live:
            self._show_state()

    def _window_clicked(self, on: bool) -> None:
        self.obs.button.setText("Close window" if on else "Open window")
        if on:
            self.window_for_obs.show_size(*(self.live.size if self.live else QUALITIES[self.quality.value or 720]))
            self.window_for_obs.show()
            self.obs.say("Open. It may be behind other windows, but do not minimise it.")
        else:
            self.window_for_obs.close()

    def _window_closed(self) -> None:
        self.obs.button.setChecked(False)
        self.obs.button.setText("Open window")
        self.obs.say()

    def _virtual_clicked(self, on: bool) -> None:
        if not on:
            self._close_output("virtual")
            return
        try:
            self.live.add_output("virtual", virtual_camera(self.live.size))
        except NoVirtualCamera as error:
            self.virtual.button.setChecked(False)
            self.virtual.say(str(error), problem=True)
            return
        except Exception as error:
            self.virtual.button.setChecked(False)
            self.virtual.say(f"The virtual camera could not start: {error}", problem=True)
            return
        self.virtual.button.setText("Turn off")
        name = "OBS Virtual Camera" if sys.platform == "win32" else "the virtual camera"
        self.virtual.say(f"On. Choose {name} in the other program.")
