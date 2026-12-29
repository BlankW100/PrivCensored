"""The main window: files on the left, preview in the middle, style on the right."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QThread, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from ..detector import Face, FaceDetector
from ..effects import EFFECTS, REGIONS, Layer, apply_layers, is_moving
from ..media import (
    IMAGE_TYPES, PHOTO_FORMATS, QUALITY, VIDEO_FORMATS, VIDEO_TYPES, VideoReader, expand_paths,
    export_suffix, is_image, load_image, output_path, shrink,
)
from ..tracking import Analysis
from .export_worker import ExportWorker, Job
from .layer_panel import LayerPanel, copy_look
from .people_strip import PeopleStrip
from .player import VIEW_SIDE, Player
from .preview import Preview
from .timeline import Timeline
from .track_workers import AnalysisWorker, FollowWorker

DEFAULT_SENSITIVITY = 40
SPEEDS = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
SKIP_SECONDS = 5


@dataclass
class MediaFile:
    """One file in the list, with its own look and face choices."""

    path: Path
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    sensitivity: int = DEFAULT_SENSITIVITY
    faces: list[Face] | None = None  # photos, once searched
    analysis: Analysis | None = None  # videos, once searched
    outdated: Analysis | None = None  # choices to carry into the next search
    problem: str = ""  # why the search failed

    @property
    def threshold(self) -> float:
        return 1 - self.sensitivity / 100

    @property
    def needs_search(self) -> bool:
        return not is_image(self.path) and self.analysis is None and not self.problem

    def summary(self, searching: int | None = None) -> str:
        look = " + ".join(f"{REGIONS[l.region]} {EFFECTS[l.effect].split(' (')[0].lower()}" for l in self.layers)
        text = f"{self.path.name}\n{look or 'No censoring'}"
        if is_image(self.path):
            return text
        if self.analysis:
            state = "Ready to review"
        elif self.problem:
            state = "Search failed"
        else:
            state = "Waiting to be searched" if searching is None else f"Finding people... {searching}%"
        return f"{text}\n{state}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PrivCensored")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.detector = FaceDetector()
        self.media: list[MediaFile] = []  # same order as the list on the left
        self.file: MediaFile | None = None
        self.frame = None  # full size
        self.view = None  # shrunk for the screen
        self.view_scale = 1.0
        self.faces: list[Face] = []
        self.time = 0.0
        self.reader: VideoReader | None = None
        self.player: Player | None = None
        self.worker: ExportWorker | None = None
        self.searcher: AnalysisWorker | None = None
        self.follower: FollowWorker | None = None

        self.panel = LayerPanel()
        self.panel.changed.connect(self._look_changed)
        self.panel.use_everywhere.connect(self._use_everywhere)
        self.preview = Preview()
        self.preview.face_clicked.connect(self._toggle_face)
        self.preview.box_drawn.connect(self._add_box)

        middle = QHBoxLayout()
        middle.setSpacing(10)
        middle.addWidget(self._files_panel())
        middle.addLayout(self._preview_area(), 1)
        middle.addWidget(self.panel)
        root = QVBoxLayout()
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)
        root.addLayout(middle, 1)
        root.addWidget(self._export_bar())
        body = QWidget()
        body.setLayout(root)
        self.setCentralWidget(body)

        self.render_timer = QTimer(self, singleShot=True, interval=30)
        self.render_timer.timeout.connect(self._render)
        self.seek_timer = QTimer(self, singleShot=True, interval=60)
        self.seek_timer.timeout.connect(self._show_video_frame)
        self.detect_timer = QTimer(self, singleShot=True, interval=250)
        self.detect_timer.timeout.connect(self._detect_again)
        self.glitch_timer = QTimer(self, interval=70)  # keeps a moving glitch moving
        self.glitch_timer.timeout.connect(self._render)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._play_or_pause)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self._skip(-SKIP_SECONDS))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self._skip(SKIP_SECONDS))
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.files, self._remove_file)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._update_state()

    # --- layout ---

    def _files_panel(self) -> QFrame:
        panel = QFrame(objectName="panel")
        panel.setFixedWidth(230)
        box = QVBoxLayout(panel)
        box.addWidget(QLabel("Files", objectName="heading"))
        self.files = QListWidget()
        self.files.setAccessibleName("Files")
        self.files.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.files.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.files.currentRowChanged.connect(self._open_row)
        box.addWidget(self.files, 1)
        self.add_button = QPushButton("Add files...")
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button = QPushButton("Remove from list")
        self.remove_button.setToolTip("Delete key. The file itself stays on your PC")
        self.remove_button.clicked.connect(self._remove_file)
        box.addWidget(self.add_button)
        box.addWidget(self.remove_button)
        return panel

    def _preview_area(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(8)
        box.addWidget(self.preview, 1)
        self.timeline = Timeline()
        self.timeline.setAccessibleName("Video position")
        self.timeline.setToolTip("Click or drag to any moment. Left and Right arrows skip 5 seconds")
        self.timeline.setRange(0, 1000)
        self.timeline.valueChanged.connect(self._seek)
        self.timeline.sliderPressed.connect(self._drag_started)
        self.timeline.sliderReleased.connect(self._drag_ended)
        self.resume = False  # keep playing once the timeline is let go
        self.speed = QComboBox()
        self.speed.setAccessibleName("Playback speed")
        self.speed.setToolTip("Playback speed for the preview. Exports are not changed")
        for name, value in SPEEDS.items():
            self.speed.addItem(name, value)
        self.speed.setCurrentText("1x")
        self.speed.activated.connect(self._speed_changed)
        self.clock = QLabel("0:00")
        self.video_row = QWidget()
        row = QHBoxLayout(self.video_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.play_button = QPushButton("Play")
        self.play_button.setToolTip("Preview with the censoring on (Space)")
        self.play_button.setFixedWidth(76)
        self.play_button.clicked.connect(self._play_or_pause)
        row.addWidget(self.play_button)
        row.addWidget(self.timeline, 1)
        row.addWidget(self.clock)
        row.addWidget(self.speed)
        box.addWidget(self.video_row)
        self.people = PeopleStrip()
        self.people.toggled.connect(self._toggle_person)
        self.people.all_set.connect(self._cover_everyone)
        box.addWidget(self.people)

        tools = QHBoxLayout()
        self.original = QPushButton("Show original")
        self.original.setCheckable(True)
        self.original.toggled.connect(self._show_original)
        self.draw_button = QPushButton("Draw missed face")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip("Drag a box over a face that was not found")
        self.draw_button.toggled.connect(self._set_drawing)
        self.sensitivity = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity.setAccessibleName("Detection sensitivity")
        self.sensitivity.setToolTip("Higher finds more faces, but may cover things that are not faces")
        self.sensitivity.setRange(20, 80)
        self.sensitivity.setValue(DEFAULT_SENSITIVITY)
        self.sensitivity.setFixedWidth(130)
        self.sensitivity.valueChanged.connect(self._sensitivity_changed)
        tools.addWidget(self.original)
        tools.addWidget(self.draw_button)
        tools.addStretch(1)
        tools.addWidget(QLabel("Sensitivity"))
        tools.addWidget(self.sensitivity)
        box.addLayout(tools)
        self.info = QLabel(objectName="hint")
        self.info.setWordWrap(True)
        box.addWidget(self.info)
        return box

    def _export_bar(self) -> QFrame:
        bar = QFrame(objectName="panel")
        row = QHBoxLayout(bar)
        self.video_format = self._option("video_format", VIDEO_FORMATS)
        self.quality = self._option("video_quality", QUALITY)
        self.quality.setToolTip("Smaller videos are never enlarged")
        self.photo_format = self._option("photo_format", PHOTO_FORMATS)
        self.photo_format.setToolTip("Photos with a moving glitch are always saved as GIF")
        for label, box in (("Video", self.video_format), ("Quality", self.quality), ("Photo", self.photo_format)):
            row.addWidget(QLabel(label))
            row.addWidget(box)
            row.addSpacing(8)
        self.progress = QProgressBar()
        row.addWidget(self.progress, 1)
        self.spacer = QWidget()
        row.addWidget(self.spacer, 1)
        self.export_all_button = QPushButton("Export all...")
        self.export_all_button.clicked.connect(self._export_all)
        self.export_button = QPushButton("Export this file...", objectName="primary")
        self.export_button.clicked.connect(self._export_or_cancel)
        row.addWidget(self.export_all_button)
        row.addWidget(self.export_button)
        return bar

    def _option(self, key: str, choices: dict) -> QComboBox:
        box = QComboBox()
        box.setAccessibleName(key.replace("_", " "))
        for name, value in choices.items():
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findText(str(self.settings.value(key, "")))))
        box.activated.connect(lambda _: self.settings.setValue(key, box.currentText()))
        return box

    # --- files ---

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.worker:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_files([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def add_files(self, paths) -> None:
        known = {file.path for file in self.media}
        first = None
        for path in expand_paths(paths):
            if path in known:
                continue
            known.add(path)
            file = MediaFile(path)
            self.media.append(file)
            item = QListWidgetItem(file.summary())
            item.setToolTip(str(path))
            self.files.addItem(item)
            first = len(self.media) - 1 if first is None else first
        if first is not None:
            self.files.setCurrentRow(first)
        elif paths:
            self._say("Nothing new to add. PrivCensored opens JPG, PNG, WebP, MP4, MOV, MKV, AVI and WebM.")
        self._search_next()
        self._update_state(info=first is not None)

    def _choose_files(self) -> None:
        kinds = " ".join(f"*{ext}" for ext in sorted(IMAGE_TYPES | VIDEO_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files", "", f"Photos and videos ({kinds})")
        if paths:
            self.add_files(paths)

    def _remove_file(self) -> None:
        row = self.files.currentRow()
        if row < 0 or self.worker:
            return
        if self.searcher and self.searcher.path == self.media[row].path:
            self._stop_search()
        self.files.blockSignals(True)
        self.files.takeItem(row)
        del self.media[row]
        self.files.blockSignals(False)
        self._open_row(self.files.currentRow())
        self._search_next()

    def _open_row(self, row: int) -> None:
        self._stop_player()
        self._stop_follow()
        self.resume = False
        for timer in (self.seek_timer, self.detect_timer, self.glitch_timer):
            timer.stop()
        if self.reader:
            self.reader.close()
        self.reader = self.file = None
        self._set_frame(None, [])
        self.time = 0.0
        self.draw_button.setChecked(False)
        self.preview.message = "Drop photos, videos or a folder here"
        if 0 <= row < len(self.media):
            file = self.file = self.media[row]
            self._quietly(self.sensitivity, file.sensitivity)
            self._quietly(self.timeline, 0)
            try:
                if is_image(file.path):
                    pixels, _ = load_image(file.path)
                    if file.faces is None:
                        file.faces = self._find(pixels)
                    self._set_frame(pixels, file.faces)
                else:
                    self.reader = VideoReader(file.path)
                    self._show_video_frame()
                    self._show_people()
            except Exception as error:
                self.preview.message = f"{file.path.name} could not be opened.\n{error}"
            self.panel.show_look(file.layers, file.path.name)
        else:
            self.panel.show_look([Layer()], "")
        self._render()
        self._update_state()

    @staticmethod
    def _quietly(slider: QSlider, value: int) -> None:
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)

    def _set_frame(self, pixels, faces: list[Face]) -> None:
        self.frame, self.faces, self.view = pixels, faces, None
        if pixels is not None:
            self.view, _ = shrink(pixels, [], VIEW_SIDE)
            self.view_scale = self.view.shape[1] / pixels.shape[1]

    # --- looks ---

    def _look_changed(self) -> None:
        if not self.file:
            return
        self._show_status(self.file)
        if self.player:
            self.player.layers = copy_look(self.file.layers)
        else:
            self.render_timer.start()

    def _use_everywhere(self) -> None:
        if not self.file:
            return
        for file in self.media:
            if file is not self.file:
                file.layers = copy_look(self.file.layers)
                self._show_status(file)
        self._say(f"All {len(self.media)} files now use this look. You can still change each one.")

    # --- faces ---

    def _find(self, pixels) -> list[Face]:
        if self.reader and self.file.analysis:
            return self.file.analysis.faces_at(self.time)
        self.detector.threshold = self.file.threshold
        return self.detector.detect_video(pixels) if self.reader else self.detector.detect_photo(pixels)

    def _sensitivity_changed(self, value: int) -> None:
        if self.file:
            self.file.sensitivity = value
            self._stop_player()
            self.detect_timer.start()

    def _detect_again(self) -> None:
        if self.frame is None or not self.file:
            return
        if self.reader:
            if self.searcher and self.searcher.path == self.file.path:
                self._stop_search()
            self._stop_follow()
            self.file.outdated = self.file.analysis or self.file.outdated
            self.file.analysis, self.file.problem = None, ""
            self._show_status(self.file)
            self._search_next()
            self._show_people()
            self._update_state(info=False)
        new = self._find(self.frame)
        if not self.reader:
            # Keep boxes drawn by hand and faces the user chose to leave visible.
            drawn = [f for f in self.faces if f.manual]
            skipped = [f for f in self.faces if not f.enabled and not f.manual]
            new = [f for f in new if not any(old.contains(*f.centre) for old in skipped)]
            new = self.file.faces = new + skipped + drawn
        self.faces = new
        self._render()
        self._update_info()

    def _toggle_face(self, index: int) -> None:
        face = self.faces[index]
        if self.reader:
            if self.file.analysis and face.person >= 0:
                self._toggle_person(face.person)
            return
        if face.manual:
            del self.faces[index]
        else:
            face.enabled = not face.enabled
        self._render()
        self._update_info()

    def _set_drawing(self, on: bool) -> None:
        if on and self.player:
            self._play_or_pause()
        self.preview.drawing = on
        self._update_info()

    def _add_box(self, *box) -> None:
        box = [value / self.view_scale for value in box]
        self.draw_button.setChecked(False)
        if self.reader:
            self._follow(box)
            return
        self.faces.append(Face.from_box(*box))
        self._render()
        self._update_info()

    # --- people in videos ---

    def _search_next(self) -> None:
        """Search the videos one after another, the open one first."""
        if self.searcher or self.worker:
            return
        waiting = [file for file in self.media if file.needs_search]
        if not waiting:
            return
        file = self.file if self.file in waiting else waiting[0]
        self.searcher = AnalysisWorker(file.path, file.threshold, file.outdated)
        self.searcher.progress.connect(self._on_search_progress)
        self.searcher.ready.connect(self._on_search_done)
        self.searcher.failed.connect(self._on_search_failed)
        self._show_status(file)
        self.searcher.start(QThread.Priority.LowPriority)  # playback comes first

    def _stop_search(self) -> None:
        searcher, self.searcher = self.searcher, None
        if searcher:
            searcher.stop()

    def _stop_follow(self) -> None:
        follower, self.follower = self.follower, None
        if follower:
            follower.stop()

    def _file_for(self, path: Path) -> MediaFile | None:
        return next((file for file in self.media if file.path == path), None)

    def _show_status(self, file: MediaFile) -> None:
        busy = self.searcher and self.searcher.path == file.path
        self.files.item(self.media.index(file)).setText(
            file.summary(int(self.searcher.part * 100) if busy else None)
        )
        if file is self.file and not file.analysis:
            self._show_people()

    def _show_people(self) -> None:
        if not self.reader:
            return
        file = self.file
        if file.analysis:
            self.people.show_people(file.analysis)
        elif file.problem:
            self.people.show_people(None, f"The search stopped: {file.problem}")
        elif self.searcher and self.searcher.path == file.path:
            percent = int(self.searcher.part * 100)
            self.people.show_people(None, f"Finding people... {percent}%  You can work on other files meanwhile.")
        else:
            self.people.show_people(None, "Waiting to be searched. You can work on other files meanwhile.")

    def _on_search_progress(self, _percent: int) -> None:
        file = self.sender() is self.searcher and self._file_for(self.searcher.path)
        if file:
            self._show_status(file)

    def _on_search_failed(self, text: str) -> None:
        if self.sender() is not self.searcher:
            return
        file = self._file_for(self.searcher.path)
        self.searcher.wait()
        self.searcher = None
        if file:
            file.problem = text
            self._show_status(file)
        self._search_next()

    def _on_search_done(self, analysis: Analysis) -> None:
        if self.sender() is not self.searcher:
            return
        path = self.searcher.path
        self.searcher.wait()
        self.searcher = None
        self._keep_analysis(path, analysis)
        self._search_next()
        if not self.searcher and not self.isActiveWindow():
            QApplication.alert(self)  # flash the taskbar button

    def _keep_analysis(self, path: Path, analysis: Analysis) -> None:
        file = self._file_for(path)
        if not file:
            return
        file.analysis, file.outdated = analysis, None
        self._show_status(file)
        if file is self.file:
            if self.player:
                self.player.faces_at = analysis.faces_at
            self._people_changed(rebuild=True)
            self._update_state()

    def _people_changed(self, rebuild: bool = False) -> None:
        if rebuild:
            self.people.show_people(self.file.analysis)
        else:
            self.people.refresh(self.file.analysis)
        if not self.player:
            self.faces = self.file.analysis.faces_at(self.time)
            self._render()
            self._update_info()

    def _toggle_person(self, number: int) -> None:
        analysis = self.file.analysis
        person = next(p for p in analysis.people if p.number == number)
        if person.drawn:  # like in photos, clicking a drawn box takes it away
            analysis.remove(number)
            self._people_changed(rebuild=True)
            return
        analysis.visible = analysis.visible ^ {number}
        self._people_changed()

    def _cover_everyone(self, cover: bool) -> None:
        analysis = self.file.analysis
        analysis.visible = frozenset() if cover else frozenset(p.number for p in analysis.people if not p.drawn)
        self._people_changed()

    def _follow(self, box) -> None:
        self.follower = FollowWorker(self.file.path, self.file.analysis, self.time, box)
        self.follower.ready.connect(self._on_followed)
        self.follower.failed.connect(self._on_follow_failed)
        self._update_state(info=False)
        self._say("Following the box through the video...")
        self.follower.start()

    def _on_follow_failed(self, text: str) -> None:
        if self.sender() is self.follower:
            self.follower = None
            self._update_state(info=False)
            self._say(f"The box could not be followed: {text}", warn=True)

    def _on_followed(self, faces: dict, thumb) -> None:
        if self.sender() is not self.follower:
            return
        self.follower.wait()
        self.follower = None
        analysis = self.file.analysis
        person = analysis.add_drawn(faces, thumb)
        self._people_changed(rebuild=True)
        self._update_state(info=False)
        start, end = _clock(analysis.times[person.first]), _clock(analysis.times[person.last])
        self._say(f"The box is followed from {start} to {end}. Check it with Play, and draw again where it stops.")

    # --- video ---

    def _seek(self, _value: int) -> None:
        if self.player:  # moved with the keyboard while playing
            self.resume = True
            self._stop_player()
        if not self.seek_timer.isActive():  # keep showing pictures during a drag
            self.seek_timer.start()

    def _drag_started(self) -> None:
        if self.player:
            self.resume = True
            self._stop_player()

    def _drag_ended(self) -> None:
        self.seek_timer.start()

    def _skip(self, seconds: float) -> None:
        if self.reader and self.reader.duration:
            step = max(1, round(abs(seconds) / self.reader.duration * 1000))
            self.timeline.setValue(self.timeline.value() + (step if seconds > 0 else -step))

    def _speed_changed(self, _index: int) -> None:
        if self.player:
            self.player.speed = self.speed.currentData()

    def _show_video_frame(self) -> None:
        if not self.reader:
            return
        if self.resume and not self.timeline.isSliderDown():
            self.resume = False
            self._play_or_pause()
            return
        self.time = self.reader.duration * self.timeline.value() / 1000
        try:
            pixels = self.reader.frame_at(self.time)
        except Exception as error:
            self._say(f"This part of the video could not be read: {error}", warn=True)
            return
        self.time = self.reader.position  # the exact frame that is shown
        self._set_frame(pixels, self._find(pixels))
        self._show_clock()
        self._render()
        self._update_info()

    def _show_clock(self) -> None:
        self.clock.setText(f"{_clock(self.time)} / {_clock(self.reader.duration)}")

    def _play_or_pause(self) -> None:
        if self.player:
            self._stop_player()
            self.resume = False
            self._show_video_frame()
            return
        if not self.reader or self.worker or not self.play_button.isEnabled():
            return
        start = self.reader.duration * self.timeline.value() / 1000
        if self.timeline.value() >= 995:
            start = 0.0
        self.glitch_timer.stop()
        self.player = Player(self.file.path, start, copy_look(self.file.layers), self.file.threshold,
                             self.file.analysis and self.file.analysis.faces_at, self.speed.currentData())
        self.player.show_original = self.original.isChecked()
        self.player.frame_ready.connect(self._on_play_frame)
        self.player.failed.connect(lambda text: self._say(f"Playback stopped: {text}", warn=True))
        self.player.finished.connect(self._on_play_end)
        self.play_button.setText("Pause")
        self._say("Playing the preview without sound. The export keeps the sound.")
        self.player.start()

    def _on_play_frame(self, picture, time: float, _faces: int) -> None:
        if self.sender() is not self.player:
            return
        self.time = time
        self.preview.set_frame(picture, [], False)
        if self.reader.duration:
            self._quietly(self.timeline, round(time / self.reader.duration * 1000))
        self._show_clock()
        self.player.shown()

    def _on_play_end(self) -> None:
        if self.sender() is self.player:
            self.player = None
            self.play_button.setText("Play")

    def _stop_player(self) -> None:
        player, self.player = self.player, None
        if player:
            player.stop()
            self.play_button.setText("Play")

    # --- showing ---

    def _show_original(self, on: bool) -> None:
        if self.player:
            self.player.show_original = on
        else:
            self._render()

    def _render(self) -> None:
        if self.player:
            return
        faces = [f.scaled(self.view_scale) for f in self.faces]
        picture = self.view
        moving = False
        if picture is not None and not self.original.isChecked():
            moving = is_moving(self.file.layers) and any(f.enabled for f in faces)
            time = perf_counter() if moving else self.time
            try:
                picture = apply_layers(picture, faces, self.file.layers, time)
            except (OSError, ValueError) as error:
                self._say(str(error), warn=True)
                moving = False
        editable = self.reader is None or bool(self.file.analysis)
        self.preview.set_frame(picture, faces, picture is not None and editable)
        if moving != self.glitch_timer.isActive():
            self.glitch_timer.start() if moving else self.glitch_timer.stop()

    def _say(self, text: str, warn: bool = False) -> None:
        self.info.setText(text)
        self.info.setProperty("warn", warn)
        self.info.style().unpolish(self.info)
        self.info.style().polish(self.info)

    def _update_info(self) -> None:
        if self.frame is None:
            self._say("Everything stays on this PC. Your originals are never changed.")
            return
        active = sum(face.enabled for face in self.faces)
        found = f"{active} face{'' if active == 1 else 's'} covered"
        if self.preview.drawing:
            self._say("Drag a box over the missed face.")
        elif self.reader:
            self._say(f"{found} in this frame. Press Play to check the whole video before you share it.",
                      warn=not active)
        else:
            self._say(f"{found}. Click a face to leave it visible, or draw a box over one that was missed.",
                      warn=not active)

    def _update_state(self, info: bool = True) -> None:
        busy = self.worker is not None
        self.video_row.setVisible(self.reader is not None)
        self.play_button.setEnabled(not busy)
        self.people.setVisible(self.reader is not None)
        searched = self.reader is None or (self.file.analysis is not None and self.follower is None)
        self.draw_button.setEnabled(self.frame is not None and searched)
        self.original.setEnabled(self.frame is not None)
        self.add_button.setEnabled(not busy)
        self.remove_button.setEnabled(bool(self.media) and not busy)
        self.export_all_button.setVisible(not busy)
        self.export_all_button.setEnabled(len(self.media) > 1)
        self.export_button.setText("Cancel" if busy else "Export this file...")
        self.export_button.setEnabled(busy or self.file is not None)
        self.progress.setVisible(busy)
        self.spacer.setVisible(not busy)
        if info:
            self._update_info()

    # --- export ---

    def _suffix(self, file: MediaFile) -> str:
        return export_suffix(
            file.path, file.layers, self.video_format.currentData(), self.photo_format.currentData()
        )

    def _last_folder(self) -> Path:
        saved = Path(str(self.settings.value("export_folder", "")) or ".")
        if saved.is_absolute() and saved.is_dir():
            return saved
        return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation))

    def _ready(self, files: list[MediaFile]) -> bool:
        for file in files:
            if not file.layers:
                problem = "has no censoring. Add a layer first."
            elif any(l.effect == "image" and not Path(l.image_path).is_file() for l in file.layers):
                problem = "uses 'Own image' but has no image yet. Upload one first."
            else:
                continue
            QMessageBox.information(self, "PrivCensored", f"{file.path.name} {problem}")
            return False
        return True

    def _export_or_cancel(self) -> None:
        if self.worker:
            self.worker.requestInterruption()
            self.export_button.setEnabled(False)
            return
        if not self.file or not self._ready([self.file]):
            return
        suffix = self._suffix(self.file)
        start = output_path(self.file.path, self._last_folder(), suffix)
        name, _ = QFileDialog.getSaveFileName(self, "Export", str(start), f"{suffix[1:].upper()} (*{suffix})")
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() != suffix:
            target = target.with_name(target.name + suffix)
            if target.exists():  # the window only asked about the name as typed
                target = output_path(target.with_suffix(""), target.parent, suffix)
        self._start([self.file], target, "file")

    def _export_all(self) -> None:
        if not self._ready(self.media):
            return
        box = QMessageBox(self)
        box.setWindowTitle("Export all")
        box.setText(f"How should the {len(self.media)} files be saved?")
        separate = box.addButton("Separate files", QMessageBox.ButtonRole.AcceptRole)
        zipped = box.addButton("One ZIP file", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is separate:
            folder = QFileDialog.getExistingDirectory(self, "Save the files in", str(self._last_folder()))
            if folder:
                self._start(self.media, Path(folder), "folder")
        elif box.clickedButton() is zipped:
            start = output_path("PrivCensored", self._last_folder(), ".zip")
            name, _ = QFileDialog.getSaveFileName(self, "Export as ZIP", str(start), "ZIP (*.zip)")
            if name:
                target = Path(name)
                if target.suffix.lower() != ".zip":
                    target = output_path(target, target.parent, ".zip")
                self._start(self.media, target, "zip")

    def _start(self, files: list[MediaFile], target: Path, mode: str) -> None:
        self._stop_player()
        self.export_folder = target if mode == "folder" else target.parent
        self.settings.setValue("export_folder", str(self.export_folder))
        jobs = [
            Job(f.path, copy_look(f.layers), f.threshold, self._suffix(f),
                None if f.faces is None else [face.scaled(1) for face in f.faces],
                f.analysis and replace(f.analysis), f.outdated,
                self.searcher if self.searcher and self.searcher.path == f.path else None)
            for f in files
        ]
        self.worker = ExportWorker(jobs, target, mode, self.quality.currentData())
        self.worker.progress.connect(self._on_progress)
        self.worker.searched.connect(self._keep_analysis)
        self.worker.finished_all.connect(self._on_finished)
        self.progress.setValue(0)
        self._update_state()
        self.worker.start()

    def _on_progress(self, percent: int, name: str) -> None:
        self.progress.setValue(percent)
        self.progress.setFormat(f"{name}  %p%")

    def _on_finished(self, count: int, notes: list, cancelled: bool) -> None:
        self.worker.wait()
        self.worker = None
        self._search_next()
        self._update_state()
        box = QMessageBox(self)
        box.setWindowTitle("PrivCensored")
        box.setText(
            ("Export cancelled. " if cancelled else "") + f"{count} file{'' if count == 1 else 's'} saved."
        )
        if notes:
            box.setIcon(QMessageBox.Icon.Warning)
            box.setInformativeText("\n".join(notes[:15]))
        box.addButton(QMessageBox.StandardButton.Close)
        show = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole) if count else None
        box.exec()
        if show and box.clickedButton() is show:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.export_folder)))

    def closeEvent(self, event) -> None:
        self._stop_player()
        self._stop_follow()
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
        self._stop_search()
        if self.reader:
            self.reader.close()
        event.accept()


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
