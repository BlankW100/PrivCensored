"""The main window: files on the left, preview in the middle, style on the right."""
from __future__ import annotations

import math
import os
import zlib
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import cv2
from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .. import __version__
from ..body import PARTS
from ..detector import Face, Nudge, same_face
from ..effects import (
    EFFECTS, REGIONS, Layer, apply_layers, face_angle, is_covered, is_moving, layer_areas, layer_covers, points_reliable, split_layers,
    wants_body, wants_faces,
)
from ..engine import forget_gpu_test, remember_gpu_test
from ..media import (
    IMAGE_TYPES, PHOTO_FORMATS, QUALITY, VIDEO_FORMATS, VIDEO_TYPES, VideoReader, expand_paths,
    export_suffix, free_path, is_image, output_path, shrink,
)
from .. import recovery
from ..power import POWER_LEVELS, searches_for, slots, stay_awake, threads_for
from ..tracking import Analysis, join, make_thumb
from ..report import note
from .export_worker import ExportWorker, Job
from .layer_panel import LayerPanel, copy_look
from .options import ModelButton, Options
from .recovery_worker import Saved, Saver, ThumbWorker, stamp_of
from .photo_workers import PhotoFinder, PhotoLoader, Picture, Task
from .people_strip import Card, PeopleStrip
from .player import VIEW_SIDE, Player
from .preview import Cover, Preview
from .timeline import Timeline
from .track_workers import AnalysisWorker, FollowWorker, GpuTestWorker
from .widgets import ComboBox, Slider, keep_focus

DEFAULT_SENSITIVITY = 40
SPEEDS = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
SKIP_SECONDS = 5
MISSING_IMAGE = "Your own image was moved or deleted, so a black cover is shown. Upload it again."
KIND_NAMES = {"face": "Faces", "body": "18+"}


@dataclass
class MediaFile:
    """One file in the list, with its own look and face choices."""

    path: Path
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    sensitivity: int = DEFAULT_SENSITIVITY
    faces: list[Face] = field(default_factory=list)  # photos
    done: frozenset[str] = frozenset()  # photos: searched for "face", "body"
    analysis: Analysis | None = None  # videos, once searched
    outdated: Analysis | None = None  # choices to carry into the next search
    problems: dict[str, str] = field(default_factory=dict)  # kind -> why the search failed
    thumbs: dict[int, object] = field(default_factory=dict)  # photos: person -> small picture
    undo: list = field(default_factory=list)
    round: int = 0  # photos: goes up with every new search

    @property
    def threshold(self) -> float:
        return 1 - self.sensitivity / 100

    @property
    def missing(self) -> tuple[str, ...]:
        """What the look needs but has not been searched for yet."""
        done = self.done if is_image(self.path) else self.analysis.searched if self.analysis else ()
        wanted = {"face": wants_faces(self.layers), "body": wants_body(self.layers)}
        return tuple(kind for kind, want in wanted.items() if want and kind not in done)

    @property
    def waiting(self) -> list[str]:
        """Videos: searches that still have to be started."""
        return [] if is_image(self.path) else [kind for kind in self.missing if kind not in self.problems]

    @property
    def ready(self) -> bool:
        """Videos: are the faces known, so they can be changed by hand?"""
        return self.analysis is not None and "face" not in self.missing

    def summary(self, running: dict[str, int] | None = None) -> str:
        look = " + ".join(f"{REGIONS[l.region]} {EFFECTS[l.effect].split(' (')[0].lower()}" for l in self.layers)
        text = f"{self.path.name}\n{look or 'No censoring'}"
        if is_image(self.path):
            if any(kind in self.problems for kind in self.missing):
                return f"{text}\nSearch failed"
            return f"{text}\n{'Searching...' if self.missing else 'Ready to review'}"
        states = []
        for kind in self.missing:
            if kind in self.problems:
                state = "failed"
            else:
                state = f"{running[kind]}%" if running and kind in running else "waiting"
            states.append(f"{KIND_NAMES[kind]}: {state}")
        state = "  ".join(states) or "Ready to review"
        return f"{text}\n{state}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PrivCensored")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.loader = PhotoLoader(VIEW_SIDE)
        self.loader.loaded.connect(self._on_photo_loaded)
        self.finder = PhotoFinder(self.loader)
        self.finder.found.connect(self._on_photo_searched)
        self.saver = Saver(recovery.vault()) if recovery.vault() else None
        self.thumbs = ThumbWorker()
        self.thumbs.made.connect(self._on_thumbs_made)
        self.save_timer = QTimer(self, singleShot=True, interval=1500)
        self.save_timer.timeout.connect(self._save_session)
        self.media: list[MediaFile] = []  # same order as the list on the left
        self.file: MediaFile | None = None
        self.frame = None  # full size
        self.view = None  # shrunk for the screen
        self.view_scale = 1.0
        self.frame_task: Task | None = None  # the video frame being searched
        self.faces: list[Face] = []
        self.time = 0.0
        self.reader: VideoReader | None = None
        self.player: Player | None = None
        self.worker: ExportWorker | None = None
        self.searchers: dict[tuple[Path, str], AnalysisWorker] = {}  # running searches
        self.follower: FollowWorker | None = None
        self.gpu_tester: GpuTestWorker | None = None

        self.panel = LayerPanel()
        self.panel.changed.connect(self._look_changed)
        self.panel.use_everywhere.connect(self._use_everywhere)
        self.preview = Preview()
        self.preview.selected_changed.connect(self._select)
        self.preview.toggled.connect(self._toggle_person)
        self.preview.drag_started.connect(self._remember)
        self.preview.nudged.connect(self._nudge)
        self.preview.box_drawn.connect(self._add_box)
        self.preview.fullscreen_wanted.connect(self._toggle_fullscreen)

        middle = QHBoxLayout()
        middle.setSpacing(10)
        files_panel = self._files_panel()
        middle.addWidget(files_panel)
        middle.addLayout(self._preview_area(), 1)
        middle.addWidget(self.panel)
        root = self.root = QVBoxLayout()
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)
        root.addLayout(middle, 1)
        export_bar = self._export_bar()
        root.addWidget(export_bar)
        self.around = (files_panel, self.panel, export_bar, self.tools, self.info)  # hidden in full screen
        self.was_maximized = False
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
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._space)
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self._toggle_fullscreen)
        self.leave_key = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._toggle_fullscreen)
        self.leave_key.setEnabled(False)
        QShortcut(QKeySequence.StandardKey.Undo, self, self._undo)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self._arrow(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self._arrow(1))
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.files, self._remove_file)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        keep_focus(self)
        self._update_state()

    # --- keys ---

    def _space(self) -> None:
        """Presses the button that was reached with Tab, or else plays the video."""
        widget = QApplication.focusWidget()
        if isinstance(widget, QAbstractButton) and widget.window() is self:
            widget.click()
        elif isinstance(widget, QComboBox) and widget.window() is self:
            widget.showPopup()
        else:
            self._play_or_pause()

    def _arrow(self, way: int) -> None:
        widget = QApplication.focusWidget()
        if isinstance(widget, QSlider) and widget is not self.timeline and widget.window() is self:
            widget.setValue(widget.value() + way * widget.singleStep())
        else:
            self._skip(way * SKIP_SECONDS)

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
        row = QHBoxLayout()
        row.addWidget(QLabel("Power"))
        self.power = Slider(Qt.Orientation.Horizontal)
        self.power.setAccessibleName("Power")
        self.power.setRange(0, len(POWER_LEVELS) - 1)
        self.power.setPageStep(1)
        self.power.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.power.setTickInterval(1)
        self.power.setToolTip(
            "How much of the processor the search may use. More is faster, but warmer and\n"
            "louder, and other programs get slower. You can change it during a search"
        )
        saved = str(self.settings.value("power", ""))
        self.power.setValue(list(POWER_LEVELS).index(saved if saved in POWER_LEVELS else "Medium"))
        self.power.valueChanged.connect(self._power_changed)
        row.addWidget(self.power, 1)
        box.addLayout(row)
        self.power_text = QLabel(objectName="hint")
        box.addWidget(self.power_text)
        self.options = Options(self.settings, self)
        self.options.gpu.clicked.connect(self._gpu_clicked)
        if self.options.gpu.isChecked():
            remember_gpu_test(self.settings.value("gpu_card", 0, type=int))
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        self.model_button = ModelButton(self.options)
        row.addWidget(self.model_button, 1)
        box.addLayout(row)
        options_button = QPushButton("Options...")
        options_button.clicked.connect(self.options.open)
        box.addWidget(options_button)
        self.again_button = QPushButton("Search again")
        self.again_button.setToolTip("With the model chosen above. Your choices are kept where they still fit")
        self.again_button.clicked.connect(self._detect_again)
        box.addWidget(self.again_button)
        self._show_power()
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
        self.speed = ComboBox()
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
        self.full_button = QPushButton("Full screen")
        self.full_button.setToolTip("F11, or double-click an empty part of the picture. Esc goes back")
        self.full_button.clicked.connect(self._toggle_fullscreen)
        box.addWidget(self.video_row)
        self.people = PeopleStrip()
        self.people.picked.connect(self._pick)
        self.people.details_wanted.connect(self._copy_details)
        self.people.time_clicked.connect(self._go_to_start)
        self.people.toggled.connect(self._toggle_person)
        self.people.all_set.connect(self._cover_everyone)
        box.addWidget(self.people)

        self.tools = QWidget()
        tools = QHBoxLayout(self.tools)
        tools.setContentsMargins(0, 0, 0, 0)
        self.original = QPushButton("Show original")
        self.original.setCheckable(True)
        self.original.toggled.connect(self._show_original)
        self.draw_button = QPushButton("Draw missed box")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip("Drag a box over something that was not found")
        self.draw_button.toggled.connect(self._set_drawing)
        self.draw_button.clicked.connect(self._ask_draw_kind)
        self.draw_kind = "face"  # what the next drawn box covers
        self.sensitivity = Slider(Qt.Orientation.Horizontal)
        self.sensitivity.setAccessibleName("Detection sensitivity")
        self.sensitivity.setToolTip("Higher finds more faces, but may cover things that are not faces")
        self.sensitivity.setRange(20, 80)
        self.sensitivity.setValue(DEFAULT_SENSITIVITY)
        self.sensitivity.setFixedWidth(130)
        self.sensitivity.valueChanged.connect(self._sensitivity_changed)
        tools.addWidget(self.original)
        tools.addWidget(self.draw_button)
        self.undo_button = QPushButton("Undo")
        self.undo_button.setToolTip("Take back the last change to a cover (Ctrl+Z)")
        self.undo_button.clicked.connect(self._undo)
        tools.addWidget(self.undo_button)
        self.reset_button = QPushButton("Reset box")
        self.reset_button.setToolTip("Put the selected cover back where it was found")
        self.reset_button.clicked.connect(self._reset_box)
        tools.addWidget(self.reset_button)
        tools.addStretch(1)
        tools.addWidget(QLabel("Sensitivity"))
        tools.addWidget(self.sensitivity)
        row = QHBoxLayout()
        row.addWidget(self.tools, 1)
        row.addWidget(self.full_button, 0, Qt.AlignmentFlag.AlignRight)
        box.addLayout(row)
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
        box = ComboBox()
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
        self._stop_searches(self.media[row].path)
        self.panel.forget(self.media[row].layers)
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
        if self.detect_timer.isActive() and any(file is self.file for file in self.media):
            self._forget_results(self.file)  # the sensitivity was changed a moment ago
        for timer in (self.seek_timer, self.detect_timer, self.glitch_timer):
            timer.stop()
        if self.reader:
            self.reader.close()
        self.reader = self.file = self.frame_task = None
        self.preview.select(-1)
        self.preview.fit()
        self.people.show_everything()
        self._set_frame(None, [])
        self.time = 0.0
        self.draw_button.setChecked(False)
        self.preview.message = "Drop photos, videos or a folder here"
        if 0 <= row < len(self.media):
            file = self.file = self.media[row]
            self._quietly(self.sensitivity, file.sensitivity)
            note(f"opened {'photo' if is_image(file.path) else 'video'} {row + 1} of {len(self.media)}, needs {file.missing}")
            self._quietly(self.timeline, 0)
            try:
                if is_image(file.path):
                    self.preview.message = f"Opening {file.path.name}..."
                    self._show_photo(self.loader.get(file.path))
                    near = [f.path for f in self.media[row + 1 : row + 2] + self.media[max(0, row - 1) : row]]
                    self.loader.ask([p for p in [file.path, *near] if is_image(p) and not self.loader.get(p)])
                else:
                    self.reader = VideoReader(file.path)
                    self._show_video_frame()
            except Exception as error:
                self.preview.message = f"{file.path.name} could not be opened.\n{error}"
            self.panel.show_look(file.layers, file.path.name)
        else:
            self.panel.show_look([Layer()], "")
        self._render()
        self._show_people()
        self._update_state()
        self._search_photos()

    def _show_photo(self, picture: Picture | None) -> None:
        if picture:
            self._set_frame(picture.pixels, self.file.faces, picture.view)

    def _on_photo_loaded(self, path: Path, picture: Picture | None, problem: str) -> None:
        if not self.file or self.file.path != path or self.frame is not None:
            return  # loaded ahead, or the user went on to another file
        self._show_photo(picture)
        if not picture:
            self.preview.message = f"{path.name} could not be opened.\n{problem}"
        self._render()
        self._show_people()
        self._update_state()

    @staticmethod
    def _quietly(slider: QSlider, value: int) -> None:
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)

    def _set_frame(self, pixels, faces: list[Face], view=None) -> None:
        self.frame, self.faces, self.view = pixels, faces, view
        if pixels is not None:
            if view is None:
                self.view, _ = shrink(pixels, [], VIEW_SIDE)
            self.view_scale = self.view.shape[1] / pixels.shape[1]

    # --- recovery after a crash ---

    def _changed(self) -> None:
        """Something worth keeping changed. Saved a moment later, in the background."""
        if self.saver and not self.save_timer.isActive():
            self.save_timer.start()

    def _save_session(self) -> None:
        files, results = [], {}
        for file in self.media:
            name = None
            if file.analysis:
                drawn = tuple(p.number for p in file.analysis.people if p.drawn)
                kinds = tuple(sorted(file.analysis.searched))
                name = f"video-{zlib.crc32(repr((str(file.path), id(file.analysis), drawn, kinds)).encode()):08x}"
                results[name] = copy(file.analysis)
            files.append(Saved(
                file.path, stamp_of(file.path), [layer.to_dict() for layer in file.layers], file.sensitivity,
                list(file.faces), file.done, name, name and (file.analysis.visible, file.analysis.forced, file.analysis.adjust),
            ))
        self.saver.ask([(files, self.files.currentRow(), results)])

    def bring_back(self) -> bool:
        """After a crash: open the same files with everything that was found."""
        state = recovery.vault() and recovery.vault().read("session")
        if not state or not state[0]:
            return False
        saved, row = state
        wanted = []
        for old in saved:
            if not old.path.is_file():
                continue
            file = MediaFile(old.path, [Layer.from_dict(d) for d in old.layers], old.sensitivity)
            if stamp_of(old.path) == old.stamp:  # else it changed and has to be searched again
                file.faces, file.done = old.faces, old.done
                people = [(face.person, 0.0, face) for face in file.faces]
                if old.analysis and (analysis := recovery.vault().read(old.analysis)):
                    file.analysis = analysis
                    analysis.visible, analysis.forced, analysis.adjust = old.choices
                    people = [(p.number, analysis.times[p.best], p.faces[p.best]) for p in analysis.people]
                if people:
                    wanted.append((file.path, people))
            self.media.append(file)
            item = QListWidgetItem(file.summary())
            item.setToolTip(str(file.path))
            self.files.addItem(item)
        if not self.media:
            return False
        self.thumbs.ask(wanted)
        self.files.setCurrentRow(min(max(row, 0), len(self.media) - 1))
        self._search_next()
        self._update_state()
        note(f"brought back {len(self.media)} files")
        return True

    def _on_thumbs_made(self, path: Path, thumbs: dict) -> None:
        file = self._file_for(path)
        if not file:
            return
        if file.analysis:
            for person in file.analysis.people:
                if person.thumb is None:
                    person.thumb = thumbs.get(person.number)
        else:
            file.thumbs = {**thumbs, **file.thumbs}
        if file is self.file:
            self._show_people()

    # --- looks ---

    def _look_changed(self) -> None:
        if not self.file:
            return
        if not self.worker:  # an export may still be waiting for them
            self._stop_searches(self.file.path, keep=self.file.missing)
        self._show_status(self.file)
        self._search_next()
        self._show_people()
        self._update_state()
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
        self._search_next()
        self._say(f"All {len(self.media)} files now use this look. You can still change each one.")

    # --- faces ---

    def _search_photos(self) -> None:
        """Say what the background should search now, the open file first."""
        large = self.options.large
        tasks = [
            Task(file.path, kind, file.threshold, large, file.round)
            for file in sorted(self.media, key=lambda f: f is not self.file) if is_image(file.path)
            for kind in file.missing if kind not in file.problems
        ]
        if self.frame_task:
            tasks.insert(0, self.frame_task)
        self.finder.ask(tasks)

    def _on_photo_searched(self, task: Task, found: list[Face], thumbs: list, problem: str) -> None:
        if task.frame is not None:
            self._on_frame_searched(task, found)
            return
        file = self._file_for(task.path)
        if not file or task.round != file.round or task.kind not in file.missing:
            return  # removed, turned off or searched again meanwhile
        if problem:
            file.problems[task.kind] = problem
        else:
            # Keep what the user changed by hand, also while this was running.
            known = [f for f in file.faces if (f.kind == "face") == (task.kind == "face")]
            pairs = [(f, t) for f, t in zip(found, thumbs) if not any(same_face(f, old) for old in known)]
            new = self._numbered([f for f, _ in pairs], file.faces)
            file.thumbs.update({face.person: thumb for face, (_, thumb) in zip(new, pairs)})
            file.faces, file.done = file.faces + new, file.done | {task.kind}
            file.undo = [state + new for state in file.undo]
        self._show_status(file)
        if file is self.file and self.frame is not None:
            self._faces_changed()
            self._update_state()

    @staticmethod
    def _numbered(new: list[Face], taken: list[Face]) -> list[Face]:
        start = max((face.person for face in taken), default=0) + 1
        return [replace(face, person=start + i) for i, face in enumerate(new)]

    def _find_in_frame(self, pixels) -> list[Face]:
        """Faces known for the video frame on screen. If the video was not
        searched yet, the background looks at this frame and shows them soon."""
        known = self.file.analysis.faces_at(self.time) if self.file.analysis else []
        if "face" in self.file.missing:
            self.frame_task = Task(self.file.path, "face", self.file.threshold, False, 0, pixels, self.time)
            self._search_photos()
        return known

    def _on_frame_searched(self, task: Task, found: list[Face]) -> None:
        if task is not self.frame_task:
            return  # the user is somewhere else by now
        self.frame_task = None
        if self.file and self.reader and not self.player and "face" in self.file.missing:
            self.faces = self.faces + self._numbered(found, self.faces)
            self._render()
            self._update_info()

    def _sensitivity_changed(self, value: int) -> None:
        if self.file:
            self.file.sensitivity = value
            self._stop_player()
            self.detect_timer.start()

    def _detect_again(self) -> None:
        file = self.file
        if not file:
            return
        self._stop_follow()
        self._forget_results(file)
        self._search_next()
        if self.frame is None:
            return  # still opening, or it cannot be opened
        if self.reader:
            self.faces = self._find_in_frame(self.frame)
        self.preview.select(-1)
        self._faces_changed()
        self._update_state(info=False)

    def _forget_results(self, file: MediaFile) -> None:
        """Search this file anew, but keep everything the user changed by hand."""
        file.undo.clear()
        file.problems = {}
        if is_image(file.path):
            file.faces = [f for f in file.faces if f.manual or not f.enabled or f.forced or f.adjust]
            file.done = frozenset()
            file.thumbs = {f.person: file.thumbs[f.person] for f in file.faces if f.person in file.thumbs}
            file.round += 1
        else:
            self._stop_searches(file.path)
            file.outdated = file.analysis or file.outdated
            file.analysis = None
        self._show_status(file)

    # --- changes by hand ---

    def _remember(self) -> None:
        """Keep the present state, so Undo can come back to it."""
        file = self.file
        file.undo.append(file.analysis.state() if self.reader else list(file.faces))
        del file.undo[:-100]
        self._update_tools()

    def _undo(self) -> None:
        file = self.file
        if not file or not file.undo or self.follower:
            return
        state = file.undo.pop()
        if self.reader:
            file.analysis.restore(state)
        else:
            file.faces = state
        self._faces_changed()

    def _faces_changed(self) -> None:
        """Show the result of any change to who is covered, or where."""
        if self.reader:
            if self.file.ready and not self.player:
                self.faces = self.file.analysis.faces_at(self.time)
        else:
            self.faces = self.file.faces
        self._render()
        self._show_people()
        self._update_info()
        self._update_tools()

    def _change_face(self, person: int, **changes) -> None:
        """Photos: replace one face, so earlier states stay as they were."""
        self.file.faces = [replace(f, **changes) if f.person == person else f for f in self.file.faces]

    def _can_edit(self) -> bool:
        return self.frame is not None and (self.reader is None or self.file.ready)

    def _knows(self, person: int) -> bool:
        """Is this person still there? The row may be a moment behind."""
        if not self.file:
            return False
        if self.reader:
            return any(p.number == person for p in self.file.analysis.people) if self.file.analysis else False
        return any(f.person == person for f in self.file.faces)

    def _toggle_person(self, person: int) -> None:
        if not self._can_edit() or not self._knows(person):
            return
        self._remember()
        face = self._face_of(person)
        if face.manual and self.reader:
            self.file.analysis.remove(person)
        elif face.manual:
            self.file.faces = [f for f in self.file.faces if f.person != person]
        else:
            self._cover([person], not (face.enabled and self._fits(face)))
        self._faces_changed()

    def _face_of(self, person: int) -> Face:
        """This person as a face, with the user's choices."""
        if not self.reader:
            return next(f for f in self.file.faces if f.person == person)
        analysis = self.file.analysis
        found = next(p for p in analysis.people if p.number == person)
        return replace(next(iter(found.faces.values())), person=person, manual=found.drawn,
                       enabled=person not in analysis.visible, forced=person in analysis.forced)

    def _fits(self, face: Face) -> bool:
        """Does the look cover this kind?"""
        return any(layer_covers(layer, face) for layer in self.file.layers)

    def _cover(self, people: list[int], cover: bool) -> None:
        """Cover also what the look leaves out, if that is what was clicked."""
        for person in people:
            face = self._face_of(person)
            if face.manual:
                continue
            forced = cover and (face.forced or not self._fits(face))
            if self.reader:
                analysis = self.file.analysis
                analysis.visible = analysis.visible - {person} if cover else analysis.visible | {person}
                analysis.forced = analysis.forced | {person} if forced else analysis.forced - {person}
            else:
                self._change_face(person, enabled=cover, forced=forced)

    def _cover_everyone(self, cover: bool, shown: list[int]) -> None:
        """Cover or uncover all cards in the row, which may be filtered."""
        shown = [person for person in shown if self._knows(person)]
        if not self._can_edit():
            return
        self._remember()
        self._cover(shown, cover)
        self._faces_changed()

    def _nudge(self, person: int, region: str, nudge: Nudge) -> None:
        if self.reader:
            self.file.analysis.set_nudge(person, region, self.time, nudge)
            self.faces = self.file.analysis.faces_at(self.time)
        else:
            face = next(f for f in self.file.faces if f.person == person)
            self._change_face(person, adjust={**face.adjust, region: nudge})
            self.faces = self.file.faces
        self._update_tools()
        if not self.render_timer.isActive():
            self.render_timer.start()

    def _reset_box(self) -> None:
        person = self.preview.selected
        self._remember()
        if self.reader:
            self.file.analysis.clear_nudges(person)
        else:
            self._change_face(person, adjust={})
        self._faces_changed()

    # --- the row of faces ---

    def _select(self, person: int) -> None:
        """Clicked in the picture."""
        self.people.select(person)
        self._update_tools()
        self._update_info()

    def _copy_details(self, person: int) -> None:
        """Numbers only, so a problem can be reported without showing the picture."""
        if not self._knows(person):
            return
        if self.reader:
            analysis = self.file.analysis
            found = next(p for p in analysis.people if p.number == person)
            lines = [(analysis.times[i], face) for i, face in sorted(found.faces.items())]
            lines = lines[:: max(1, len(lines) // 40)]
        else:
            lines = [(0.0, face) for face in self.file.faces if face.person == person]
        height, width = self.frame.shape[:2]
        text = [f"PrivCensored {__version__}, picture {width}x{height}, sensitivity {self.file.sensitivity}",
                f"{self.file.summary().splitlines()[1]}", "time  x y w h  tilt  score  eyes clear"]
        text += [
            f"{time:.2f}  {face.x:.0f} {face.y:.0f} {face.box_w:.0f} {face.box_h:.0f}  "
            f"{math.degrees(face_angle(face)):.0f}  {face.score:.2f}  {'yes' if points_reliable(face) else 'no'}"
            for time, face in lines
        ]
        QApplication.clipboard().setText("\n".join(text))
        self._say("Details copied. They hold only numbers, no picture and no file name.")

    def _go_to(self, index: int) -> None:
        """Show one frame of the open video."""
        self._stop_player()
        self.resume = False
        self._quietly(self.timeline, self._place(self.file.analysis.times[index]))
        self._show_video_frame(self.file.analysis.times[index])

    def _place(self, time: float) -> int:
        """Where a moment is on the timeline."""
        return round(time / self.reader.duration * 1000) if self.reader.duration else 0

    def _go_to_start(self, person: int) -> None:
        if not self._knows(person):
            return
        found = next(p for p in self.file.analysis.people if p.number == person)
        self.preview.select(person)
        self.people.select(person)
        self._go_to(found.seen[0])
        self._update_tools()

    def _pick(self, person: int) -> None:
        """Clicked in the row. In a video, go to a moment that shows them."""
        if not self._knows(person):
            return
        if self.preview.selected == person:
            person = -1
        self.preview.select(person)
        self.people.select(person)
        if self.reader and person >= 0 and not self.player:
            analysis = self.file.analysis
            found = next(p for p in analysis.people if p.number == person)
            if analysis.index_at(self.time) not in found.faces:
                self._go_to(found.best)
        self._update_tools()
        self._update_info()

    def _wanted(self, kind: str) -> bool:
        """Is this kind covered by any layer? If not, there is no use listing it."""
        return wants_faces(self.file.layers) if kind == "face" else wants_body(self.file.layers)

    def _show_people(self) -> None:
        file = self.file
        self.people.setVisible(self.frame is not None)
        if self.frame is None:
            return
        if not (wants_faces(file.layers) or wants_body(file.layers)):
            self.people.show_text("Nothing to search for. Turn on Faces or 18+ body parts at the top right.")
        elif not self.reader:
            cards = [
                Card(f.person, _name(f.kind, n, f.manual), file.thumbs.get(f.person), is_covered(f, file.layers),
                     f.manual, kind=f.kind, left_out=not self._fits(f))
                for n, f in enumerate(file.faces, 1) if self._wanted(f.kind)
            ]
            if cards or not file.missing:
                self.people.show_cards(cards, self.preview.selected, self._search_note(file))
            else:
                self.people.show_text(self._search_note(file))
        elif file.analysis:
            analysis = file.analysis
            cards = []
            for n, p in enumerate(sorted(analysis.people, key=lambda p: p.kind != "face"), 1):
                if self._wanted(p.kind):
                    name = _name(p.kind, n, p.drawn)
                    start, end = (_clock(analysis.times[i]) for i in p.seen)
                    face = self._face_of(p.number)
                    when = start if start == end else f"{start} - {end}"
                    cards.append(Card(
                        p.number, name, p.thumb, is_covered(face, file.layers), p.drawn, f"{name}, seen {when}",
                        kind=p.kind, left_out=not self._fits(face), time=when,
                    ))
            self.people.show_cards(cards, self.preview.selected, self._search_note(file))
        else:
            self.people.show_text(f"{self._search_note(file)}  You can work on other files meanwhile.")

    def _search_note(self, file: MediaFile) -> str:
        notes = []
        for kind in file.missing:
            what = "faces" if kind == "face" else "18+ parts"
            searcher = self.searchers.get((file.path, kind))
            if kind in file.problems:
                notes.append(f"The search for {what} stopped: {file.problems[kind]}")
            elif is_image(file.path):
                notes.append(f"Searching for {what}...")
            elif searcher:
                notes.append(f"Searching for {what}... {int(searcher.part * 100)}%")
            else:
                notes.append(f"Waiting to search for {what}.")
        return "  ".join(notes)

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
        self._remember()
        face = replace(Face.from_box(*box), kind=self.draw_kind)
        face = self._numbered([face], self.file.faces)[0]
        self.file.thumbs[face.person] = make_thumb(self.frame, face)
        self.file.faces = self.file.faces + [face]
        self.preview.select(face.person)
        self._faces_changed()

    def _ask_draw_kind(self, on: bool) -> None:
        """Which kind of thing was missed? Asked only if there is a choice."""
        if not on:
            return
        self.draw_kind = "face"
        if not wants_body(self.file.layers):
            return
        menu = QMenu(self)
        menu.addAction("What was missed?").setEnabled(False)
        for kind, name in {"face": "Face", **PARTS}.items():
            if self._wanted(kind):
                menu.addAction(name).setData(kind)
        chosen = menu.exec(self.draw_button.mapToGlobal(self.draw_button.rect().bottomLeft()))
        if chosen:
            self.draw_kind = chosen.data()
            self._update_info()
        else:
            self.draw_button.setChecked(False)

    # --- people in videos ---

    def _show_power(self) -> None:
        level = list(POWER_LEVELS)[self.power.value()]
        slots.set_limit(threads_for(level))
        self.power_text.setText(f"{level}: up to {slots.limit} of {os.cpu_count() or slots.limit} threads")

    def _power_changed(self, value: int) -> None:
        self.settings.setValue("power", list(POWER_LEVELS)[value])
        self._show_power()
        self._search_next()

    def _gpu_clicked(self, on: bool) -> None:
        self.settings.setValue("gpu", on)
        if on and not self.gpu_tester:
            forget_gpu_test()
            self.options.gpu.setEnabled(False)
            self.options.show_test(0, "Starting")
            self.gpu_tester = GpuTestWorker()
            self.gpu_tester.advanced.connect(self.options.show_test)
            self.gpu_tester.ready.connect(self._gpu_tested)
            self.gpu_tester.start()

    def _gpu_tested(self, test) -> None:
        self.gpu_tester.wait()
        self.gpu_tester = None
        self.options.gpu.setEnabled(True)
        self.options.gpu.setChecked(test.usable)
        self.settings.setValue("gpu", test.usable)
        self.settings.setValue("gpu_card", test.card)
        text = test.text + (" It is used for videos you search from now on." if test.usable else "")
        self.options.show_test_result(text)
        if not self.options.isVisible():
            QMessageBox.information(self, "PrivCensored", text)

    def _search_next(self) -> None:
        """Start as many searches as allowed, the open file first."""
        self._search_photos()
        if self.worker:
            return
        waiting = [
            (file, kind) for file in self.media for kind in file.waiting
            if (file.path, kind) not in self.searchers
        ]
        waiting.sort(key=lambda item: item[0] is not self.file)
        if self._nothing_runs():
            # Searches spread their pictures over the threads themselves.
            # Everything else is fastest when OpenCV does that.
            cv2.setNumThreads(1 if waiting else -1)
        for file, kind in waiting[: max(0, searches_for(slots.limit) - len(self.searchers))]:
            searcher = AnalysisWorker(file.path, kind, file.threshold, self.options.setup())
            self.searchers[file.path, kind] = searcher
            searcher.progress.connect(self._on_search_progress)
            searcher.ready.connect(self._on_search_done)
            searcher.failed.connect(self._on_search_failed)
            self._show_status(file)
            note(f"video search started: {kind}, {searcher.setup}, {slots.limit} threads")
            searcher.start()
        self._stay_awake()

    def _nothing_runs(self) -> bool:
        """OpenCV's number of threads must not change while something uses it."""
        return not (
            self.searchers or self.player or self.worker or self.follower or self.finder.busy or self.loader.busy
            or AnalysisWorker.any_ending()
        )

    def _stay_awake(self) -> None:
        stay_awake(bool(self.searchers or self.worker))

    def _stop_searches(self, path: Path, keep: tuple[str, ...] = ()) -> None:
        for kind in KIND_NAMES.keys() - set(keep):
            searcher = self.searchers.pop((path, kind), None)
            if searcher:
                searcher.stop_soon()

    def _finished_search(self) -> AnalysisWorker | None:
        """The search that sent this signal, unless it was stopped meanwhile."""
        searcher = self.sender()
        if searcher is None:  # it was stopped a moment ago
            return
        if self.searchers.get((searcher.path, searcher.kind)) is not searcher:
            return None
        searcher.wait()
        return self.searchers.pop((searcher.path, searcher.kind))

    def _stop_follow(self) -> None:
        follower, self.follower = self.follower, None
        if follower:
            follower.stop_soon()

    def _file_for(self, path: Path) -> MediaFile | None:
        return next((file for file in self.media if file.path == path), None)

    def _show_status(self, file: MediaFile) -> None:
        running = {
            kind: int(self.searchers[file.path, kind].part * 100)
            for kind in KIND_NAMES if (file.path, kind) in self.searchers
        }
        self.files.item(self.media.index(file)).setText(file.summary(running))
        self._changed()
        if file is self.file and self.frame is not None and file.missing:
            self._show_people()

    def _on_search_progress(self, _percent: int) -> None:
        searcher = self.sender()
        if searcher is None:  # it was stopped a moment ago
            return
        file = self._file_for(searcher.path)
        if file and self.searchers.get((searcher.path, searcher.kind)) is searcher:
            self._show_status(file)

    def _on_search_failed(self, text: str) -> None:
        searcher = self._finished_search()
        if not searcher:
            return
        file = self._file_for(searcher.path)
        if file:
            file.problems[searcher.kind] = text
            self._show_status(file)
        self._search_next()

    def _on_search_done(self, found) -> None:
        searcher = self._finished_search()
        if not searcher:
            return
        self._keep_analysis(searcher.path, searcher.kind, found)
        note(f"video search finished: {searcher.kind}")
        self._search_next()
        if not self.searchers and not self.isActiveWindow():
            QApplication.alert(self)  # flash the taskbar button

    def _keep_analysis(self, path: Path, kind: str, found: Analysis) -> None:
        file = self._file_for(path)
        if not file or (file.analysis and kind in file.analysis.searched):
            return
        file.analysis = join(file.analysis, found, kind, file.outdated)
        if not file.missing:
            file.outdated = None
        self._show_status(file)
        if file is self.file:
            if self.player:
                self.player.faces_at = self._faces_at()
            self._faces_changed()
            self._update_state()

    def _faces_at(self):
        """For playback: tracked faces, or None to search while playing."""
        if self.file.analysis and "face" not in self.file.missing:
            return self.file.analysis.faces_at
        return None if self.file.missing else lambda _time: []

    def _follow(self, box) -> None:
        self.follower = FollowWorker(self.file.path, self.file.analysis, self.time, box, self.draw_kind)
        self.follower.ready.connect(self._on_followed)
        self.follower.failed.connect(self._on_follow_failed)
        self._update_state(info=False)
        self._say("Following the box through the video...")
        self.follower.start()

    def _on_follow_failed(self, text: str) -> None:
        if self.follower and self.sender() is self.follower:
            self.follower = None
            self._update_state(info=False)
            self._say(f"The box could not be followed: {text}", warn=True)

    def _on_followed(self, faces: dict, thumb) -> None:
        if not self.follower or self.sender() is not self.follower:
            return
        self.follower.wait()
        self.follower = None
        analysis = self.file.analysis
        self._remember()
        person = analysis.add_drawn(faces, thumb)
        self.preview.select(person.number)
        self._faces_changed()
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

    def _show_video_frame(self, time: float | None = None) -> None:
        if not self.reader:
            return
        if self.resume and not self.timeline.isSliderDown():
            self.resume = False
            self._play_or_pause()
            return
        self.time = self.reader.duration * self.timeline.value() / 1000 if time is None else time
        try:
            pixels = self.reader.frame_at(self.time)
        except Exception as error:
            self._say(f"This part of the video could not be read: {error}", warn=True)
            return
        self.time = self.reader.position  # the exact frame that is shown
        self._set_frame(pixels, self._find_in_frame(pixels))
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
                             self._faces_at(), self.speed.currentData())
        self.player.show_original = self.original.isChecked()
        self.player.frame_ready.connect(self._on_play_frame)
        self.player.failed.connect(lambda text: self._say(f"Playback stopped: {text}", warn=True))
        self.player.finished.connect(self._on_play_end)
        self.play_button.setText("Pause")
        self._say("Playing the preview without sound. The export keeps the sound.")
        self.player.start()

    def _on_play_frame(self, picture, time: float, faces: list) -> None:
        if not self.player or self.sender() is not self.player:
            return
        self.time = time
        self.preview.set_frame(picture, faces, [], False)
        self._quietly(self.timeline, self._place(time))
        self._show_clock()
        self.player.shown()

    def _on_play_end(self) -> None:
        player = self.player
        if player is None or self.sender() is not player:
            return
        self.player = None
        self.play_button.setText("Play")
        if player.at_end:  # the last picture can be edited, and Play starts again
            self._show_video_frame(self.time)
            self._quietly(self.timeline, self.timeline.maximum())
        else:
            self._render()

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
            except (OSError, ValueError):  # the own image is gone: never show what is below it
                safe = [replace(layer, effect="cover") if layer.effect == "image" else layer
                        for layer in self.file.layers]
                picture = apply_layers(picture, faces, safe, time)
                self.panel.badge.setText("Own image is missing")
                self._say(MISSING_IMAGE, warn=True)
        faces = [f for f in faces if self._wanted(f.kind)] if self.file else []
        self.preview.set_frame(picture, faces, self._covers(faces), self._can_edit())
        if moving != self.glitch_timer.isActive():
            self.glitch_timer.start() if moving else self.glitch_timer.stop()

    def _covers(self, faces: list[Face]) -> list[Cover]:
        """Outlines of what is drawn, for dragging. Layers on one spot share one."""
        covers, seen = [], set()
        for layer in split_layers(self.file.layers):
            if layer.region not in seen:
                seen.add(layer.region)
                for face, areas in layer_areas(faces, layer):
                    nudge = face.adjust.get(layer.region, Nudge())
                    covers += [Cover(face.person, layer.region, area, nudge) for area in areas]
        return covers

    def _say(self, text: str, warn: bool = False) -> None:
        self.info.setText(text)
        self.info.setProperty("warn", warn)
        self.info.style().unpolish(self.info)
        self.info.style().polish(self.info)

    def _update_info(self) -> None:
        if self.frame is None:
            self._say("Everything stays on this PC. Your originals are never changed.")
            return
        if not self.reader and self.file.missing and not self.preview.drawing and self.preview.selected < 0:
            self._say("Searching this photo in the background. You can already open other files.")
            return
        if any(_image_gone(layer) for layer in self.file.layers):
            self._say(MISSING_IMAGE, warn=True)
            return
        listed = [face for face in self.faces if self._wanted(face.kind)]
        active = sum(is_covered(face, self.file.layers) for face in listed)
        rest = f", {len(listed) - active} visible" if active < len(listed) else ""
        where = " in this frame" if self.reader else ""
        if self.preview.drawing:
            what = {"face": "face", **PARTS}[self.draw_kind].lower()
            self._say(f"Drag a box over the missed {what}.")
        elif self.preview.selected >= 0 and self._can_edit():
            text = "Drag the cover to move it, a square to resize it, or the round handle to turn it."
            if self.reader:
                text += " The change follows the person. Change it again at another moment to blend between the two."
            self._say(text)
        elif self.reader:
            self._say(f"{active} covered{rest}{where}. Press Play to check the whole video before you share it.",
                      warn=not active)
        else:
            self._say(f"{active} covered{rest}. Click a face to adjust its cover, or double-click to uncover it.",
                      warn=not active)

    def _update_tools(self) -> None:
        self._changed()  # called after everything the user does
        file, person = self.file, self.preview.selected
        editable = bool(file) and self._can_edit() and self.follower is None
        self.undo_button.setEnabled(editable and bool(file.undo))
        changed = False
        if editable and person >= 0:
            changed = person in file.analysis.adjust if self.reader else any(
                f.person == person and f.adjust for f in file.faces
            )
        self.reset_button.setEnabled(changed)

    def _update_state(self, info: bool = True) -> None:
        busy = self.worker is not None
        self.video_row.setVisible(self.reader is not None)
        self.play_button.setEnabled(not busy)
        self._update_tools()
        searched = self.reader is None or (self.file.ready and self.follower is None)
        self.draw_button.setEnabled(self.frame is not None and searched)
        self.original.setEnabled(self.frame is not None)
        self.add_button.setEnabled(not busy)
        self.remove_button.setEnabled(bool(self.media) and not busy)
        self.again_button.setEnabled(self.file is not None and not busy)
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
                problem = "has no censoring. Turn on Faces or 18+ body parts first."
            elif any(l.effect == "image" and not l.image_path for l in file.layers):
                problem = "uses 'Own image' but has no image yet. Upload one first."
            elif any(_image_gone(l) for l in file.layers):
                problem = "uses an own image that was moved or deleted. Upload it again, or choose another style."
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
            # The window only asked about the name as typed, so never replace a file.
            target = free_path(target.parent, target.name, suffix)
        if any(target.resolve() == file.path.resolve() for file in self.media):
            QMessageBox.information(self, "PrivCensored", f"{target.name} is one of the files in your list, and "
                                    "originals are never replaced. Choose another name.")
            return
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
                    target = free_path(target.parent, target.name, ".zip")
                self._start(self.media, target, "zip")

    def _start(self, files: list[MediaFile], target: Path, mode: str) -> None:
        self._stop_player()
        self.export_folder = target if mode == "folder" else target.parent
        self.settings.setValue("export_folder", str(self.export_folder))
        jobs = [
            Job(
                f.path, copy_look(f.layers), f.threshold, self._suffix(f), f.missing, f.faces,
                f.analysis and replace(f.analysis), f.outdated,
                {kind: self.searchers[f.path, kind] for kind in f.missing if (f.path, kind) in self.searchers},
                self.options.setup(),
            )
            for f in files
        ]
        self.worker = ExportWorker(jobs, target, mode, self.quality.currentData())
        self.worker.progress.connect(self._on_progress)
        self.worker.searched.connect(self._keep_analysis)
        self.worker.finished_all.connect(self._on_finished)
        self.progress.setValue(0)
        self._update_state()
        note(f"export started: {len(jobs)} files, {mode}")
        self.worker.start()
        self._stay_awake()

    def _on_progress(self, percent: int, name: str) -> None:
        self.progress.setValue(percent)
        self.progress.setFormat(f"{name}  %p%")

    def _on_finished(self, count: int, notes: list, cancelled: bool) -> None:
        self.worker.wait()
        self.worker = None
        note(f"export ended: {count} saved, {len(notes)} notes")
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

    def _toggle_fullscreen(self) -> None:
        """Only the picture and its controls, over the whole screen."""
        full = not self.leave_key.isEnabled()
        self.leave_key.setEnabled(full)
        for widget in self.around:
            widget.setVisible(not full)
        self.people.setMaximumHeight(0 if full else 16777215)
        margin = 4 if full else 10
        self.root.setContentsMargins(margin, margin, margin, margin)
        self.full_button.setText("Leave full screen" if full else "Full screen")
        if full:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        elif self.was_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        self.preview.setFocus()

    def closeEvent(self, event) -> None:
        if self.worker and self.isVisible() and QMessageBox.question(
            self, "PrivCensored", "An export is still running. Stop it and close?"
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        self.hide()  # the rest can take a moment
        self.save_timer.stop()
        for worker in (self.saver, self.thumbs, self.loader):
            if worker:
                worker.end()
        self.finder.end()
        self._stop_player()
        self._stop_follow()
        if self.options.engine_worker:
            self.options.engine_worker.wait()
        if self.gpu_tester:
            self.hide()
            self.gpu_tester.wait()
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
        for searcher in self.searchers.values():
            searcher.requestInterruption()
        for path, _ in list(self.searchers):
            self._stop_searches(path)
        AnalysisWorker.wait_for_all()
        if self.reader:
            self.reader.close()
        event.accept()


def _image_gone(layer: Layer) -> bool:
    return layer.effect == "image" and bool(layer.image_path) and not Path(layer.image_path).is_file()


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def _name(kind: str, number: int, drawn: bool) -> str:
    if kind == "face":
        return "Drawn" if drawn else f"Face {number}"
    return PARTS[kind]
