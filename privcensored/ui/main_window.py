"""The main window: what was found on the left, the picture in the middle, the look on the right,
the lanes of a video below, and the files along the bottom.

Its larger parts live in `searches.py`, `playback.py`, `export_window.py` and `session.py`.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from time import monotonic, perf_counter

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar,
    QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import __version__, recovery
from ..body import PARTS
from ..detector import Face, Nudge
from ..effects import (
    Layer, apply_layers, drop_looks, face_angle, general_layers, is_covered, is_moving, layer_areas, points_reliable,
    split_layers,
)
from ..engine import remember_gpu_test
from ..media import IMAGE_TYPES, VIDEO_TYPES, VideoReader, expand_paths, shrink
from ..report import note
from ..tracking import make_thumb
from .export_window import Exporting, ExportWindow, image_gone
from .export_worker import ExportWorker
from .file_strip import FileStrip, PictureTask, StripPainter
from .found_list import SIDE, FoundList
from .icons import DARK, icon
from .lanes import FIRST_HEIGHT, WhoAndWhen
from .live_page import LivePage
from .look_panel import LookPanel
from .model import KIND_NAMES, MediaFile, copy_look
from .moments import Moments
from .options import ModelButton, Options
from .photo_workers import PhotoFinder, PhotoLoader, Picture, Task
from .playback import SKIP_SECONDS, Playback
from .player import VIEW_SIDE, Player
from .preview import Cover, Preview
from .recovery_worker import Saver, ThumbWorker
from .search_panel import HowMuch, SearchPage
from .searches import Searches
from .session import Session
from .shortcuts import ShortcutSheet
from .track_workers import AnalysisWorker, FollowWorker, GpuTestWorker
from .transport import Transport
from .widgets import Segments, button, finish_typing, keep_focus, restyle

MISSING_IMAGE = "Your own image was moved or deleted, so a black cover is shown. Upload it again."
SAME_CHANGE = 1.0  # seconds in which more of the same change is one step for Undo
LEAST_STAGE = 268  # height the picture and its controls keep when the lanes are made higher


class MainWindow(Searches, Playback, Moments, Exporting, Session, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PrivCensored")
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.loader = PhotoLoader(VIEW_SIDE)
        self.loader.loaded.connect(self._on_photo_loaded)
        self.finder = PhotoFinder(self.loader)
        self.finder.found.connect(self._on_photo_searched)
        self.strip_painter = StripPainter(self.loader)
        self.strip_painter.made.connect(self._on_strip_picture)
        self.strip_tasks: dict[Path, PictureTask] = {}  # small pictures that still have to be made
        self.saver = Saver(recovery.vault()) if recovery.vault() else None
        self.thumbs = ThumbWorker()
        self.thumbs.made.connect(self._on_thumbs_made)
        self.media: list[MediaFile] = []  # same order as the files along the bottom
        self.file: MediaFile | None = None
        self.frame = None  # full size
        self.view = None  # shrunk for the screen
        self.view_scale = 1.0
        self.frame_task: Task | None = None  # the video frame being searched
        self.faces: list[Face] = []
        self.chosen: list[int] = []  # people chosen in the list, the picture or the lanes
        self.last_change = (None, "", 0.0)  # file, what and when, see _look_changing
        self.time = 0.0
        self.target: float | None = None
        self.resume = False  # keep playing once the playhead is let go
        self.ended = False  # played to the end, so Play starts from the beginning
        self.reader: VideoReader | None = None
        self.player: Player | None = None
        self.worker: ExportWorker | None = None
        self.searchers: dict[tuple[Path, str], AnalysisWorker] = {}  # running searches
        self.follower: FollowWorker | None = None
        self.gpu_tester: GpuTestWorker | None = None
        self.draw_kind = "face"  # what the next drawn box covers

        self.save_timer = self._timer(1500, self._save_session)
        self.render_timer = self._timer(30, self._render)
        self.seek_timer = self._timer(60, self._arrive)
        self.detect_timer = self._timer(250, self._detect_again)
        self.strip_timer = self._timer(300, lambda: self.strip_painter.ask(self._strip_order()))
        self.glitch_timer = QTimer(self, interval=70)  # keeps a moving glitch moving
        self.glitch_timer.timeout.connect(self._render)

        self.options = Options(self.settings, self)
        self.options.gpu.clicked.connect(self._gpu_clicked)
        if self.options.gpu.isChecked():
            remember_gpu_test(self.settings.value("gpu_card", 0, type=int))
        self.export_window = ExportWindow(self.settings, self)
        self._build()
        self.full = self.was_maximized = False
        self._update_state()

    def _timer(self, milliseconds: int, then) -> QTimer:
        timer = QTimer(self, singleShot=True, interval=milliseconds)
        timer.timeout.connect(then)
        return timer

    # --- layout ---

    def _build(self) -> None:
        self.search_page = SearchPage(self.settings, self.options)
        self.sensitivity = self.search_page.sensitivity
        self.sensitivity.valueChanged.connect(self._sensitivity_changed)
        self.search_page.again.clicked.connect(self._detect_again)
        self.search_page.power_changed.connect(self._search_next)
        self.panel = LookPanel(self.settings, self.search_page)
        self.panel.search.show_summary(self.search_page.summary)
        self.search_page.summary_changed.connect(self.panel.search.show_summary)
        self.panel.changing.connect(self._look_changing)
        self.panel.settled.connect(self._look_settled)
        self.panel.changed.connect(self._look_changed)
        self.panel.use_everywhere.connect(self._use_everywhere)

        self.who = WhoAndWhen(self.settings.value("lanes_open", True, type=bool),
                              self.settings.value("lanes_height", FIRST_HEIGHT, type=int))
        self.lanes = self.who.lanes
        self.lanes.seek.connect(self._seek)
        self.lanes.grabbed.connect(self._drag_started)
        self.lanes.dropped.connect(self._drag_ended)
        self.lanes.picked.connect(self._picked_in_lanes)
        self.lanes.toggled.connect(self._toggle_person)
        self.who.height_changed.connect(self._lanes_changed)
        self._connect_moments()

        self.header, self.left, self.strip = self._header(), self._left(), self._strip()
        top = QHBoxLayout()
        top.setSpacing(0)
        top.addWidget(self.left)
        top.addWidget(self._stage(), 1)
        column = QVBoxLayout()
        column.setSpacing(0)
        column.addLayout(top, 1)
        column.addWidget(self.who)
        middle = QHBoxLayout()
        middle.setSpacing(0)
        middle.addLayout(column, 1)
        middle.addWidget(self.panel)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        files = QWidget()
        inside = QVBoxLayout(files)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(0)
        inside.addLayout(middle, 1)
        inside.addWidget(self.strip)
        self.live_page = LivePage(self.settings)
        self.live_page.changed.connect(self._camera_changed)
        self.pages = QStackedWidget()
        self.pages.addWidget(files)
        self.pages.addWidget(self.live_page)
        root.addWidget(self.header)
        root.addWidget(self.pages, 1)
        self.setCentralWidget(body)
        self.around = (self.header, self.left, self.panel, self.strip)  # hidden in full screen
        keep_focus(self)

        screen = QGuiApplication.primaryScreen().availableSize()
        self.setMinimumSize(min(1080, screen.width()), min(620, screen.height() - 40))
        self.resize(min(1440, screen.width() - 40), min(900, screen.height() - 60))
        self.preview.setFocus()
        if saved := self.settings.value("window"):
            self.restoreGeometry(saved)

    def _header(self) -> QFrame:
        header = QFrame(objectName="header")
        header.setFixedHeight(48)
        row = QHBoxLayout(header)
        row.setContentsMargins(16, 0, 16, 0)
        row.setSpacing(10)
        row.addWidget(QLabel("PrivCensored", objectName="title"))
        self.places = Segments({"files": "Files", "live": "Live camera"}, "Work on")
        self.places.setToolTip("Photos and videos (Ctrl+1), or the live camera (Ctrl+2)")
        self.places.setFixedWidth(220)
        self.places.show_value("files")
        self.places.chosen.connect(self._open_place)
        row.addWidget(self.places)
        self.promise = QLabel("Offline. Your originals are never changed.", objectName="hint")
        row.addWidget(self.promise)
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Export")
        row.addWidget(self.progress, 1)
        self.spacer = QWidget()
        row.addWidget(self.spacer, 1)
        self.model_button = ModelButton(self.options)
        self.model_button.setMinimumWidth(172)
        options = button("Options", "options", "Models, graphics card and the error log")
        options.clicked.connect(self.options.open)
        self.keys_button = button("Shortcuts", "keys", "Keyboard shortcuts (?)")
        self.keys_button.clicked.connect(self._show_shortcuts)
        self.export_button = QPushButton("Export", objectName="primary")
        self.export_button.setToolTip("Ctrl+E")
        self.export_button.setMinimumWidth(80)
        self.export_button.clicked.connect(self._export_or_cancel)
        for one in (self.model_button, options, self.keys_button, self.export_button):
            row.addWidget(one)
        return header

    def _open_place(self, place: str) -> None:
        """Files or live camera. The camera goes on while files are open, and the other way round."""
        live = place == "live"
        if live and not self.at_live and self.live_page.camera.currentData() is None:
            self.live_page.look_for_cameras()
        self.places.show_value(place)
        if live and self.player:
            self._play_or_pause()
        self.pages.setCurrentWidget(self.live_page if live else self.pages.widget(0))
        self._update_state()
        self._make_room()
        finish_typing()
        (self.live_page.feed if live else self.preview).setFocus()

    @property
    def at_live(self) -> bool:
        return self.pages.currentWidget() is self.live_page

    def _camera_changed(self) -> None:
        on = self.live_page.on
        tab = self.places.buttons["live"]
        tab.setText("\u25cf Camera is on" if on else "Live camera")
        restyle(tab, live=on)
        self._stay_awake()
        self._search_next()

    def _left(self) -> QFrame:
        left = QFrame(objectName="left")
        box = QVBoxLayout(left)
        box.setContentsMargins(10, 10, 2, 8)
        box.setSpacing(8)
        self.found = FoundList()
        self.found.chosen.connect(self._picked)
        self.found.toggled.connect(self._toggle_person)
        self.found.time_clicked.connect(self._go_to_start)
        self.found.details_wanted.connect(self._copy_details)
        self.found.remove_wanted.connect(lambda person: self._remove_drawn([person]))
        self.found.cover_wanted.connect(self._cover_everyone)
        box.addWidget(self.found, 1)
        self.draw_button = button("Draw a missed one", "draw", "Drag a box over something that was not found (D)",
                                  checkable=True)
        self.draw_button.setIcon(icon("draw", checked=DARK))
        self.draw_button.toggled.connect(self._set_drawing)
        self.draw_button.clicked.connect(self._ask_draw_kind)
        below = QVBoxLayout()
        below.setContentsMargins(0, 0, SIDE, 0)
        below.setSpacing(8)
        below.addWidget(self.draw_button)
        self.how_much = HowMuch()
        self.how_much.chosen.connect(self.sensitivity.setValue)
        below.addWidget(self.how_much)
        box.addLayout(below)
        return left

    def _stage(self) -> QFrame:
        stage = QFrame(objectName="stage")
        box = QVBoxLayout(stage)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.preview = Preview()
        self.preview.selected_changed.connect(lambda person: self._choose([person] if person >= 0 else []))
        self.preview.toggled.connect(self._toggle_here)
        self.preview.drag_started.connect(self._remember)
        self.preview.drag_ended.connect(self._faces_changed)
        self.preview.nudged.connect(self._nudge)
        self.preview.box_drawn.connect(self._add_box)
        self.preview.fullscreen_wanted.connect(self._toggle_fullscreen)
        inside = QVBoxLayout()
        inside.setContentsMargins(12, 12, 12, 0)
        inside.addWidget(self.preview, 1)
        box.addLayout(inside, 1)
        self.info = QLabel(objectName="info")
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(28)
        box.addWidget(self.info)
        bar = self.transport = Transport()
        bar.play.clicked.connect(self._play_or_pause)
        bar.skip_back.clicked.connect(lambda: self._skip(-SKIP_SECONDS))
        bar.skip_next.clicked.connect(lambda: self._skip(SKIP_SECONDS))
        bar.frame_back.clicked.connect(lambda: self._step(-1))
        bar.frame_next.clicked.connect(lambda: self._step(1))
        bar.clock.typed.connect(self._seek)
        bar.speed.activated.connect(self._speed_changed)
        bar.undo.clicked.connect(self._undo)
        bar.redo.clicked.connect(self._redo)
        bar.reset.clicked.connect(self._reset_box)
        bar.before.toggled.connect(self._show_original)
        bar.smaller.clicked.connect(lambda: self.preview.zoom_by(1 / 1.3))
        bar.larger.clicked.connect(lambda: self.preview.zoom_by(1.3))
        bar.fit.clicked.connect(self.preview.fit)
        bar.full.clicked.connect(self._toggle_fullscreen)
        self.preview.zoomed.connect(bar.show_zoom)
        bar.show_zoom(1.0)
        box.addWidget(bar)
        return stage

    def _strip(self) -> QFrame:
        strip = QFrame(objectName="strip")
        row = QHBoxLayout(strip)
        row.setContentsMargins(16, 6, 16, 6)
        row.setSpacing(10)
        self.files = FileStrip()
        self.files.currentRowChanged.connect(self._open_row)
        self.files.remove_wanted.connect(self._remove_file)
        self.add_button = button("Add files", "plus", "Or drop photos, videos or a folder on the window")
        self.add_button.setObjectName("add")
        self.add_button.setFixedSize(108, 88)
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button = button("Remove", tip="Take the open file off the list (Delete). The file itself "
                                    "stays on your PC", name="Remove the open file from the list")
        self.remove_button.clicked.connect(self._remove_file)
        self.files_text = QLabel(objectName="hint")
        self.files_text.setAlignment(Qt.AlignmentFlag.AlignRight)
        side = QVBoxLayout()
        side.addStretch(1)
        side.addWidget(self.files_text)
        side.addWidget(self.remove_button)
        side.addStretch(1)
        row.addWidget(self.add_button)
        row.addWidget(self.files, 1)
        row.addLayout(side)
        return strip

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._make_room()

    def _make_room(self) -> None:
        """Share the window between its parts."""
        width, low = self.width(), self.height() < 820
        left, right = (226, 286) if width < 1240 else (236, 296) if width < 1700 else (250, 328)
        self.left.setFixedWidth(left)
        self.panel.setFixedWidth(right)
        self.live_page.set_room(left, right)
        self.lanes.left = left if not self.full else 60
        self.promise.setVisible(width >= 1400 and not self.worker)
        self.found.set_low(low)
        self.how_much.set_low(low)
        height = self.height() - (0 if self.full else 48 + self.strip.sizeHint().height())
        self.who.set_room(max(0, height - max(LEAST_STAGE, self.left.minimumSizeHint().height())))

    def _lanes_changed(self) -> None:
        self.settings.setValue("lanes_open", self.who.is_open)
        self.settings.setValue("lanes_height", self.who.tall)

    # --- keys ---

    def keyPressEvent(self, event) -> None:
        """Keys that the control with the focus had no use for. Fields and lists come first."""
        key, held = event.key(), event.modifiers()
        if held & Qt.KeyboardModifier.ControlModifier and key in (Qt.Key.Key_1, Qt.Key.Key_2):
            self._open_place("files" if key == Qt.Key.Key_1 else "live")
            return
        if self.at_live:
            if event.text() == "?":
                self._show_shortcuts()
            elif held or event.isAutoRepeat() or not self.live_page.key(key):
                super().keyPressEvent(event)
            return
        typing = isinstance(QApplication.focusWidget(), QLineEdit)
        if held & Qt.KeyboardModifier.ControlModifier:
            shift = held & Qt.KeyboardModifier.ShiftModifier
            action = {
                Qt.Key.Key_E: self._export_or_cancel if not self.worker else None,
                Qt.Key.Key_Z: self._redo if shift else self._undo,
                Qt.Key.Key_Y: self._redo,
                Qt.Key.Key_A: self._choose_all,
            }.get(key)
            if typing and key != Qt.Key.Key_E:
                action = None
        elif typing or held & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier):
            action = None
        else:
            action = self._action_for(key, event.text(), event.isAutoRepeat())
        if action:
            action()
        else:
            super().keyPressEvent(event)

    def _action_for(self, key, text: str, again: bool):
        video = self.reader is not None
        signs = {
            "+": lambda: self.preview.zoom_by(1.3), "=": lambda: self.preview.zoom_by(1.3),
            "-": lambda: self.preview.zoom_by(1 / 1.3),
            "[": lambda: self._part_by_key(False), "]": lambda: self._part_by_key(True),
            ",": lambda: self._step_by_key(-1, again), ".": lambda: self._step_by_key(1, again),
        }
        K = Qt.Key
        moves = {
            K.Key_Left: lambda: self._skip(-SKIP_SECONDS) if video else self._next_file(-1),
            K.Key_Right: lambda: self._skip(SKIP_SECONDS) if video else self._next_file(1),
            K.Key_Up: lambda: self._choose_next(-1),
            K.Key_Down: lambda: self._choose_next(1),
        }
        once = {
            K.Key_Space: self._play_or_pause,
            K.Key_Home: lambda: self._seek(0.0),
            K.Key_End: lambda: self._seek(self.reader.duration if video else 0.0),
            K.Key_C: lambda: self._cover_chosen(True),
            K.Key_V: lambda: self._cover_chosen(False),
            K.Key_N: self._next_check,
            K.Key_M: self._mark_checked,
            K.Key_D: self.draw_button.click,
            K.Key_B: self.transport.before.click,
            K.Key_0: self.preview.fit,
            K.Key_F: self._toggle_fullscreen,
            K.Key_F11: self._toggle_fullscreen,
            K.Key_Delete: lambda: self._remove_key() if self.key else self._remove_drawn(self.chosen),
            K.Key_Escape: self._escape,
        }
        if text == "?":
            return self._show_shortcuts
        return signs.get(text) or moves.get(key) or (None if again else once.get(key))

    def _step_by_key(self, way: int, again: bool) -> None:
        """A held key can be faster than the pictures. Leave out what came meanwhile."""
        if not again or perf_counter() - getattr(self, "stepped", 0.0) > 0.01:
            self._step(way)
            self.stepped = perf_counter()

    def _escape(self) -> None:
        if self.draw_button.isChecked():
            self.draw_button.setChecked(False)
        elif self.part or self.key:
            self._clear_marks()
        elif self.full:
            self._toggle_fullscreen()
        else:
            self._choose([])

    def _show_shortcuts(self) -> None:
        ShortcutSheet(self).exec()

    # --- files ---

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and not self.worker:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add_files([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def add_files(self, paths) -> None:
        if self.at_live:
            self._open_place("files")
        known = {file.path for file in self.media}
        first = None
        for path in expand_paths(paths):
            if path in known:
                continue
            known.add(path)
            self.media.append(MediaFile(path))
            self.files.blockSignals(True)  # the first new one is opened below, when all are there
            self.files.add(path)
            self.files.blockSignals(False)
            self._show_status(self.media[-1])
            first = len(self.media) - 1 if first is None else first
        if first is not None:
            finish_typing()
            self._show_file(first)
        elif paths:
            self._say("Nothing new to add. PrivCensored opens JPG, PNG, WebP, MP4, MOV, MKV, AVI and WebM.")
        self._search_next()
        self._update_state(info=first is not None)

    def _show_file(self, row: int) -> None:
        if row == self.files.currentRow():
            self._open_row(row)
        else:
            self.files.setCurrentRow(row)

    def _next_file(self, way: int) -> None:
        if self.media:
            self.files.setCurrentRow((self.files.currentRow() + way) % len(self.media))

    def _choose_files(self) -> None:
        kinds = " ".join(f"*{ext}" for ext in sorted(IMAGE_TYPES | VIDEO_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files", "", f"Photos and videos ({kinds})")
        if paths:
            self.add_files(paths)

    def _remove_file(self) -> None:
        row = self.files.currentRow()
        if row < 0 or self.worker:
            return
        file = self.media[row]
        self._stop_searches(file.path)
        self.panel.forget(file.layers)
        self.strip_tasks.pop(file.path, None)
        self.strip_painter.forget(file.path)
        self.files.blockSignals(True)
        self.files.takeItem(row)
        del self.media[row]
        self.files.setCurrentRow(min(row, len(self.media) - 1))
        self.files.blockSignals(False)
        self._open_row(self.files.currentRow())
        self._search_next()

    def _open_row(self, row: int) -> None:
        self._stop_player()
        self._stop_follow()
        self.resume = self.ended = False
        self.target = None
        if self.detect_timer.isActive() and any(file is self.file for file in self.media):
            self._forget_results(self.file)  # how much to find was changed a moment ago
        for timer in (self.seek_timer, self.detect_timer, self.glitch_timer, self.render_timer):
            timer.stop()
        if self.reader:
            self.reader.close()
        self.reader = self.file = self.frame_task = None
        self.chosen, self.open_checks, self.panel.person = [], [], None
        self._clear_marks()
        self.who.show_left(0)
        self.preview.select(-1)
        self.preview.fit()
        self.found.show_everything()
        self.found.show_cards([], "", "")
        self._set_frame(None, [])
        self.time = 0.0
        self.draw_button.setChecked(False)
        self.preview.message = "Drop photos, videos or a folder here"
        self.lanes.show_lanes([])
        if 0 <= row < len(self.media):
            file = self.file = self.media[row]
            self._show_amount(file.sensitivity)
            note(f"opened {'photo' if file.photo else 'video'} {row + 1} of {len(self.media)}, needs {file.missing}")
            try:
                if file.photo:
                    self.preview.message = f"Opening {file.path.name}..."
                    self._show_photo(self.loader.get(file.path))
                    near = self.media[row + 1 : row + 2] + self.media[max(0, row - 1) : row]
                    self.loader.ask([f.path for f in [file, *near] if f.photo and not self.loader.get(f.path)])
                else:
                    self.reader = VideoReader(file.path)
                    self.who.show_video(self.reader.duration)
                    self.transport.show_length(self.reader.duration)
                    self._show_video_frame(0.0)
            except Exception as error:
                self.preview.message = f"{file.path.name} could not be opened.\n{error}"
            self.panel.show_look(file.layers)
        else:
            self.panel.show_look([Layer()])
        self._render()
        self._show_people()
        self._update_state()
        self._search_next()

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

    def _set_frame(self, pixels, faces: list[Face], view=None) -> None:
        self.frame, self.faces, self.view = pixels, faces, view
        if pixels is not None:
            if view is None:
                self.view, _ = shrink(pixels, [], VIEW_SIDE)
            self.view_scale = self.view.shape[1] / pixels.shape[1]

    # --- the files along the bottom ---

    def _show_status(self, file: MediaFile, picture: bool = True) -> None:
        """How far a file is, in the row of files. `picture`: its covers may have changed too."""
        self._changed()
        running = {
            kind: int(self.searchers[file.path, kind].part * 100)
            for kind in KIND_NAMES if (file.path, kind) in self.searchers
        }
        state, percent = "wait", None
        if not file.missing:
            lanes = file.lanes()
            cards = file.cards()
            unsure = sum(not check.done for lane in lanes for check in lane.checks)
            bare = any(card.state in ("visible", "partly") for card in cards)
            state = "bare" if bare or not file.layers else "check" if unsure else "ready"
            words = f"Ready. {_count(cards, unsure)}" if file.layers else "Nothing is covered"
        elif any(kind in file.problems for kind in file.missing):
            state, words = "failed", "Search failed"
        else:
            if running:
                percent = sum(running.get(kind, 0) for kind in file.missing) // len(file.missing)
            words = "  ".join(f"{KIND_NAMES[kind]}: {running[kind]}%" if kind in running else
                              f"{KIND_NAMES[kind]}: {'searching' if file.photo else 'waiting'}"
                              for kind in file.missing)
        self.files.show_state(self.media.index(file), state, percent, f"{words}\n{file.look}")
        done = sum(not other.missing for other in self.media)
        self.files_text.setText(f"{len(self.media)} file{'' if len(self.media) == 1 else 's'}, {done} ready")
        if picture:
            self._ask_strip_picture(file)
        if file is self.file and self.frame is not None and file.missing:
            self._show_people()

    def _ask_strip_picture(self, file: MediaFile) -> None:
        """Make its small picture again, a moment after the last change."""
        file.pictures += 1
        faces = tuple(file.faces) if file.photo else file.analysis.faces_at if file.analysis else ()
        self.strip_tasks[file.path] = PictureTask(
            file.path, tuple(copy_look(file.layers)), faces, not file.missing, file.pictures)
        self.strip_timer.start()

    def _strip_order(self) -> list[PictureTask]:
        order = {file.path: i for i, file in enumerate(self.media)}
        here = self.file and self.file.path
        return sorted(self.strip_tasks.values(), key=lambda task: (task.path != here, order.get(task.path, 0)))

    def _on_strip_picture(self, path: Path, number: int, picture, length) -> None:
        file = self._file_for(path)
        if file and number == file.pictures:  # else a newer one is on its way
            self.strip_tasks.pop(path, None)
            self.files.show_picture(self.media.index(file), picture, length)

    # --- looks ---

    def _look_changing(self, what: str, held: bool) -> None:
        """Moving a slider, or typing a text, is one step for Undo."""
        file, before, when = self.last_change
        now = monotonic()
        if self.file and not (file is self.file and before == what and (held or now - when < SAME_CHANGE)):
            self._remember()
        self.last_change = (self.file, what, now)

    def _look_settled(self) -> None:
        self.last_change = (None, "", 0.0)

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
                file.remember()
                self.panel.forget(file.layers)
                file.layers = copy_look(general_layers(self.file.layers))
                self._show_status(file)
        self._search_next()
        self._say(f"All {len(self.media)} files now use this look. You can still change each one.")

    # --- how much to find ---

    def _show_amount(self, value: int) -> None:
        self.sensitivity.show_value(value)
        self.how_much.show_value(value)

    def _sensitivity_changed(self, value: int) -> None:
        self.how_much.show_value(value)
        if self.file and value != self.file.sensitivity:
            self.file.sensitivity = value
            self._stop_player()
            self.detect_timer.start()

    # --- changes by hand ---

    def _remember(self) -> None:
        """Keep the present state, so Undo can come back to it."""
        self.file.remember()
        self._look_settled()
        self._update_tools()

    def _undo(self) -> None:
        self._go_back(False)

    def _redo(self) -> None:
        self._go_back(True)

    def _go_back(self, forward: bool) -> None:
        file = self.file
        if not file or self.follower:
            return
        before = copy_look(file.layers)
        if not file.go_back(forward):
            return
        self._look_settled()
        self._clear_marks()
        if file.layers != before:
            self.panel.show_look(file.layers)
            self._look_changed()
        self._faces_changed()

    def _faces_changed(self) -> None:
        """Show the result of any change to who is covered, or where."""
        if self.reader:
            if self.file.ready and not self.player:
                self.faces = self.file.analysis.faces_at(self.time)
        else:
            self.faces = self.file.faces
        self._show_status(self.file)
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
        """Is this person still there? The lists may be a moment behind."""
        return bool(self.file) and self.file.knows(person)

    def _toggle_person(self, person: int) -> None:
        """The switch in the list or in a lane was clicked."""
        if self._state_of(person) == "check":  # the question mark: show the moment it is about
            check = next((c for c in self.open_checks if c.person == person and c.covered is not True), None)
            if check:
                self._go_to_check(check)
        else:
            self._toggle_here(person)

    def _toggle_here(self, person: int) -> None:
        if self._knows(person):
            self._cover_everyone(self._state_of(person) in ("visible", "partly"), [person])

    def _state_of(self, person: int) -> str:
        return next((card.state for card in self.found.cards if card.person == person), "")

    def _cover_everyone(self, cover: bool, people: list[int]) -> None:
        """Cover these, or leave them visible."""
        people = [person for person in people if self._knows(person)]
        if not people or not self._can_edit():
            return
        self._remember()
        for person in people:
            self._cover(person, cover)
        self._faces_changed()
        if cover and any(self._state_of(person) == "visible" for person in people):
            self._say_opacity()

    def _say_opacity(self) -> None:
        self._say("Nothing is hidden, because the opacity on the right is 0. Raise it.", look="warn")

    def _cover(self, person: int, cover: bool) -> None:
        """Cover also what the look leaves out, if that is what was clicked."""
        face = self.file.face_of(person)
        forced = cover and not face.manual and (face.forced or not self.file.fits(face))
        if self.reader:
            self.file.analysis.cover(person, cover, forced)
        else:
            self._change_face(person, enabled=cover, forced=forced)

    def _cover_chosen(self, cover: bool) -> None:
        if self.part:
            self._answer(cover)
        elif self.chosen:
            self._cover_everyone(cover, self.chosen)
        elif self.frame is not None:
            self._say("Choose someone first, in the picture or in the list.")

    def _remove_drawn(self, people: list[int]) -> None:
        """Only what the user drew can be removed. The rest can be left visible."""
        if not self._can_edit():
            return
        drawn = [person for person in people if self._knows(person) and self.file.face_of(person).manual]
        if not drawn:
            if people:
                self._say("Only boxes that you drew can be removed. Press V to leave this one visible.")
            return
        self._remember()
        for person in drawn:
            if self.reader:
                self.file.analysis.remove(person)
            else:
                self.file.faces = [f for f in self.file.faces if f.person != person]
            if self.file.own_look(person):
                self.file.layers[:] = drop_looks(self.file.layers, person)
        self._choose([person for person in self.chosen if person not in drawn])
        self.panel.show_look(self.file.layers)
        self._faces_changed()

    def _nudge(self, person: int, region: str, nudge: Nudge) -> None:
        if not self._knows(person):
            return  # removed while the mouse was still held
        if self.reader:
            self.file.analysis.set_nudge(person, region, self.time, nudge)
            self.faces = self.file.analysis.faces_at(self.time)
        else:
            self._change_face(person, adjust={**self.file.face_of(person).adjust, region: nudge})
            self.faces = self.file.faces
        self._ask_strip_picture(self.file)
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

    # --- who is chosen ---

    def _choose(self, people: list[int], last: int | None = None) -> None:
        """Show them as chosen everywhere: in the picture, the list and the lanes."""
        self.chosen = list(people)
        last = last if last is not None else self.chosen[-1] if self.chosen else -1
        self.preview.select(last, self.chosen)
        self.found.choose(self.chosen, last)
        self.lanes.choose(self.chosen)
        self._show_whose_look()
        self._clear_marks()
        self._update_tools()
        self._update_info()

    def _show_whose_look(self) -> None:
        """One chosen person can get a look of their own, on the right."""
        only = self.chosen[0] if len(self.chosen) == 1 else -1
        self.panel.show_person(next((card for card in self.found.cards if card.person == only), None))

    def _picked_in_lanes(self, person: int, more: bool) -> None:
        if more:
            others = [one for one in self.chosen if one != person]
            self._choose(others if person in self.chosen else [*others, person])
        else:
            self._choose([person])

    def _picked(self, people: list[int], last: int) -> None:
        """Chosen in the list. In a video, go to a moment that shows them."""
        people = [person for person in people if self._knows(person)]
        self._choose(people, last if last in people else None)
        if self.reader and len(people) == 1 and not self.player:
            found = self.file.analysis.person(people[0])
            if self.file.analysis.index_at(self.time) not in found.faces:
                self._go_to(found.best)

    def _choose_all(self) -> None:
        self._choose(self.found.shown)

    def _choose_next(self, way: int) -> None:
        shown = self.found.shown
        if shown:
            now = self.preview.selected
            row = shown.index(now) + way if now in shown else 0 if way > 0 else len(shown) - 1
            self._picked([shown[min(max(row, 0), len(shown) - 1)]], -1)

    def _go_to_start(self, person: int) -> None:
        if self._knows(person):
            self._choose([person])
            self._go_to(self.file.analysis.person(person).seen[0])

    def _copy_details(self, person: int) -> None:
        """Numbers only, so a problem can be reported without showing the picture."""
        if not self._knows(person):
            return
        if self.reader:
            analysis = self.file.analysis
            lines = [(analysis.times[i], face) for i, face in sorted(analysis.person(person).faces.items())]
            lines = lines[:: max(1, len(lines) // 40)]
        else:
            lines = [(0.0, self.file.face_of(person))]
        height, width = self.frame.shape[:2]
        text = [f"PrivCensored {__version__}, picture {width}x{height}, sensitivity {self.file.sensitivity}",
                self.file.look, "time  x y w h  tilt  score  eyes clear"]
        text += [
            f"{time:.2f}  {face.x:.0f} {face.y:.0f} {face.box_w:.0f} {face.box_h:.0f}  "
            f"{math.degrees(face_angle(face)):.0f}  {face.score:.2f}  {'yes' if points_reliable(face) else 'no'}"
            for time, face in lines
        ]
        QApplication.clipboard().setText("\n".join(text))
        self._say("Details copied. They hold only numbers, no picture and no file name.")

    # --- drawing a missed one ---

    def _set_drawing(self, on: bool) -> None:
        if on and self.player:
            self._play_or_pause()
        self.preview.drawing = on
        self.preview.update()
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
        self._faces_changed()
        self._choose([face.person])

    def _ask_draw_kind(self, on: bool) -> None:
        """Which kind of thing was missed? Asked only if there is a choice."""
        if not on:
            return
        self.draw_kind = "face"
        if not self.file.wants("body"):
            return
        menu = QMenu(self)
        menu.addAction("What was missed?").setEnabled(False)
        for kind, name in {"face": "Face", **PARTS}.items():
            if self.file.wants(kind):
                menu.addAction(name).setData(kind)
        chosen = menu.exec(self.draw_button.mapToGlobal(self.draw_button.rect().bottomLeft()))
        if chosen:
            self.draw_kind = chosen.data()
            self._update_info()
        else:
            self.draw_button.setChecked(False)

    # --- showing ---

    def _show_original(self, on: bool) -> None:
        self.preview.before = on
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
        if picture is not None and not self.preview.before:
            moving = is_moving(self.file.layers) and any(f.enabled for f in faces)
            time = perf_counter() if moving else self.time
            try:
                picture = apply_layers(picture, faces, self.file.layers, time)
            except (OSError, ValueError):  # the own image is gone: never show what is below it
                safe = [replace(layer, effect="cover") if layer.effect == "image" else layer
                        for layer in self.file.layers]
                picture = apply_layers(picture, faces, safe, time)
                self.panel.badge.setText("Own image is missing")
                self._say(MISSING_IMAGE, look="warn")
        faces = [f for f in faces if self.file.wants(f.kind)] if self.file else []
        self.preview.bare = {f.person for f in faces if not is_covered(f, self.file.layers)}
        self.preview.set_frame(picture, faces, self._covers(faces), self._can_edit())
        if moving != self.glitch_timer.isActive():
            self.glitch_timer.start() if moving else self.glitch_timer.stop()

    def _covers(self, faces: list[Face]) -> list[Cover]:
        """Outlines of what is drawn, for dragging. Layers on one spot share one."""
        covers, seen = [], set()
        layers = split_layers(self.file.layers) if self.file else []
        for layer in layers:
            for face, areas in layer_areas(faces, layer, layers):
                if (face.person, layer.region) not in seen:
                    seen.add((face.person, layer.region))
                    nudge = face.adjust.get(layer.region, Nudge())
                    covers += [Cover(face.person, layer.region, area, nudge) for area in areas]
        return covers

    def _show_people(self) -> None:
        """The list on the left, the lanes and the count on the right."""
        file = self.file
        if self.frame is None:
            self.found.show_cards([], "", "")
            self.panel.show_count("")
            return
        lanes, notes = file.lanes(), self._search_note(file)
        cards = [lane.card for lane in lanes] if self.reader else file.cards()
        self.open_checks = [check for lane in lanes for check in lane.checks if not check.done]
        self.open_checks.sort(key=lambda check: (check.start, check.person))
        if not file.layers:
            text = "Nothing to search for. Turn on Faces or 18+ body parts on the right."
        elif notes:
            text = notes + ("" if file.photo or cards else "  You can work on other files meanwhile.")
        else:
            text = "" if cards else "Nothing was found. Look closely, and draw a box over what was missed."
        self.found.show_cards(cards, f"Found in this {'photo' if file.photo else 'video'}", text)
        self.panel.show_count("" if not file.layers else _count(cards, len(self.open_checks)) if not file.missing else
                              "The search is not finished yet.",
                              sum(check.covered is not True for check in self.open_checks) if file.layers else 0,
                              bool(cards or file.missing or not file.layers))
        known = {card.person for card in cards}
        if not known.issuperset(self.chosen):
            self._choose([person for person in self.chosen if person in known])
        self.preview.names = {card.person: card.name for card in cards}
        if self.reader:
            self.lanes.show_lanes(lanes, text)
            self.lanes.choose(self.chosen)
            self.who.show_left(len(self.open_checks))
        self._show_whose_look()
        self._show_tools()

    def _search_note(self, file: MediaFile) -> str:
        notes = []
        for kind in file.missing:
            what = "faces" if kind == "face" else "18+ parts"
            searcher = self.searchers.get((file.path, kind))
            if kind in file.problems:
                notes.append(f"The search for {what} stopped: {file.problems[kind]}")
            elif file.photo:
                notes.append(f"Searching for {what}...")
            elif searcher:
                notes.append(f"Searching for {what}... {int(searcher.part * 100)}%")
            else:
                notes.append(f"Waiting to search for {what}.")
        return "  ".join(notes)

    def _say(self, text: str, look: str = "") -> None:
        """`look` is "warn" for what needs attention, or "check"."""
        self.info.setText(text)
        restyle(self.info, look=look)

    def _update_info(self) -> None:
        if self.frame is None:
            self._say("Everything stays on this PC. Your originals are never changed.")
            return
        file = self.file
        if not self.reader and file.missing and not self.preview.drawing and self.preview.selected < 0:
            self._say("Searching this photo in the background. You can already open other files.")
            return
        if any(image_gone(layer) for layer in file.layers):
            self._say(MISSING_IMAGE, look="warn")
            return
        listed = [face for face in self.faces if file.wants(face.kind)]
        active = sum(is_covered(face, file.layers) for face in listed)
        rest = f", {len(listed) - active} visible" if active < len(listed) else ""
        if self.preview.drawing:
            what = {"face": "face", **PARTS}[self.draw_kind].lower()
            self._say(f"Drag a box over the missed {what}. Esc stops.")
        elif self.reader and (check := self._check_here()):
            self._say_check(check)
        elif self._can_edit() and any(face.person == self.preview.selected for face in listed):
            text = "Drag the cover to move it, a square to resize it, or the round handle to turn it."
            if self.reader:
                text += " Change it again at another moment, and it glides between the two."
            if self.preview.selected in self.preview.bare:
                text = "This one stays visible. Press C or click its switch to cover it."
            self._say(text)
        elif self.reader and file.missing:
            self._say("This video is still searched. Until that is done, covers can be missing.", look="warn")
        elif self.reader:
            self._say(f"{active} covered{rest} in this frame. Play the whole video before you share it.",
                      look="" if active else "warn")
        else:
            self._say(f"{active} covered{rest}. Click a face to adjust its cover, or double-click to uncover it.",
                      look="" if active else "warn")

    def _update_tools(self) -> None:
        self._changed()  # called after everything the user does
        file, person, bar = self.file, self.preview.selected, self.transport
        free = file is not None and self.follower is None
        bar.undo.setEnabled(free and bool(file.undo))
        bar.redo.setEnabled(free and bool(file.redo))
        moved = False
        if free and self._can_edit() and person >= 0 and file.knows(person):
            moved = person in file.analysis.adjust if self.reader else bool(file.face_of(person).adjust)
        bar.reset.setEnabled(moved)

    def _update_state(self, info: bool = True) -> None:
        busy = self.worker is not None
        self.who.setVisible(self.reader is not None)
        self.transport.show_video(self.reader is not None)
        self.transport.play.setEnabled(not busy)
        self._update_tools()
        searched = self.reader is None or (self.file.ready and self.follower is None)
        self.draw_button.setEnabled(self.frame is not None and searched)
        self.transport.before.setEnabled(self.frame is not None)
        self.add_button.setEnabled(not busy)
        self.remove_button.setEnabled(bool(self.media) and not busy)
        if not self.media:
            self.files_text.setText("")
        for one in (self.how_much, self.sensitivity):
            one.setEnabled(self.file is not None)
        self.search_page.again.setEnabled(self.file is not None and not busy)
        self.panel.everywhere.setEnabled(len(self.media) > 1)
        self.export_button.setText("Cancel" if busy else "Export")
        self.export_button.setEnabled(busy or self.file is not None)
        self.progress.setVisible(busy)
        self.spacer.setVisible(not busy)
        self.promise.setVisible(not busy and self.width() >= 1400)
        self.promise.setText("Nothing leaves this PC unless you send it." if self.at_live else
                             "Offline. Your originals are never changed.")
        self.model_button.setVisible(not self.at_live)
        self.export_button.setVisible(busy or not self.at_live)
        if info:
            self._update_info()

    def _toggle_fullscreen(self) -> None:
        """Only the picture and its controls, over the whole screen."""
        self.full = full = not self.full
        for widget in self.around:
            widget.setVisible(not full)
        self.who.fold(self.who.is_open and not full, remember=False)
        self.transport.show_full(full)
        if full:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        elif self.was_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        self._make_room()
        self.preview.setFocus()

    def closeEvent(self, event) -> None:
        if self.worker and self.isVisible() and QMessageBox.question(
            self, "PrivCensored", "An export is still running. Stop it and close?"
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        if self.live_page.on and self.isVisible() and QMessageBox.question(
            self, "PrivCensored", "The camera is on. Turn it off and close?"
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        if not self.full:
            self.settings.setValue("window", self.saveGeometry())
        self.hide()  # the rest can take a moment
        self.live_page.end()
        for timer in (self.save_timer, self.render_timer, self.seek_timer, self.detect_timer, self.strip_timer,
                      self.glitch_timer):
            timer.stop()  # or they would start a thread again
        for worker in (self.saver, self.thumbs, self.strip_painter, self.loader, self.finder):
            if worker:
                worker.end()
        self._stop_player()
        self._stop_follow()
        if self.options.engine_worker:
            self.options.engine_worker.wait()
        if self.gpu_tester:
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


def _count(cards, unsure: int = 0) -> str:
    """Such as "3 covered, 1 visible."."""
    if not cards:
        return "Nothing was found."
    states = [card.state for card in cards]
    bare, partly = states.count("visible"), states.count("partly")
    covered = len(cards) - bare - partly
    counts = (covered, "covered"), (partly, "partly covered"), (bare, "visible")
    text = ", ".join(f"{count} {word}" for count, word in counts if count) + "."
    if unsure:
        text += " One moment to check." if unsure == 1 else f" {unsure} moments to check."
    return text
