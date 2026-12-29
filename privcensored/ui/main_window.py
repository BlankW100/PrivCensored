"""The main window: files on the left, preview in the middle, style on the right."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from ..detector import Face, FaceDetector
from ..effects import EFFECTS, REGIONS, Layer, apply_layers, is_moving
from ..media import (
    IMAGE_TYPES, PHOTO_FORMATS, QUALITY, VIDEO_FORMATS, VIDEO_TYPES, VideoReader, expand_paths,
    export_suffix, is_image, load_image, output_path, shrink,
)
from .export_worker import ExportWorker, Job
from .layer_panel import LayerPanel, copy_look
from .player import VIEW_SIDE, Player
from .preview import Preview

DEFAULT_SENSITIVITY = 40


@dataclass
class MediaFile:
    """One file in the list, with its own look and face choices."""

    path: Path
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    sensitivity: int = DEFAULT_SENSITIVITY
    faces: list[Face] | None = None  # photos only, once searched

    @property
    def threshold(self) -> float:
        return 1 - self.sensitivity / 100

    def summary(self) -> str:
        look = " + ".join(f"{REGIONS[l.region]} {EFFECTS[l.effect].split(' (')[0].lower()}" for l in self.layers)
        return f"{self.path.name}\n{look or 'No censoring'}"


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
        self.remove_button.clicked.connect(self._remove_file)
        box.addWidget(self.add_button)
        box.addWidget(self.remove_button)
        return panel

    def _preview_area(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(8)
        box.addWidget(self.preview, 1)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("Video position")
        self.timeline.setRange(0, 1000)
        self.timeline.valueChanged.connect(self._seek)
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
        box.addWidget(self.video_row)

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
        self._update_state(info=first is not None)

    def _choose_files(self) -> None:
        kinds = " ".join(f"*{ext}" for ext in sorted(IMAGE_TYPES | VIDEO_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files", "", f"Photos and videos ({kinds})")
        if paths:
            self.add_files(paths)

    def _remove_file(self) -> None:
        row = self.files.currentRow()
        if row < 0:
            return
        self.files.blockSignals(True)
        self.files.takeItem(row)
        del self.media[row]
        self.files.blockSignals(False)
        self._open_row(self.files.currentRow())

    def _open_row(self, row: int) -> None:
        self._stop_player()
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
        self.files.item(self.media.index(self.file)).setText(self.file.summary())
        if self.player:
            self.player.layers = copy_look(self.file.layers)
        else:
            self.render_timer.start()

    def _use_everywhere(self) -> None:
        if not self.file:
            return
        for row, file in enumerate(self.media):
            if file is not self.file:
                file.layers = copy_look(self.file.layers)
                self.files.item(row).setText(file.summary())
        self._say(f"All {len(self.media)} files now use this look. You can still change each one.")

    # --- faces ---

    def _find(self, pixels) -> list[Face]:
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
        if face.manual:
            del self.faces[index]
        else:
            face.enabled = not face.enabled
        self._render()
        self._update_info()

    def _set_drawing(self, on: bool) -> None:
        self.preview.drawing = on
        self._update_info()

    def _add_box(self, *box) -> None:
        self.faces.append(Face.from_box(*(value / self.view_scale for value in box)))
        self.draw_button.setChecked(False)
        self._render()
        self._update_info()

    # --- video ---

    def _seek(self, _value: int) -> None:
        self._stop_player()
        self.seek_timer.start()

    def _show_video_frame(self) -> None:
        if not self.reader:
            return
        self.time = self.reader.duration * self.timeline.value() / 1000
        try:
            pixels = self.reader.frame_at(self.time)
        except Exception as error:
            self._say(f"This part of the video could not be read: {error}", warn=True)
            return
        self._set_frame(pixels, self._find(pixels))
        self._show_clock()
        self._render()
        self._update_info()

    def _show_clock(self) -> None:
        self.clock.setText(f"{_clock(self.time)} / {_clock(self.reader.duration)}")

    def _play_or_pause(self) -> None:
        if self.player:
            self._stop_player()
            self._show_video_frame()
            return
        if not self.reader or self.worker or not self.play_button.isEnabled():
            return
        start = self.reader.duration * self.timeline.value() / 1000
        if self.timeline.value() >= 995:
            start = 0.0
        self.glitch_timer.stop()
        self.player = Player(self.file.path, start, copy_look(self.file.layers), self.file.threshold)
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
                picture = apply_layers(picture, faces, self.file.layers, time, is_video=self.reader is not None)
            except (OSError, ValueError) as error:
                self._say(str(error), warn=True)
                moving = False
        self.preview.set_frame(picture, faces, picture is not None and self.reader is None)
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
        if self.reader:
            self._say(f"{found} in this frame. Press Play to check the whole video before you share it.",
                      warn=not active)
        elif self.preview.drawing:
            self._say("Drag a box over the missed face.")
        else:
            self._say(f"{found}. Click a face to leave it visible, or draw a box over one that was missed.",
                      warn=not active)

    def _update_state(self, info: bool = True) -> None:
        busy = self.worker is not None
        self.video_row.setVisible(self.reader is not None)
        self.play_button.setEnabled(not busy)
        self.draw_button.setEnabled(self.frame is not None and self.reader is None)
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
                None if f.faces is None else [face.scaled(1) for face in f.faces])
            for f in files
        ]
        self.worker = ExportWorker(jobs, target, mode, self.quality.currentData())
        self.worker.progress.connect(self._on_progress)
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
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
        if self.reader:
            self.reader.close()
        event.accept()


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
