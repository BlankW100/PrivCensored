"""The main window: files on the left, preview in the middle, style on the right."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from ..detector import Face, FaceDetector
from ..effects import Layer, apply_layers
from ..media import IMAGE_TYPES, QUALITY, VIDEO_TYPES, VideoReader, expand_paths, is_image, load_image
from .export_worker import ExportWorker, Job
from .layer_panel import LayerPanel
from .preview import Preview


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceVeil")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.detector = FaceDetector()
        self.path: Path | None = None
        self.frame = None
        self.faces: list[Face] = []
        self.time = 0.0
        self.reader: VideoReader | None = None
        self.checked: dict[Path, list[Face]] = {}  # faces per image, with the user's edits
        self.worker: ExportWorker | None = None

        self.panel = LayerPanel()
        self.panel.changed.connect(self._render_soon)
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
        self._update_state()

    # --- layout ---

    def _files_panel(self) -> QFrame:
        panel = QFrame(objectName="panel")
        panel.setFixedWidth(230)
        box = QVBoxLayout(panel)
        box.addWidget(QLabel("Files", objectName="heading"))
        self.files = QListWidget()
        self.files.setAccessibleName("Files")
        self.files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.files.currentItemChanged.connect(self._open_selected)
        box.addWidget(self.files, 1)
        add = QPushButton("Add files...")
        add.clicked.connect(self._choose_files)
        self.remove_button = QPushButton("Remove from list")
        self.remove_button.clicked.connect(self._remove_file)
        box.addWidget(add)
        box.addWidget(self.remove_button)
        return panel

    def _preview_area(self) -> QVBoxLayout:
        box = QVBoxLayout()
        box.setSpacing(8)
        box.addWidget(self.preview, 1)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("Video position")
        self.timeline.setRange(0, 1000)
        self.timeline.valueChanged.connect(lambda _: self.seek_timer.start())
        self.clock = QLabel("0:00")
        self.video_row = QWidget()
        row = QHBoxLayout(self.video_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.timeline, 1)
        row.addWidget(self.clock)
        box.addWidget(self.video_row)

        tools = QHBoxLayout()
        self.original = QPushButton("Show original")
        self.original.setCheckable(True)
        self.original.toggled.connect(self._render)
        self.draw_button = QPushButton("Draw missed face")
        self.draw_button.setCheckable(True)
        self.draw_button.setToolTip("Drag a box over a face that was not found")
        self.draw_button.toggled.connect(self._set_drawing)
        self.sensitivity = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity.setAccessibleName("Detection sensitivity")
        self.sensitivity.setToolTip("Higher finds more faces, but may cover things that are not faces")
        self.sensitivity.setRange(20, 80)
        self.sensitivity.setValue(40)
        self.sensitivity.setFixedWidth(130)
        self.sensitivity.valueChanged.connect(lambda _: self.detect_timer.start())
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
        fallback = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        saved = self.settings.value("export_folder", "") or str(Path(fallback) / "FaceVeil")
        self.folder = Path(saved)
        self.folder_button = QPushButton()
        self.folder_button.setToolTip("Change where exports are saved")
        self.folder_button.clicked.connect(self._choose_folder)
        self._show_folder()
        self.quality = QComboBox()
        self.quality.setAccessibleName("Video quality")
        self.quality.addItems(list(QUALITY))
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.export_all_box = QCheckBox("All files")
        self.export_button = QPushButton("Export", objectName="primary")
        self.export_button.setMinimumWidth(110)
        self.export_button.clicked.connect(self._export_or_cancel)
        row.addWidget(QLabel("Save to"))
        row.addWidget(self.folder_button)
        row.addWidget(QLabel("Video quality"))
        row.addWidget(self.quality)
        row.addWidget(self.progress, 1)
        row.addStretch(0)
        row.addWidget(self.export_all_box)
        row.addWidget(self.export_button)
        return bar

    # --- files ---

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_files([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def add_files(self, paths) -> None:
        known = {self.files.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.files.count())}
        first = None
        for path in expand_paths(paths):
            if str(path) in known:
                continue
            known.add(str(path))
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.files.addItem(item)
            first = first or item
        if first:
            self.files.setCurrentItem(first)
        elif paths:
            self.info.setText("Nothing new to add. FaceVeil opens JPG, PNG, WebP, MP4, MOV, MKV, AVI and WebM.")

    def _choose_files(self) -> None:
        kinds = " ".join(f"*{ext}" for ext in sorted(IMAGE_TYPES | VIDEO_TYPES))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files", "", f"Photos and videos ({kinds})")
        if paths:
            self.add_files(paths)

    def _remove_file(self) -> None:
        item = self.files.takeItem(self.files.currentRow())
        if item:
            self.checked.pop(Path(item.data(Qt.ItemDataRole.UserRole)), None)

    def _open_selected(self, item, _previous=None) -> None:
        if self.reader:
            self.reader.close()
        self.reader, self.frame, self.faces, self.path = None, None, [], None
        self.time = 0.0
        self.draw_button.setChecked(False)
        self.preview.message = "Drop photos, videos or a folder here"
        if item:
            path = Path(item.data(Qt.ItemDataRole.UserRole))
            try:
                if is_image(path):
                    self.frame, _ = load_image(path)
                    if path not in self.checked:
                        self.checked[path] = self._find(FaceDetector.IMAGE_SIZES)
                    self.faces = self.checked[path]
                else:
                    self.reader = VideoReader(path)
                self.path = path
            except Exception as error:
                self.frame = None
                self.preview.message = f"{path.name} could not be opened.\n{error}"
        if self.reader:
            self.timeline.blockSignals(True)
            self.timeline.setValue(0)
            self.timeline.blockSignals(False)
            self._show_video_frame()
        else:
            self._render()
        self._update_state()

    # --- faces ---

    def _find(self, sizes) -> list[Face]:
        self.detector.threshold = 1 - self.sensitivity.value() / 100
        return self.detector.detect(self.frame, sizes)

    def _show_video_frame(self) -> None:
        if not self.reader:
            return
        self.time = self.reader.duration * self.timeline.value() / 1000
        try:
            self.frame = self.reader.frame_at(self.time)
        except Exception as error:
            self.info.setText(f"This part of the video could not be read: {error}")
            return
        self.faces = self._find(FaceDetector.VIDEO_SIZES)
        self.clock.setText(f"{_clock(self.time)} / {_clock(self.reader.duration)}")
        self._render()
        self._update_info()

    def _detect_again(self) -> None:
        # Other photos are searched again with the new setting when opened.
        # Photos with hand-made changes keep them.
        self.checked = {
            path: faces for path, faces in self.checked.items()
            if any(face.manual or not face.enabled for face in faces)
        }
        if self.frame is None:
            return
        if self.reader:
            self.faces = self._find(FaceDetector.VIDEO_SIZES)
        else:
            kept = [f for f in self.faces if f.manual or not f.enabled]
            new = self._find(FaceDetector.IMAGE_SIZES)
            for old in kept:
                centre = old.x + old.w / 2, old.y + old.h / 2
                new = [f for f in new if old.manual or not f.contains(*centre)]
            self.faces = self.checked[self.path] = new + kept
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

    def _add_box(self, x, y, w, h) -> None:
        self.faces.append(Face.from_box(x, y, w, h))
        self.draw_button.setChecked(False)
        self._render()
        self._update_info()

    # --- showing ---

    def _render_soon(self) -> None:
        if hasattr(self, "render_timer"):
            self.render_timer.start()

    def _render(self, *_args) -> None:
        editable = self.reader is None and self.frame is not None
        picture = self.frame
        if self.frame is not None and not self.original.isChecked():
            try:
                picture = apply_layers(
                    self.frame, self.faces, self.panel.layers, self.time, is_video=self.reader is not None
                )
            except (OSError, ValueError) as error:
                self._say(str(error), warn=True)
            else:
                self._update_info()
        self.preview.set_frame(picture, self.faces, editable)

    def _say(self, text: str, warn: bool = False) -> None:
        self.info.setText(text)
        self.info.setProperty("warn", warn)
        self.info.style().unpolish(self.info)
        self.info.style().polish(self.info)

    def _update_info(self) -> None:
        if self.worker or self.frame is None:
            if not self.worker:
                self._say("Everything stays on this PC. Your originals are never changed.")
            return
        active = sum(face.enabled for face in self.faces)
        found = f"{active} face{'' if active == 1 else 's'} covered"
        if self.reader:
            self._say(
                f"{found} in this frame. Move the slider to check other moments. "
                "Watch the export before sharing: fast or turned faces can be missed.",
                warn=not active,
            )
        elif self.preview.drawing:
            self._say("Drag a box over the missed face.")
        else:
            self._say(f"{found}. Click a face to leave it visible, or draw a box over one that was missed.",
                      warn=not active)

    def _update_state(self) -> None:
        busy = self.worker is not None
        image = self.frame is not None and self.reader is None
        self.video_row.setVisible(self.reader is not None)
        self.draw_button.setEnabled(image and not busy)
        self.original.setEnabled(self.frame is not None)
        self.remove_button.setEnabled(self.files.count() > 0 and not busy)
        self.export_button.setText("Cancel" if busy else "Export")
        self.export_button.setEnabled(busy or self.files.count() > 0)
        self.progress.setVisible(busy)
        self._update_info()

    # --- export ---

    def _show_folder(self) -> None:
        self.folder_button.setText(f"...\\{self.folder.name}" if self.folder.name else str(self.folder))
        self.folder_button.setToolTip(f"{self.folder}\nClick to change")

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save exports to", str(self.folder))
        if folder:
            self.folder = Path(folder)
            self.settings.setValue("export_folder", folder)
            self._show_folder()

    def _export_or_cancel(self) -> None:
        if self.worker:
            self.worker.requestInterruption()
            self.export_button.setEnabled(False)
            return
        if not self.panel.layers:
            QMessageBox.information(self, "FaceVeil", "Add at least one censor layer first.")
            return
        if any(l.effect == "image" and not Path(l.image_path).is_file() for l in self.panel.layers):
            QMessageBox.information(self, "FaceVeil", "Choose an image for the 'Own image' layer first.")
            return
        if self.export_all_box.isChecked():
            items = [self.files.item(i) for i in range(self.files.count())]
        else:
            items = [self.files.currentItem()]
        paths = [Path(item.data(Qt.ItemDataRole.UserRole)) for item in items if item]
        if not paths:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            QMessageBox.warning(self, "FaceVeil", f"The export folder could not be created: {error}")
            return
        jobs = [Job(p, [Face(**vars(f)) for f in self.checked[p]] if p in self.checked else None) for p in paths]
        layers = [Layer(**layer.to_dict()) for layer in self.panel.layers]
        self.worker = ExportWorker(
            jobs, layers, self.folder, QUALITY[self.quality.currentText()], 1 - self.sensitivity.value() / 100
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_all.connect(self._on_finished)
        self.progress.setValue(0)
        self._update_state()
        self.worker.start()

    def _on_progress(self, percent: int, name: str) -> None:
        self.progress.setValue(percent)
        self.progress.setFormat(f"{name}  %p%")

    def _on_finished(self, saved: list, notes: list, cancelled: bool) -> None:
        self.worker.wait()
        self.worker = None
        self._update_state()
        box = QMessageBox(self)
        box.setWindowTitle("FaceVeil")
        box.setText(
            ("Export cancelled. " if cancelled else "") + f"{len(saved)} file{'' if len(saved) == 1 else 's'} saved."
        )
        if notes:
            box.setIcon(QMessageBox.Icon.Warning)
            box.setInformativeText("\n".join(notes[:15]))
        box.addButton(QMessageBox.StandardButton.Close)
        show = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole) if saved else None
        box.exec()
        if show and box.clickedButton() is show:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))

    def closeEvent(self, event) -> None:
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
        if self.reader:
            self.reader.close()
        event.accept()


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
