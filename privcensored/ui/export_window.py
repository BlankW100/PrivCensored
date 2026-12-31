"""Exporting: the window with the choices, and the part of the main window that runs it."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from ..effects import Layer
from ..media import PHOTO_FORMATS, QUALITY, VIDEO_FORMATS, export_suffix, free_path, output_path
from ..report import note
from ..tracking import Analysis
from .export_worker import ExportWorker, Job
from .model import MediaFile, copy_look
from .widgets import ComboBox, Segments, finish_typing


class ExportWindow(QDialog):
    """What to export and how. The formats are remembered between starts."""

    def __init__(self, settings: QSettings, parent: QWidget):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Export")
        self.setFixedWidth(440)
        self.file: MediaFile | None = None
        self.media: list[MediaFile] = []
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 18, 20, 18)
        box.setSpacing(12)
        self.which = Segments({"one": "This file", "all": "All files"}, "What to export")
        self.which.chosen.connect(lambda _: self._refresh())
        box.addWidget(self.which)
        self.names = self._hint()
        box.addWidget(self.names)
        self.form = QFormLayout()
        self.form.setVerticalSpacing(8)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.pack = ComboBox()
        self.pack.setAccessibleName("Save as")
        self.pack.addItem("Separate files", "folder")
        self.pack.addItem("One ZIP file", "zip")
        self.form.addRow("Save as", self.pack)
        self.video_format = self._option("Video", "video_format", VIDEO_FORMATS)
        self.quality = self._option("Video quality", "video_quality", QUALITY)
        self.quality.setToolTip("Smaller videos are never enlarged")
        self.photo_format = self._option("Photo", "photo_format", PHOTO_FORMATS)
        self.photo_format.setToolTip("Photos with a moving glitch are always saved as GIF")
        box.addLayout(self.form)
        self.note = self._hint()
        box.addWidget(self.note)
        row = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.go = QPushButton(objectName="primary")
        self.go.setDefault(True)
        self.go.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(self.go, 1)
        box.addLayout(row)

    @staticmethod
    def _hint() -> QLabel:
        label = QLabel(objectName="hint")
        label.setWordWrap(True)
        return label

    def _option(self, label: str, key: str, choices: dict) -> ComboBox:
        box = ComboBox()
        box.setAccessibleName(label)
        for name, value in choices.items():
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findText(str(self.settings.value(key, "")))))
        box.activated.connect(lambda _: self.settings.setValue(key, box.currentText()))
        self.form.addRow(label, box)
        return box

    def show_files(self, file: MediaFile, media: list[MediaFile]) -> None:
        self.file, self.media = file, media
        self.which.buttons["all"].setText(f"All {len(media)} files")
        self.which.setVisible(len(media) > 1)
        if len(media) < 2 or not self.which.value:
            self.which.show_value("one")
        self._refresh()

    @property
    def files(self) -> list[MediaFile]:
        return self.media if self.which.value == "all" else [self.file]

    def suffix(self, file: MediaFile) -> str:
        return export_suffix(
            file.path, file.layers, self.video_format.currentData(), self.photo_format.currentData()
        )

    def _refresh(self) -> None:
        files, several = self.files, self.which.value == "all"
        names = [file.path.name for file in files]
        self.names.setText(", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else ""))
        photos = sum(file.photo for file in files)
        self.form.setRowVisible(self.pack, several)
        self.form.setRowVisible(self.video_format, photos < len(files))
        self.form.setRowVisible(self.quality, photos < len(files))
        self.form.setRowVisible(self.photo_format, photos > 0)
        waiting = sum(bool(file.missing) for file in files)
        text = "Your originals are not changed. Location, device and dates are left out."
        if waiting:
            what = "This file is" if len(files) == 1 else "One file is" if waiting == 1 else f"{waiting} files are"
            text = f"{what} still being searched. The export waits for the search. {text}"
        self.note.setText(text)
        self.go.setText(f"Export {len(files)} files..." if several else "Export this file...")
        self.adjustSize()


def image_gone(layer: Layer) -> bool:
    return layer.effect == "image" and bool(layer.image_path) and not Path(layer.image_path).is_file()


class Exporting:
    """Part of the main window."""

    worker: ExportWorker | None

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
            elif any(image_gone(l) for l in file.layers):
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
        finish_typing()
        if not self.file:
            return
        if self.detect_timer.isActive():  # how much to find was changed a moment ago
            self.detect_timer.stop()
            self._detect_again()
        self.export_window.show_files(self.file, self.media)
        if self.export_window.exec() == QDialog.DialogCode.Accepted:
            self._export(self.export_window.files, self.export_window.pack.currentData())

    def _export(self, files: list[MediaFile], pack: str) -> None:
        """Ask where to, and start. Files next to each other, or one ZIP."""
        if not self._ready(files):
            return
        if self.export_window.which.value != "all":
            self._export_one(files[0])
        elif pack == "folder":
            folder = QFileDialog.getExistingDirectory(self, "Save the files in", str(self._last_folder()))
            if folder:
                self._start(files, Path(folder), "folder")
        else:
            start = output_path("PrivCensored", self._last_folder(), ".zip")
            name, _ = QFileDialog.getSaveFileName(self, "Export as ZIP", str(start), "ZIP (*.zip)")
            if name:
                target = Path(name)
                if target.suffix.lower() != ".zip":
                    target = free_path(target.parent, target.name, ".zip")
                self._start(files, target, "zip")

    def _export_one(self, file: MediaFile) -> None:
        suffix = self.export_window.suffix(file)
        start = output_path(file.path, self._last_folder(), suffix)
        name, _ = QFileDialog.getSaveFileName(self, "Export", str(start), f"{suffix[1:].upper()} (*{suffix})")
        if not name:
            return
        target = Path(name)
        if target.suffix.lower() != suffix:
            # The window only asked about the name as typed, so never replace a file.
            target = free_path(target.parent, target.name, suffix)
        if any(target.resolve() == other.path.resolve() for other in self.media):
            QMessageBox.information(self, "PrivCensored", f"{target.name} is one of the files in your list, and "
                                    "originals are never replaced. Choose another name.")
            return
        self._start([file], target, "file")

    def _start(self, files: list[MediaFile], target: Path, mode: str) -> None:
        self._stop_player()
        self.export_folder = target if mode == "folder" else target.parent
        self.settings.setValue("export_folder", str(self.export_folder))
        jobs = [
            Job(
                f.path, copy_look(f.layers), f.threshold, self.export_window.suffix(f), f.missing, f.faces,
                f.analysis and replace(f.analysis), dict(f.outdated),
                {kind: self.searchers[f.path, kind] for kind in f.missing if (f.path, kind) in self.searchers},
                self.options.setup(),
            )
            for f in files
        ]
        self.worker = ExportWorker(jobs, target, mode, self.export_window.quality.currentData())
        self.worker.progress.connect(self._on_progress)
        self.worker.searched.connect(self._keep_searched)
        self.worker.finished_all.connect(self._on_finished)
        self.progress.setValue(0)
        self._update_state()
        note(f"export started: {len(jobs)} files, {mode}")
        self.worker.start()
        self._stay_awake()

    def _keep_searched(self, path: Path, kind: str, found: Analysis) -> None:
        """What the export searched itself, unless how much to find was changed meanwhile."""
        job = next((job for job in self.worker.jobs if job.source == path), None) if self.worker else None
        file = self._file_for(path)
        if job and file and file.threshold == job.threshold:
            self._keep_analysis(path, kind, found)

    def _on_progress(self, percent: int, name: str) -> None:
        self.progress.setValue(percent)
        self.progress.setFormat(f"Exporting {name}  %p%")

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
