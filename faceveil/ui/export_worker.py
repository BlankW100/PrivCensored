"""Runs exports in the background so the window stays responsive."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..detector import Face, FaceDetector
from ..effects import Layer, apply_layers
from ..media import Cancelled, export_video, is_image, load_image, output_path, save_image


@dataclass
class Job:
    source: Path
    faces: list[Face] | None = None  # images the user has already checked


class ExportWorker(QThread):
    progress = Signal(int, str)
    finished_all = Signal(list, list, bool)  # saved paths, notes, cancelled

    def __init__(self, jobs: list[Job], layers: list[Layer], folder: Path, crf: int, threshold: float):
        super().__init__()
        self.jobs, self.layers, self.folder = jobs, layers, folder
        self.crf, self.threshold = crf, threshold

    def run(self) -> None:
        saved, notes = [], []
        stopped = False
        try:
            detector = FaceDetector(self.threshold)
            for number, job in enumerate(self.jobs):
                name = job.source.name

                def report(part: float, number=number, name=name):
                    self.progress.emit(int((number + part) / len(self.jobs) * 100), name)

                report(0)
                try:
                    target = output_path(job.source, self.folder)
                    if is_image(job.source):
                        pixels, alpha = load_image(job.source)
                        faces = job.faces
                        if faces is None:
                            faces = detector.detect(pixels, FaceDetector.IMAGE_SIZES)
                        save_image(target, apply_layers(pixels, faces, self.layers), alpha)
                        if not any(face.enabled for face in faces):
                            notes.append(f"{name}: no face was censored")
                    else:
                        _, with_faces = export_video(
                            job.source, target, self.layers, detector, self.crf,
                            report, self.isInterruptionRequested,
                        )
                        if not with_faces:
                            notes.append(f"{name}: no faces were found")
                    saved.append(target)
                except Cancelled:
                    raise
                except Exception as error:  # one bad file must not stop the rest
                    notes.append(f"{name}: failed, {error}")
                if self.isInterruptionRequested():
                    raise Cancelled()
        except Cancelled:
            stopped = True
        except Exception as error:
            notes.append(f"Export stopped: {error}")
        self.finished_all.emit(saved, notes, stopped)
