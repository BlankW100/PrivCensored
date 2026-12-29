"""Runs exports in the background so the window stays responsive."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..detector import Face, FaceDetector
from ..effects import Layer
from ..media import Cancelled, export_photo, export_video, is_image, load_image, make_zip, output_path
from ..tracking import Analysis, analyse
from .track_workers import AnalysisWorker


@dataclass
class Job:
    source: Path
    layers: list[Layer]
    threshold: float
    suffix: str
    faces: list[Face] | None = None  # photos the user has already checked
    analysis: Analysis | None = None  # videos already searched
    earlier: Analysis | None = None  # choices to carry into a new search
    searcher: AnalysisWorker | None = None  # this video's search, if running


class ExportWorker(QThread):
    """`target` is a file for one job, a folder for several, or a .zip."""

    progress = Signal(int, str)
    searched = Signal(object, object)  # path, analysis
    finished_all = Signal(int, list, bool)  # files saved, notes, cancelled

    def __init__(self, jobs: list[Job], target: Path, mode: str, quality: int):
        super().__init__()
        self.jobs, self.target, self.mode, self.quality = jobs, target, mode, quality

    def run(self) -> None:
        notes: list[str] = []
        saved: list[Path] = []
        count, stopped = 0, False
        try:
            if self.mode == "zip":
                with tempfile.TemporaryDirectory(prefix="privcensored_") as folder:
                    self._run_jobs(Path(folder), saved, notes)
                    if saved:
                        self.progress.emit(99, self.target.name)
                        make_zip(saved, self.target)
                        count = len(saved)
            else:
                self._run_jobs(self.target, saved, notes)
        except Cancelled:
            stopped = True
        except Exception as error:
            notes.append(f"Export stopped: {error}")
        if self.mode != "zip":
            count = len(saved)
        self.finished_all.emit(count, notes, stopped)

    def _run_jobs(self, place: Path, saved: list[Path], notes: list[str]) -> None:
        for number, job in enumerate(self.jobs):
            name = job.source.name

            def report(part: float, number=number, name=name):
                self.progress.emit(int((number + part) / len(self.jobs) * 100), name)

            if self.isInterruptionRequested():
                raise Cancelled()
            report(0)
            target = place if self.mode == "file" else output_path(job.source, place, job.suffix)
            try:
                if target.resolve() == job.source.resolve():
                    raise ValueError("choose another name, so the original is not replaced")
                found = self._export(job, target, report)
                if not found:
                    notes.append(f"{name}: no face was censored, please check it")
                saved.append(target)
            except Cancelled:
                raise
            except Exception as error:  # one bad file must not stop the rest
                notes.append(f"{name}: not saved, {error}")

    def _export(self, job: Job, target: Path, report) -> bool:
        detector = FaceDetector(job.threshold)
        if is_image(job.source):
            pixels, alpha = load_image(job.source)
            faces = job.faces if job.faces is not None else detector.detect_photo(pixels)
            export_photo(target, pixels, alpha, faces, job.layers)
            return any(face.enabled for face in faces)
        analysis, share = job.analysis, 0.0
        if analysis is None:
            share = 0.5
            analysis = self._search(job, detector, lambda p: report(p * share))
        _, with_faces = export_video(
            job.source, target, job.layers, analysis.faces_at, self.quality,
            lambda p: report(share + p * (1 - share)), self.isInterruptionRequested,
        )
        return with_faces > 0

    def _search(self, job: Job, detector: FaceDetector, report) -> Analysis:
        if job.searcher:  # already under way, so wait for it
            while not job.searcher.wait(100):
                if self.isInterruptionRequested():
                    raise Cancelled()
                report(job.searcher.part)
            if job.searcher.result:
                return job.searcher.result
        analysis = analyse(job.source, detector, report, self.isInterruptionRequested)
        if job.earlier:
            analysis.adopt(job.earlier)
        self.searched.emit(job.source, analysis)
        return analysis
