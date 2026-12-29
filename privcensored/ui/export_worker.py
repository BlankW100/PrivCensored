"""Runs exports in the background so the window stays responsive."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..body import BodyDetector
from ..detector import Face, FaceDetector
from ..effects import Layer, wants_body
from ..media import Cancelled, export_photo, export_video, is_image, load_image, make_zip, output_path
from ..tracking import Analysis, join, search_video
from .track_workers import AnalysisWorker


@dataclass
class Job:
    source: Path
    layers: list[Layer]
    threshold: float
    suffix: str
    faces: list[Face] | None = None  # photos the user has already checked
    body_done: bool = False  # photo already searched for 18+ parts
    analysis: Analysis | None = None  # videos already searched
    earlier: Analysis | None = None  # choices to carry into a new search
    searcher: AnalysisWorker | None = None  # this video's search, if running


class ExportWorker(QThread):
    """`target` is a file for one job, a folder for several, or a .zip."""

    progress = Signal(int, str)
    searched = Signal(object, object)  # path, results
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
        if is_image(job.source):
            pixels, alpha = load_image(job.source)
            faces = job.faces
            if faces is None:
                faces = FaceDetector(job.threshold).detect_photo(pixels)
            if wants_body(job.layers) and not job.body_done:
                faces = faces + BodyDetector(job.threshold).detect_photo(pixels)
            export_photo(target, pixels, alpha, faces, job.layers)
            return any(face.enabled for face in faces)
        analysis, share = job.analysis, 0.0
        body = wants_body(job.layers)
        if analysis is None or (body and not analysis.has_body):
            share = 0.5
            analysis = self._search(job, body, lambda p: report(p * share))
        _, with_faces = export_video(
            job.source, target, job.layers, analysis.faces_at, self.quality,
            lambda p: report(share + p * (1 - share)), self.isInterruptionRequested,
        )
        return with_faces > 0

    def _search(self, job: Job, body: bool, report) -> Analysis:
        current = job.analysis
        if job.searcher:  # already under way, so wait for it
            while not job.searcher.wait(100):
                if self.isInterruptionRequested():
                    raise Cancelled()
                report(job.searcher.part)
            if job.searcher.result:
                current = join(current, job.searcher.result, job.earlier)
        need_body = body and not (current and current.has_body)
        if current is None or need_body:
            found = search_video(
                job.source, job.threshold, current is None, need_body, report, self.isInterruptionRequested
            )
            self.searched.emit(job.source, found)
            # The window joins the same results itself, so work on a copy here.
            current = join(current, tuple(a and replace(a) for a in found), job.earlier)
        return current
