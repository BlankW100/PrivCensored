"""The options page, and the quick model menu on the main window."""
from __future__ import annotations

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QDialog, QFrame, QGridLayout, QLabel, QMenu, QPushButton,
    QRadioButton, QVBoxLayout, QWidget,
)

from ..body import has_big_model
from ..tracking import DETECTORS, SearchSetup
from .track_workers import EngineWorker

# Name -> (in the menu, on the options page, speed 1-3, accuracy 1-3).
DETECTOR_TEXTS = {
    "Light": ("fastest", "For slower PCs and clear faces. One main model per picture.", 3, 1),
    "Standard": ("balanced", "For masks and difficult angles. Two models together.", 2, 2),
    "Thorough": ("slowest", "For very fast movement. Two models on every single frame.", 1, 3),
}
CHECK_TEXTS = {
    "Small": ("fast", "One small model finds parts, and looks at every match again.", 3, 2),
    "Large": ("accurate", "A much larger model also searches, and has the last word.", 1, 3),
}


class Options(QDialog):
    """Choices for all searches. They are remembered between starts."""

    changed = Signal()

    def __init__(self, settings: QSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Options")
        self.setMinimumWidth(680)
        saved = str(settings.value("detector", ""))
        self.detector = saved if saved in DETECTORS else "Standard"
        self.check = str(settings.value("body_check", "Small"))
        if self.check not in CHECK_TEXTS or not has_big_model():
            self.check = "Small"

        box = QVBoxLayout(self)
        box.setContentsMargins(16, 16, 16, 16)
        box.setSpacing(8)
        self.rows: dict[str, QRadioButton] = {}
        box.addWidget(QLabel("Detector for videos", objectName="heading"))
        box.addWidget(self._group(DETECTOR_TEXTS, self.set_detector))
        box.addWidget(self._hint("Photos always get the full search."))
        box.addSpacing(8)
        box.addWidget(QLabel("Model for 18+ body parts", objectName="heading"))
        box.addWidget(self._group(CHECK_TEXTS, self.set_check))
        box.addWidget(self._hint(
            "Large finds somewhat more in blurry and noisy pictures, but 18+ searches take longer."
        ))
        box.addSpacing(8)
        box.addWidget(QLabel("Engine", objectName="heading"))
        self.engine_text = self._hint("The fastest way for this PC is chosen by itself.")
        self.engine_worker: EngineWorker | None = None
        box.addWidget(self.engine_text)
        self.gpu = QCheckBox("Use graphics card for the heavy models")
        self.gpu.setToolTip("Tests your graphics card first. It is used only if it is correct and faster")
        self.gpu.setChecked(settings.value("gpu", False, type=bool))
        box.addWidget(self.gpu)
        box.addWidget(self._hint(
            "New choices are used for files searched from now on. For a file that is already done,\n"
            "press \"Search again\" on the main window."
        ))
        done = QPushButton("Done", objectName="primary")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        box.addWidget(done, 0, Qt.AlignmentFlag.AlignRight)
        self._refresh()

    # --- what the searches use ---

    def setup(self) -> SearchSetup:
        return DETECTORS[self.detector]._replace(gpu=self.gpu.isChecked(), large=self.large)

    @property
    def large(self) -> bool:
        return self.check == "Large" and has_big_model()

    def set_detector(self, name: str) -> None:
        self.detector = name
        self.settings.setValue("detector", name)
        self._refresh()

    def set_check(self, name: str) -> None:
        if name == "Large" and not has_big_model():  # someone deleted the file
            name = "Small"
        self.check = name
        self.settings.setValue("body_check", name)
        self._refresh()

    # --- page ---

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.engine_worker:  # once, and in the background: it loads the large model
            self.engine_worker = EngineWorker()
            self.engine_worker.ready.connect(
                lambda name: self.engine_text.setText(f"Chosen for the large 18+ model on this PC: {name}")
            )
            self.engine_worker.start()

    @staticmethod
    def _hint(text: str) -> QLabel:
        label = QLabel(text, objectName="hint")
        label.setWordWrap(True)
        return label

    def _group(self, texts: dict, choose) -> QFrame:
        frame = QFrame(objectName="panel")
        grid = QGridLayout(frame)
        grid.setHorizontalSpacing(16)
        grid.setColumnStretch(1, 1)
        for column, title in ((2, "Speed"), (3, "Accuracy")):
            grid.addWidget(QLabel(title, objectName="hint"), 0, column)
        group = QButtonGroup(frame)
        for line, (name, (_, text, speed, accuracy)) in enumerate(texts.items(), 1):
            button = self.rows[name] = QRadioButton(name)
            button.setAccessibleDescription(text)
            button.clicked.connect(lambda _=False, name=name: choose(name))
            group.addButton(button)
            grid.addWidget(button, line, 0)
            grid.addWidget(self._hint(text), line, 1)
            for column, title, value in ((2, "Speed", speed), (3, "Accuracy", accuracy)):
                dots = QLabel("\u25cf" * value + "\u25cb" * (3 - value))
                dots.setAccessibleName(f"{title} {value} of 3")
                grid.addWidget(dots, line, column)
        return frame

    def _refresh(self) -> None:
        self.rows[self.detector].setChecked(True)
        self.rows[self.check].setChecked(True)
        self.rows["Large"].setEnabled(has_big_model())
        self.changed.emit()


class ModelButton(QPushButton):
    """Shows the current model. Its menu switches it with one click."""

    def __init__(self, options: Options):
        super().__init__()
        self.options = options
        self.setToolTip("Switch between fast and accurate. For files searched from now on")
        menu = QMenu(self)
        self.actions_by_name: dict[str, QAction] = {}
        for title, texts, choose in (
            ("Detector", DETECTOR_TEXTS, options.set_detector),
            ("18+ body parts", CHECK_TEXTS, options.set_check),
        ):
            header = menu.addAction(title)
            header.setEnabled(False)
            group = QActionGroup(menu)
            for name, (short, *_rest) in texts.items():
                action = menu.addAction(f"{name}: {short}")
                action.setCheckable(True)
                action.triggered.connect(lambda _=False, name=name, choose=choose: choose(name))
                group.addAction(action)
                self.actions_by_name[name] = action
            menu.addSeparator()
        menu.addAction("All options...", options.open)
        self.setMenu(menu)
        options.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        for name in (self.options.detector, self.options.check):
            self.actions_by_name[name].setChecked(True)
        self.setText(f"{self.options.detector}, {self.options.check.lower()} 18+")
