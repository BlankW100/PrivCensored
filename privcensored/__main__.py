import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __version__
from .power import run_at_full_speed
from .ui.main_window import MainWindow
from .ui.theme import apply_theme


def show_errors() -> None:
    """There is no console window, so show problems and keep them in a file."""
    folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation))
    shown = set()

    def report(kind, error, trace) -> None:
        text = f"PrivCensored {__version__}\n" + "".join(traceback.format_exception(kind, error, trace))
        if sys.stderr:
            print(text, file=sys.stderr)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "errors.log", "a", encoding="utf-8") as log:
                log.write(text + "\n")
        except OSError:
            pass
        place = (kind, traceback.extract_tb(trace)[-1].lineno if trace else 0)
        if place in shown:  # once is enough for the same problem
            return
        shown.add(place)
        box = QMessageBox(QMessageBox.Icon.Warning, "PrivCensored", f"Something went wrong: {error}")
        box.setInformativeText("You can go on working. The details below help to fix it.")
        box.setDetailedText(text)
        box.exec()

    sys.excepthook = report


def main() -> int:
    run_at_full_speed()
    app = QApplication(sys.argv)
    app.setApplicationName("PrivCensored")
    app.setOrganizationName("PrivCensored")
    apply_theme(app)
    show_errors()
    window = MainWindow()
    window.show()
    window.add_files(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
