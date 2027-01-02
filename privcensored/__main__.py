import os
import sys
import traceback

from . import recovery, report


def show_errors() -> None:
    """There is no console window, so show problems and keep them in a file."""
    from .ui.report_window import ReportWindow

    shown = set()

    def on_error(kind, error, trace) -> None:
        place = (kind, traceback.extract_tb(trace)[-1].lineno if trace else 0)
        if sys.stderr:
            traceback.print_exception(kind, error, trace)
        if place in shown:  # once is enough for the same problem
            report.note(f"ERROR again: {error}")
            return
        shown.add(place)
        text = report.log_error(kind, error, trace)
        ReportWindow("Something went wrong", f"{error}\n\nYou can go on working.", text).exec()

    sys.excepthook = on_error


def run_app() -> int:
    again = recovery.take_key()
    report.start_log()
    try:
        return _open_window(again)
    except Exception:
        # Without a console window nobody would see this.
        report.log_error(*sys.exc_info())
        traceback.print_exc()
        return report.START_FAILED


def _open_window(again: bool) -> int:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .power import no_crash_dumps, run_at_full_speed
    from .ui.app_icon import set_app_icon
    from .ui.main_window import MainWindow
    from .ui.theme import apply_theme

    no_crash_dumps()
    run_at_full_speed()
    app = QApplication(sys.argv)
    app.setApplicationName("PrivCensored")
    app.setOrganizationName("PrivCensored")
    set_app_icon(app)
    apply_theme(app)
    show_errors()
    alive = QTimer(interval=1000)
    alive.timeout.connect(report.still_alive)
    alive.start()
    window = MainWindow()
    window.show()
    if not (again and window.bring_back()):
        window.add_files(sys.argv[1:])
    code = app.exec()
    report.end_log()
    return code


def main() -> int:
    if os.environ.get(report.CHILD):
        return run_app()
    return report.run_and_watch([sys.executable, "-m", "privcensored", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
