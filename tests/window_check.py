"""Opens the real window and closes it again, started the way the user starts it: one
process that watches, one with the app, and the key over stdin. With --crash the app is
killed once, and must bring its file back.

    python tests/window_check.py [--crash]     (with the Python that has the libraries)
"""
import os
import signal
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def app(place: Path, crash: bool) -> int:
    from PySide6.QtCore import QTimer

    from privcensored import __main__, recovery
    from privcensored.ui import main_window

    def look(window) -> None:
        saved = recovery.vault() and (recovery.vault().folder / "session").exists()
        if window.media and not saved:
            return QTimer.singleShot(200, lambda: look(window))
        crashed = place / "crashed"
        if crash and not crashed.exists():
            crashed.touch()
            os.kill(os.getpid(), signal.SIGTERM)
        with open(place / "seen", "w", encoding="utf-8") as file:
            print(window.isVisible(), recovery.vault() is not None, [f.path.name for f in window.media], file=file)
        window.close()

    class Window(main_window.MainWindow):
        def show(self) -> None:
            super().show()
            QTimer.singleShot(1500, lambda: look(self))

    main_window.MainWindow = Window
    return __main__.run_app()


def main() -> int:
    crash = "--crash" in sys.argv
    if os.environ.get("PRIVCENSORED_CHILD"):
        sys.argv = sys.argv[:2]  # the app opens every argument as a file
        return app(Path(os.environ["CHECK_PLACE"]), crash)
    from PIL import Image

    from privcensored import report
    from privcensored.ui import report_window

    asked = []
    report_window.show_crash = lambda reason, log, kept: asked.append(reason) or len(asked) == 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        place = Path(name)
        os.environ.update(CHECK_PLACE=name, APPDATA=name, XDG_DATA_HOME=name, XDG_CONFIG_HOME=name)
        Image.new("RGB", (320, 240), "grey").save(place / "grey.png")
        code = report.run_and_watch([sys.executable, __file__, str(place / "grey.png"), *["--crash"] * crash])
        seen = (place / "seen").read_text("utf-8").strip() if (place / "seen").exists() else report.read_log()
    print(f"code {code}, crashes {len(asked)}, seen: {seen}")
    good = code == 0 and seen == "True True ['grey.png']" and len(asked) == crash
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
