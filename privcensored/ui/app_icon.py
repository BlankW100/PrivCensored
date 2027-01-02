"""The program icon, for the windows and the taskbar."""

import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

ICON = Path(__file__).parent.parent / "icon.ico"


def set_app_icon(app: QApplication) -> None:
    if sys.platform == "win32":
        # Without a name of its own, Windows shows the Python icon in the taskbar.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PrivCensored")
    app.setWindowIcon(QIcon(str(ICON)))
