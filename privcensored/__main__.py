import sys

from PySide6.QtWidgets import QApplication

from .ui.main_window import MainWindow
from .ui.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PrivCensored")
    app.setOrganizationName("PrivCensored")
    apply_theme(app)
    window = MainWindow()
    window.show()
    window.add_files(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
