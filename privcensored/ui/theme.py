"""Dark theme: a palette for the standard controls plus a few style rules."""
from PySide6.QtGui import QColor, QPalette

LEVEL_COLORS = {3: "#2f7d52", 2: "#8f6210", 1: "#b0433c", 0: "#4a5158"}

STYLE = """
QFrame#panel { background: #23272b; border-radius: 8px; }
QFrame#facelook, QFrame#bodylook { background: #1d2124; border-radius: 8px; border: 1px solid #353c42; }
QFrame#facelook { border-left: 4px solid #4cc2b2; }
QFrame#bodylook { border-left: 4px solid #e0a03c; }
QPushButton#facelooktitle, QPushButton#bodylooktitle {
    background: transparent; border: none; padding: 4px 0; text-align: left; font-size: 14px; font-weight: 700;
}
QPushButton#facelooktitle { color: #7fe0d2; }
QPushButton#bodylooktitle { color: #f2bf6b; }
QPushButton#facelooktitle:hover, QPushButton#bodylooktitle:hover { color: #ffffff; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: 0; }
QLabel#heading { font-weight: 600; color: #ffffff; }
QLabel#hint { color: #a3abb2; }
QLabel#hint[warn="true"] { color: #f2b85c; }
QPushButton {
    background: #343a40; border: 1px solid #4b535a; border-radius: 6px; padding: 6px 10px;
}
QPushButton:hover { background: #3e454c; }
QPushButton:checked { background: #1f5f58; border-color: #37a597; }
QPushButton:focus { border-color: #6fd8ca; }
QPushButton:disabled { color: #767e85; background: #2a2e32; }
QPushButton#primary { background: #23776c; border-color: #37a597; font-weight: 600; color: #ffffff; }
QPushButton#primary:hover { background: #2a887b; }
QPushButton#primary:disabled { background: #2a2e32; border-color: #4b535a; color: #767e85; }
QPushButton#mainswitch { font-size: 14px; font-weight: 600; border-width: 2px; color: #a3abb2; }
QPushButton#mainswitch:checked { background: #23776c; border-color: #4cc2b2; color: #ffffff; }
QPushButton#mainswitch:hover { border-color: #6fd8ca; }
QPushButton#mainswitch:focus { border-color: #ffffff; }
QListWidget, QLineEdit, QPlainTextEdit { background: #1b1e21; border: 1px solid #4b535a; border-radius: 6px; padding: 4px; }
QListWidget:focus, QLineEdit:focus { border-color: #6fd8ca; }
QListWidget::item { padding: 6px; border-radius: 4px; }
QListWidget::item:selected { background: #1f5f58; color: #ffffff; }
QToolButton#person { background: #23272b; border: 2px solid #3a4148; border-radius: 6px; font-size: 11px; }
QToolButton#person:hover { background: #343a40; }
QToolButton#person:checked { border-color: #4cc2b2; background: #1f3d3a; }
QToolButton#person:focus { background: #343a40; }
QPushButton#time { padding: 0; font-size: 11px; background: transparent; border: 0; color: #9fd8d0; }
QPushButton#time:hover, QPushButton#time:focus { color: #ffffff; text-decoration: underline; }
QPushButton#switch { padding: 0; font-size: 12px; background: #1f5f58; border-color: #37a597; }
QPushButton#switch:hover { background: #277a71; }
QPushButton#switch[off="true"] { background: #4a3a1c; border-color: #f2b85c; color: #f2b85c; }
QScrollBar:horizontal { background: transparent; height: 8px; }
QScrollBar::handle:horizontal { background: #4b535a; border-radius: 4px; min-width: 30px; }
QSlider { min-height: 20px; }
QSlider::groove:horizontal { height: 4px; background: #4b535a; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #37a597; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #e6e8ea; }
QSlider::handle:horizontal:focus { background: #6fd8ca; }
QLabel#highlevel, QLabel#middlelevel, QLabel#lowlevel { border-radius: 9px; padding: 2px 10px; font-weight: 600; }
QLabel#highlevel { background: #1d5c53; color: #b9f3ea; }
QLabel#middlelevel { background: #3a434a; color: #e3e8ec; }
QLabel#lowlevel { background: #5a4522; color: #ffe0a8; }
QProgressBar { background: #1b1e21; border: 1px solid #4b535a; border-radius: 6px; text-align: center; }
QProgressBar::chunk { background: #23776c; border-radius: 5px; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #4b535a; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {
    background: transparent; height: 0; width: 0;
}
"""


def dark_palette() -> QPalette:
    palette = QPalette()
    role = QPalette.ColorRole
    for name, color in {
        role.Window: "#1b1e21", role.WindowText: "#e6e8ea", role.Base: "#1b1e21",
        role.AlternateBase: "#23272b", role.Text: "#e6e8ea", role.Button: "#343a40",
        role.ButtonText: "#e6e8ea", role.ToolTipBase: "#343a40", role.ToolTipText: "#e6e8ea",
        role.PlaceholderText: "#8b949b", role.Highlight: "#23776c", role.HighlightedText: "#ffffff",
        role.Link: "#6fd8ca",
    }.items():
        palette.setColor(name, QColor(color))
    for name in (role.Text, role.ButtonText, role.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, name, QColor("#767e85"))
    return palette


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE)
