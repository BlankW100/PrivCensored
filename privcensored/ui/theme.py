"""Dark theme: a palette for the standard controls plus the style rules."""
from PySide6.QtGui import QColor, QPalette

BACK, DEEP, RAISED, LINE, EDGE = "#17191b", "#101112", "#1f2224", "#2d3134", "#41474b"
TEXT_COLOR, MUTED = "#e6e8e9", "#a9b0b4"
TEAL, AMBER, CHECK = "#7fd8cb", "#f0b75e", "#ffd84d"  # faces, 18+ parts, warnings
LEVEL_COLORS = {3: "#2f7d52", 2: "#8f6210", 1: "#b0433c", 0: "#4a5158"}

STYLE = """
* { font-size: 13px; }
QMainWindow, QDialog { background: @BACK; }
QFrame#header { border: 0; border-bottom: 1px solid @LINE; }
QFrame#left { border: 0; border-right: 1px solid @LINE; }
QFrame#right { border: 0; border-left: 1px solid @LINE; }
QFrame#stage { background: @DEEP; border: 0; }
QFrame#transport { background: @DEEP; border: 0; border-top: 1px solid #1d2022; }
QFrame#time { background: #16191a; border: 0; border-top: 1px solid @LINE; }
QFrame#strip { border: 0; border-top: 1px solid @LINE; }
QFrame#section { border: 0; border-bottom: 1px solid @LINE; }
QFrame#foot { border: 0; border-top: 1px solid @LINE; }
QFrame#panel { background: @RAISED; border: 1px solid @LINE; border-radius: 8px; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: 0; }

QLabel#title { font-size: 15px; font-weight: 700; }
QLabel#heading { font-weight: 600; color: #ffffff; }
QLabel#hint { color: @MUTED; font-size: 12px; }
QLabel#hint[look="warn"] { color: @AMBER; }
QPushButton#segment[live="true"] { color: #ff9d94; font-weight: 700; }
QPushButton#segment[live="true"]:checked { color: #b3261e; }
QLabel#info { color: #c3c9cc; padding: 5px 14px; }
QLabel#info[look="warn"] { color: @AMBER; }
QLabel#info[look="check"] { color: @CHECK; font-weight: 600; }
QLabel#badge { color: #ffffff; border-radius: 6px; padding: 5px; font-weight: 600; }
QLabel#sectiontitle { font-size: 15px; font-weight: 700; }
QLabel#sectiontitle[kind="face"], QLabel#keygroup { color: @TEAL; }
QLabel#sectiontitle[kind="body"] { color: @AMBER; }
QLabel#keygroup { font-weight: 700; }
QLabel#key { border: 1px solid #7d868b; border-radius: 4px; padding: 1px 6px; font-size: 12px; font-weight: 600; }

QPushButton {
    background: @RAISED; border: 1px solid @EDGE; border-radius: 6px; padding: 0 11px; min-height: 30px;
}
QPushButton[square="true"] { padding: 0; }
QPushButton:hover { background: #2b3033; }
QPushButton:checked { background: @TEXT; color: #17191b; border-color: @TEXT; font-weight: 600; }
QPushButton:disabled { color: #6f777b; background: transparent; border-color: #30363a; }
QPushButton:focus { border: 2px solid #ffffff; }
QPushButton#primary { background: #35b8a6; border-color: #35b8a6; font-weight: 700; color: #0b1d1a; }
QPushButton#primary:hover { background: #48cab8; }
QPushButton#primary:focus { border-color: #ffffff; }
QPushButton#primary:disabled { background: #2a2e32; border-color: @EDGE; color: #737b80; }
QPushButton#check { background: @CHECK; border-color: @CHECK; color: #221c00; font-weight: 700; }
QPushButton#check:hover { background: #ffe27c; }
QPushButton#check:focus { border-color: #ffffff; }
QPushButton#tight { padding: 0 3px; }
QPushButton#flat { background: transparent; border-color: transparent; padding: 0 6px; font-weight: 600; }
QPushButton#flat:hover { background: #2b3033; }
QPushButton#flat:focus { border-color: #ffffff; }
QPushButton#segment { background: transparent; padding: 0 4px; min-height: 28px; }
QPushButton#segment:hover { background: #262a2d; }
QPushButton#segment:checked { background: @TEXT; }
QPushButton#segment:focus { border-color: @TEAL; }
QPushButton#link {
    background: transparent; border: 1px solid transparent; color: @TEAL; font-weight: 600; text-align: left;
    padding: 0 2px; min-height: 24px;
}
QPushButton#link:hover { text-decoration: underline; }
QPushButton#link:focus { border: 1px solid #ffffff; }
QPushButton#fold { background: transparent; border: 2px solid transparent; padding: 0; }
QPushButton#fold:hover { background: @RAISED; }
QPushButton#fold:focus { border-color: #ffffff; }
QPushButton#onoff {
    background: transparent; border-radius: 14px; min-height: 26px; min-width: 24px; padding: 0 10px; font-weight: 700;
}
QPushButton#onoff:checked[kind="face"] { background: #35b8a6; border-color: #35b8a6; color: #0b1d1a; }
QPushButton#onoff:checked[kind="body"] { background: #e3a343; border-color: #e3a343; color: #241700; }
QPushButton#onoff:focus, QPushButton#onoff:checked:focus { border-color: #ffffff; }
QPushButton#add { background: transparent; border: 1px dashed #6a7277; border-radius: 8px; }
QPushButton#add:hover { background: @RAISED; }
QPushButton#add:focus { border: 2px solid #ffffff; }
QPushButton::menu-indicator { subcontrol-position: right center; subcontrol-origin: padding; right: 6px; }
QToolButton#style { background: @RAISED; border: 1px solid @EDGE; border-radius: 8px; padding: 4px 0 2px 0; }
QToolButton#style:hover { background: #2b3033; }
QToolButton#style:checked { font-weight: 600; background: #263431; border: 2px solid @TEAL; }
QToolButton#style:checked[kind="body"] { background: #372d1d; border-color: @AMBER; }
QToolButton#style:focus { border: 2px solid #ffffff; }

QListWidget { background: transparent; border: 0; }
QListWidget#files:focus { background: transparent; }
QLineEdit, QPlainTextEdit { background: @RAISED; border: 1px solid @EDGE; border-radius: 6px; padding: 3px 6px; }
QLineEdit { min-height: 22px; }
QLineEdit:hover { border-color: #6a7277; }
QLineEdit:focus { border-color: @TEAL; background: #0e1011; }
QLineEdit:disabled { color: #6f777b; }
QComboBox { background: #23272a; border: 1px solid @EDGE; border-radius: 6px; padding: 3px 8px; min-height: 22px; }
QComboBox:hover { background: #2b3033; }
QComboBox:focus { border: 2px solid #ffffff; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox::down-arrow { image: none; }
QComboBox QAbstractItemView { background: #23272a; border: 1px solid @EDGE; selection-background-color: #23776c; }
QTabWidget::pane { border: 1px solid @LINE; border-radius: 6px; }
QTabBar::tab { background: transparent; color: @MUTED; padding: 7px 14px; border: 0; }
QTabBar::tab:selected { color: #ffffff; font-weight: 600; border-bottom: 2px solid @TEAL; }
QCheckBox { min-height: 26px; spacing: 8px; }
QRadioButton { min-height: 24px; spacing: 8px; }
QCheckBox::indicator, QRadioButton::indicator {
    width: 8px; height: 8px; padding: 3px; border: 1px solid #8b949b; background-clip: content; background: transparent;
}
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:checked, QRadioButton::indicator:checked { border-color: @TEAL; background-color: @TEAL; }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { border-color: #41474b; }
QCheckBox:focus, QRadioButton:focus { color: #ffffff; text-decoration: underline; }

QSlider { min-height: 22px; }
QSlider::groove:horizontal { height: 5px; background: #474d51; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #35b8a6; border-radius: 2px; }
QSlider::handle:horizontal { width: 15px; margin: -5px 0; border-radius: 7px; background: #f1f3f4; }
QSlider::handle:horizontal:focus { background: @TEAL; }
QLabel#highlevel, QLabel#middlelevel, QLabel#lowlevel { border-radius: 9px; padding: 2px 10px; font-weight: 600; }
QLabel#highlevel { background: #1d5c53; color: #b9f3ea; }
QLabel#middlelevel { background: #3a434a; color: #e3e8ec; }
QLabel#lowlevel { background: #5a4522; color: #ffe0a8; }
QProgressBar { background: @RAISED; border: 1px solid @EDGE; border-radius: 6px; text-align: center; min-height: 26px; }
QProgressBar::chunk { background: #23776c; border-radius: 5px; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar:horizontal { background: transparent; height: 10px; }
QScrollBar::handle { background: #4b5357; border-radius: 4px; margin: 1px; }
QScrollBar::handle:hover { background: #69737a; }
QScrollBar::handle:vertical { min-height: 30px; }
QScrollBar::handle:horizontal { min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {
    background: transparent; height: 0; width: 0;
}
QToolTip { background: #e6e8e9; color: #17191b; border: 0; padding: 4px 6px; }
"""
for _name, _color in {"@BACK": BACK, "@DEEP": DEEP, "@RAISED": RAISED, "@LINE": LINE, "@EDGE": EDGE,
                      "@TEXT": TEXT_COLOR, "@MUTED": MUTED, "@TEAL": TEAL, "@AMBER": AMBER, "@CHECK": CHECK}.items():
    STYLE = STYLE.replace(_name, _color)


def dark_palette() -> QPalette:
    palette = QPalette()
    role = QPalette.ColorRole
    for name, color in {
        role.Window: "#17191b", role.WindowText: "#e6e8e9", role.Base: "#17191b",
        role.AlternateBase: "#1f2224", role.Text: "#e6e8e9", role.Button: "#23272a",
        role.ButtonText: "#e6e8e9", role.ToolTipBase: "#23272a", role.ToolTipText: "#e6e8e9",
        role.PlaceholderText: "#8b949b", role.Highlight: "#23776c", role.HighlightedText: "#ffffff",
        role.Link: "#6fd8ca",
    }.items():
        palette.setColor(name, QColor(color))
    for name in (role.Text, role.ButtonText, role.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, name, QColor("#737b80"))
    return palette


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE)
