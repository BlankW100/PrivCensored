"""Controls that ignore the mouse wheel, and buttons that leave the keyboard alone.

Qt changes the value of dropdowns and sliders when the wheel turns over them, so
scrolling the page changed settings by accident. Ignored events go on to the
page, which scrolls.
"""
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QHBoxLayout, QLineEdit, QPushButton, QSlider, QWidget,
)

from .icons import DARK, MUTE, TEXT, icon, paint_icon

ARROWS = (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)


def finish_typing() -> None:
    """Take over what was typed, as if the user had left the field."""
    field = QApplication.focusWidget()
    if isinstance(field, QLineEdit):
        field.clearFocus()


class _ButtonKeys(QObject):
    """Qt moves the focus when an arrow key is pressed on a button. Here the
    arrows move through the video or the list, so the window gets them.
    Clicking a button ends typing, though the button does not take the keyboard."""

    def eventFilter(self, button, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress:
            finish_typing()
            before = QApplication.focusWidget()
            if isinstance(before, QAbstractButton) and before is not button:
                before.clearFocus()  # reached with Tab earlier, and Space would still press it
        if event.type() == QEvent.Type.KeyPress and event.key() in ARROWS:
            event.ignore()
            return True
        return False


_button_keys = _ButtonKeys()


def keep_focus(inside: QWidget) -> None:
    """Buttons take the keyboard only with Tab, not when clicked. Otherwise Space
    would press the last clicked button again instead of playing the video."""
    for button in inside.findChildren(QAbstractButton):
        if button.focusPolicy() != Qt.FocusPolicy.NoFocus:
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        button.installEventFilter(_button_keys)


class _Button(QPushButton):
    """With a little more room between the picture and the words."""

    def setText(self, text: str) -> None:
        super().setText(f" {text}" if text and not self.icon().isNull() else text)


def button(text: str = "", picture: str = "", tip: str = "", name: str = "", checkable: bool = False) -> QPushButton:
    """`name` is read aloud, and is only needed for buttons without text."""
    result = _Button()
    if picture:
        result.setIcon(icon(picture, TEXT, DARK))
    result.setText(text)
    result.setToolTip(tip)
    result.setAccessibleName(name or text)
    result.setCheckable(checkable)
    if not text:
        result.setProperty("square", True)
        result.setFixedWidth(32)
    return result


def restyle(widget: QWidget, **properties) -> None:
    """Set properties the style sheet looks at, and paint again if one changed."""
    if any(widget.property(key) != value for key, value in properties.items()):
        for key, value in properties.items():
            widget.setProperty(key, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class Segments(QWidget):
    """A row of buttons of which one is chosen."""

    chosen = Signal(object)

    def __init__(self, choices: dict, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.buttons: dict[object, QPushButton] = {}
        self.value = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        for value, text in choices.items():
            one = self.buttons[value] = QPushButton(text, objectName="segment", checkable=True)
            one.setAccessibleName(f"{name}: {text}")
            one.clicked.connect(lambda _=False, value=value: self._clicked(value))
            row.addWidget(one, 1)

    def _clicked(self, value) -> None:
        self.show_value(value)
        self.chosen.emit(value)

    def show_value(self, value) -> None:
        """None, or something else that is not in the row, chooses nothing."""
        self.value = value
        for key, one in self.buttons.items():
            one.setChecked(key == value)


class ComboBox(QComboBox):
    def __init__(self):
        super().__init__()
        # Not when clicked, or the letters for shortcuts would choose something here.
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def wheelEvent(self, event) -> None:
        event.ignore()

    def mousePressEvent(self, event) -> None:
        finish_typing()
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_icon(painter, "open", QRectF(self.width() - 20, self.height() / 2 - 6, 12, 12),
                   TEXT if self.isEnabled() else MUTE)


class Slider(QSlider):
    def wheelEvent(self, event) -> None:
        event.ignore()

    def mousePressEvent(self, event) -> None:
        finish_typing()
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        """With Shift the arrows make larger steps."""
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and event.key() in ARROWS:
            up = event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Up)
            self.setValue(self.value() + (self.pageStep() if up else -self.pageStep()))
        else:
            super().keyPressEvent(event)
