"""Right-hand panel: what to censor, and one box of settings for each."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from ..effects import (
    BODY_REGIONS, CHEST_STYLES, EFFECTS, EMOJI_DIR, FACE_REGIONS, FONTS, LEVEL_NAMES, RANDOM_EMOJI, Layer,
    emoji_names, load_picture, privacy_level,
)
from .theme import LEVEL_COLORS
from .widgets import keep_focus, ComboBox, Slider

UPLOAD = "Upload own image..."
ADVICE = {
    3: "The whole face is replaced.",
    2: "Hides the face from people, but software may still recognise it.",
    1: "The person may still be recognisable.",
    0: "Nothing is censored. Turn on Faces or 18+ body parts at the top.",
}


def copy_look(layers: list[Layer]) -> list[Layer]:
    return [Layer(**layer.to_dict()) for layer in layers]


class LookBox(QFrame):
    """The settings for one kind of thing: faces, or 18+ body parts."""

    changed = Signal()

    def __init__(self, title: str, name: str, regions: dict[str, str]):
        super().__init__(objectName=name)
        self.title, self.regions = title, regions
        self.layer: Layer | None = None
        self._page: QWidget | None = None
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(10, 8, 10, 8)
        self._box.setSpacing(4)
        self.header = QPushButton(objectName=f"{name}title", checkable=True, checked=True)
        self.header.setToolTip("Click to fold or unfold")
        self.header.toggled.connect(self._fold)
        self._box.addWidget(self.header)
        self._fold(True)

    def _fold(self, is_open: bool) -> None:
        self.header.setText(f"{'\u25be' if is_open else '\u25b8'}  {self.title}")
        if self._page:
            self._page.setVisible(is_open)

    def show_layer(self, layer: Layer | None) -> None:
        """Changes go straight into `layer`. None hides the box."""
        self.layer = layer
        self.setVisible(layer is not None)
        self._rebuild()

    def _rebuild(self) -> None:
        if self._page:
            self._page.hide()
            self._box.removeWidget(self._page)
            self._page.deleteLater()  # later, because one of its dropdowns may have called this
            self._page = None
        if self.layer is None:
            return
        self._page = QWidget()
        form = QFormLayout(self._page)
        form.setContentsMargins(0, 4, 0, 4)
        form.setVerticalSpacing(9)
        self._build_form(form, self.layer)
        keep_focus(self._page)
        self._box.addWidget(self._page)
        self._page.setVisible(self.header.isChecked())

    def _set(self, key: str, value, rebuild: bool = False) -> None:
        setattr(self.layer, key, value)
        if rebuild:
            self._rebuild()
        self.changed.emit()

    def _style(self, form) -> None:
        names = {key: UPLOAD if key == "image" and not self.layer.image_path else name
                 for key, name in EFFECTS.items()}
        box = ComboBox()
        box.setAccessibleName("Style")
        for value, name in names.items():
            box.addItem(name, value)
        box.setCurrentIndex(box.findData(self.layer.effect))

        def pick(index):
            value = box.itemData(index)
            if value == "image" and not self.layer.image_path:
                if not self._upload():  # nothing chosen, so keep the old style
                    box.setCurrentIndex(box.findData(self.layer.effect))
                return
            self._set("effect", value, rebuild=True)

        box.activated.connect(pick)
        form.addRow("Style", box)

    def _slider(self, form, label, key, low, high, unit="%", tip="") -> None:
        layer = self.layer
        slider = Slider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(getattr(layer, key))
        slider.setAccessibleName(label)
        slider.setToolTip(tip)
        value = QLabel(f"{getattr(layer, key)}{unit}")
        value.setFixedWidth(44)
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def update(number):
            value.setText(f"{number}{unit}")
            self._set(key, number)

        slider.valueChanged.connect(update)
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(value)
        form.addRow(label, row)

    def _choice(self, form, label, key, options: dict, rebuild=False) -> None:
        box = ComboBox()
        box.setAccessibleName(label)
        for value, name in options.items():
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findData(getattr(self.layer, key))))

        def pick(index):
            value = box.itemData(index)  # read first, a rebuild deletes the box
            self._set(key, value, rebuild)

        box.activated.connect(pick)
        form.addRow(label, box)

    def _color(self, form, label, key) -> None:
        button = QPushButton()
        button.setAccessibleName(label)

        def paint():
            color = QColor(getattr(self.layer, key))
            ink = "#000000" if color.lightness() > 140 else "#ffffff"
            button.setText(color.name())
            button.setStyleSheet(f"background: {color.name()}; color: {ink};")

        def pick():
            color = QColorDialog.getColor(QColor(getattr(self.layer, key)), self, label)
            if color.isValid():
                self._set(key, color.name())
                paint()

        button.clicked.connect(pick)
        paint()
        form.addRow(label, button)

    def _build_form(self, form: QFormLayout, layer: Layer) -> None:
        self._choice(form, "Cover", "region", self.regions, rebuild=True)
        if layer.region in ("body", "breasts", "male_chest"):
            self._choice(form, "Chest", "chest", CHEST_STYLES)
        self._style(form)
        effect = layer.effect

        if effect == "mosaic":
            self._slider(form, "Blocks", "blocks", 2, 40, "", "Blocks across the face. Fewer means chunkier.")
            self._choice(form, "Block shape", "block_shape",
                         {"square": "Square", "hexagon": "Hexagon", "dots": "Dots"})
        elif effect == "cover":
            self._color(form, "Colour", "color")
            text = QLineEdit(layer.text)
            text.setPlaceholderText("Leave empty for a plain bar")
            text.setAccessibleName("Text")
            text.setMaxLength(60)
            text.textChanged.connect(lambda t: self._set("text", t))
            form.addRow("Text", text)
            self._color(form, "Text colour", "text_color")
            self._choice(form, "Font", "font", {name: name for name in FONTS})
            self._slider(form, "Text size", "text_size", 20, 100)
        elif effect == "glitch":
            self._choice(form, "Type", "glitch_mode",
                         {"safe": "Safe (replaces the face)", "real": "Real (distorts the face)"})
            self._slider(form, "Strength", "strength", 5, 100)
            self._slider(form, "Slice size", "slice_size", 5, 60)
            self._slider(form, "Colour split", "color_split", 0, 100)
            self._slider(form, "Speed", "speed", 1, 30, "/s", "Changes per second")
            moving = QCheckBox("Moving (photos are saved as GIF)")
            moving.setChecked(bool(layer.moving))
            moving.toggled.connect(lambda on: self._set("moving", int(on)))
            form.addRow(moving)
        elif effect == "emoji":
            self._emoji(form)
        elif effect == "image":
            button = QPushButton(Path(layer.image_path).name if layer.image_path else UPLOAD)
            button.setToolTip("Click to choose another image")
            button.clicked.connect(self._upload)
            form.addRow("Your image", button)
            note = QLabel("Always square (1:1). Other shapes are cut from the middle.")
            note.setObjectName("hint")
            note.setWordWrap(True)
            form.addRow(note)
        elif effect == "blur":
            self._slider(form, "Strength", "blur", 10, 100)

        self._slider(form, "Opacity", "opacity", 0, 100)
        self._slider(form, "Width" if effect not in ("emoji", "image") else "Size", "width", 50, 250)
        if effect not in ("emoji", "image"):
            self._slider(form, "Height", "height", 50, 250)
            self._shape(form)
        self._slider(form, "Tilt", "rotate", -180, 180, "°")
        self._slider(form, "Move across", "offset_x", -100, 100)
        self._slider(form, "Move down", "offset_y", -100, 100)

    def _shape(self, form: QFormLayout) -> None:
        corner = self.layer.corner
        box = ComboBox()
        box.setAccessibleName("Shape")
        for name, value in (("Rectangle", 0), ("Rounded", 40), ("Oval", 100)):
            box.addItem(name, value)
        box.setCurrentIndex(0 if corner <= 0 else 2 if corner >= 100 else 1)
        box.activated.connect(lambda i: self._set("corner", box.itemData(i), rebuild=True))
        form.addRow("Shape", box)
        if 0 < corner < 100:
            self._slider(form, "Roundness", "corner", 1, 99)

    def _emoji(self, form: QFormLayout) -> None:
        box = ComboBox()
        box.setIconSize(QSize(28, 28))
        box.setAccessibleName("Emoji")
        for name in emoji_names():
            box.addItem(QIcon(str(EMOJI_DIR / f"{name}.png")), "", name)
        box.addItem("Random per person", RANDOM_EMOJI)
        box.addItem(UPLOAD, UPLOAD)
        box.setCurrentIndex(max(0, box.findData(self.layer.emoji)))

        def pick(index):
            if box.itemData(index) != UPLOAD:
                self._set("emoji", box.itemData(index))
            elif not self._upload():
                box.setCurrentIndex(box.findData(self.layer.emoji))

        box.activated.connect(pick)
        form.addRow("Emoji", box)

    def _ask_image(self) -> str:
        """Let the user choose a picture. Returns "" if there is none to use."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Upload own image", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if path:
            try:
                load_picture(path)
            except (OSError, ValueError):
                QMessageBox.warning(self, "PrivCensored", "That image could not be opened.")
                return ""
        return path

    def _upload(self) -> bool:
        path = self._ask_image()
        if path:
            self.layer.effect = "image"
            self._set("image_path", path, rebuild=True)
        return bool(path)


class LayerPanel(QFrame):
    changed = Signal()
    use_everywhere = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setFixedWidth(340)
        self.layers: list[Layer] = [Layer()]
        self.aside: dict[tuple[int, str], list[Layer]] = {}  # settings of what is turned off, for each file

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # What to censor comes first: it is the main choice.
        root.addWidget(self._heading("What to censor"))
        switches = QHBoxLayout()
        self.face_box = self._switch("Faces", "Turn off to skip the search for faces, which saves time")
        self.face_box.clicked.connect(lambda on: self._turn("face", on))
        self.body_box = self._switch(
            "18+ body parts", "Finds visibly nude breasts, genitals and buttocks. Covered ones are ignored"
        )
        self.body_box.clicked.connect(lambda on: self._turn("body", on))
        switches.addWidget(self.face_box)
        switches.addWidget(self.body_box)
        root.addLayout(switches)

        self.title = self._heading("")
        self.title.setToolTip("Each file keeps its own look")
        root.addWidget(self.title)

        self.face_look = LookBox("Settings for faces", "facelook", FACE_REGIONS)
        self.body_look = LookBox("Settings for 18+ body parts", "bodylook", BODY_REGIONS)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 6, 0)
        column.setSpacing(10)
        for look in (self.face_look, self.body_look):
            look.changed.connect(self._notify)
            column.addWidget(look)
        column.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(page)
        root.addWidget(self.scroll, 1)

        self.badge = QLabel()
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.advice = QLabel()
        self.advice.setObjectName("hint")
        self.advice.setWordWrap(True)
        everywhere = QPushButton("Use this look for all files")
        everywhere.clicked.connect(self.use_everywhere)
        root.addWidget(everywhere)
        root.addWidget(self.badge)
        root.addWidget(self.advice)
        self.show_look(self.layers, "")

    def show_look(self, layers: list[Layer], name: str) -> None:
        """Show one file's look. Edits change `layers` in place."""
        self.layers = layers
        self.title.setText(self.title.fontMetrics().elidedText(
            f"Look for {name}" if name else "Look", Qt.TextElideMode.ElideMiddle, 300))
        self._show_layers()

    @staticmethod
    def _heading(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("heading")
        return label

    @staticmethod
    def _switch(name: str, tip: str) -> QPushButton:
        """A large button that shows whether it is on."""
        button = QPushButton(objectName="mainswitch", checkable=True)
        button.setAccessibleName(name)
        button.setToolTip(tip)
        button.setFixedHeight(58)
        button.toggled.connect(lambda on: button.setText(f"{name}\n{'\u2713 On' if on else 'Off'}"))
        button.setText(f"{name}\nOff")
        return button

    def _of(self, kind: str) -> list[Layer]:
        return [layer for layer in self.layers if (layer.region in BODY_REGIONS) == (kind == "body")]

    def _show_layers(self) -> None:
        for look, kind in ((self.face_look, "face"), (self.body_look, "body")):
            look.show_layer(next(iter(self._of(kind)), None))
        self._notify()

    def forget(self, layers: list[Layer]) -> None:
        """The file is gone, and another one's look may get the same id."""
        for kind in ("face", "body"):
            self.aside.pop((id(layers), kind), None)

    def _turn(self, kind: str, on: bool) -> None:
        """Turn faces or body parts on or off. Their settings are kept."""
        if on:
            new = self.aside.pop((id(self.layers), kind), None)
            new = new or [Layer() if kind == "face" else Layer(region="body", effect="cover")]
        else:
            self.aside[id(self.layers), kind] = self._of(kind)
            new = []
        face, body = (new, self._of("body")) if kind == "face" else (self._of("face"), new)
        self.layers[:] = face + body
        self._show_layers()

    def _notify(self) -> None:
        level = privacy_level(self.layers)
        face, body = bool(self._of("face")), bool(self._of("body"))
        body_only = body and not face
        see_through = [name for name, on, kind in (("Faces", face, "face"), ("18+ body parts", body, "body"))
                       if on and all(layer.opacity <= 0 for layer in self._of(kind))]
        self.badge.setText("Faces are not covered" if body_only else f"Privacy: {LEVEL_NAMES[level]}")
        self.badge.setStyleSheet(
            f"background: {LEVEL_COLORS[level]}; color: white; border-radius: 6px; padding: 6px; font-weight: 600;"
        )
        advice = "Turn on Faces to hide who it is." if body_only else ADVICE[level]
        if see_through:
            advice = f"{' and '.join(see_through)}: the opacity is 0, so nothing is hidden. Raise it."
        self.advice.setText(advice)
        self.face_box.setChecked(face)
        self.body_box.setChecked(body)
        self.changed.emit()
