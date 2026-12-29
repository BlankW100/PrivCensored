"""Right-hand panel: presets, stacked layers and each layer's settings."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QSize, QStandardPaths, Qt, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QColorDialog, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QListWidget, QMessageBox, QPushButton, QScrollArea, QSlider, QVBoxLayout,
    QWidget,
)

from ..effects import (
    BODY_REGIONS, CHEST_STYLES, EFFECTS, EMOJI_DIR, FONTS, LEVEL_NAMES, RANDOM_EMOJI, REGIONS, Layer, emoji_names, load_picture,
    privacy_level, wants_body, wants_faces,
)
from .theme import LEVEL_COLORS

UPLOAD = "Upload own image..."
BUILT_IN = {
    "Face mosaic": [Layer()],
    "Solid black cover": [Layer(effect="cover")],
    "Black eye bar": [Layer(region="eyes", effect="cover")],
    "CENSORED eye bar": [Layer(region="eyes", effect="cover", text="CENSORED")],
    "CENSORED mouth bar": [Layer(region="mouth", effect="cover", text="CENSORED")],
    "REDACTED face": [Layer(effect="cover", text="REDACTED")],
    "Glitch face": [Layer(effect="glitch")],
    "Emoji face": [Layer(effect="emoji")],
    "Soft blur": [Layer(effect="blur")],
    "Mosaic + eye bar": [Layer(), Layer(region="eyes", effect="cover", text="CENSORED")],
}
ADVICE = {
    3: "The whole face is replaced.",
    2: "Hides the face from people, but software may still recognise it.",
    1: "The person may still be recognisable.",
    0: "Nothing is censored. Add a layer.",
}


def copy_look(layers: list[Layer]) -> list[Layer]:
    return [Layer(**layer.to_dict()) for layer in layers]


def presets_file() -> Path:
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return Path(folder) / "presets.json"


def presets_to_read() -> Path:
    """The app was called FaceVeil before 0.3, so pick up looks saved then."""
    current = presets_file()
    old = current.parents[2] / "FaceVeil" / "FaceVeil" / "presets.json"
    return old if old.is_file() and not current.exists() else current


class LayerPanel(QFrame):
    changed = Signal()
    use_everywhere = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setFixedWidth(330)
        self.layers: list[Layer] = [Layer()]
        self.saved: dict[str, list[Layer]] = self._load_presets()

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # What to censor comes first: it is the main choice.
        root.addWidget(self._heading("What to censor"))
        switches = QHBoxLayout()
        self.face_box = self._switch("Faces", "Turn off to skip the search for faces, which saves time")
        self.face_box.clicked.connect(self._faces_clicked)
        self.body_box = self._switch(
            "18+ body parts", "Finds visibly nude breasts, genitals and buttocks. Covered ones are ignored"
        )
        self.body_box.clicked.connect(self._body_clicked)
        switches.addWidget(self.face_box)
        switches.addWidget(self.body_box)
        root.addLayout(switches)

        row = QHBoxLayout()
        self.preset_box = QComboBox()
        self.preset_box.setAccessibleName("Preset")
        self.preset_box.activated.connect(self._use_preset)
        save = QPushButton("Save look")
        save.setToolTip("Save these layers as a preset")
        save.clicked.connect(self._save_preset)
        row.addWidget(self.preset_box, 1)
        row.addWidget(save)
        self.title = self._heading("")
        self.title.setToolTip("Each file keeps its own look")
        root.addWidget(self.title)
        root.addLayout(row)
        self._fill_presets()

        self.list = QListWidget()
        self.list.setFixedHeight(104)
        self.list.setAccessibleName("Layers")
        self.list.currentRowChanged.connect(self._show_settings)
        root.addWidget(self._heading("Layers (the last one is on top)"))
        root.addWidget(self.list)
        buttons = QHBoxLayout()
        for label, tip, slot in (
            ("Add", "Add another layer", self._add),
            ("Remove", "Remove the selected layer", self._remove),
            ("Up", "Move the layer down the stack", lambda: self._move(-1)),
            ("Down", "Move the layer to the top of the stack", lambda: self._move(1)),
        ):
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        root.addLayout(buttons)

        self.aside: dict[int, list[Layer]] = {}  # face layers of files with faces turned off
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
        self.preset_box.setCurrentIndex(0)
        self._refresh_list(0)

    # --- small helpers ---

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

    @property
    def current(self) -> Layer | None:
        row = self.list.currentRow()
        return self.layers[row] if 0 <= row < len(self.layers) else None

    def _notify(self) -> None:
        level = privacy_level(self.layers)
        body_only = level == 0 and bool(self.layers)
        self.badge.setText("Faces are not covered" if body_only else f"Privacy: {LEVEL_NAMES[level]}")
        self.badge.setStyleSheet(
            f"background: {LEVEL_COLORS[level]}; color: white; border-radius: 6px; padding: 6px; font-weight: 600;"
        )
        self.advice.setText("Add a face layer to hide who it is." if body_only else ADVICE[level])
        self.body_box.setChecked(wants_body(self.layers))
        self.face_box.setChecked(wants_faces(self.layers))
        self.changed.emit()

    def _refresh_list(self, row: int) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for layer in self.layers:
            self.list.addItem(f"{REGIONS[layer.region]}: {EFFECTS[layer.effect]}")
        self.list.setCurrentRow(min(row, len(self.layers) - 1))
        self.list.blockSignals(False)
        self._show_settings()
        self._notify()

    # --- layers ---

    def _faces_clicked(self, on: bool) -> None:
        if on:
            self.layers[:0] = self.aside.pop(id(self.layers), None) or [Layer()]
        else:
            self.aside[id(self.layers)] = [l for l in self.layers if l.region not in BODY_REGIONS]
            self.layers[:] = [layer for layer in self.layers if layer.region in BODY_REGIONS]
        self._refresh_list(0)

    def _body_clicked(self, on: bool) -> None:
        if on:
            self.layers.append(Layer(region="body", effect="cover"))
        else:
            self.layers[:] = [layer for layer in self.layers if layer.region not in BODY_REGIONS]
        self._refresh_list(len(self.layers) - 1)

    def _add(self) -> None:
        self.layers.append(Layer(region="eyes", effect="cover"))
        self._refresh_list(len(self.layers) - 1)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            del self.layers[row]
            self._refresh_list(max(0, row - 1))

    def _move(self, step: int) -> None:
        row, new = self.list.currentRow(), self.list.currentRow() + step
        if row >= 0 and 0 <= new < len(self.layers):
            self.layers[row], self.layers[new] = self.layers[new], self.layers[row]
            self._refresh_list(new)

    # --- settings form ---

    def _set(self, key: str, value, rebuild: bool = False) -> None:
        setattr(self.current, key, value)
        if rebuild:
            self._refresh_list(self.list.currentRow())
        else:
            self._notify()

    def _style(self, form) -> None:
        names = {key: UPLOAD if key == "image" and not self.current.image_path else name
                 for key, name in EFFECTS.items()}
        box = QComboBox()
        box.setAccessibleName("Style")
        for value, name in names.items():
            box.addItem(name, value)
        box.setCurrentIndex(box.findData(self.current.effect))

        def pick(index):
            value = box.itemData(index)
            if value == "image" and not self.current.image_path:
                if not self._upload():  # nothing chosen, so keep the old style
                    box.setCurrentIndex(box.findData(self.current.effect))
                return
            self._set("effect", value, rebuild=True)

        box.activated.connect(pick)
        form.addRow("Style", box)

    def _slider(self, form, label, key, low, high, unit="%", tip="") -> None:
        layer = self.current
        slider = QSlider(Qt.Orientation.Horizontal)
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
        box = QComboBox()
        box.setAccessibleName(label)
        for value, name in options.items():
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findData(getattr(self.current, key))))

        def pick(index):
            value = box.itemData(index)  # read first, a rebuild deletes the box
            self._set(key, value, rebuild)

        box.activated.connect(pick)
        form.addRow(label, box)

    def _color(self, form, label, key) -> None:
        button = QPushButton()
        button.setAccessibleName(label)

        def paint():
            color = QColor(getattr(self.current, key))
            ink = "#000000" if color.lightness() > 140 else "#ffffff"
            button.setText(color.name())
            button.setStyleSheet(f"background: {color.name()}; color: {ink};")

        def pick():
            color = QColorDialog.getColor(QColor(getattr(self.current, key)), self, label)
            if color.isValid():
                self._set(key, color.name())
                paint()

        button.clicked.connect(pick)
        paint()
        form.addRow(label, button)

    def _show_settings(self, _row: int = 0) -> None:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 4, 8, 4)
        form.setVerticalSpacing(9)
        layer = self.current
        if layer:
            self._build_form(form, layer)
        else:
            form.addRow(QLabel("Press Add to create a layer."))
        self.scroll.setWidget(page)

    def _build_form(self, form: QFormLayout, layer: Layer) -> None:
        self._choice(form, "Cover", "region", REGIONS, rebuild=True)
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
        corner = self.current.corner
        box = QComboBox()
        box.setAccessibleName("Shape")
        for name, value in (("Rectangle", 0), ("Rounded", 40), ("Oval", 100)):
            box.addItem(name, value)
        box.setCurrentIndex(0 if corner <= 0 else 2 if corner >= 100 else 1)
        box.activated.connect(lambda i: self._set("corner", box.itemData(i), rebuild=True))
        form.addRow("Shape", box)
        if 0 < corner < 100:
            self._slider(form, "Roundness", "corner", 1, 99)

    def _emoji(self, form: QFormLayout) -> None:
        box = QComboBox()
        box.setIconSize(QSize(28, 28))
        box.setAccessibleName("Emoji")
        for name in emoji_names():
            box.addItem(QIcon(str(EMOJI_DIR / f"{name}.png")), "", name)
        box.addItem("Random per person", RANDOM_EMOJI)
        box.addItem(UPLOAD, UPLOAD)
        box.setCurrentIndex(max(0, box.findData(self.current.emoji)))

        def pick(index):
            if box.itemData(index) != UPLOAD:
                self._set("emoji", box.itemData(index))
            elif not self._upload():
                box.setCurrentIndex(box.findData(self.current.emoji))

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
            self.current.effect = "image"
            self._set("image_path", path, rebuild=True)
        return bool(path)

    # --- presets ---

    def _load_presets(self) -> dict[str, list[Layer]]:
        try:
            data = json.loads(presets_to_read().read_text("utf-8"))
            return {name: [Layer.from_dict(d) for d in layers] for name, layers in data.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            return {}

    def _fill_presets(self) -> None:
        self.preset_box.clear()
        self.preset_box.addItem("Choose a preset...")
        self.preset_box.addItems(list(BUILT_IN) + [UPLOAD] + list(self.saved))

    def _use_preset(self, index: int) -> None:
        name = self.preset_box.itemText(index)
        if name == UPLOAD:
            path = self._ask_image()
            if path:
                self._replace_look([Layer(effect="image", image_path=path)])
            else:
                self.preset_box.setCurrentIndex(0)
            return
        layers = self.saved.get(name) or BUILT_IN.get(name)
        if layers:
            self._replace_look(copy_look(layers))

    def _replace_look(self, layers: list[Layer]) -> None:
        """A preset for faces leaves the 18+ layers alone, and the other way round."""
        body = wants_body(layers)
        kept = [layer for layer in self.layers if (layer.region in BODY_REGIONS) != body]
        both = body and any(layer.region not in BODY_REGIONS for layer in layers)
        self.layers[:] = layers if both else layers + kept
        self._refresh_list(0)

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save look", "Preset name:")
        name = name.strip()
        if not ok or not name:
            return
        if name in BUILT_IN or name == UPLOAD:
            QMessageBox.information(self, "PrivCensored", "That name is used by a built-in preset. Try another.")
            return
        self.saved[name] = copy_look(self.layers)
        path = presets_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({n: [l.to_dict() for l in ls] for n, ls in self.saved.items()}, indent=2), "utf-8"
            )
        except OSError as error:
            QMessageBox.warning(self, "PrivCensored", f"The preset could not be saved: {error}")
        self._fill_presets()
        self.preset_box.setCurrentText(name)
