"""Right side: how covers look, and how to search. One panel is open at a time."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from ..effects import (
    BODY_REGIONS, CHEST_STYLES, EFFECTS, EMOJI_DIR, FACE_REGIONS, FONTS, LEVEL_NAMES, RANDOM_EMOJI, WEAK, Layer,
    drop_looks, emoji_names, general_layers, load_picture, privacy_level,
)
from .icons import TEXT, icon
from .model import STYLE_NAMES, Card
from .number import NumberSlider
from .theme import AMBER, LEVEL_COLORS, TEAL
from .widgets import ComboBox, Segments, button, keep_focus

UPLOAD = "Upload own image..."
STYLE_TIPS = {"cover": "A bar or solid cover, with your own text if you like", "image": "Your own image"}
ADVICE = {
    3: "The whole face is replaced.",
    2: "Hides the face from people, but software may still recognise it.",
    1: "The person may still be recognisable.",
    0: "Nothing is censored. Turn on Faces or 18+ body parts above.",
}


class _FitScroll(QScrollArea):
    """As high as its page if there is room, or else it scrolls."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def sizeHint(self) -> QSize:
        page = self.widget()
        if not page:
            return QSize(100, 0)
        high = page.heightForWidth(self.width()) if page.hasHeightForWidth() else 0
        return QSize(100, max(high, page.sizeHint().height()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()  # long lines wrap differently now

    def minimumSizeHint(self) -> QSize:
        return QSize(100, 60)


class Section(QFrame):
    """One panel: a header that folds it, maybe with an On/Off switch, and a page."""

    opened = Signal(str)  # its key, or "" when it was folded
    switched = Signal(bool)

    def __init__(self, key: str, title: str, switch_tip: str = ""):
        super().__init__(objectName="section")
        self.key, self.title = key, title
        self.setProperty("kind", key)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(6, 4, 14, 4)
        head.setSpacing(6)
        self.header = QPushButton(objectName="fold", checkable=True)
        self.header.setFixedHeight(44)
        self.header.clicked.connect(lambda on: self.opened.emit(key if on else ""))
        inside = QHBoxLayout(self.header)
        inside.setContentsMargins(6, 0, 4, 0)
        inside.setSpacing(9)
        self.arrow = QLabel()
        words = QVBoxLayout()
        words.setSpacing(0)
        name = QLabel(title, objectName="sectiontitle")
        name.setProperty("kind", key)
        self.summary = QLabel(objectName="hint")
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        words.addStretch(1)
        words.addWidget(name)
        words.addWidget(self.summary)
        words.addStretch(1)
        inside.addWidget(self.arrow)
        inside.addLayout(words, 1)
        for label in (self.arrow, name, self.summary):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        head.addWidget(self.header, 1)
        self.switch = None
        if switch_tip:
            self.switch = QPushButton("Off", objectName="onoff", checkable=True)
            self.switch.setProperty("kind", key)
            self.switch.setAccessibleName(title)
            self.switch.setToolTip(switch_tip)
            self.switch.toggled.connect(lambda on: self.switch.setText("On" if on else "Off"))
            self.switch.clicked.connect(self.switched)
            head.addWidget(self.switch)
        box.addLayout(head)
        self.scroll = _FitScroll()
        box.addWidget(self.scroll, 1)
        self.fold(False)

    def fold(self, is_open: bool) -> None:
        self.header.setChecked(is_open)
        self.arrow.setPixmap(icon("open" if is_open else "closed").pixmap(16, 16))
        self.scroll.setVisible(is_open)
        self._name()

    def show_summary(self, text: str) -> None:
        self.summary.setText(text)
        self._name()

    def _name(self) -> None:
        self.header.setAccessibleName(f"{self.title}. {self.summary.text()}")
        self.header.setToolTip(f"Click to {'fold' if self.header.isChecked() else 'open'}. {self.summary.text()}")

    def set_page(self, page: QWidget) -> None:
        old = self.scroll.takeWidget()
        if old:
            old.hide()
            old.deleteLater()  # later, because one of its controls may have called this
        self.scroll.setWidget(page)
        self.scroll.updateGeometry()


def form_page() -> tuple[QWidget, QFormLayout]:
    page = QWidget()
    form = QFormLayout(page)
    form.setContentsMargins(14, 2, 12, 12)
    form.setHorizontalSpacing(9)
    form.setVerticalSpacing(8)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return page, form


class LookSection(Section):
    """The settings for one kind of thing: faces, or 18+ body parts."""

    changing = Signal(str, bool)  # sent before a change: what, and is a slider held?
    settled = Signal()
    changed = Signal()

    layer: Layer | None = None
    regions: dict[str, str] = {}
    layers: list[Layer] = []
    person: Card | None = None
    only = False  # change the look of `person` only
    people = True  # can single people have a look of their own?
    own_shown = False  # does the page say that this is a look of their own?
    others = 0  # how many people have their own look

    def __init__(self, settings: QSettings, key: str, title: str, regions: dict[str, str], tip: str):
        super().__init__(key, title, tip)
        self.settings, self.regions = settings, regions
        self.more = settings.value(f"more_{key}", False, type=bool)  # also show what is needed less often
        self.controls: dict[str, QWidget] = {}

    def show_layers(self, layers: list[Layer], person: Card | None) -> None:
        """Changes go straight into one of `layers`. `person` is chosen in the list."""
        self.layers, self.person = layers, person
        mine = [layer for layer in layers if layer.region in self.regions]
        self.others = len({layer.person for layer in mine if layer.person is not None})
        self.layer = next(iter(general_layers(mine)), None)
        self.switch.setChecked(self.layer is not None)
        own = next((layer for layer in mine if person and layer.person == person.person), None)
        if own or not person:
            self.only = own is not None  # someone with a look of their own: show that look
        if self.only and self.layer:
            self.layer = own or self._new_look()
        self._rebuild()

    def _new_look(self) -> Layer:
        """The start of a look for one person. It is not used before the first change."""
        region = self.layer.region if self.key == "face" else self.person.kind
        return replace(self.layer, person=self.person.person, region=region)

    def _choose_scope(self, only: bool) -> None:
        self.only = only
        layer = self.layers and next((l for l in general_layers(self.layers) if l.region in self.regions), None)
        if layer:
            self.layer = layer
            if only:
                own = next((l for l in self.layers if l.person == self.person.person and l.region in self.regions), None)
                self.layer = own or self._new_look()
        self._rebuild()

    def _general_again(self) -> None:
        self.changing.emit(f"{self.key} own look", False)
        self.settled.emit()
        self.layers[:] = drop_looks(self.layers, self.person.person)
        self.only = False
        self.show_layers(self.layers, self.person)
        self.changed.emit()

    def fold(self, is_open: bool) -> None:
        super().fold(is_open)
        if is_open and self.regions:
            self._rebuild()

    def _rebuild(self) -> None:
        self._summarise()
        if not self.header.isChecked():
            return  # built when it is opened
        place = self.scroll.verticalScrollBar().value()
        page, form = form_page()
        self.controls = {}
        if self.layer is None:
            hint = QLabel("Off. Nothing of this kind is searched or covered.", objectName="hint")
            hint.setWordWrap(True)
            form.addRow(hint)
        else:
            self._build_form(form, self.layer)
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if label:
                label.widget().setFixedWidth(70)
        keep_focus(page)
        self.set_page(page)
        self.scroll.verticalScrollBar().setValue(place)

    def _summarise(self) -> None:
        layer = next((l for l in general_layers(self.layers) if l.region in self.regions), None)
        text = "Off. Nothing is covered"
        if layer:
            text = f"{STYLE_NAMES[layer.effect]}, {self.regions[layer.region].lower()}"
            if self.others:
                text += f", {self.others} own look{'s' if self.others > 1 else ''}"
        self.show_summary(text)

    def _set(self, layer: Layer, key: str, value, rebuild: bool = False, held: bool = False) -> None:
        self.changing.emit(f"{self.key} {key}", held)
        self._start_look(layer)
        setattr(layer, key, value)
        if rebuild:
            self._rebuild()
        else:
            self._summarise()
        self.changed.emit()

    def _start_look(self, layer: Layer) -> None:
        """The first change to a look for one person makes it count."""
        if not any(one is layer for one in self.layers):
            self.layers.append(layer)
            self.others += 1

    def _slider(self, form, label, key, low, high, unit="%", tip="", big=10) -> None:
        layer = self.layer
        slider = NumberSlider(label, low, high, getattr(layer, key), unit, tip, big)
        slider.settled.connect(self.settled)
        slider.settled.connect(lambda: QTimer.singleShot(0, lambda: self._show_own(slider.held)))
        slider.valueChanged.connect(lambda number: self._set(layer, key, number, held=slider.held))
        self.controls[key] = slider
        form.addRow(label, slider)

    def _choice(self, form, label, key, options: dict, rebuild=False) -> None:
        layer, box = self.layer, ComboBox()
        box.setAccessibleName(label)
        for value, name in options.items():
            box.addItem(name, value)
        box.setCurrentIndex(max(0, box.findData(getattr(layer, key))))

        def pick(index):
            value = box.itemData(index)  # read first, a rebuild deletes the box
            if value != getattr(layer, key):
                self._set(layer, key, value, rebuild)

        box.activated.connect(pick)
        self.controls[key] = box
        form.addRow(label, box)

    def _color(self, form, label, key) -> None:
        layer, box = self.layer, QPushButton()

        def paint():
            color = QColor(getattr(layer, key))
            ink = "#000000" if color.lightness() > 140 else "#ffffff"
            box.setText(color.name())
            box.setAccessibleName(f"{label}: {color.name()}")
            box.setStyleSheet(f"background: {color.name()}; color: {ink};")

        def pick():
            color = QColorDialog.getColor(QColor(getattr(layer, key)), self, label)
            if color.isValid():
                self._set(layer, key, color.name())
                paint()

        box.clicked.connect(pick)
        paint()
        form.addRow(label, box)

    def _scope(self, form) -> None:
        """Whose look is changed here."""
        if not self.people:
            return
        everyone = "faces" if self.key == "face" else "parts"
        name = self.person.name if self.person else ""
        scope = Segments({True: f"Only {name}" if name else "Only one",
                          False: f"All other {everyone}" if self.others else f"All {everyone}"}, "Change the look of")
        scope.show_value(self.only)
        scope.buttons[True].setEnabled(self.person is not None)
        scope.setToolTip(f"Changes below count only for {name}, or for all" if name else
                         "Choose one first, in the picture or in the list")
        scope.chosen.connect(self._choose_scope)
        self.controls["scope"] = scope
        form.addRow(scope)
        has_own = self.own_shown = self.only and any(layer is self.layer for layer in self.layers)
        text = ""
        if self.only:
            text = f"{name} has its own look." if has_own else f"What you change now counts only for {name}."
        elif self.others:
            text = f"{self.others} own look{'s stay as they are' if self.others > 1 else ' stays as it is'}."
        if text:
            form.addRow(QLabel(text, objectName="hint"))
        if has_own:
            again = QPushButton("Use the general look again")
            again.clicked.connect(self._general_again)
            self.controls["general"] = again
            form.addRow(again)

    def _show_own(self, held: bool) -> None:
        """A look was just started. Say so, but not while its slider is held."""
        if not held and self.only and not self.own_shown and any(layer is self.layer for layer in self.layers):
            self._rebuild()

    def _styles(self, form) -> None:
        grid = QGridLayout()
        grid.setSpacing(6)
        for place, effect in enumerate(EFFECTS):
            tile = QToolButton(objectName="style", checkable=True, checked=effect == self.layer.effect)
            tile.setProperty("kind", self.key)
            tile.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            tile.setIcon(icon(effect, TEXT, TEAL if self.key == "face" else AMBER))
            tile.setIconSize(QSize(18, 18))
            tile.setText(STYLE_NAMES[effect])
            tile.setToolTip(STYLE_TIPS.get(effect, ""))
            tile.setAccessibleName(f"Style: {STYLE_NAMES[effect]}")
            tile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            tile.setFixedHeight(48)
            tile.clicked.connect(lambda _=False, effect=effect: self._pick_style(effect))
            self.controls[f"style {effect}"] = tile
            grid.addWidget(tile, place // 3, place % 3)
        form.addRow(grid)

    def _pick_style(self, effect: str) -> None:
        if effect == "image" and not self.layer.image_path:
            if not self._upload():  # nothing chosen, so keep the old style
                self._rebuild()
        elif effect != self.layer.effect:
            self._set(self.layer, "effect", effect, rebuild=True)
        else:
            self.controls[f"style {effect}"].setChecked(True)

    def _build_form(self, form: QFormLayout, layer: Layer) -> None:
        self._scope(form)
        self._styles(form)
        if self.key == "face" or not self.only:
            self._choice(form, "Covers", "region", self.regions, rebuild=True)
        if layer.region in ("body", "breasts", "male_chest"):
            self._choice(form, "Chest", "chest", CHEST_STYLES)
        effect, plain = layer.effect, layer.effect not in ("emoji", "image")

        if effect == "mosaic":
            self._slider(form, "Blocks", "blocks", 2, 40, "", "Blocks across the face. Fewer means chunkier", 5)
        elif effect == "cover":
            text = QLineEdit(layer.text)
            text.setPlaceholderText("Empty for a plain bar")
            text.setAccessibleName("Text")
            text.setMaxLength(60)
            text.textChanged.connect(lambda t: self._set(layer, "text", t))
            form.addRow("Text", text)
            self._color(form, "Colour", "color")
        elif effect == "glitch":
            self._choice(form, "Type", "glitch_mode",
                         {"safe": "Safe, replaces the face", "real": "Real, distorts the face"})
            self._slider(form, "Strength", "strength", 5, 100)
            moving = QCheckBox("Moving (photos become GIFs)")
            moving.setChecked(bool(layer.moving))
            moving.toggled.connect(lambda on: self._set(layer, "moving", int(on)))
            form.addRow(moving)
        elif effect == "emoji":
            self._emoji(form)
        elif effect == "image":
            upload = QPushButton(Path(layer.image_path).name if layer.image_path else UPLOAD)
            upload.setToolTip("Click to choose another image. Images are cut to a square")
            upload.clicked.connect(self._upload)
            form.addRow("Your image", upload)
        elif effect == "blur":
            self._slider(form, "Strength", "blur", 10, 100)

        self._slider(form, "Width" if plain else "Size", "width", 50, 250)
        if plain:
            self._slider(form, "Height", "height", 50, 250)
        self._slider(form, "Opacity", "opacity", 0, 100, tip="Below 100% the face shows through")
        more = QPushButton("Fewer settings" if self.more else "More: shape, tilt, position", objectName="link")
        more.clicked.connect(self._show_more)
        self.controls["more"] = more
        form.addRow(more)
        if self.more:
            self._build_more(form, effect, plain)

    def _build_more(self, form: QFormLayout, effect: str, plain: bool) -> None:
        if effect == "mosaic":
            self._choice(form, "Pattern", "block_shape", {"square": "Square", "hexagon": "Hexagon", "dots": "Dots"})
        elif effect == "cover":
            self._color(form, "Text colour", "text_color")
            self._choice(form, "Font", "font", {name: name for name in FONTS})
            self._slider(form, "Text size", "text_size", 20, 100)
        elif effect == "glitch":
            self._slider(form, "Slices", "slice_size", 5, 60, tip="How large the slices are")
            self._slider(form, "Colours", "color_split", 0, 100, tip="How far the colours move apart")
            self._slider(form, "Speed", "speed", 1, 30, "/s", "Changes per second", 5)
        if plain:
            self._shape(form)
        self._slider(form, "Tilt", "rotate", -180, 180, "\u00b0", big=15)
        self._slider(form, "Left, right", "offset_x", -100, 100, tip="Move the cover sideways")
        self._slider(form, "Up, down", "offset_y", -100, 100, tip="Move the cover up or down")

    def _show_more(self) -> None:
        self.more = not self.more
        self.settings.setValue(f"more_{self.key}", self.more)
        self._rebuild()

    def _shape(self, form: QFormLayout) -> None:
        layer, box = self.layer, ComboBox()
        corner = layer.corner
        box.setAccessibleName("Shape")
        for name, value in (("Rectangle", 0), ("Rounded", 40), ("Oval", 100)):
            box.addItem(name, value)
        box.setCurrentIndex(0 if corner <= 0 else 2 if corner >= 100 else 1)
        box.activated.connect(lambda i: self._set(layer, "corner", box.itemData(i), rebuild=True))
        form.addRow("Shape", box)
        if 0 < corner < 100:
            self._slider(form, "Rounded", "corner", 1, 99)

    def _emoji(self, form: QFormLayout) -> None:
        layer, box = self.layer, ComboBox()
        box.setIconSize(QSize(28, 28))
        box.setAccessibleName("Emoji")
        for name in emoji_names():
            box.addItem(QIcon(str(EMOJI_DIR / f"{name}.png")), "", name)
        box.addItem("Random per person", RANDOM_EMOJI)
        box.addItem(UPLOAD, UPLOAD)
        box.setCurrentIndex(max(0, box.findData(layer.emoji)))

        def pick(index):
            if box.itemData(index) != UPLOAD:
                self._set(layer, "emoji", box.itemData(index))
            elif not self._upload():
                box.setCurrentIndex(box.findData(layer.emoji))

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
        layer, path = self.layer, self._ask_image()
        if path:
            self.changing.emit(f"{self.key} image", False)
            self._start_look(layer)
            layer.effect, layer.image_path = "image", path
            self._rebuild()
            self.changed.emit()
        return bool(path)


class LookPanel(QFrame):
    changing = Signal(str, bool)  # see LookSection
    settled = Signal()
    changed = Signal()
    use_everywhere = Signal()

    def __init__(self, settings: QSettings, search_page: QWidget):
        super().__init__(objectName="right")
        self.settings = settings
        self.layers: list[Layer] = [Layer()]
        self.person: Card | None = None
        self.maybe_bare, self.found = 0, True
        self.aside: dict[tuple[int, str], list[Layer]] = {}  # settings of what is turned off, for each file
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

        self.face_look = LookSection(
            settings, "face", "Faces", FACE_REGIONS, "Turn off to skip the search for faces, which saves time")
        self.body_look = LookSection(
            settings, "body", "18+ body parts", BODY_REGIONS,
            "Finds visibly nude breasts, genitals and buttocks. Covered ones are ignored")
        self.search = Section("search", "Search and speed")
        self.search.set_page(search_page)
        self.sections = {look.key: look for look in (self.face_look, self.body_look, self.search)}
        for look in self.sections.values():
            look.opened.connect(self.open)
            root.addWidget(look)
        for kind, look in (("face", self.face_look), ("body", self.body_look)):
            look.changing.connect(self.changing)
            look.settled.connect(self.settled)
            look.changed.connect(self._changed)
            look.switched.connect(lambda on, kind=kind: self._turn(kind, on))
        root.addStretch(1)

        foot = QFrame(objectName="foot")
        box = QVBoxLayout(foot)
        box.setContentsMargins(14, 10, 14, 10)
        box.setSpacing(7)
        self.badge = QLabel(objectName="badge")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.count = QLabel(objectName="heading")
        self.advice = QLabel(objectName="hint")
        for label in (self.count, self.advice):
            label.setWordWrap(True)
        self.everywhere = button("Use this look for all files", tip="Copy the look of this file to the other files")
        self.everywhere.clicked.connect(self.use_everywhere)
        for widget in (self.badge, self.count, self.advice, self.everywhere):
            box.addWidget(widget)
        root.addWidget(foot)

        saved = str(settings.value("open_panel", "face"))
        self.open(saved if saved in self.sections else "")
        self.show_look(self.layers)
        self.show_count("")
        keep_focus(self)

    def open(self, key: str) -> None:
        for name, section in self.sections.items():
            section.fold(name == key)
        self.settings.setValue("open_panel", key)

    def show_look(self, layers: list[Layer]) -> None:
        """Show one file's look. Edits change `layers` in place."""
        self.layers = layers
        for look in (self.face_look, self.body_look):
            mine = self.person and self.person.body == (look.key == "body")
            look.show_layers(layers, self.person if mine else None)
        self._rate()

    def show_person(self, card: Card | None) -> None:
        """Who is chosen, so that only their look can be changed."""
        was = self.person and (self.person.person, self.person.name)
        self.person = card
        if was != (card and (card.person, card.name)):
            if not (was and card and was[0] == card.person):
                self.face_look.only = self.body_look.only = False
            self.show_look(self.layers)

    def show_count(self, text: str, maybe_bare: int = 0, found: bool = True) -> None:
        """`maybe_bare` is the number of open moments where someone may be uncovered."""
        self.count.setText(text)
        self.count.setVisible(bool(text))
        self.maybe_bare, self.found = maybe_bare, found
        self._rate()

    def _of(self, kind: str) -> list[Layer]:
        return [layer for layer in self.layers if (layer.region in BODY_REGIONS) == (kind == "body")]

    def forget(self, layers: list[Layer]) -> None:
        """The file is gone, and another one's look may get the same id."""
        for kind in ("face", "body"):
            self.aside.pop((id(layers), kind), None)

    def forget_people(self, layers: list[Layer]) -> None:
        """After a new search the numbers can mean someone else."""
        for kind in ("face", "body"):
            if (id(layers), kind) in self.aside:
                self.aside[id(layers), kind] = general_layers(self.aside[id(layers), kind])

    def _turn(self, kind: str, on: bool) -> None:
        """Turn faces or body parts on or off. Their settings are kept."""
        self.changing.emit(f"{kind} on", False)
        self.settled.emit()  # twice the same switch is two changes
        if on:
            new = self.aside.pop((id(self.layers), kind), None)
            new = new or [Layer() if kind == "face" else Layer(region="body", effect="cover")]
        else:
            self.aside[id(self.layers), kind] = self._of(kind)
            new = []
        face, body = (new, self._of("body")) if kind == "face" else (self._of("face"), new)
        self.layers[:] = face + body
        self.show_look(self.layers)
        self.changed.emit()

    def _changed(self) -> None:
        self._rate()
        self.changed.emit()

    def _rate(self) -> None:
        level = privacy_level(self.layers)
        face, body = bool(self._of("face")), bool(self._of("body"))
        body_only = body and not face
        see_through = [name for name, on, kind in (("Faces", face, "face"), ("18+ body parts", body, "body"))
                       if on and all(layer.opacity <= 0 for layer in self._of(kind))]
        self.badge.setText("Faces are not covered" if body_only else f"Privacy: {LEVEL_NAMES[level]}")
        self.badge.setStyleSheet(f"background: {LEVEL_COLORS[level]};")
        advice = "Turn on Faces to hide who it is." if body_only else ADVICE[level]
        if see_through:
            advice = f"{' and '.join(see_through)}: the opacity is 0, so nothing is hidden. Raise it."
        elif any(layer.opacity <= 0 for layer in self.layers):
            advice = "The opacity is 0 in one of the looks, so something stays visible. Raise it."
        if not self.found:
            self.badge.setText("Nothing is covered")
            self.badge.setStyleSheet(f"background: {LEVEL_COLORS[WEAK]};")
            advice = "If someone is in it, use Draw a missed one, or More on the left."
        if self.maybe_bare:  # "Strong" would promise too much
            self.badge.setText("Check first")
            self.badge.setStyleSheet(f"background: {LEVEL_COLORS[WEAK]};")
            advice = "Someone may be uncovered at a yellow moment. Press N to go there."
        self.advice.setText(advice)
