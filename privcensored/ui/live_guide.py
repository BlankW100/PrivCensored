"""How to bring the live picture into other programs, step by step."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QTabWidget, QVBoxLayout, QWidget

from .live_feed import WINDOW_TITLE

if sys.platform == "linux":
    CAMERA_NAME = "PrivCensored"
    INSTALL = ("Install v4l2loopback, for example with <code>sudo apt install v4l2loopback-dkms</code>, and start it with "
               "<code>sudo modprobe v4l2loopback exclusive_caps=1 card_label=PrivCensored</code>")
else:
    CAMERA_NAME = "OBS Virtual Camera"
    INSTALL = ("Install <b>OBS Studio</b> (free, obsproject.com) and start it once. It brings the virtual camera.")

PAGES = {
    "OBS": ("Stream or record with OBS", [
        "Turn the camera on here.",
        "Press <b>Open window</b> under <b>Window for OBS</b>.",
        f"In OBS, press <b>+</b> under Sources, choose <b>Window Capture</b>, and pick <b>{WINDOW_TITLE}</b>. "
        "If it stays black, set the capture method to <b>Windows 10 (1903 and up)</b>.",
        "Keep that window open. It may be behind other windows, but not minimised.",
        "Do not add your webcam itself to OBS. That picture has no covers.",
    ], "Add your microphone in OBS as usual. PrivCensored never touches the sound. The picture is a little late, so "
       "give the microphone the same delay: right-click the sound in OBS, Advanced Audio Properties, Sync Offset."),
    "Zoom, Discord, browser": ("Use it as a webcam", [
        INSTALL,
        "Turn the camera on here, and switch on <b>Virtual camera</b>.",
        f"In Zoom, Discord, Teams or your browser, choose <b>{CAMERA_NAME}</b> as the camera.",
        "Check the small picture there before you join. It must show the covers.",
    ], "OBS itself may be closed. On a Mac, or to use OBS at the same time: follow the OBS page, and press "
       "<b>Start Virtual Camera</b> in OBS."),
    "Live2D and avatars": ("Show a character instead of your face", [
        "<b>Simple:</b> choose <b>Image</b> or <b>Emoji</b> on the right. Your own picture then sits on your head and "
        "follows it. Nothing else is needed.",
        "<b>Live2D:</b> start your avatar program, such as VTube Studio, and choose its plain colour background with "
        "<b>Transparent in capture</b>.",
        f"In OBS, add <b>{WINDOW_TITLE}</b> as a Window Capture, and the avatar above it as a Game Capture with "
        "<b>Allow Transparency</b>.",
        "Put the avatar over your head. Your face stays covered below it, also when the avatar slips or stops.",
    ], "Both programs need to see you. Use a phone for the avatar, or let two programs share the webcam: Windows 11, "
       "Settings, Bluetooth and devices, Cameras, your camera, Advanced camera options, <b>Allow multiple apps to use "
       "camera at the same time</b>."),
    "Recording": ("Save a video on this PC", [
        "Turn the camera on, and press <b>Record</b>.",
        "Press <b>Stop</b> when you are done. The MP4 is in the folder you chose.",
    ], "Only covered pictures are saved, and there is no second copy without covers. That also means a cover can "
       "never be taken off later. The recording has no sound yet. To record with sound, use OBS."),
}


class LiveGuide(QDialog):
    def __init__(self, page: str = "OBS", parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Use the live picture in other programs")
        self.setMinimumWidth(620)
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 16, 20, 16)
        box.setSpacing(12)
        self.tabs = QTabWidget()
        for name, (title, steps, more) in PAGES.items():
            sheet = QWidget()
            inside = QVBoxLayout(sheet)
            inside.setContentsMargins(16, 16, 16, 12)
            inside.setSpacing(10)
            inside.addWidget(QLabel(title, objectName="title"))
            for number, step in enumerate(steps, 1):
                inside.addWidget(self._text(f"{number}.&nbsp; {step}"))
            inside.addSpacing(4)
            inside.addWidget(self._text(more, "hint"))
            inside.addStretch(1)
            self.tabs.addTab(sheet, name)
        self.tabs.setCurrentIndex(list(PAGES).index(page))
        box.addWidget(self.tabs)
        close = QPushButton("Close", objectName="primary")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        box.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)

    @staticmethod
    def _text(text: str, look: str = "") -> QLabel:
        label = QLabel(text, objectName=look)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        return label
