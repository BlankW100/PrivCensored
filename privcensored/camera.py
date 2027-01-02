"""Cameras: their names, and a steady flow of pictures from one of them."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Iterator

import cv2
import numpy as np

QUALITIES = {480: (640, 480), 720: (1280, 720), 1080: (1920, 1080)}
OUR_OUTPUTS = ("obs virtual camera", "obs-camera", "privcensored")  # what we send to must not be what we read from
SILENT = 5.0  # seconds without a picture until the camera counts as lost


@dataclass(frozen=True)
class CameraInfo:
    number: int
    name: str
    backend: int = cv2.CAP_ANY


def cameras() -> list[CameraInfo]:
    """The cameras of this PC. Does not turn any of them on. Can take a second."""
    try:
        found = {"win32": _on_windows, "darwin": _on_mac}.get(sys.platform, _on_linux)()
    except Exception:
        found = [CameraInfo(0, "Camera")]  # the names are only for choosing
    return [one for one in found if one.name.lower() not in OUR_OUTPUTS]


def _on_windows() -> list[CameraInfo]:
    from cv2_enumerate_cameras import enumerate_cameras

    # DirectShow starts quickly, and also lists virtual cameras.
    return [CameraInfo(one.index, one.name, cv2.CAP_DSHOW) for one in enumerate_cameras(cv2.CAP_DSHOW)]


def _on_mac() -> list[CameraInfo]:
    answer = subprocess.run(
        ["system_profiler", "-json", "SPCameraDataType"], capture_output=True, text=True, timeout=10).stdout
    names = [one["_name"] for one in json.loads(answer)["SPCameraDataType"]]
    return [CameraInfo(i, name, cv2.CAP_AVFOUNDATION) for i, name in enumerate(names)]


def _on_linux(folder: Path = Path("/sys/class/video4linux")) -> list[CameraInfo]:
    found = []
    for device in sorted(folder.glob("video*"), key=lambda p: int(p.name[5:])):
        if (device / "index").read_text().strip() != "0":
            continue  # extra channels of the same camera, without pictures
        found.append(CameraInfo(int(device.name[5:]), (device / "name").read_text().strip(), cv2.CAP_V4L2))
    return found


class Camera:
    """One camera that is on. Use it from one thread."""

    def __init__(self, info: CameraInfo, quality: int = 720, fps: int = 30):
        self._capture = cv2.VideoCapture(info.number, info.backend)
        if not self._capture.isOpened():
            self._capture.release()
            raise OSError(f"{info.name} could not be opened. Another program may be using it, "
                          "or the camera is blocked in the privacy settings of your system.")
        width, height = QUALITIES[quality]
        # Most webcams reach 30 pictures a second in HD only when they pack them.
        self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def pictures(self, stop: threading.Event) -> Iterator[tuple[float, np.ndarray]]:
        """Ends when the camera stops sending."""
        last = monotonic()
        while not stop.is_set():
            ok, picture = self._capture.read()
            now = monotonic()
            if ok and picture is not None and picture.size:
                last = now
                if picture.ndim == 2:
                    picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
                yield now, picture
            elif now - last > SILENT or not self._capture.isOpened():
                return
            else:
                stop.wait(0.02)

    def close(self) -> None:
        self._capture.release()
