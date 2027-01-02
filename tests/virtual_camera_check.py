"""Sends covered pictures to the real virtual camera, and reads them back as a webcam.

Needs OBS Studio (Windows) or v4l2loopback (Linux), so it runs on GitHub, not with the other tests.
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
GREEN, BLUE = (40, 200, 40), (200, 60, 30)


def picture(width, height):
    image = np.full((height, width, 3), GREEN, np.uint8)
    image[:, width // 2 :] = BLUE
    return image


def read(number, backend):
    """In a process of its own, like Zoom would."""
    capture = cv2.VideoCapture(number, backend)
    print("opened", capture.isOpened(), flush=True)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    image = None
    for _ in range(60):
        ok, now = capture.read()
        image = now if ok else image
        time.sleep(0.02)
    assert image is not None, "no picture"
    h, w = image.shape[:2]
    left, right = image[h // 2, w // 4].astype(int), image[h // 2, w * 3 // 4].astype(int)
    print("read", image.shape, left, right, flush=True)
    assert np.abs(left - GREEN).max() < 30 and np.abs(right - BLUE).max() < 30, "wrong colours"


if len(sys.argv) > 1:
    read(int(sys.argv[1]), int(sys.argv[2]))
    sys.exit()

from privcensored import camera  # noqa: E402
from privcensored.outputs import has_virtual_camera, virtual_camera  # noqa: E402

print("cameras offered:", camera.cameras())
assert has_virtual_camera(), "no virtual camera on this PC"
names = camera.OUR_OUTPUTS
camera.OUR_OUTPUTS = ()
found = camera.cameras()
camera.OUR_OUTPUTS = names
print("all cameras:", found)
one = next(c for c in found if "obs" in c.name.lower() or "privcensored" in c.name.lower())
output = virtual_camera((1280, 720))
output.send(picture(1280, 720), 0.0)
reader = subprocess.Popen([sys.executable, __file__, str(one.number), str(one.backend)])
while reader.poll() is None:
    output.send(picture(1280, 720), 0.0)
    time.sleep(1 / 30)
output.close()
print("virtual camera works" if reader.returncode == 0 else "virtual camera FAILED")
if reader.returncode:
    sys.exit(1)

# The same device as the webcam of the live camera: the whole way through the program.
if sys.platform == "win32" or sys.platform == "linux":
    import threading

    output = virtual_camera((1280, 720))
    stop = threading.Event()

    def play():
        while not stop.is_set():
            output.send(picture(1280, 720), 0.0)
            time.sleep(1 / 30)

    threading.Thread(target=play, daemon=True).start()
    time.sleep(0.5)
    from privcensored.effects import Layer
    from privcensored.live import Live

    class Keep:
        last = None

        def send(self, image, when):
            self.last = image

        def close(self):
            pass

    live, keep = Live(lambda: camera.Camera(one, 720), [Layer()], hide_without_face=False), Keep()
    live.add_output("keep", keep)
    live.start()
    for _ in range(100):
        time.sleep(0.2)
        if live.state.camera == "on" and not live.state.hidden:
            break
    time.sleep(2)
    print("live:", live.state, keep.last.shape, keep.last[300, 300], keep.last[300, 1000])
    good = live.state.camera == "on" and np.abs(keep.last[300, 300].astype(int) - GREEN).max() < 30
    live.stop()
    stop.set()
    print("live camera works" if good else "live camera FAILED")
    sys.exit(0 if good else 1)
