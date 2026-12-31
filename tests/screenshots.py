"""Prints small pictures of the window as text, to see it on systems we do not have."""
import base64, os, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av, numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QBuffer, QByteArray, QSettings
from PySide6.QtWidgets import QApplication
folder = Path(tempfile.mkdtemp())
def scene(x):
    im = Image.new("RGB", (640, 360), (150, 165, 150)); d = ImageDraw.Draw(im)
    for i, c in enumerate(((225, 180, 145), (150, 100, 70))):
        a = x + i * 230
        d.ellipse((a, 90, a + 100, 220), fill=c); d.ellipse((a + 24, 135, a + 38, 147), fill="black"); d.ellipse((a + 62, 135, a + 76, 147), fill="black"); d.arc((a + 28, 160, a + 72, 195), 10, 170, fill="black", width=4)
    return im
scene(120).save(folder / "drawn.png")
with av.open(str(folder / "drawn.mp4"), "w") as out:
    v = out.add_stream("libx264", rate=25); v.width, v.height, v.pix_fmt = 640, 360, "yuv420p"
    for i in range(150): out.mux(v.encode(av.VideoFrame.from_image(scene(60 + i))))
    out.mux(v.encode(None))
app = QApplication([])

from privcensored.ui import main_window as W, theme
theme.apply_theme(app)
w = W.MainWindow(); w.show()
def spin(s):
    end = time.time() + s
    while time.time() < end: app.processEvents(); time.sleep(.01)
w.add_files([folder / "drawn.png", folder / "drawn.mp4"]); spin(12)
def shot(name, size, row):
    w.files.setCurrentRow(row); w.resize(*size); spin(1.5)
    data = QByteArray(); buffer = QBuffer(data); buffer.open(QBuffer.OpenModeFlag.WriteOnly); w.grab().save(buffer, "PNG")
    print(f"SHOT {name} {w.width()}x{w.height()} {w.minimumWidth()}x{w.minimumHeight()} font {app.font().family()} {app.devicePixelRatio()}")
    text = base64.b64encode(bytes(data)).decode()
    for i in range(0, len(text), 4000): print(f"PNG:{name}:{text[i:i+4000]}")
shot("small_photo", (1180, 700), 0); shot("small_video", (1180, 700), 1); shot("big_video", (1440, 900), 1)
w.close(); os._exit(0)
