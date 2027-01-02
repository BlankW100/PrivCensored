<p align="center">
  <img src="docs/banner.png" width="1280" alt="PrivCensored: Share the photo, not the person. By Blue">
</p>

# PrivCensored

A free desktop app that finds and covers faces and 18+ body parts in photos and videos. Everything
happens on your own PC: no account, no upload, no internet.

![Before: a painting of six people. After: all six faces are covered with a mosaic](docs/before-after.jpg)

![The app window, with the picture in the middle, the six faces it found, and the settings](docs/app.jpg)

## What it does

- Finds faces by itself and follows each person through a video.
- Finds exposed 18+ body parts too. This is off until you turn it on.
- Covers everyone, or leaves the people you choose visible.
- Lets you move, resize, add or remove any cover by hand.
- Saves photos as PNG or JPEG, and videos as MP4, MOV or GIF.
- **Live camera (new, still being tested):** covers your face while you record, stream or call.
- Removes hidden data such as location and date. Your original files are never changed.

No app finds everything, so **check each export before you share it.**

## Run it

1. Install [Python 3.12 to 3.15](https://www.python.org/downloads/) (64-bit).
2. Press **Code > Download ZIP** on this page and unpack it.
3. Open a terminal in that folder and run `py start.py` on Windows, or `python3 start.py` on
   macOS and Linux.

The first start downloads the libraries into the folder `.runtime`. After that it works offline.
`start.py` is new and still being tested. On Windows you can also double-click `run.bat`.

## Live camera

![The live camera page: a painting with the face covered, and three places the picture can go](docs/live.jpg)

Press **Live camera** at the top, then **Turn camera on**. Send the covered picture to:

- **Recording:** an MP4 on your PC, without sound for now.
- **Window for OBS:** a clean window to capture in OBS, also together with a Live2D avatar.
- **Virtual camera:** a webcam for Zoom, Discord and browsers. Needs [OBS Studio](https://obsproject.com) on
  Windows, or v4l2loopback on Linux. On a Mac it works through OBS.

The picture is about 0.8 seconds late, so a cover is there before the face is. If no face is found,
others see a plain card. Press **H** to hide everything at once. Very fast movement can still slip
through, so try it alone before you go live.

## Examples

Made with PrivCensored itself.

![Twelve pictures of the Mona Lisa: the original, mosaic with squares, hexagons and dots, solid cover, cover with text, oval cover, safe glitch, real glitch, emoji, own image and blur](docs/styles.jpg)

**Moving glitch:** safe (left) replaces the face, real (right) distorts it.

![The safe glitch and the real glitch, moving](docs/glitch.gif)

**Cover the full face or only a part:**

![Full face, eyes, mouth, or eyes and mouth](docs/areas.jpg)

**Leave someone visible:**

![Five faces are covered and one stays visible](docs/one-visible.jpg)

<details>
<summary><b>18+ body parts</b> (click to show a classical painting, covered)</summary>

![A painting of Venus with the chest covered by a solid cover, a mosaic and a blur](docs/body.jpg)

</details>

## Licence and credits

PrivCensored is free software under the **GNU AGPL-3.0** (see `LICENSE`). Versions up to
0.4.0 were released under the MIT licence.

| Part | Licence |
|---|---|
| [YuNet](https://github.com/opencv/opencv_zoo) face model | MIT, `privcensored/models/YUNET_LICENSE` |
| [CenterFace](https://github.com/Star-Clouds/CenterFace) face model | MIT, `privcensored/models/CENTERFACE_LICENSE` |
| [NudeNet](https://github.com/notAI-tech/NudeNet) 18+ models | AGPL-3.0, `privcensored/models/NUDENET_NOTICE` |
| [Noto Emoji](https://github.com/googlefonts/noto-emoji) images | `privcensored/emoji/LICENSE` |
| Qt for Python | LGPL |
| PyAV, with FFmpeg and x264 | BSD, with GPL parts |

Example pictures, all in the public domain: Mona Lisa by Leonardo da Vinci, The Syndics by Rembrandt,
and The Birth of Venus by Sandro Botticelli.
