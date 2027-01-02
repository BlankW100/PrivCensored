<p align="center">
  <img src="docs/banner.png" width="1280" alt="PrivCensored: Share the photo, not the person. By Blue">
</p>

# PrivCensored

**Share the photo, not the person.**

PrivCensored finds faces in photos and videos and censors them. It runs entirely on
your own PC: no account, no upload, and no network calls from the app.

![Before: a painting of six people. After: all six faces are covered with a mosaic](docs/before-after.jpg)

![The app window, with the picture in the middle, the six faces it found, and the settings](docs/app.jpg)

## Run it (Windows)

1. Install [Python 3.12 or newer](https://www.python.org/downloads/) and tick
   "Add python.exe to PATH".
2. Double-click `run.bat`. The first run downloads the libraries. After that it
   works offline.

On macOS or Linux:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m privcensored
```

## New way for every system (new, still being tested)

`start.py` does the same on Windows, Linux and Mac. On Windows, `run.bat` stays the safe
choice until this is well tested. The two do not disturb each other.

1. Install Python 3.12, 3.13, 3.14 or 3.15 (64-bit) from
   [python.org](https://www.python.org/downloads/). Many Linux systems already have it.
2. On this GitHub page, press **Code > Download ZIP** and unpack it. No account is needed.
   On Windows, choose a place outside OneDrive, or it uploads the libraries too.
3. Open a terminal in the unpacked folder and run `py start.py` on Windows, or
   `python3 start.py` on Linux and Mac. If Windows does not know `py`, use `python start.py`.

The first start downloads 120 to 310 MB from PyPI, the public library of Python, into the
folder `.runtime`. It needs about 1.3 GB of free space. Every file is checked before it is
used. After that, starting needs no internet. To remove everything, delete the folder.

It is made for Windows 10 and 11, macOS 14 or newer, and Linux from about 2022, such as Ubuntu
22.04. If something is missing, it says what to do.

For Chinese, Japanese or Korean text on a bar, some Linux systems need an extra font, for example
`sudo apt install fonts-noto-cjk`. Without it the letters show as empty boxes.

| Command | What it does |
|---|---|
| `python start.py --check` | Shows versions and problems. Changes nothing, and shows no names |
| `python start.py --reinstall` | Sets up the libraries again |
| `python start.py --setup-only` | Sets up, but does not open the app |
| `python start.py --pack FOLDER` | Downloads everything for a PC without internet |
| `python start.py --from FOLDER` | Sets up from that folder, without internet |

The PC without internet needs the same kind of system and the same Python version, for example
Windows and Python 3.13.

If you use [uv](https://docs.astral.sh/uv): `uv tool run --from FOLDER privcensored` also works,
with the unpacked folder or the ZIP. It takes the newest libraries that fit, not the exact ones
that `start.py` uses.

## See every style

All examples were made with PrivCensored itself, and every style can be adjusted.

![Twelve pictures of the Mona Lisa: the original, mosaic with squares, hexagons and dots, solid cover, cover with text, oval cover, safe glitch, real glitch, emoji, own image and blur](docs/styles.jpg)

**The glitch can move,** in videos and as a GIF. Left: safe glitch, which replaces the face. Right: real glitch, which distorts it.

![The safe glitch and the real glitch, moving](docs/glitch.gif)

**Cover the full face or only a part of it:**

![Full face, eyes, mouth, or eyes and mouth](docs/areas.jpg)

**Leave chosen people visible:**

![Five faces are covered and one stays visible](docs/one-visible.jpg)

**18+ body parts** can have the same styles as faces.

<details>
<summary>Show the 18+ example (a classical painting, covered)</summary>

![A painting of Venus with the chest covered by a solid cover, a mosaic and a blur](docs/body.jpg)

</details>

<sub>The pictures are old paintings in the public domain: Mona Lisa by Leonardo da Vinci, The Syndics by
Rembrandt, and The Birth of Venus by Sandro Botticelli. No real photos of people are in this project.</sub>

## What it does

- Opens JPG, PNG, WebP, MP4, MOV, MKV, AVI and WebM, one at a time or by folder.
- Covers the full face, the eyes or the mouth, and follows the tilt of the head,
  including sideways and upside-down faces in photos.
- Finds faces that are masked, tilted, sideways or upside down, using two models together.
- Can also find and cover **exposed 18+ body parts** (breasts, genitals, buttocks). Off by
  default; covered body parts are ignored.
  Chests can get one box over both breasts, a box on each, or small nipple covers.
- Follows each person through a video, and lets you leave chosen people visible.
- Gives every file its own look, and single people a look of their own. One button copies a look
  to all files.
- Searches for faces and for 18+ parts separately. Turn on only what you need with the
  On/Off switches on the right, and only that search runs.
- Keeps searching at full speed while minimised, and keeps the PC awake while it is busy.
- Searches several videos at once in the background, while you work on other files. You choose
  how much of the PC it may use.
- Lets you choose between fast and accurate models, from a menu or the options page.
- Plays videos in the preview with the censoring on, at 0.5x to 4x speed (no sound).
  Click or drag to any moment, go one frame or 5 seconds back or forward, or type a time.
- Shows in lanes who is covered, and when. You can cover only a part of a video.
- Marks moments where it is not sure, so you know where to look.
- Leaves out metadata such as location, device and dates. Originals are never changed.

| Style | Settings |
|---|---|
| Mosaic | Blocks across the face; square, hexagon or dot blocks |
| Bar / solid cover | Your own text (including Chinese, Japanese and Korean), font, colours, rectangle, rounded or oval |
| Glitch | Safe (replaces the face) or real (distorts it); moving or frozen |
| Emoji / own image | Size, tilt, position. Choose **Image** to upload your own; images are cut to a square |
| Blur | Strength |

Every style also has opacity, size, tilt and position. Faces and 18+ body parts each have their
own panel of settings; opening one folds the other. Every slider has a number next to it: click it, type,
and press Enter. The mouse wheel never changes a setting. A face cover can go over the full face, the eyes, the mouth, or eyes and mouth.

## The window

- **Left:** everything found in the open photo or video. **How much to find** has three steps: Less,
  Normal and More. More also finds small or unclear faces, but may cover wrong things. The exact
  number is under **Search and speed**.
- **Middle:** the picture. **Right:** how covers look, and the privacy label.
- **Bottom:** your files, each with a small picture. It stays blurred until the file is searched.
  A tick means ready, an eye that something stays visible, a question mark that there is
  something to check.

Press **?** for all keyboard shortcuts.

## Checking and adjusting

- Click someone in the list, the picture or a lane to see where they are. The switch next to the name
  covers or uncovers them. Hold Ctrl or Shift to choose several, then press C (cover) or V (leave visible).
- In videos the list shows when each one was found, such as `0:02 - 0:05`. Click the time
  to jump to the moment they first appear.
- **Adjust a cover:** click it in the picture, then drag it to move it, a square to resize
  it, or the round handle to turn it. The round arrow under the picture puts it back.
- **A look for one person:** choose someone, then click "Only Face 1" on the right. What you change
  then counts only for them, and a small brush marks them. "Use the general look again" takes it back.
- **Draw a missed one** adds something that was not found, and asks what it is. In videos the box is
  followed for up to 10 seconds each way, until it loses the picture or the scene changes. Delete
  removes a drawn box.
- **Undo** (Ctrl+Z) and **redo** (Ctrl+Shift+Z) work for covers and settings.
- If the app is not sure where the eyes are, an eye or mouth cover grows to the whole face.
- To report a wrong cover without showing the picture, right-click its row and choose
  "Copy details for a bug report". It copies only numbers.
- Press Delete in the row of files to take a file off the list. The file itself is not deleted.

## The timeline

Under a video, **Who and when** has a lane for everyone: teal or amber is covered, striped grey is visible,
and empty means they are not there. Ctrl and scroll zooms in.

- **Only a part:** drag along a lane, then choose Cover or Leave visible.
- **Longer or shorter:** choose a lane and drag the white ends of its covers.
- **Moments to check** are yellow, with a question mark: the app lost someone, or a cover may sit in the
  wrong place. Press N to go to the next one. Answer with C, V, or M (it is fine as it is).
- **Diamonds** show where you moved a cover by hand. Between two of them the cover glides. Click one to
  go there, and press Delete to remove it.
- **Same person as...** joins two lanes when the app took one person for two.

## Export

| | Formats | Size |
|---|---|---|
| Videos | MP4 or MOV with sound, GIF without | 1080p, 720p, 480p or 360p, never enlarged |
| Photos | PNG, JPEG, JPG | Same as the original |
| Photos with a moving glitch | GIF, a two-second loop | Up to 1080 pixels on the long side |

**Export** (Ctrl+E) saves one file, or all of them as separate files or one ZIP. Video GIFs get very
large, so keep them short and small.

## Looking closely

Scroll with the mouse over the picture to zoom in on that spot, up to 10x. Drag an empty part
of the picture (or use the middle button) to move around. Scroll out to see everything again.
F, F11, the **Full screen** button or a double-click on an empty part shows only the picture. Esc
goes back.

## Choose a model: fast or accurate

The model button at the top switches with one click. **Options** shows the same
choices with explanations. They are remembered, and used for files searched from then on.
**Search this file again**, under Search and speed, repeats a finished file with another model.

**Detector**, for videos. Photos always get the full search.

| | How it looks | Use it for |
|---|---|---|
| Light | YuNet, with CenterFace for second opinions, 12 to 24 times a second | Slower PCs, clear faces. Fastest |
| Standard | Both models together, 12 to 24 times a second | Masks, difficult angles. The default |
| Thorough | Both models on every frame | Very fast movement. Slowest |

**18+ body parts.** Every match is checked again before it is believed, and dropped if it looks
more like a foot, an armpit, a belly or something covered.

| | How it works | Use it for |
|---|---|---|
| Small | NudeNet 320n finds parts and checks them from several distances | Everyday use. The default |
| Large | NudeNet 640m also searches, and has the last word | Files that matter. About half as fast |

How they did on small home-made tests, run on an Intel i7: 57 altered copies of three artworks (114 breasts to
find) and 236 altered ordinary pictures. Real photos and videos will differ.

| | Found | Ordinary pictures with a false match |
|---|---|---|
| Without the check (0.8 and older) | 81% | 43 (18%) |
| Small | 76% | 3 (1%) |
| Large | 80% | None |

## The engine: fast without any setup

The app finds the fastest way to run the large model on your PC by itself. There is nothing to
install or set up: no administrator rights, no drivers, no change to PATH. All of it lives in
the project folder, and nothing goes online.

- **Compact copy.** The large model is stored in 8-bit numbers (INT8) and runs on OpenVINO,
  which uses the special instructions of recent processors. 26 MB instead of 104.
- **Loaded once, shared by all.** Every search uses the same copy, on as many threads as the
  Power setting allows.
- **Checked before use.** The engine must recognise a known picture on your processor first. If
  not, the app quietly goes back to the full model on OpenCV: slower, but right.
- **Offline.** OpenVINO comes with a package that reports usage. The app blocks it, and a test
  makes sure of that.

18+ searches with the large model on an Intel i7-13620H, using 4 threads:

| | 0.10 | 0.11 |
|---|---|---|
| Clip of a nude statue | 2.6 pictures/s | 8.6 pictures/s |
| Clip without nudity | 11.9 pictures/s | 41.4 pictures/s |

The small models stay in full precision: they gained no speed, and compact copies missed some
faint faces.

**Use graphics card** in Options (Windows, off by default, experimental) moves the heaviest work
to the graphics card. The app tests the card first, and uses it only if the results are right
and faster. It works in a separate process, one picture at a time. If the driver hangs or crashes,
only that process ends, and the processor finishes the search.

## Power

**Power**, under Search and speed, sets how much of the processor a search may use: Low (a quarter), Medium (half,
the default), High or Full. It can be changed during a search. More power also takes more
memory: with 1080p videos about 1 GB at 4 threads, 2 to 2.5 GB at 8 and up to 4 GB at 12.

## Privacy label

The label rates the current look, not whether every face was found. If someone has a look of their
own, the weakest look counts.

- **Strong**: the face is fully replaced (solid cover, safe glitch, full emoji).
- **Medium**: hidden from people, but software may still recognise it (chunky mosaic, heavy blur).
- **Weak**: the person may be recognisable (eye or mouth bars, see-through covers, fine mosaic).

## If something goes wrong

If the app crashes, a window says why and shows the log, with buttons to copy it or start again.
**Start again** brings back your files, what was found and your changes, so nothing has to be
searched twice. An unfinished export is removed and has to be started again. After a power cut
or a restart of the PC nothing can be brought back.

Earlier logs are under **Options > Error log**. Logs hold steps and technical details, no pictures.

## What stays on your PC

| | Where | When it goes away |
|---|---|---|
| Your originals | Where they were, never changed | Yours to keep or delete |
| Exports | Where you save them | Yours |
| Settings: models, power, last export folder, size of the window | Windows registry, or `~/.config` | Stay |
| Log of the last session, up to 10 error reports | `%APPDATA%\PrivCensored`, or `~/.local/share` | Replaced by newer ones |
| Work for recovery after a crash | The same folder, encrypted | When the app closes |

The recovery files hold file names, positions and settings, no pictures. They are encrypted with
AES-256, and the key exists only in memory while the app runs, so no other program can read them.

Exports carry no location, names, dates, hidden thumbnails, subtitles or extra tracks, and no
colours hidden under transparent areas. The file name stays part of the new name, and the sound of a
video is copied as it is, voices included.

## Known limits

- No detector finds every face. **Watch each export before sharing it.**
- A face that is never clearly seen is not covered. Covers start half a second
  early and bridge gaps of up to a second, but only once a face has been found.
- Two models must agree before something counts as a face. Some bags, shirts and patterns
  still pass. Click "Covered" next to them to uncover them.
- When a face turns away or slides out of view, its cover follows the movement in the
  picture for up to 2.5 seconds.
- When people cross closely in front of each other, their numbers can swap. This
  matters if one of them is left visible, so check those moments.
- A person who leaves and comes back, or appears after a cut, counts as someone new, until you join
  the two lanes.
- The app does not notice every moment it gets wrong. No question mark does not mean all is well.
- The 18+ search uses a small model. It misses some parts and has some false matches, so never
  rely on it alone. It says nothing about the age or consent of the people in a picture.
- A bare chest counts as male, and is left alone, only when a clearly male face is near it.
  Otherwise it is covered, and can be uncovered by hand.
- What your settings leave out stays visible, for example breasts if you cover "Genitals". The list
  says "Visible". Click that to cover it anyway.
- Very large photos need a lot of memory, about 3 GB for 48 megapixels.
- "Nipples only" is an estimate from the breast's position. Check it closely.
- Upside-down faces are found in photos but mostly missed in videos.
- Faces in profile, looking down or partly hidden are often missed.
- Mouth bars are sized for a closed or slightly open mouth. Raise the height for
  a wide-open one.
- Only the picture is censored. Voices, clothes and places can identify people too.
- Animated WebP files are treated as a single picture. HDR video may look washed out.

## How it works

1. **Detect** (`detector.py`): the YuNet and CenterFace models scan each frame at several sizes, to
   catch both distant and close-up faces. They only understand fairly upright
   faces, so turned copies are searched too and the best match wins.
2. **Track** (`tracking.py`, videos): detections are linked into people, using weak
   matches to bridge difficult frames. The whole video is searched first, so gaps
   are filled from both sides and covers start before a face is first seen.
3. **Place** (`effects.py`): five facial points give the head tilt and the eye and
   mouth positions. Bar sizes follow the face box. If the points look wrong, an eye or mouth cover grows to the
   whole face.
4. **Censor** (`effects.py`): each effect is drawn on an upright patch sized to the
   face, then rotated back into the frame.
5. **Export** (`media.py`): frames are encoded to a temporary file that is renamed
   only when complete. If anything fails, the export stops, so an uncensored
   frame is never written.

## If something goes wrong

Problems are shown in a window and saved in `%APPDATA%\PrivCensored\PrivCensored\errors.log`.

## Tests

```
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

`requirements.lock` holds the exact libraries for `start.py`. After a change in
`requirements.txt`, write it again with `python tools/make_lock.py` (needs uv).

## Roadmap

- [x] Stage 1: app window, photos, videos, all styles, export with sound
- [x] Stage 2: tracking with look-ahead, per-person choices and fixes in videos
- [ ] Stage 3: voice changer and word bleeping (several languages) for uploaded videos
- [ ] Stage 4: live camera, screen recording and OBS output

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
