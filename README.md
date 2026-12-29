# PrivCensored

PrivCensored finds faces in photos and videos and censors them. It runs entirely on
your own PC: no account, no upload, and no network calls from the app.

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

## What it does

- Opens JPG, PNG, WebP, MP4, MOV, MKV, AVI and WebM, one at a time or by folder.
- Covers the full face, the eyes or the mouth, and follows the tilt of the head,
  including sideways and upside-down faces in photos.
- Follows each person through a video, and lets you leave chosen people visible.
- Gives every file its own look. One button copies a look to all files.
- Searches videos in the background, one after another, while you work on other files.
- Plays videos in the preview with the censoring on, at 0.5x to 4x speed (no sound).
  Click or drag the timeline to any moment, or skip 5 seconds with the arrow keys.
- Leaves out metadata such as location, device and dates. Originals are never changed.

| Style | Settings |
|---|---|
| Mosaic | Blocks across the face; square, hexagon or dot blocks |
| Bar / solid cover | Your own text (including Chinese, Japanese and Korean), font, colours, rounded corners |
| Glitch | Safe (replaces the face) or real (distorts it); moving or frozen |
| Emoji / own image | Size, tilt, position. "Upload own image..." is in the preset, style and emoji lists; images are cut to a square |
| Blur | Strength |

Every style also has opacity, size, tilt and position. Styles can be stacked and
saved as presets.

## Choosing who is covered

- **Photos:** click a face to leave it visible, or draw a box over one that was missed.
- **Videos:** everyone found appears in a row under the video. Click a person there,
  or in the picture, to cover or uncover them for the whole video. "Draw missed
  face" follows a box you draw for up to 10 seconds each way, until it loses the
  picture or the scene changes. Click a drawn box to remove it.
- Press Delete to take the selected file off the list. The file itself is not deleted.

## Export

| | Formats | Size |
|---|---|---|
| Videos | MP4 or MOV with sound, GIF without | 1080p, 720p, 480p or 360p, never enlarged |
| Photos | PNG, JPEG, JPG | Same as the original |
| Photos with a moving glitch | GIF, a two-second loop | Up to 1080 pixels on the long side |

Export one file, or all of them as separate files or one ZIP. Video GIFs get very
large, so keep them short and small.

## Privacy label

The label rates the current look, not whether every face was found.

- **Strong**: the face is fully replaced (solid cover, safe glitch, full emoji).
- **Medium**: hidden from people, but software may still recognise it (chunky mosaic, heavy blur).
- **Weak**: the person may be recognisable (eye or mouth bars, see-through covers, fine mosaic).

## Known limits

- No detector finds every face. **Watch each export before sharing it.**
- A face that is never clearly seen is not covered. Covers start half a second
  early and bridge gaps of up to a second, but only once a face has been found.
- When people cross closely in front of each other, their numbers can swap. This
  matters if one of them is left visible, so check those moments.
- A person who leaves and comes back, or appears after a cut, counts as someone new.
- Upside-down faces are found in photos but mostly missed in videos.
- Faces in profile, looking down or partly hidden are often missed.
- Mouth bars are sized for a closed or slightly open mouth. Raise the height for
  a wide-open one.
- Only the picture is censored. Voices, clothes and places can identify people too.
- Animated WebP files are treated as a single picture. HDR video may look washed out.

## How it works

1. **Detect** (`detector.py`): the YuNet model scans each frame at several sizes, to
   catch both distant and close-up faces. It only understands fairly upright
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

## Tests

```
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

## Roadmap

- [x] Stage 1: app window, photos, videos, all styles, export with sound
- [x] Stage 2: tracking with look-ahead, per-person choices and fixes in videos
- [ ] Stage 3: voice changer and word bleeping (several languages) for uploaded videos
- [ ] Stage 4: live camera, screen recording and OBS output

## Credits

PrivCensored's code is under the MIT licence. It uses the
[YuNet](https://github.com/opencv/opencv_zoo) face model (MIT, see
`privcensored/models/YUNET_LICENSE`) and [Noto Emoji](https://github.com/googlefonts/noto-emoji)
images (see `privcensored/emoji/LICENSE`). Qt for Python is under the LGPL, and the
PyAV package bundles FFmpeg with the GPL x264 encoder. Check those terms before
distributing a packaged build.
