# Darkroom mockup

A try-out of a new window for PrivCensored. It is one web page. It is not the app, and it
changes nothing in the app.

## Open it

Double-click `index.html`. It opens in your browser and works offline: it loads nothing
from the internet and saves nothing. Best on a window of 1180 pixels wide or more.

## What to try

1. Click a covered face in the picture. Drag its cover, a square, or the round handle.
2. Click the number next to **Blocks**, type 20, press Enter. Every slider has such a number:
   up and down keys change it, with Shift faster. The mouse wheel never changes a setting.
3. Open **party.mp4** and press Space. The lanes show who is covered, and when.
4. Press **N** to go to a moment to check, then **C** (cover) or **V** (leave visible).
5. Drag over a part of a lane, then choose Cover or Leave visible. Drag a white end to make a
   cover longer. Hold Ctrl and scroll to zoom in.
6. Go to 0:28 and draw a box on the face of the person with the hat. They were missed.

Press **?** for all keyboard shortcuts.

## What is only pretend

- The people, files and search results are drawn or made up. Nothing is really searched, and
  "Finds more or fewer" only adds one made-up find in `museum.jpg`.
- The "check" moments are placed by hand. The real app has to work them out.
- A drawn box follows the person because the page knows where they are.
- Export, Add files and "Use my own image" do nothing. Models and power change no result.
- There is one **Size**. The app has Width and Height, and more settings for text and glitch.
- The numbers next to Power (1 to 16) are new. The app has four steps: Low, Medium, High, Full.

## Timeline: what the app has, and what is new

Judged from the code of 0.14.0. "Small" is display work on data that exists. "Medium" also
changes how choices are stored. "Large" needs new search logic and testing on real videos.

| Feature | Already in the app today | New work needed |
|---|---|---|
| Play, pause, 0.5x to 4x | Yes | None |
| Click or drag to a moment | Yes, on one plain slider | Small: ruler and playhead |
| Step one frame, type a time | No. Only 5 seconds back or forward | Small |
| One lane per person: picture, name, switch | The data and the switch exist, as cards under the picture | Small to medium: draw the lanes |
| Coloured parts, gaps when someone is away | Yes, as data for every frame | Small, but see the next row |
| The same lane after someone was lost for a few seconds | No. After about 1 second (up to 2.5 if the movement can be followed) they count as someone new, with a new number | Large: recognise that it is the same person, or let the user join two lanes |
| Yellow "check" marks | No. Scores per frame are kept, but the reasons (lost, crossing, at the edge) are not | Large: find these moments with few false alarms |
| Go to the next one, mark as checked | No | Small, once the marks exist. The marks must be kept for undo and recovery |
| Cover or uncover only a part | No. A person is covered or visible in the whole video | Medium: store parts per person, and use them in preview, export, undo and recovery |
| Drag an end to make a cover longer | No. Covers start half a second early by themselves | Medium: also decide where the cover sits when no face is found |
| Diamonds, gliding between two positions | Moving, resizing, turning and gliding work today | Small: show the diamonds, jump to one, remove one |
| Zoom, scroll, fit all, height, fold | No | Small to medium |
| Draw a missed one, with its own lane | Drawing and following (up to 10 seconds each way) work today | Small: show it as a lane |
| Lanes that fill up while the search runs | No. Results come when the search is finished | Medium. Could be left out |

## Other parts that are new

| Feature | Already in the app today | New work needed |
|---|---|---|
| A look for one person ("Only Face 1") | No. One look per file for faces, one for 18+ | Medium |
| Type a number next to a slider | No. The value is only shown | Small |
| Redo | No. Undo covers moving, covering and drawing, not settings | Medium for settings, small for the rest |
| Choose several with Ctrl or Shift | No. Only "Cover all" and "Cover these" | Small |
| Shortcuts C, V, N, B, D and others | Space, arrows, Ctrl+Z, F11, Esc and Delete exist | Small |
| File strip with pictures, folding panels that close each other | A text list; panels fold separately | Medium |

## Check it

`python check.py` clicks through everything in Chrome and takes screenshots. It needs
`pip install playwright`. It also checks that there are no errors and no requests to other
places. It was run in Chrome only, not in Firefox or Safari.

The emoji pictures are Noto Emoji, the same as in the app (`privcensored/emoji/LICENSE`).
