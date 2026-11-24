# Pipeline film: from video to expression (Layer 3, visual)

A 61-second, 1080p, silent 3D film that walks through the Layer 3 expression pipeline of the
Video Data Platform: source video, ffmpeg frame sampling, what a frame is (pixels), MediaPipe
Face Landmarker, speaker attribution, EmotiEffLib, and the time-coded row that comes out.

It is an explainer, not a result. The clip is synthetic and every number on screen is illustrative.

## Files

| File | What it holds |
|---|---|
| `film.py` | Camera path, the 3D stages, the pixel zoom, titles, and the command line. Run this. |
| `synthetic_source.py` | The stand-in clip (two mannequin speakers) and everything the film says the pipeline found on it. This is the part a real clip replaces. |
| `filmlib.py` | Shared helpers: sizes, palette, easing, fonts and text, and the face-mesh topology. |
| `assets/canonical_face_model.obj` | MediaPipe's generic face mesh (468 vertices, 898 triangles). |
| `assets/fonts/` | Inter and DejaVu Sans Mono, with their licence files. |
| `requirements.txt` | `numpy`, `scipy`, `skia-python`. |

## Run it

Needs Python 3 and `ffmpeg` on the path.

```
pip install -r requirements.txt
python film.py still 630 frame.png             # one frame, to check a change quickly
python film.py render film.mp4                 # the whole film, 1842 frames at 30 fps
python film.py render part.mp4 --start 450 --end 1002
```

Options: `--mesh PATH` and `--font-dir DIR` (they go before `still` or `render`) override the
files in `assets/`; fonts are also searched in the system font folders. `--crf N` sets x264
quality on `render`.

A full render is a few minutes on one core. To go faster, render two frame ranges in two
terminals and join them without re-encoding:

```
python film.py render a.mp4 --end 921
python film.py render b.mp4 --start 921
printf "file 'a.mp4'\nfile 'b.mp4'\n" > list.txt
ffmpeg -f concat -safe 0 -i list.txt -c copy film.mp4
```

Built and checked with Python 3.13, numpy 2.5, scipy 1.18, skia-python 144 on Linux. It has not
been run on macOS or Windows yet.

## Storyboard

Film time is what you see in a player. Scene time is what the timings inside `film.py` use: the
pixel zoom is spliced in as 8.4 s during which scene time stands still at 15.47 s, so after the
zoom, film time = scene time + 8.4 s (`render_film`).

| Film time | Frames | Stage | What happens |
|---|---|---|---|
| 0:00 – 0:06 | 0 – 179 | 01 Source video | The clip plays on a screen with a millisecond timecode. |
| 0:06 – 0:15.5 | 180 – 464 | 02 Sample frames | 19 frames peel off into a 30 fps stack; every sixth is kept (`fps=5`, 200 ms apart); the 12 400 ms frame flies to the next station. |
| 0:15.5 – 0:23.9 | 465 – 716 | 02 A frame is a grid of pixels | 240x zoom into one eye; R, G, B values appear in each pixel; one pixel is pulled out as three bars; 1920 x 1080 x 3 = 6.2 million numbers. |
| 0:23.9 – 0:33.4 | 717 – 1001 | 03 Find the faces | Scan, two face boxes, 478 landmarks grow on both faces, face 0's mesh lifts off the frame in 3D with callouts (landmarks, 52 blendshape scores, head pose). |
| 0:33.4 – 0:41.4 | 1002 – 1241 | 04 Whose face is it? | A Layer 0 speaker timeline rises; face 0's mouth signal is matched to SPEAKER_00's turn; labels become SPEAKER_00 · CEO and SPEAKER_01 · CFO. |
| 0:41.4 – 0:52.4 | 1242 – 1571 | 05 Read the expression | The aligned face crop flies through seven network blocks; a panel shows eight expression scores, valence and arousal. |
| 0:52.4 – 1:01.4 | 1572 – 1841 | Recap | Pull back to the whole line; closing card with the row: `start_ms`, `end_ms`, `speaker`, `expr_valence`, `expr_arousal`, `model_version`, `run_id`. |

World layout: the pipeline runs along +X, with stations at x = 0 (screen), 13 – 42 (stack and
sample row), 58 (landmark frame and speaker console), 76 – 97 (network), 107 (scores panel). The
camera path is `CAMKEYS`: timed position and target points joined by a monotone spline.

## Wording rules the film follows

- Facial outputs are "expression", never "emotion" (proposal sections 5.4 and 14). The panel
  carries the line "expression, not emotion". The eight class names are the library's own.
- Proposal vocabulary: Layer 0 speakers, Layer 3 visual, `start_ms`, `end_ms`, `model_version`, `run_id`.
- No real people, names or footage. The speakers are mannequins built from the generic mesh,
  with roles only (CEO, CFO).

## Assumptions still open

- **Stage 04 is a guess.** It shows the proposal's route (sections 5.1 and 5.4): face track to
  speaker turn to role. The real method for "whose face is it" has not been described yet.
- **`fps=5`** comes from the proposal's example in section 5.4, and the clip is assumed to be
  1080p at 30 fps.
- **The closing row** is one frame-level sample (200 ms). The proposal stores visual features
  per face track and sentence; the film does not show that aggregation.
- The pipeline differs from the proposal's tool list (section 5.4, Appendix B), which names
  insightface or RetinaFace and LibreFace or OpenFace. The film follows the pipeline as built.

## Using a real clip

`film.py` reads the clip only through the object `SRC` (`SRC = SyntheticSource()` near the top).
A real-clip source has to provide the same things:

| Attribute or method | Meaning |
|---|---|
| `src_fps`, `stack_first`, `chosen` | Clip frame rate; first clip frame of the 19-frame stack; the sampled frame the film follows (`stack_first + 12`). |
| `frame(fi)` | Clip frame `fi` as a 1600 x 900 skia image. The film shows the 6 s before `stack_first`, then the stack. |
| `hires_size`, `hires()` | Decoded size, and the chosen frame at that size as (skia image, H x W x 4 uint8 array). Used by the pixel zoom. |
| `zoom_pixel` | (x, y) of the pixel the zoom lands on, in decoded-frame coordinates. |
| `faces` | One dict per face on the chosen frame: `cx`, `cy`, `s`, `px`, `py`, `V`, `score`, `speaker`, `role`. Landmark `i` sits at texture pixel (`cx + s*V[i,0]`, `cy - s*V[i,1]`); `V[i,2]` is depth in the same units, positive towards the viewer. Landmarks use MediaPipe's numbering, so Face Landmarker output maps directly (first 468 points). |
| `face_points(i, extra_yaw)` | (px, py, V) for face `i` turned by `extra_yaw` radians about its vertical axis. For real landmarks, rotate `V` about the Y axis and recompute `px`. |
| `expr`, `valence`, `arousal` | EmotiEffLib scores for face 0 on the chosen frame. |
| `speaker_turns`, `mouth` | Speaker turns in ms relative to the chosen frame; one mouth-opening value per sampled frame and face, starting 600 ms before it. |

Limits to know before doing this: the stages assume exactly two faces (face 0 is followed,
face 1 stays on the frame), the sampling step (every sixth frame, 200 ms) is written into the
stage code, and no real-clip source has been written or tested yet.

Before using real footage, check the clip's source and licence with Legal (proposal section 14),
keep the result internal, and take identity labels from the pipeline's own output, name captions
or a participant list.

## Picking this up in a Claude chat

The same files are saved in the "Video Processing" Project under `claude/pipeline-film/`
(this README and the three `.py` files). In a new chat there:

1. Read the four docs and write them into one folder in the workspace.
2. Put the mesh at `assets/canonical_face_model.obj`, from
   `https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj`.
3. `pip install skia-python`. Inter and DejaVu Sans Mono were already installed in the workspace
   and are found by the system font search.
4. Check with `python film.py still 630 frame.png`, then change and re-render only the frame
   ranges that changed.

## Licences of bundled files

- `canonical_face_model.obj`: from the MediaPipe repository (Apache License 2.0).
- Inter: SIL Open Font License 1.1 (`assets/fonts/LICENSE-Inter.txt`).
- DejaVu Sans Mono: DejaVu fonts licence (`assets/fonts/LICENSE-DejaVu.txt`).
