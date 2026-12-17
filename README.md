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
| `filmlib.py` | Shared helpers: sizes, palette, easing, fonts and text, the face-mesh topology, and the ffmpeg lookup. |
| `clip_source.py` | A real clip as the source: frames decoded with ffmpeg, findings read from the analysis JSON. Runs no model. |
| `analyze_clip.py` | Runs Face Landmarker and EmotiEffLib on one moment of a real clip and writes `clips/ID.analysis.json`. |
| `download_clip.py` | Downloads one clip with `yt-dlp` into `clips/`, with a provenance sidecar (source URL, capture time, sha256). |
| `assets/canonical_face_model.obj` | MediaPipe's generic face mesh (468 vertices, 898 triangles). |
| `assets/fonts/` | Inter and DejaVu Sans Mono, with their licence files. |
| `requirements.txt` | `numpy`, `scipy`, `skia-python`. Enough to render, including a real clip that is already analysed. |
| `requirements-analysis.txt` | What `download_clip.py` and `analyze_clip.py` need on top. |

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
- The default film has no real people, names or footage. The speakers are mannequins built from
  the generic mesh, with roles only (CEO, CFO). With `--clip` the footage is real; the film still
  adds roles only, never names.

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

`film.py` reads the clip only through the object `SRC`. Without options that is the synthetic clip.
With `--clip` it is a `ClipSource`, which decodes frames with ffmpeg and reads everything "found"
on them from an analysis file. Three steps, the first two once per clip:

```
pip install -r requirements-analysis.txt
python download_clip.py "URL"                                   # clips/ID.mp4 and clips/ID.json
python analyze_clip.py clips/ID.mp4 --frame 1636 --role CEO --role-source "name caption on screen"
python film.py --clip clips/ID.mp4 still 900 frame.png          # then render as usual
python film.py --clip clips/ID.mp4 render out/film_clip.mp4
```

`--frame` (or `--at SECONDS`) is the sampled frame the film follows. The film shows the 6 s before
it, so pick a moment at least 7 s into one continuous shot, with the face frontal and the eyes open.
`clips/` and `out/` are in `.gitignore`: clips, sidecars, analysis files and renders stay local.

What a real clip changes on screen:

- The stages work with any number of faces. Face 0 (the largest) is followed; other faces get a box
  and landmarks and stay on the frame. With one face, stage 04 has one mouth signal.
- Times come from the clip's own frame rate. A 29.97 fps clip shows "29.97 frames per second", and
  the sampled frames are 200.2 ms apart, shown rounded.
- A real clip has no timecode burned in, so the clock is drawn beside the screen in stage 01.
- Face Landmarker gives no detection score, so the face label is "face 0" without a number.

What is real and what is not, with a real clip:

- **Real:** the frames, the 478 landmarks, the mouth signal (gap between the inner lips over the
  face height, on eight sampled frames), and the expression scores, valence and arousal (EmotiEffLib
  `enet_b0_8_va_mtl` on the chosen frame only). The `jawOpen` blendshape is saved as well, but on
  the first clip it stayed under 0.01 while the lips visibly moved, so it is not the mouth signal.
- **Placeholder:** the speaker turns. There is no Layer 0 diarisation step yet, so voiced audio
  around the chosen frame is given to SPEAKER_00, assuming the face on screen is the one talking.
  The analysis file says so in `speaker_turns_source`. Stage 04 remains a guess (see above).
- **Set by hand:** the role label (`--role`), with its origin recorded in `role_source`.

The `SRC` interface, for anyone writing another source:

| Attribute or method | Meaning |
|---|---|
| `src_fps`, `stack_first`, `chosen` | Clip frame rate; first clip frame of the 19-frame stack; the sampled frame the film follows (`stack_first + 12`). |
| `frame(fi)` | Clip frame `fi` as a 1600 x 900 skia image. The film shows the 6 s before `stack_first`, then the stack. |
| `hires_size`, `hires()` | Decoded size, and the chosen frame at that size as (skia image, H x W x 4 uint8 array). Used by the pixel zoom. |
| `zoom_pixel` | (x, y) of the pixel the zoom lands on, in decoded-frame coordinates. |
| `faces` | One dict per face on the chosen frame: `cx`, `cy`, `s`, `px`, `py`, `V`, `score` (or `None`), `speaker`, `role`. Landmark `i` sits at texture pixel (`cx + s*V[i,0]`, `cy - s*V[i,1]`); `V[i,2]` is depth in the same units, positive towards the viewer. Landmarks use MediaPipe's numbering (first 468 points). |
| `face_points(i, extra_yaw)` | (px, py, V) for face `i` turned by `extra_yaw` radians about its vertical axis. |
| `expr`, `valence`, `arousal` | EmotiEffLib scores for face 0 on the chosen frame, highest first. |
| `speaker_turns`, `mouth` | Speaker turns in ms relative to the chosen frame; one mouth-opening value per sampled frame and face, starting 600 ms before it. |
| `has_timecode`, `model_version`, `run_id` | Optional: whether the frames carry their own timecode (default yes), and the two values shown in the closing row. |

Limits: the sampling step (every sixth frame) is written into the stage code, and the real-clip
path has been checked on one clip only. `mediapipe` and `onnxruntime` had no build for Python 3.14
on Intel macOS when this was written, so `analyze_clip.py` may need another machine or Python
version; rendering does not.

Before using real footage, check the clip's source and licence with Legal (proposal section 14),
keep the result internal, and take identity labels from the pipeline's own output, name captions
or a participant list. Footage from broadcast media or third-party uploads is outside the
platform's collection rules (proposal sections 4.1 and 4.3): a film made with it is a local
proof of concept, not a platform output.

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
