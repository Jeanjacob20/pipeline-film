"""A real clip as the film's source: frames decoded with ffmpeg, everything "found" on them read
from the analysis JSON that analyze_clip.py writes.

ClipSource offers the same attributes and methods as SyntheticSource (see the README). It runs
no model itself, so the film needs only ffmpeg, numpy, scipy and skia to render a real clip.

Frame numbers are the clip's own (0-based); times come from the clip's exact frame rate
(29.97 fps is 30000/1001), never from a rounded one.
"""
import functools
import json
import math
import os
import subprocess

import numpy as np
import skia

import filmlib

filmlib.ensure_mesh()
from filmlib import TW, TH, V0, L_EYE_R  # noqa: E402

LEAD_S = 6.0          # the film plays this much of the clip before the stack
STACK = 19            # frames in the stack
N_MESH = 468          # the film's mesh topology uses the first 468 landmarks


def _ffmpeg():
    return filmlib.ffmpeg_exe()


def extract_frames(clip, first, count, out_dir, size=None, ext='jpg'):
    """Decode clip frames first .. first+count-1 into out_dir as f_<frame>.<ext>. Skips frames already there."""
    os.makedirs(out_dir, exist_ok=True)
    want = [os.path.join(out_dir, 'f_%06d.%s' % (first + k, ext)) for k in range(count)]
    if all(os.path.isfile(p) for p in want):
        return want
    num, den = probe_fps(clip)
    start = max(0.0, (first - 0.5) * den / num)            # half a frame early: the seek lands on frame `first`
    cmd = [_ffmpeg(), '-y', '-loglevel', 'error', '-ss', '%.6f' % start, '-i', clip, '-an', '-frames:v', str(count),
           '-fps_mode', 'passthrough']
    if size:
        cmd += ['-vf', 'scale=%d:%d:flags=lanczos' % size]
    cmd += ['-q:v', '2'] if ext == 'jpg' else []
    cmd += ['-start_number', str(first), os.path.join(out_dir, 'f_%06d.' + ext)]
    subprocess.run(cmd, check=True)
    missing = [p for p in want if not os.path.isfile(p)]
    if missing:
        raise SystemExit('ffmpeg wrote %d of %d frames; first missing: %s' % (count - len(missing), count, missing[0]))
    return want


@functools.lru_cache(maxsize=8)
def probe_fps(clip):
    """The clip's frame rate as (numerator, denominator), read from the container by ffmpeg."""
    import re
    out = subprocess.run([_ffmpeg(), '-hide_banner', '-i', clip], capture_output=True, text=True).stderr
    m = re.search(r'Stream #\S+.*Video:.*?(\d+(?:\.\d+)?) tbr', out)
    if not m:
        raise SystemExit('could not read the frame rate of ' + clip)
    tbr = float(m.group(1))
    for num, den in ((24000, 1001), (30000, 1001), (60000, 1001)):
        if abs(tbr - num / den) < 0.01:
            return num, den
    return int(round(tbr * 1000)), 1000


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class ClipSource:
    has_timecode = False            # the film draws the clock beside the screen instead

    def __init__(self, clip, analysis=None, cache_dir=None):
        self.clip = os.path.abspath(clip)
        analysis = analysis or os.path.splitext(self.clip)[0] + '.analysis.json'
        if not os.path.isfile(analysis):
            raise SystemExit('no analysis file %s: run analyze_clip.py on the clip first' % analysis)
        with open(analysis, encoding='utf-8') as f:
            a = json.load(f)
        self.analysis = a
        num, den = a['fps']
        self.src_fps = num / den
        self.chosen = int(a['chosen_frame'])
        self.stack_first = self.chosen - 12
        self.hires_size = (int(a['width']), int(a['height']))
        self.model_version = str(a.get('model_version', 'emotiefflib')).split()[0]     # short form for the closing row
        self.run_id = a.get('run_id', 'r-0001')
        stem = os.path.splitext(os.path.basename(self.clip))[0]
        self._cache = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'cache',
                                                '%s_%06d' % (stem, self.chosen))
        self._first = self.stack_first - int(math.ceil(LEAD_S * self.src_fps)) - 2
        if self._first < 0:
            raise SystemExit('the chosen frame needs %.0f s of clip before it' % (LEAD_S + 0.5))
        self._count = self.stack_first + STACK - self._first

        self.faces, self._V = [], []
        for fa in a['faces']:
            lm = np.asarray(fa['landmarks'], float)                    # normalised x, y; z on the same scale as x
            px, py = lm[:N_MESH, 0] * TW, lm[:N_MESH, 1] * TH
            s = (px.max() - px.min()) / (V0[:, 0].max() - V0[:, 0].min())   # texture pixels per unit of the generic mesh
            cx, cy = float(px.mean()), float(py.mean())
            z = -lm[:N_MESH, 2] * TW / s                               # MediaPipe z is negative towards the camera
            V = np.stack([(px - cx) / s, -(py - cy) / s, z - np.median(z) + 2.5], 1)
            self._V.append(V)
            self.faces.append(dict(cx=cx, cy=cy, s=float(s), px=px, py=py, V=V, score=fa.get('score'),
                                   speaker=fa.get('speaker', 'SPEAKER_%02d' % len(self.faces)),
                                   role=fa.get('role') or 'speaker'))
        if not self.faces:
            raise SystemExit('the analysis found no face on frame %d' % self.chosen)

        lm0 = np.asarray(a['faces'][0]['landmarks'], float)
        w, h = self.hires_size
        if len(lm0) > 468:                                             # iris centre, when the model gives irises
            ex, ey = lm0[468, 0] * w, lm0[468, 1] * h
        else:
            ex, ey = lm0[L_EYE_R, 0].mean() * w, lm0[L_EYE_R, 1].mean() * h
        self.zoom_pixel = (int(min(w - 2, max(1, ex))), int(min(h - 2, max(1, ey))))

        self.expr = sorted(((str(n), float(v)) for n, v in a['expr']), key=lambda e: -e[1])
        self.valence, self.arousal = float(a['valence']), float(a['arousal'])
        self.speaker_turns = [(str(n), [tuple(t) for t in turns]) for n, turns in a['speaker_turns']]
        self.mouth = [[float(v) for v in m] for m in a['mouth']]

    def _ensure_frames(self):
        extract_frames(self.clip, self._first, self._count, self._cache, size=(TW, TH))

    @functools.lru_cache(maxsize=48)
    def frame(self, fi):
        """Clip frame fi as a TW x TH skia image."""
        fi = min(max(int(fi), self._first), self._first + self._count - 1)
        self._ensure_frames()
        return skia.Image.open(os.path.join(self._cache, 'f_%06d.jpg' % fi))

    @functools.lru_cache(maxsize=1)
    def hires(self):
        """The chosen frame at decoded size: (skia image, H x W x 4 uint8 RGBA array)."""
        path = extract_frames(self.clip, self.chosen, 1, os.path.join(self._cache, 'hires'), ext='png')[0]
        img = skia.Image.open(path)
        return img, img.toarray(colorType=skia.kRGBA_8888_ColorType)

    def face_points(self, i, extra_yaw=0.0):
        """(px, py, V) for face i, turned by extra_yaw radians about its vertical axis."""
        f = self.faces[i]
        V = self._V[i] @ rot_y(extra_yaw).T
        return f['cx'] + f['s'] * V[:, 0], f['cy'] - f['s'] * V[:, 1], V
