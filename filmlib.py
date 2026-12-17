"""Shared pieces of the pipeline film: sizes, palette, easing, fonts and text,
and the MediaPipe face-mesh topology (468 vertices, 898 triangles).

Call configure() before importing anything that reads the mesh.
"""
import functools
import glob
import math
import os
import shutil
import sys

import numpy as np
import skia

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {'mesh': os.path.join(HERE, 'assets', 'canonical_face_model.obj'), 'font_dir': None}

W, H, FPS = 1920, 1080, 30            # output size and frame rate
TW, TH = 1600, 900                    # size of the clip texture shown on the 3D frames

# ---------------------------------------------------------------- palette
BG = (6, 8, 12)
TXT = (233, 237, 242)
DIM = (138, 148, 163)
FRAMEC = (150, 190, 255)
MINT = (84, 224, 199)
AMBER = (245, 180, 83)
VIOLET = (170, 146, 255)


def col(rgb, a=1.0):
    return skia.Color(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(max(0, min(1, a)) * 255))


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def seg(t, a, b):
    return clamp((t - a) / (b - a))


def ez(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ez5(x):
    x = clamp(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, p):
    return a + (b - a) * p


def rad(d):
    return d * math.pi / 180


# ---------------------------------------------------------------- fonts
FONT_FILES = {
    'disp': 'InterDisplay-SemiBold.otf',
    'sb': 'Inter-SemiBold.otf',
    'med': 'Inter-Medium.otf',
    'reg': 'Inter-Regular.otf',
    'mono': 'DejaVuSansMono.ttf',
    'monob': 'DejaVuSansMono-Bold.ttf',
}
SYSTEM_FONT_DIRS = ['/usr/share/fonts', '/usr/local/share/fonts', '~/.fonts', '~/.local/share/fonts',
                    '~/Library/Fonts', '/Library/Fonts', 'C:/Windows/Fonts']


@functools.lru_cache(maxsize=None)
def font_path(name):
    """--font-dir first, then assets/fonts beside this file, then the system font folders."""
    fname = FONT_FILES[name]
    for d in (CFG['font_dir'], os.path.join(HERE, 'assets', 'fonts')):
        if d and os.path.exists(os.path.join(d, fname)):
            return os.path.join(d, fname)
    for d in SYSTEM_FONT_DIRS:
        hits = glob.glob(os.path.join(os.path.expanduser(d), '**', fname), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError('font %s not found; pass --font-dir or put it in assets/fonts' % fname)


_TF = {}


@functools.lru_cache(maxsize=None)
def font(name, size):
    if name not in _TF:
        _TF[name] = skia.Typeface.MakeFromFile(font_path(name))
    f = skia.Font(_TF[name], size)
    f.setSubpixel(True)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def text(c, s, x, y, fname='reg', size=24, rgb=TXT, a=1.0, align='l'):
    if a <= 0.003 or not s:
        return 0
    f = font(fname, size)
    w = f.measureText(s)
    if align == 'c':
        x -= w / 2
    elif align == 'r':
        x -= w
    c.drawString(s, x, y, f, skia.Paint(AntiAlias=True, Color=col(rgb, a)))
    return w


def stroke(rgb, a=1.0, w=1.5, blur=0, cap=True):
    p = skia.Paint(AntiAlias=True, Color=col(rgb, a), Style=skia.Paint.kStroke_Style, StrokeWidth=w)
    if cap:
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p


def fill(rgb, a=1.0, blur=0):
    p = skia.Paint(AntiAlias=True, Color=col(rgb, a))
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p


# ---------------------------------------------------------------- ffmpeg
@functools.lru_cache(maxsize=1)
def ffmpeg_exe():
    """ffmpeg on the path, beside the interpreter (.venv/bin/ffmpeg), or from the imageio-ffmpeg package."""
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    beside = os.path.join(os.path.dirname(sys.executable), 'ffmpeg')
    if os.path.isfile(beside) and os.access(beside, os.X_OK):
        return beside
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit('ffmpeg not found: pip install imageio-ffmpeg, or install ffmpeg and put it on the path')


# ---------------------------------------------------------------- face mesh topology
def load_obj(path):
    V, F = [], []
    for l in open(path):
        p = l.split()
        if not p:
            continue
        if p[0] == 'v':
            V.append([float(x) for x in p[1:4]])
        elif p[0] == 'f':
            F.append([int(q.split('/')[0]) - 1 for q in p[1:4]])
    return np.array(V), np.array(F)


# Vertex loops, in MediaPipe's landmark numbering.
L_LIPS_O = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
L_LIPS_I = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
L_EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
L_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
          149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
L_BROW_R = [70, 63, 105, 66, 107]
L_BROW_L = [300, 293, 334, 296, 336]
BROW_ALL = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

V0 = FACES = EDGES = DNOSE = None     # filled by load_mesh()


def load_mesh(path=None):
    """Canonical face: vertices in cm (x right, y up, z towards the viewer), triangles, edges,
    and each vertex's distance from the nose tip (used to reveal landmarks outwards)."""
    global V0, FACES, EDGES, DNOSE
    V0, FACES = load_obj(path or CFG['mesh'])
    e = set()
    for a, b, c_ in FACES:
        for i, j in ((a, b), (b, c_), (c_, a)):
            e.add((min(i, j), max(i, j)))
    EDGES = np.array(sorted(e))
    DNOSE = np.linalg.norm(V0 - V0[4], axis=1)


def configure(mesh=None, font_dir=None):
    if mesh:
        CFG['mesh'] = mesh
    if font_dir:
        CFG['font_dir'] = font_dir
    font_path.cache_clear()
    load_mesh()


def ensure_mesh():
    if V0 is None:
        load_mesh()
