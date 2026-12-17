#!/usr/bin/env python3
"""Layer 3 pipeline film: video -> ffmpeg frames -> pixels -> Face Landmarker -> speaker -> EmotiEffLib.

One continuous camera move through a 3D scene. The 3D is done by hand (numpy projection),
drawn with skia and piped to ffmpeg.

    python film.py still 630 frame.png          # one frame of the film
    python film.py render film.mp4              # the whole film (1842 frames at 30 fps)
    python film.py render part.mp4 --start 450 --end 1002
    python film.py --clip clips/ID.mp4 render film_clip.mp4      # a real clip, analysed by analyze_clip.py

Timings in this file are in scene seconds; render_film() maps film frames to scene time and
splices in the pixel zoom. The clip and everything "found" on it come from SRC: the synthetic clip by default, or a real
clip with --clip (see the README). The stages work with any number of faces; face 0 is followed.
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
import skia
from scipy.interpolate import PchipInterpolator

import filmlib


def _parse_args():
    ap = argparse.ArgumentParser(description='Render the Layer 3 pipeline film.')
    ap.add_argument('--mesh', help='canonical_face_model.obj (default: assets/ beside this file)')
    ap.add_argument('--font-dir', help='folder holding the Inter and DejaVu Sans Mono files (default: assets/fonts, then system fonts)')
    ap.add_argument('--clip', help='a real clip to use instead of the synthetic one (needs its analysis JSON)')
    ap.add_argument('--analysis', help='analysis JSON written by analyze_clip.py (default: CLIP.analysis.json)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    st = sub.add_parser('still', help='render one film frame to a PNG')
    st.add_argument('frame', type=int)
    st.add_argument('out')
    rd = sub.add_parser('render', help='render the film, or a range of frames, to an MP4')
    rd.add_argument('out')
    rd.add_argument('--start', type=int, default=0, help='first film frame (default 0)')
    rd.add_argument('--end', type=int, default=None, help='one past the last film frame (default: end of film)')
    rd.add_argument('--crf', type=int, default=17, help='x264 quality, lower is better (default 17)')
    return ap.parse_args()


ARGS = _parse_args() if __name__ == '__main__' else argparse.Namespace(mesh=None, font_dir=None, clip=None, analysis=None)
filmlib.configure(mesh=ARGS.mesh, font_dir=ARGS.font_dir)      # before the imports below, which read the mesh

from filmlib import (W, H, FPS, TW, TH, BG, TXT, DIM, FRAMEC, MINT, AMBER, VIOLET, col, clamp, seg, ez, ez5,  # noqa: E402
                     lerp, rad, font, text, stroke, fill, FACES, EDGES, DNOSE, L_LIPS_O, L_LIPS_I, L_EYE_R,
                     L_EYE_L, L_OVAL, L_BROW_R, L_BROW_L)
if ARGS.clip:
    from clip_source import ClipSource  # noqa: E402
    SRC = ClipSource(ARGS.clip, ARGS.analysis)
else:
    from synthetic_source import SyntheticSource  # noqa: E402
    SRC = SyntheticSource()
DUR = 53.0                   # scene seconds, without the pixel zoom

# ---------------------------------------------------------------- camera
CAMKEYS = [
    # t,    pos,                 target
    (0.0, (0.2, 7.5, 18.6), (0.0, 7.0, 0.0)),
    (3.5, (0.9, 7.7, 20.5), (0.3, 7.0, 0.0)),
    (6.0, (-3.0, 9.0, 25.0), (8.0, 6.8, 0.0)),
    (8.8, (3.0, 9.5, 25.0), (20.0, 6.0, 0.0)),
    (10.6, (8.0, 9.8, 28.5), (23.5, 6.0, 0.0)),
    (12.6, (15.0, 10.0, 35.0), (28.5, 6.3, 0.0)),
    (15.2, (53.0, 8.6, 25.0), (58.0, 7.4, 0.0)),
    (15.6, (53.0, 8.6, 25.0), (58.0, 7.4, 0.0)),
    (17.6, (57.4, 7.9, 21.0), (58.0, 7.2, 0.0)),
    (20.0, (57.0, 8.1, 16.5), (56.4, 7.6, 0.0)),
    (23.0, (63.5, 8.9, 13.5), (55.2, 8.0, 1.6)),
    (25.0, (62.0, 9.8, 18.0), (56.4, 7.2, 2.0)),
    (27.2, (61.5, 12.4, 31.0), (58.0, 4.7, 2.5)),
    (32.6, (56.5, 12.0, 31.5), (58.4, 4.8, 2.5)),
    (35.0, (59.5, 10.2, 25.0), (72.0, 7.3, 0.0)),
    (37.2, (63.0, 10.6, 25.0), (84.0, 7.2, 0.0)),
    (39.6, (82.0, 10.0, 27.0), (99.0, 7.2, 0.0)),
    (41.6, (96.5, 8.7, 21.0), (105.6, 7.4, 0.0)),
    (43.8, (98.6, 8.9, 22.6), (106.0, 7.4, 0.0)),
    (47.6, (53.0, 35.0, 97.0), (53.0, 4.5, 0.0)),
    (53.0, (53.0, 37.5, 102.0), (53.0, 4.5, 0.0)),
]
_ct = np.array([k[0] for k in CAMKEYS])
_cv = np.array([list(k[1]) + list(k[2]) for k in CAMKEYS], float)
_cam_interp = PchipInterpolator(_ct, _cv, axis=0)
FOV = rad(40)


class Cam:
    def __init__(s, t=0.0, pos=None, tgt=None):
        if pos is None:
            v = _cam_interp(clamp(t, 0, DUR))
            pos, tgt = v[:3], v[3:]
        s.pos = np.asarray(pos, float)
        s.tgt = np.asarray(tgt, float)
        f = s.tgt - s.pos
        s.dist = np.linalg.norm(f)
        s.f = f / s.dist
        r = np.cross(s.f, np.array([0, 1.0, 0]))
        s.r = r / np.linalg.norm(r)
        s.u = np.cross(s.r, s.f)
        s.F = (H / 2) / math.tan(FOV / 2)

    def proj(s, P):
        P = np.atleast_2d(np.asarray(P, float))
        d = P - s.pos
        z = d @ s.f
        zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
        x = W / 2 + s.F * (d @ s.r) / zz
        y = H / 2 - s.F * (d @ s.u) / zz
        return np.stack([x, y, z], 1)

    def depth(s, P):
        return float(np.linalg.norm(np.asarray(P, float) - s.pos))


def line3(cam, A, B):
    """clip segment to near plane, return screen pts or None"""
    near = 0.4
    a = (np.asarray(A, float) - cam.pos) @ cam.f
    b = (np.asarray(B, float) - cam.pos) @ cam.f
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if a < near and b < near:
        return None
    if a < near:
        A = A + (B - A) * ((near - a) / (b - a))
    if b < near:
        B = B + (A - B) * ((near - b) / (a - b))
    p = cam.proj(np.stack([A, B]))
    return p


def draw_line3(c, cam, A, B, paint):
    p = line3(cam, A, B)
    if p is not None:
        c.drawLine(float(p[0, 0]), float(p[0, 1]), float(p[1, 0]), float(p[1, 1]), paint)


def poly3(c, cam, pts, paint, close=False):
    S = cam.proj(pts)
    if (S[:, 2] < 0.4).any():
        return
    if S[:, 0].max() < -60 or S[:, 0].min() > W + 60 or S[:, 1].max() < -60 or S[:, 1].min() > H + 60:
        return
    pa = skia.Path()
    pa.moveTo(float(S[0, 0]), float(S[0, 1]))
    for q in S[1:]:
        pa.lineTo(float(q[0]), float(q[1]))
    if close:
        pa.close()
    c.drawPath(pa, paint)


# ---------------------------------------------------------------- planes in 3D
def frame(C, yaw=0.0, sc=1.0, hw=8.0, hh=4.5, tilt=None):
    cy, sy = math.cos(yaw), math.sin(yaw)
    R = np.array([cy, 0, -sy])
    N = np.array([sy, 0, cy])
    U = np.array([0, 1.0, 0])
    if tilt is not None:                      # lean back: top edge away from +Z viewer
        U = np.array([0, math.sin(tilt), -math.cos(tilt)])
        N = np.cross(R, U)
    return dict(C=np.array(C, float), R=R, U=U, N=N, hw=hw * sc, hh=hh * sc)


def corners(fr):
    C, R, U, hw, hh = fr['C'], fr['R'], fr['U'], fr['hw'], fr['hh']
    return np.array([C - R * hw + U * hh, C + R * hw + U * hh, C + R * hw - U * hh, C - R * hw - U * hh])


def plane_mat(cam, fr, lw, lh):
    S = cam.proj(corners(fr))
    if (S[:, 2] < 0.6).any():
        return None, S
    m = skia.Matrix()
    ok = m.setPolyToPoly([skia.Point(0, 0), skia.Point(lw, 0), skia.Point(lw, lh), skia.Point(0, lh)],
                         [skia.Point(float(p[0]), float(p[1])) for p in S])
    return (m if ok else None), S


SAMPLING = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)


def draw_img_plane(c, cam, fr, img, src=None, alpha=1.0, outline=None, oa=1.0, ow=2.0, glow=0.0, dark=0.0):
    m, S = plane_mat(cam, fr, 100, 100)
    if m is None:
        return
    if S[:, 0].max() < -60 or S[:, 0].min() > W + 60 or S[:, 1].max() < -60 or S[:, 1].min() > H + 60:
        return
    if alpha > 0.004:
        c.save()
        c.concat(m)
        p = skia.Paint(AntiAlias=True)
        p.setAlphaf(alpha)
        c.drawImageRect(img, src or skia.Rect.MakeWH(img.width(), img.height()), skia.Rect.MakeWH(100, 100), SAMPLING, p)
        if dark > 0:
            c.drawRect(skia.Rect.MakeWH(100, 100), fill(BG, dark * alpha))
        c.restore()
    if outline is not None and oa > 0.004:
        pa = skia.Path()
        pa.moveTo(float(S[0, 0]), float(S[0, 1]))
        for q in S[1:]:
            pa.lineTo(float(q[0]), float(q[1]))
        pa.close()
        if glow > 0:
            c.drawPath(pa, stroke(outline, 0.55 * oa * glow, ow * 3.5, blur=9))
        c.drawPath(pa, stroke(outline, oa, ow))


def reflect(fr):
    g = dict(fr)
    g['C'] = fr['C'] * np.array([1, -1, 1])
    g['U'] = fr['U'] * np.array([1, -1, 1])
    return g


def f2w(fr, px, py, n=0.0):
    px = np.atleast_1d(np.asarray(px, float))
    py = np.atleast_1d(np.asarray(py, float))
    n = np.broadcast_to(np.asarray(n, float), px.shape)
    u = (px / TW * 2 - 1) * fr['hw']
    v = (1 - py / TH * 2) * fr['hh']
    return fr['C'] + np.outer(u, fr['R']) + np.outer(v, fr['U']) + np.outer(n, fr['N'])


LA = [1.0]


def billboard(c, cam, P, s, fname='mono', size=22, rgb=TXT, a=1.0, align='c', dy=0.0, dx=0.0, bg=False):
    a *= LA[0]
    if a <= 0.004:
        return
    S = cam.proj(P)[0]
    if S[2] < 0.6:
        return
    x, y = float(S[0]) + dx, float(S[1]) + dy
    if bg:
        w = font(fname, size).measureText(s)
        x0 = x - (w / 2 if align == 'c' else w if align == 'r' else 0)
        c.drawRoundRect(skia.Rect.MakeLTRB(x0 - 12, y - size * 1.05, x0 + w + 12, y + size * 0.45), 6, 6, fill(BG, 0.78 * a))
    text(c, s, x, y, fname, size, rgb, a, align)


# ---------------------------------------------------------------- hologram mesh
def iris_pts(P3):
    out = []
    for loop in (L_EYE_R, L_EYE_L):
        cen = P3[loop].mean(0)
        r = np.linalg.norm(P3[loop[0]] - P3[loop[8]]) * 0.2
        ax = (P3[loop[8]] - P3[loop[0]])
        ax /= np.linalg.norm(ax)
        up = P3[loop[12]] - P3[loop[4]]
        up /= np.linalg.norm(up)
        out += [cen, cen + ax * r, cen - ax * r, cen + up * r, cen - up * r]
    return np.array(out)


def draw_holo(c, cam, Pw, mask, rgb, a_pts=1.0, a_edge=0.3, a_fill=0.0, a_cont=0.9, pr=None):
    S = cam.proj(Pw)
    if (S[:, 2] < 0.6).any():
        return
    X, Y = S[:, 0], S[:, 1]
    d = float(S[:, 2].mean())
    if a_fill > 0.004:
        wn = np.cross(Pw[FACES[:, 1]] - Pw[FACES[:, 0]], Pw[FACES[:, 2]] - Pw[FACES[:, 0]])
        wn /= (np.linalg.norm(wn, axis=1) + 1e-9)[:, None]
        tocam = cam.pos - Pw[FACES[:, 0]]
        tocam /= np.linalg.norm(tocam, axis=1)[:, None]
        facing = np.abs((wn * tocam).sum(1))
        bucket = np.clip((facing * 4).astype(int), 0, 3)
        mk = mask[FACES].all(1)
        for b in range(4):
            pa = skia.Path()
            for fi in np.nonzero((bucket == b) & mk)[0]:
                i, j, k = FACES[fi]
                pa.moveTo(float(X[i]), float(Y[i]))
                pa.lineTo(float(X[j]), float(Y[j]))
                pa.lineTo(float(X[k]), float(Y[k]))
                pa.close()
            c.drawPath(pa, fill(rgb, a_fill * (0.25 + 0.3 * b)))
    if a_edge > 0.004:
        pa = skia.Path()
        ok = mask[EDGES[:, 0]] & mask[EDGES[:, 1]]
        for i, j in EDGES[ok]:
            pa.moveTo(float(X[i]), float(Y[i]))
            pa.lineTo(float(X[j]), float(Y[j]))
        c.drawPath(pa, stroke(rgb, a_edge, 0.9, cap=False))
    if a_cont > 0.004:
        pa = skia.Path()
        for loop, closed in ((L_LIPS_O, 1), (L_LIPS_I, 1), (L_EYE_R, 1), (L_EYE_L, 1), (L_OVAL, 1), (L_BROW_R, 0), (L_BROW_L, 0)):
            pts = [i for i in loop]
            first = True
            for q, i in enumerate(pts + ([pts[0]] if closed else [])):
                if not mask[i]:
                    first = True
                    continue
                if first:
                    pa.moveTo(float(X[i]), float(Y[i]))
                    first = False
                else:
                    pa.lineTo(float(X[i]), float(Y[i]))
        c.drawPath(pa, stroke(rgb, a_cont, 1.6))
    if a_pts > 0.004:
        r = pr if pr else clamp(30.0 / d, 0.9, 2.6)
        pts = [skia.Point(float(X[i]), float(Y[i])) for i in np.nonzero(mask)[0]]
        if mask[L_EYE_R].all() and mask[L_EYE_L].all():
            ip = cam.proj(iris_pts(Pw))
            pts += [skia.Point(float(q[0]), float(q[1])) for q in ip]
        if pts:
            c.drawPoints(skia.Canvas.kPoints_PointMode, pts, stroke(rgb, a_pts, r * 2))


def mesh_world(fr, P, px, py, Vr, lift=0.03, zs=0.0, g=1.0):
    """Landmarks of face P as 3D points: flat on frame fr (zs=0) or lifted off it with real depth."""
    cx, cy, s = P['cx'], P['cy'], P['s']
    pxg = cx + g * (px - cx)
    pyg = cy + g * (py - cy)
    n = lift + zs * (Vr[:, 2] - 2.5) * s / TW * 2 * fr['hw'] * g
    return f2w(fr, pxg, pyg, n)


# ---------------------------------------------------------------- layout constants
SCREEN = frame((0, 7.5, 0))
K = 19
SAMP = [0, 6, 12, 18]
STACK_YAW = rad(-52)
ROW_YAW = rad(-18)
FC_POS = np.array([58.0, 7.5, 0.0])
FC = frame(FC_POS)
CON = frame((58.0, 2.5, 8.6), hw=13.0, hh=2.75, tilt=rad(50))
BOXES = []
_x = 76.0
for w_, h_, g_ in ((1.0, 7.0, 8), (1.4, 5.6, 7), (1.8, 4.4, 6), (2.2, 3.4, 5), (2.6, 2.6, 4), (3.0, 1.9, 3), (3.4, 1.4, 2)):
    BOXES.append((_x + w_ / 2, w_, h_, g_))
    _x += w_ + 1.0
NET_END = _x - 1.0
PANEL = frame((107.0, 7.5, 0.0), yaw=rad(-20), hw=6.5, hh=4.0)
FA = SRC.faces[0]                                    # face 0 is followed; any other face stays on the frame


def frame_ms(fi):
    """Time of clip frame fi in ms, from the clip's own frame rate."""
    return round(fi / SRC.src_fps * 1000)


MS0 = frame_ms(SRC.stack_first)                      # time of the first stack frame, ms
CMS = frame_ms(SRC.chosen)                           # time of the chosen frame, ms
SAMPLE_MS = 200                                      # fps=5


def fmt_signed(x):
    """Two decimals with a sign, and never "-0.00"."""
    return '%+.2f' % (round(x, 2) + 0.0)


def fmt_ms(ms):
    return '{:,}'.format(int(ms)).replace(',', ' ')


def bbox(px, py, m=0.14):
    x0, x1, y0, y1 = px.min(), px.max(), py.min(), py.max()
    w, h = x1 - x0, y1 - y0
    return x0 - m * w, y0 - m * h, x1 + m * w, y1 + m * h


FBOX = [bbox(f['px'], f['py']) for f in SRC.faces]
BOX_A = FBOX[0]
_cs = 1.12 * max(BOX_A[2] - BOX_A[0], BOX_A[3] - BOX_A[1])
_ccx, _ccy = (BOX_A[0] + BOX_A[2]) / 2, (BOX_A[1] + BOX_A[3]) / 2
CROP = (_ccx - _cs / 2, _ccy - _cs / 2, _ccx + _cs / 2, _ccy + _cs / 2)


# ---------------------------------------------------------------- pixel zoom insert
SRC_W, SRC_H = SRC.hires_size
ZOOM = [None]
N_INS = 464                 # last scene frame before the insert
T_F = N_INS / FPS
ZLEN = 8.4                  # multiple of the rail-dash period (1.2 s)
N_ZOOM = int(round(ZLEN * FPS))
CH = ((255, 107, 107), (99, 220, 140), (110, 160, 255))


SELX, SELY = SRC.zoom_pixel


def s2w(sx, sy):
    return np.array([FC_POS[0] - 8 + sx / SRC_W * 16, FC_POS[1] + 4.5 - sy / SRC_H * 9, 0.0])


def zoom_cam(u):
    base = Cam(T_F)
    E = s2w(SELX + 0.5, SELY + 0.5)
    w = ez5(seg(u, 0.2, 3.9)) * (1 - ez5(seg(u, 6.7, 8.3)))
    k = ez(min(1.0, w * 2.5))
    tgt = lerp(base.tgt, E, k)
    dv = lerp((base.pos - base.tgt) / base.dist, np.array([0, 0, 1.0]), k)
    dv /= np.linalg.norm(dv)
    d = math.exp(lerp(math.log(base.dist), math.log(0.105), w))
    return Cam(pos=tgt + dv * d, tgt=tgt)


def draw_zoom_frame(c, cam, u):
    img, arr = SRC.hires()
    x0w, y1w = FC_POS[0] - 8, FC_POS[1] + 4.5
    hits = []
    for sxp, syp in ((0, 0), (W, 0), (W, H), (0, H)):
        dv = cam.f * cam.F + cam.r * (sxp - W / 2) - cam.u * (syp - H / 2)
        if dv[2] >= -1e-6:
            hits = None
            break
        hits.append(cam.pos + dv * (-cam.pos[2] / dv[2]))
    if hits is None:
        sx0, sy0, sx1, sy1 = 0.0, 0.0, float(SRC_W), float(SRC_H)
    else:
        hx = [(h[0] - x0w) / 16 * SRC_W for h in hits]
        hy = [(y1w - h[1]) / 9 * SRC_H for h in hits]
        sx0, sx1 = max(0.0, min(hx) - 2), min(float(SRC_W), max(hx) + 2)
        sy0, sy1 = max(0.0, min(hy) - 2), min(float(SRC_H), max(hy) + 2)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    S = cam.proj(np.array([s2w(sx0, sy0), s2w(sx1, sy0), s2w(sx1, sy1), s2w(sx0, sy1)]))
    m = skia.Matrix()
    if not m.setPolyToPoly([skia.Point(sx0, sy0), skia.Point(sx1, sy0), skia.Point(sx1, sy1), skia.Point(sx0, sy1)],
                           [skia.Point(float(p[0]), float(p[1])) for p in S]):
        return
    cs = cam.F * (16 / SRC_W) / max(float(cam.pos[2]), 1e-3)      # screen px per source pixel
    r = skia.Rect.MakeLTRB(sx0, sy0, sx1, sy1)
    c.save()
    c.concat(m)
    c.drawImageRect(img, r, r, SAMPLING, skia.Paint(AntiAlias=True))
    an = seg(cs, 3.0, 8.0)
    if an > 0:
        p = skia.Paint()
        p.setAlphaf(an)
        c.drawImageRect(img, r, r, skia.SamplingOptions(skia.FilterMode.kNearest), p)
    ga = seg(cs, 16, 44)
    if ga > 0:
        pa = skia.Path()
        for x in range(int(math.ceil(sx0)), int(sx1) + 1):
            pa.moveTo(x, sy0)
            pa.lineTo(x, sy1)
        for y in range(int(math.ceil(sy0)), int(sy1) + 1):
            pa.moveTo(sx0, y)
            pa.lineTo(sx1, y)
        c.drawPath(pa, stroke((4, 6, 10), 0.6 * ga, 1.8 / cs, cap=False))
    c.restore()
    # frame outline while it is still an object in the room
    oa = 1 - seg(cs, 1.5, 3.0)
    if oa > 0:
        poly3(c, cam, corners(FC), stroke(TXT, 0.75 * oa, 2.0), close=True)
    # channel values inside each pixel
    va = seg(cs, 84, 110)
    if va > 0:
        fs = cs * 0.15
        for iy in range(max(0, int(sy0)), min(SRC_H, int(sy1) + 1)):
            for ix in range(max(0, int(sx0)), min(SRC_W, int(sx1) + 1)):
                q = cam.proj(s2w(ix + 0.5, iy + 0.5))[0]
                if q[0] < -cs or q[0] > W + cs or q[1] < -cs or q[1] > H + cs:
                    continue
                rgb = arr[iy, ix, :3]
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                tc = (16, 20, 28) if lum > 135 else (236, 240, 246)
                for li, (ch, v) in enumerate(zip('RGB', rgb)):
                    yy = float(q[1]) + (li - 1) * fs * 1.22 + fs * 0.36
                    text(c, ch, float(q[0]) - fs * 1.55, yy, 'mono', fs, tc, 0.55 * va)
                    text(c, '%3d' % v, float(q[0]) + fs * 1.6, yy, 'monob', fs, tc, 0.92 * va, 'r')
    # one pixel, three numbers
    sa = seg(u, 4.1, 4.5) * (1 - seg(u, 6.4, 6.8))
    if sa > 0 and cs > 60:
        q = cam.proj(s2w(SELX + 0.5, SELY + 0.5))[0]
        cx, cy = float(q[0]), float(q[1])
        h = cs / 2
        rr = skia.Rect.MakeLTRB(cx - h, cy - h, cx + h, cy + h)
        c.drawRect(rr, stroke((255, 255, 255), 0.6 * sa, 10, blur=8))
        c.drawRect(rr, stroke((255, 255, 255), sa, 4))
        pa_ = seg(u, 4.4, 4.9) * (1 - seg(u, 6.4, 6.8))
        if pa_ > 0:
            rgb = [int(v) for v in arr[SELY, SELX, :3]]
            X0, Y0, PW, PH = 1150.0, 300.0, 640.0, 430.0
            Y0 += (1 - ez(seg(u, 4.4, 5.0))) * 16
            c.drawLine(cx + h, cy, X0, cy, stroke((255, 255, 255), 0.8 * pa_, 2))
            c.drawRoundRect(skia.Rect.MakeXYWH(X0, Y0, PW, PH), 16, 16, fill((12, 15, 22), pa_))
            c.drawRoundRect(skia.Rect.MakeXYWH(X0, Y0, PW, PH), 16, 16, stroke((255, 255, 255), 0.22 * pa_, 1.5))
            text(c, 'One pixel', X0 + 40, Y0 + 66, 'disp', 40, TXT, pa_)
            text(c, 'x %d   y %d' % (SELX, SELY), X0 + 40, Y0 + 100, 'mono', 22, DIM, pa_)
            c.drawRoundRect(skia.Rect.MakeXYWH(X0 + PW - 118, Y0 + 34, 78, 78), 8, 8, fill(rgb, pa_))
            c.drawRoundRect(skia.Rect.MakeXYWH(X0 + PW - 118, Y0 + 34, 78, 78), 8, 8, stroke((255, 255, 255), 0.5 * pa_, 1.5))
            for i, (ch, v) in enumerate(zip(('Red', 'Green', 'Blue'), rgb)):
                y = Y0 + 178 + i * 74
                pb = ez(seg(u, 4.8 + 0.18 * i, 5.5 + 0.18 * i))
                text(c, ch, X0 + 40, y + 12, 'sb', 30, CH[i], pa_)
                c.drawRoundRect(skia.Rect.MakeXYWH(X0 + 150, y - 12, 340, 26), 6, 6, fill((255, 255, 255), 0.08 * pa_))
                c.drawRoundRect(skia.Rect.MakeXYWH(X0 + 150, y - 12, max(6, 340 * v / 255 * pb), 26), 6, 6, fill(CH[i], pa_))
                text(c, '%d' % round(v * pb), X0 + PW - 40, y + 13, 'monob', 34, TXT, pa_, 'r')
            text(c, '0', X0 + 150, Y0 + PH - 38, 'mono', 20, DIM, pa_)
            text(c, '255', X0 + 490, Y0 + PH - 38, 'mono', 20, DIM, pa_, 'r')


def draw_zoom_hud(c, u):
    a = seg(u, 0.2, 0.7) * (1 - seg(u, 7.9, 8.3))
    if a <= 0:
        return
    text(c, '02', 96, 928, 'mono', 24, FRAMEC, a)
    text(c, 'A frame is a grid of pixels', 96, 984, 'disp', 54, TXT, a)
    subs = [(0.3, 3.9, 'ffmpeg decodes each sampled frame to %d × %d pixels' % (SRC_W, SRC_H)),
            (4.0, 5.6, 'Each pixel is three numbers: red, green and blue, from 0 to 255'),
            (5.7, 8.3, '%d × %d × 3 ≈ %.1f million numbers per frame. That grid is all the models see.'
             % (SRC_W, SRC_H, SRC_W * SRC_H * 3 / 1e6))]
    for ta, tb, sline in subs:
        text(c, sline, 96, 1030, 'reg', 26, DIM, a * seg(u, ta, ta + 0.35) * (1 - seg(u, tb - 0.3, tb)))


# ---------------------------------------------------------------- floor
def draw_floor(c, cam, t):
    t = t + (ZOOM[0] or 0.0)
    d0 = cam.dist * 0.55
    segs = []
    for z in range(-44, 48, 4):
        xs = np.arange(-28, 136, 8)
        for x in xs:
            segs.append(((x, 0, z), (x + 8, 0, z)))
    for x in range(-28, 137, 4):
        zs = np.arange(-44, 44, 8)
        for z in zs:
            segs.append(((x, 0, z), (x, 0, z + 8)))
    A = np.array([s[0] for s in segs], float)
    B = np.array([s[1] for s in segs], float)
    za = (A - cam.pos) @ cam.f
    zb = (B - cam.pos) @ cam.f
    ok = (za > 1.0) & (zb > 1.0)
    SA, SB = cam.proj(A), cam.proj(B)
    mid = (A + B) / 2
    dist = np.linalg.norm(mid - cam.pos, axis=1)
    al = np.exp(-np.clip(dist - d0, 0, None) / (18 + cam.dist * 0.9))
    lv = np.clip((al * 6).astype(int), 0, 5)
    for b in range(6):
        pa = skia.Path()
        for i in np.nonzero(ok & (lv == b))[0]:
            pa.moveTo(float(SA[i, 0]), float(SA[i, 1]))
            pa.lineTo(float(SB[i, 0]), float(SB[i, 1]))
        c.drawPath(pa, stroke((120, 150, 200), 0.022 + 0.022 * b, 1.0, cap=False))
    # pipeline rail with flowing dashes
    draw_line3(c, cam, (-8, 0.01, 0), (114, 0.01, 0), stroke((150, 180, 230), 0.22, 1.6))
    ph = (t * 5.0) % 6.0
    x = -8 + ph
    pa = skia.Path()
    while x < 113:
        p = line3(cam, (x, 0.01, 0), (x + 1.3, 0.01, 0))
        if p is not None:
            pa.moveTo(float(p[0, 0]), float(p[0, 1]))
            pa.lineTo(float(p[1, 0]), float(p[1, 1]))
        x += 6.0
    c.drawPath(pa, stroke((190, 215, 255), 0.55, 2.2))


def stand(c, cam, fr, a=0.25):
    b = fr['C'] - fr['U'] * fr['hh']
    draw_line3(c, cam, b, (b[0], 0, b[2]), stroke((150, 180, 230), a, 1.4))


# ---------------------------------------------------------------- scenes
def stack_pose(k, t):
    """returns (frame, alpha, sampled, hl) for stack frame k or None"""
    t0 = 6.0 + 0.075 * k
    if t < t0:
        return None
    p = ez5(seg(t, t0, t0 + 1.5))
    slot = np.array([13 + 0.9 * k, 5.5, 0.0])
    C = lerp(np.array([0, 7.5, 0.06]), slot, p) + np.array([0, 0, 3.0 * math.sin(math.pi * p)])
    yaw = lerp(0, STACK_YAW, p)
    sc = lerp(1.0, 0.5, p)
    alpha = seg(t, t0, t0 + 0.12)
    sampled = k in SAMP
    ph = ez(seg(t, 9.6, 10.2))
    pg = ez(seg(t, 10.0, 11.0))
    ps = ez5(seg(t, 10.6, 12.2))
    if sampled:
        j = SAMP.index(k)
        C = C + np.array([lerp(0, 13 + 9.5 * j - slot[0], ps), 0.5 * ps, 0])
        yaw = lerp(yaw, ROW_YAW, ps)
    else:
        alpha *= lerp(1, 0.0, pg)
        C = C + np.array([0, -1.2 * pg, 0])
    return frame(C, yaw, sc), alpha, sampled, ph


def chosen_pose(t):
    pf = ez5(seg(t, 13.0, 15.4))
    start = np.array([13 + 9.5 * 2, 6.0, 0.0])
    C = lerp(start, FC_POS, pf) + np.array([0, 0, 7.0 * math.sin(math.pi * pf)])
    return frame(C, lerp(ROW_YAW, 0, pf), lerp(0.5, 1.0, pf)), pf


def build(cam, t, items, refl):
    def add(P, fn):
        items.append((cam.depth(P), fn))

    # ---------------- 01 source screen
    vt = SRC.stack_first / SRC.src_fps - 6.0 + min(t, 6.0)      # the clip plays for 6 s, then holds
    tex_src = SRC.frame(int(round(vt * SRC.src_fps)))
    add(SCREEN['C'], lambda c: (stand(c, cam, SCREEN), draw_img_plane(c, cam, SCREEN, tex_src, outline=FRAMEC, oa=0.5, ow=1.6)))
    if not getattr(SRC, 'has_timecode', True):         # a real clip carries no timecode of its own: show the clock beside it
        ms = int(round(vt * 1000))
        tc = '%02d:%02d:%02d.%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)
        corner = SCREEN['C'] + SCREEN['R'] * SCREEN['hw'] + SCREEN['U'] * (SCREEN['hh'] + 0.45)
        add(SCREEN['C'] + SCREEN['N'] * 0.5, lambda c: billboard(c, cam, corner, tc, 'mono', 24, TXT,
                                                                 seg(t, 0.4, 1.2) * (1 - seg(t, 12.6, 13.2)), align='r', bg=True))
    refl.append((SCREEN, tex_src, 0.07))

    # ---------------- 02 stack + samples
    if t >= 6.0:
        for k in range(K):
            if k == 12 and t >= 13.0:
                continue
            sp = stack_pose(k, t)
            if sp is None:
                continue
            fr, alpha, sampled, ph = sp
            tex = SRC.frame(SRC.stack_first + k)
            dim = 0.0
            if sampled and t > 12.6:
                dim = 0.35 * ez(seg(t, 12.6, 13.4)) + 0.3 * ez(seg(t, 15.0, 16.0))
            if sampled:
                def fn(c, fr=fr, tex=tex, alpha=alpha, ph=ph, dim=dim, k=k):
                    if t > 11.0:
                        stand(c, cam, fr, 0.2 * seg(t, 11.0, 12.0))
                    draw_img_plane(c, cam, fr, tex, alpha=alpha, outline=FRAMEC, oa=0.35 + 0.65 * ph, ow=1.4 + 1.4 * ph,
                                   glow=ph * (1 - dim * 2), dark=dim)
                    pl = seg(t, 11.5, 12.2)
                    if pl > 0:
                        j = SAMP.index(k)
                        b = fr['C'] - fr['U'] * (fr['hh'] + 0.55)
                        billboard(c, cam, b, fmt_ms(frame_ms(SRC.stack_first + SAMP[j])) + ' ms', 'mono', 22,
                                  FRAMEC if j != 2 else TXT, pl * (1 - dim), dy=6)
                add(fr['C'], fn)
            else:
                add(fr['C'], lambda c, fr=fr, tex=tex, alpha=alpha: draw_img_plane(
                    c, cam, fr, tex, alpha=alpha, outline=FRAMEC, oa=max(0.10, 0.30 * min(1, alpha * 3)), ow=1.0))
        a1 = seg(t, 8.9, 9.4) * (1 - seg(t, 10.2, 10.7))
        add((21, 9.2, 0), lambda c: billboard(c, cam, (21, 8.9, 0), ('%.2f' % SRC.src_fps).rstrip('0').rstrip('.') + ' frames per second', 'mono', 24, TXT, a1, bg=True))
        a2 = seg(t, 12.0, 12.6)
        add((26.5, 9.9, 0), lambda c: billboard(c, cam, (26.5, 9.6, 0), 'fps=5  ·  one frame every 200 ms', 'mono', 24, TXT, a2, bg=True))
        if t >= 13.0:   # empty slot left behind by the chosen frame
            slot = frame((32, 6.0, 0), ROW_YAW, 0.5)
            add(slot['C'], lambda c: (poly3(c, cam, corners(slot), stroke(FRAMEC, 0.5, 1.4), close=True),
                                      billboard(c, cam, slot['C'] - slot['U'] * (slot['hh'] + 0.55), fmt_ms(CMS) + ' ms', 'mono', 22, TXT, 0.65, dy=6)))

    # ---------------- 03 chosen frame, faces, landmarks
    if t >= 13.0:
        fr, pf = chosen_pose(t)
        texc = SRC.frame(SRC.chosen)
        p_lm = seg(t, 17.6, 19.6)
        p_lift = ez5(seg(t, 20.0, 22.5)) * (1 - 0.82 * ez5(seg(t, 33.0, 34.0)))
        p_id = ez(seg(t, 29.4, 30.2))
        dimf = 0.42 * ez(seg(t, 20.0, 22.0)) * (1 - 0.6 * ez(seg(t, 33.0, 34.0)))

        def fn_frame(c):
            stand(c, cam, fr, 0.3)
            if ZOOM[0] is not None:
                draw_zoom_frame(c, cam, ZOOM[0])
                return
            draw_img_plane(c, cam, fr, texc, outline=TXT, oa=0.75, ow=2.0, glow=1 - seg(t, 15.4, 16.4), dark=dimf)
            # scan sweep
            ps = seg(t, 16.0, 17.4)
            if 0 < ps < 1:
                m, S = plane_mat(cam, fr, TW, TH)
                if m is not None:
                    c.save()
                    c.concat(m)
                    c.clipRect(skia.Rect.MakeWH(TW, TH))
                    y = lerp(-20, TH + 150, ps)
                    c.drawRect(skia.Rect.MakeLTRB(0, y - 150, TW, y), skia.Paint(Shader=skia.GradientShader.MakeLinear(
                        points=[(0, y - 150), (0, y)], colors=[col(MINT, 0), col(MINT, 0.32)])))
                    c.drawRect(skia.Rect.MakeLTRB(0, y - 3, TW, y + 3), fill(MINT, 0.95))
                    c.restore()
        add(fr['C'] - fr['N'] * 0.2, fn_frame)
        if t > 15.0:
            refl.append((fr, texc, 0.07 * seg(t, 15.0, 15.6)))

        if t >= 16.4:
            for bi, (bx, P) in enumerate(zip(FBOX, SRC.faces)):
                tb = 16.75 + 0.2 * bi
                pb = ez(seg(t, tb, tb + 0.35))
                if pb <= 0:
                    continue
                colr = tuple(lerp(np.array(MINT, float), np.array(AMBER, float), p_id))
                fade = 1.0
                if bi == 0:
                    fade = 1 - 0.75 * ez(seg(t, 20.0, 21.0))

                def fn_box(c, bx=bx, pb=pb, colr=colr, bi=bi, fade=fade):
                    x0, y0, x1, y1 = bx
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                    k_ = lerp(1.25, 1.0, pb)
                    x0, x1 = mx + (x0 - mx) * k_, mx + (x1 - mx) * k_
                    y0, y1 = my + (y0 - my) * k_, my + (y1 - my) * k_
                    P4 = f2w(fr, [x0, x1, x1, x0], [y0, y0, y1, y1], 0.04)
                    poly3(c, cam, P4, stroke(colr, 0.45 * pb * fade, 1.3), close=True)
                    L = 0.22
                    for q in range(4):
                        a_, b_, d_ = P4[q], P4[(q + 1) % 4], P4[(q - 1) % 4]
                        poly3(c, cam, np.array([a_ + (d_ - a_) * L, a_, a_ + (b_ - a_) * L]), stroke(colr, pb * fade, 3.0))
                add(fr['C'] + fr['N'] * 0.1, fn_box)

            # labels over faces
            def fn_lab(c):
                for bi, (bx, P) in enumerate(zip(FBOX, SRC.faces)):
                    tb = 16.95 + 0.2 * bi
                    a = seg(t, tb, tb + 0.3) * (1 - seg(t, 33.3, 33.9))
                    if a <= 0:
                        continue
                    top = f2w(fr, (bx[0] + bx[2]) / 2, bx[1], 0.05)[0]
                    if bi == 0:
                        g = 1 + 0.55 * p_lift
                        top = f2w(fr, P['cx'], P['cy'] - g * (P['cy'] - bx[1]), 0.05 + 3.2 * p_lift)[0]
                    tid = 29.6 + 1.2 * bi
                    a_id = seg(t, tid, tid + 0.5)
                    a_role = seg(t, tid + 0.9, tid + 1.4)
                    s0 = 'face %d' % bi + ('   %.2f' % P['score'] if P.get('score') is not None else '')
                    if a_id < 1:
                        billboard(c, cam, top, s0, 'mono', 22, MINT, a * (1 - a_id), dy=-14, bg=True)
                    if a_id > 0:
                        role = P['role']
                        s1 = 'face %d  =  %s' % (bi, P['speaker'])
                        if a_role > 0.5:
                            s1 += '  ·  ' + role
                        billboard(c, cam, top, s1, 'monob' if bi == 0 else 'mono', 22, AMBER, a_id * (1.0 if bi == 0 else 0.8), dy=-14, bg=True)
            add(fr['C'] + fr['N'] * 4.5, fn_lab)

            # landmark overlays
            if p_lm > 0:
                maskB = DNOSE < p_lm * 13.5
                for FO in SRC.faces[1:]:
                    PwB = mesh_world(fr, FO, FO['px'], FO['py'], FO['V'])
                    add(fr['C'] + fr['N'] * 0.15, lambda c, PwB=PwB: draw_holo(c, cam, PwB, maskB, MINT, a_pts=0.85, a_edge=0.22, a_cont=0.7))
                ex = p_lift * rad(13) * math.sin((t - 20.0) * 0.8)
                pxa, pya, Vra = SRC.face_points(0, ex) if p_lift > 0 else (FA['px'], FA['py'], FA['V'])
                PwA = mesh_world(fr, FA, pxa, pya, Vra, lift=0.03 + 3.2 * p_lift, zs=1.15 * p_lift, g=1 + 0.55 * p_lift)
                maskA = DNOSE < p_lm * 13.5
                cen = PwA.mean(0)

                def fn_meshA(c):
                    draw_holo(c, cam, PwA, maskA, MINT, a_pts=0.95, a_edge=0.24 + 0.14 * p_lift, a_fill=0.16 * p_lift, a_cont=0.9)
                    # counter while growing
                    if 0 < p_lm and t < 20.4:
                        n = int(round(478 * min(1, maskA.mean() * 1.0))) if p_lm < 1 else 478
                        a = (1 - seg(t, 19.9, 20.4))
                        pt = f2w(fr, BOX_A[2] + 20, (BOX_A[1] + BOX_A[3]) / 2, 0.05)[0]
                        billboard(c, cam, pt, '%3d landmarks' % n, 'mono', 22, MINT, a, align='l', dy=8, bg=True)
                    # callouts once lifted
                    ac = seg(t, 22.3, 23.0) * (1 - seg(t, 24.8, 25.4))
                    if ac > 0:
                        S = cam.proj(PwA)
                        rows = [(10, 'head pose', '4 × 4 transformation matrix'), (4, '478 landmarks', 'x, y, z per point'),
                                (61, '52 blendshape scores', 'jawOpen, mouthSmile, browInnerUp …')]
                        xr = float(S[:, 0].min()) - 90
                        ys = float(S[:, 1].mean())
                        for q, (li, a1_, b1_) in enumerate(rows):
                            aq = ac * seg(t, 22.3 + 0.35 * q, 22.8 + 0.35 * q)
                            if aq <= 0:
                                continue
                            yy = ys - 130 + q * 118
                            sx, sy = float(S[li, 0]), float(S[li, 1])
                            pa = skia.Path()
                            pa.moveTo(sx, sy)
                            pa.lineTo(xr + 40, yy - 8)
                            pa.lineTo(xr + 12, yy - 8)
                            c.drawPath(pa, stroke(MINT, 0.6 * aq, 1.3))
                            c.drawCircle(sx, sy, 4.5, fill(TXT, aq))
                            text(c, a1_, xr, yy, 'sb', 30, TXT, aq, 'r')
                            text(c, b1_, xr, yy + 34, 'mono', 20, DIM, aq, 'r')
                add(cen + fr['N'] * 1.5, fn_meshA)

                # link to console (04)
                pl = ez(seg(t, 28.2, 29.2))
                if pl > 0:
                    chin = PwA[152]
                    tgt = con_pt(tx(CMS), 345 + 30 - 62 * SRC.mouth[0][3] - 10)

                    def fn_link(c):
                        mid = np.array([tgt[0], chin[1] - 1.2, tgt[2]])
                        pts = np.array([chin, lerp(chin, mid, min(1, pl * 2)), lerp(mid, tgt, clamp(pl * 2 - 1))])
                        poly3(c, cam, pts, stroke(AMBER, 0.5, 5, blur=5))
                        poly3(c, cam, pts, stroke(AMBER, 0.95, 2.0))
                    add(tgt + np.array([0, 2, 4.0]), fn_link)

    # ---------------- 04 speaker console
    if t >= 25.2:
        pc = ez5(seg(t, 25.2, 26.6))
        con = dict(CON)
        con['C'] = CON['C'] + np.array([0, -3.2 * (1 - pc), 0])
        add(con['C'] + np.array([0, 0, 3.0]), lambda c: draw_console(c, cam, con, t, pc))

    # ---------------- 05 crop tile, network, panel
    if t >= 33.2:
        pcz = ez(seg(t, 33.2, 33.8))
        fr = FC
        x0, y0, x1, y1 = CROP
        P4 = f2w(fr, [x0, x1, x1, x0], [y0, y0, y1, y1], 0.06)
        add(fr['C'] + fr['N'] * 0.3, lambda c: poly3(c, cam, P4, stroke(VIOLET, pcz, 2.4), close=True))
        a_cl = pcz * (1 - seg(t, 36.0, 36.6))
        add(fr['C'] + fr['N'] * 5.0, lambda c: billboard(c, cam, f2w(fr, x0, y1, 0.06)[0], 'aligned face crop', 'mono', 22, VIOLET,
                                                        a_cl * (1 - seg(t, 34.6, 35.2)), align='l', dy=34, bg=True))
        if t >= 33.8:
            pfly = ez5(seg(t, 33.8, 36.3))
            pin = ez(seg(t, 36.3, 36.9))
            c0 = f2w(fr, (x0 + x1) / 2, (y0 + y1) / 2, 0.08)[0]
            h0 = (x1 - x0) / TW * 16 / 2
            C = lerp(c0, np.array([75.2, 7.5, 0.0]), pfly) + np.array([0, 0, 5.0 * math.sin(math.pi * pfly)])
            C = C + np.array([0.9 * pin, 0, 0])
            hh_ = lerp(h0, 2.9, pfly)
            tile = frame(C, lerp(0, rad(-90), pfly), 1.0, hw=hh_, hh=hh_)
            texc = SRC.frame(SRC.chosen)
            add(C, lambda c: draw_img_plane(c, cam, tile, texc, src=skia.Rect.MakeLTRB(x0, y0, x1, y1), alpha=1 - pin,
                                             outline=VIOLET, oa=1 - pin, ow=2.4, glow=0.8))
    if t >= 34.3:
        for i, (bxc, bw, bh, gn) in enumerate(BOXES):
            pa_ = ez(seg(t, 34.4 + 0.15 * i, 35.2 + 0.15 * i))
            if pa_ <= 0:
                continue
            tact = 36.5 + 0.42 * i
            act = math.exp(-((t - tact - 0.15) / 0.28) ** 2) if t > tact - 0.6 else 0.0
            done = seg(t, tact, tact + 0.3)
            add((bxc, 7.5, 0), lambda c, i=i, bxc=bxc, bw=bw, bh=bh, gn=gn, pa_=pa_, act=act, done=done:
                draw_box(c, cam, bxc, bw, bh * lerp(0.6, 1, pa_), gn, pa_, act, done))
            if i < len(BOXES) - 1:
                nx = BOXES[i + 1][0] - BOXES[i + 1][1] / 2
                add((bxc + bw, 7.5, 0), lambda c, bxc=bxc, bw=bw, nx=nx, pa_=pa_, act=act, done=done: (
                    draw_line3(c, cam, (bxc + bw / 2, 7.5, 0), (nx, 7.5, 0), stroke(VIOLET, (0.25 + 0.4 * done) * pa_, 1.6)),
                    draw_line3(c, cam, (bxc + bw / 2, 7.5, 0), (nx, 7.5, 0), stroke(TXT, act, 4, blur=4)) if act > 0.02 else None))
        an = seg(t, 35.4, 36.0)
        add((86, 13, 0), lambda c: (billboard(c, cam, (86, 12.7, 0), 'EmotiEffLib', 'sb', 34, VIOLET, an, bg=True),
                                    billboard(c, cam, (86, 12.7, 0), 'EfficientNet backbone  ·  trained on AffectNet', 'mono', 20, DIM, an, dy=34, bg=True)))
    if t >= 38.6:
        pp = ez5(seg(t, 38.6, 39.6))
        lx = PANEL['C'] - PANEL['R'] * PANEL['hw']
        add((101, 7.5, 0), lambda c: draw_line3(c, cam, (NET_END, 7.5, 0), lerp(np.array([NET_END, 7.5, 0]), lx, pp),
                                                 stroke(VIOLET, 0.7, 1.8)))
        add(PANEL['C'], lambda c: (stand(c, cam, PANEL, 0.25 * pp), draw_panel(c, cam, t, pp)))


def con_pt(lx, ly, con=None):
    con = con or CON
    u = (lx / 2600 * 2 - 1) * con['hw']
    v = (1 - ly / 550 * 2) * con['hh']
    return con['C'] + con['R'] * u + con['U'] * v + con['N'] * 0.03


T0MS, PXMS, LX0 = CMS - 646.0, 1.3, 460.0        # ms at the lane's left edge, px per ms, lane x


def tx(ms):
    return LX0 + (ms - T0MS) * PXMS


def draw_console(c, cam, con, t, pc):
    m, S = plane_mat(cam, con, 2600, 550)
    if m is None:
        return
    c.save()
    c.concat(m)
    c.drawRoundRect(skia.Rect.MakeWH(2600, 550), 18, 18, fill((14, 18, 27), 0.90 * pc))
    c.drawRoundRect(skia.Rect.MakeWH(2600, 550), 18, 18, stroke(AMBER, 0.55 * pc, 3))
    text(c, 'LAYER 0 · SPEAKERS', 40, 70, 'mono', 28, DIM, pc)
    c.clipRect(skia.Rect.MakeLTRB(0, 0, 2600, 550))
    # ruler
    for ms in range(CMS - 600, CMS + 1000, SAMPLE_MS):
        x = tx(ms)
        c.drawLine(x, 84, x, 500, stroke((255, 255, 255), 0.07 * pc, 2, cap=False))
        text(c, fmt_ms(ms), x, 68, 'mono', 30, DIM, pc, 'c')
    pl = ez(seg(t, 26.4, 27.6))
    rows = [(name, 150 + 82 * q, [(CMS + a_, CMS + b_) for a_, b_ in turns])
            for q, (name, turns) in enumerate(SRC.speaker_turns)]
    hi = ez(seg(t, 29.2, 29.9))
    for name, y, turns in rows:
        act = hi if name == FA['speaker'] else 0
        text(c, name, 40, y + 13, 'monob', 38, tuple(lerp(np.array(TXT, float), np.array(AMBER, float), act)), pc)
        c.drawRoundRect(skia.Rect.MakeLTRB(LX0, y - 26, 2540, y + 26), 8, 8, fill((255, 255, 255), 0.035 * pc))
        for a_, b_ in turns:
            xa, xb = tx(a_), tx(b_)
            xb = xa + (xb - xa) * pl
            if xb - xa > 2:
                if act > 0:
                    c.drawRoundRect(skia.Rect.MakeLTRB(xa, y - 26, xb, y + 26), 8, 8, fill(AMBER, 0.5 * act, blur=14))
                c.drawRoundRect(skia.Rect.MakeLTRB(xa, y - 26, xb, y + 26), 8, 8,
                                fill(AMBER, (0.38 + 0.5 * act) * pc if name == FA['speaker'] else 0.30 * pc))
    # mouth signals from landmarks
    ps = seg(t, 27.4, 28.6)
    sig = [('face %d · mouth' % q, 345 + 95 * q, SRC.mouth[q], MINT, 1.0 if q == 0 else 0.6) for q in range(len(SRC.faces))]
    for name, y, vals, rgb, aa in sig:
        act = hi if name.startswith('face 0') else 0
        crgb = tuple(lerp(np.array(rgb, float), np.array(AMBER, float), act))
        text(c, name, 40, y + 13, 'mono', 36, tuple(lerp(np.array(TXT, float), np.array(AMBER, float), act)), pc * (0.6 + 0.4 * aa))
        c.drawLine(LX0, y + 30, 2540, y + 30, stroke((255, 255, 255), 0.10 * pc, 2, cap=False))
        if ps > 0:
            pa = skia.Path()
            n = len(vals)
            upto = ps * (n - 1)
            for q in range(n):
                if q > upto + 1e-6:
                    break
                x, yy = tx(CMS - 600 + SAMPLE_MS * q), y + 30 - 62 * vals[q]
                (pa.moveTo if q == 0 else pa.lineTo)(x, yy)
            q0 = int(upto)
            if q0 < n - 1:
                f = upto - q0
                pa.lineTo(lerp(tx(CMS - 600 + SAMPLE_MS * q0), tx(CMS - 600 + SAMPLE_MS * (q0 + 1)), f),
                          y + 30 - 62 * lerp(vals[q0], vals[q0 + 1], f))
            c.drawPath(pa, stroke(crgb, aa * pc, 4))
            for q in range(n):
                if q <= upto:
                    c.drawCircle(tx(CMS - 600 + SAMPLE_MS * q), y + 30 - 62 * vals[q], 7, fill(crgb, aa * pc))
    # playhead
    x = tx(CMS)
    c.drawLine(x, 84, x, 510, stroke(TXT, 0.9 * pc, 3, cap=False))
    c.drawRoundRect(skia.Rect.MakeLTRB(x - 78, 500, x + 78, 540), 8, 8, fill(TXT, pc))
    text(c, fmt_ms(CMS) + ' ms', x, 530, 'monob', 24, BG, pc, 'c')
    c.restore()


def draw_box(c, cam, xc, bw, bh, gn, a, act, done):
    hx, hy = bw / 2, bh / 2
    cen = np.array([xc, 7.5, 0.0])
    faces = [((-1, 0, 0), (0, 0, 1), (0, 1, 0), hy, hy, hx), ((1, 0, 0), (0, 0, -1), (0, 1, 0), hy, hy, hx),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0), hx, hy, hy), ((0, 0, -1), (-1, 0, 0), (0, 1, 0), hx, hy, hy),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1), hx, hy, hy), ((0, -1, 0), (1, 0, 0), (0, 0, 1), hx, hy, hy)]
    order = []
    for n, r, u, hr, hu, hn in faces:
        n, r, u = np.array(n, float), np.array(r, float), np.array(u, float)
        fc = cen + n * hn
        vis = float(n @ (cam.pos - fc)) > 0
        order.append((cam.depth(fc), vis, n, r, u, hr, hu, fc))
    for d, vis, n, r, u, hr, hu, fc in sorted(order, key=lambda o: -o[0]):
        P4 = np.array([fc - r * hr + u * hu, fc + r * hr + u * hu, fc + r * hr - u * hu, fc - r * hr - u * hu])
        base = 0.10 if vis else 0.04
        shade = 1.0 if abs(n[0]) > 0.5 else 0.6 if abs(n[2]) > 0.5 else 0.8
        poly3(c, cam, P4, fill(VIOLET, a * (base * shade + 0.07 * done + 0.38 * act)), close=True)
        poly3(c, cam, P4, stroke(VIOLET, a * (0.75 if vis else 0.22), 1.5), close=True)
        if vis and n[0] < -0.5 and gn > 1:       # feature-map grid on the input face
            pa_alpha = a * (0.16 + 0.5 * act)
            for q in range(1, gn):
                f = q / gn * 2 - 1
                draw_line3(c, cam, fc + r * hr * f - u * hu, fc + r * hr * f + u * hu, stroke(VIOLET, pa_alpha, 1.0, cap=False))
                draw_line3(c, cam, fc - r * hr + u * hu * f, fc + r * hr + u * hu * f, stroke(VIOLET, pa_alpha, 1.0, cap=False))
    if act > 0.03:
        S = cam.proj(cen)[0]
        c.drawCircle(float(S[0]), float(S[1]), 60 * bh / 7 + 30, fill(VIOLET, 0.22 * act, blur=40))


def draw_panel(c, cam, t, pp):
    fr = PANEL
    m, S = plane_mat(cam, fr, 1300, 800)
    if m is None:
        return
    c.save()
    c.concat(m)
    c.scale(1, lerp(0.85, 1, pp))
    c.drawRoundRect(skia.Rect.MakeWH(1300, 800), 20, 20, fill((14, 16, 28), 0.93 * pp))
    c.drawRoundRect(skia.Rect.MakeWH(1300, 800), 20, 20, stroke(VIOLET, 0.7 * pp, 3))
    text(c, 'Expression scores', 60, 92, 'disp', 50, TXT, pp)
    text(c, 'face 0 · %s · %s ms' % (FA['role'], fmt_ms(CMS)), 1240, 90, 'mono', 26, DIM, pp, 'r')
    xmax = max(0.6, max(v for _, v in SRC.expr))        # bar scale: the track is 0 .. xmax
    for i, (name, v) in enumerate(SRC.expr):
        y = 172 + i * 60
        pb = ez(seg(t, 39.9 + 0.08 * i, 40.9 + 0.08 * i))
        wob = 1 + 0.25 * math.sin(t * 9 + i * 1.7) * (1 - pb) * (pb > 0)
        val = v * pb * wob
        top = i == 0
        text(c, name, 60, y + 12, 'sb' if top else 'reg', 34, TXT if top else (196, 202, 212), pp)
        c.drawRoundRect(skia.Rect.MakeXYWH(330, y - 14, 720, 30), 6, 6, fill((255, 255, 255), 0.06 * pp))
        if val > 0.002:
            c.drawRoundRect(skia.Rect.MakeXYWH(330, y - 14, min(720, max(8, 720 * val / xmax)), 30), 6, 6, fill(VIOLET, (1.0 if top else 0.55) * pp))
        text(c, '%.2f' % val, 1240, y + 12, 'monob' if top else 'mono', 32, TXT if top else DIM, pp * (pb > 0), 'r')
    pv = ez(seg(t, 41.2, 42.0))
    y = 690
    c.drawLine(60, 646, 1240, 646, stroke((255, 255, 255), 0.12 * pp, 2, cap=False))
    for q, (nm, v) in enumerate((('valence', SRC.valence), ('arousal', SRC.arousal))):
        x = 60 + q * 600
        text(c, nm, x, y + 12, 'reg', 34, (196, 202, 212), pp * pv)
        gx0, gx1 = x + 170, x + 400
        c.drawLine(gx0, y, gx1, y, stroke((255, 255, 255), 0.25 * pp * pv, 3))
        c.drawLine((gx0 + gx1) / 2, y - 12, (gx0 + gx1) / 2, y + 12, stroke((255, 255, 255), 0.4 * pp * pv, 2))
        c.drawCircle(lerp((gx0 + gx1) / 2, gx1, v * pv), y, 11, fill(VIOLET, pp * pv))
        text(c, fmt_signed(v * pv), x + 430, y + 12, 'monob', 32, TXT, pp * pv)
    text(c, 'expression, not emotion — what the face shows, not what the person feels', 60, 766, 'reg', 26, DIM, pp * seg(t, 42.0, 42.7))
    c.restore()


# ---------------------------------------------------------------- HUD
STAGES = [
    (0.5, 6.0, '01', 'Source video', 'One file. Everything downstream hangs on its millisecond clock.', 'reg', TXT),
    (6.0, 15.4, '02', 'Sample frames', 'ffmpeg -i call.mp4 -vf fps=5 frames/%06d.jpg', 'mono', FRAMEC),
    (15.5, 25.0, '03', 'Find the faces', 'MediaPipe Face Landmarker, on every sampled frame', 'reg', MINT),
    (25.0, 33.0, '04', 'Whose face is it?', 'Match each face track to a speaker turn on the same clock', 'reg', AMBER),
    (33.0, 44.2, '05', 'Read the expression', 'EmotiEffLib on the aligned face crop', 'reg', VIOLET),
]
STRIP = ['Video', 'ffmpeg', 'Face Landmarker', 'Speaker', 'EmotiEffLib']


def draw_hud(c, cam, t):
    # scrims
    c.drawRect(skia.Rect.MakeLTRB(0, 800, W, H), skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[(0, 800), (0, H)], colors=[col(BG, 0), col(BG, 0.9)])))
    c.drawRect(skia.Rect.MakeLTRB(0, 0, W, 150), skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[(0, 0), (0, 150)], colors=[col(BG, 0.8), col(BG, 0)])))
    if t < 45.5:
        c.save()
        c.translate(0, H + 40)
        c.scale(1, 0.34)
        c.drawCircle(220, 0, 1050, skia.Paint(Shader=skia.GradientShader.MakeRadial(
            center=(220, 0), radius=1050, colors=[col(BG, 0.95), col(BG, 0.8), col(BG, 0)], positions=[0, 0.5, 1])))
        c.restore()
    a0 = seg(t, 0.4, 1.2)
    # top strip
    cur = -1
    for i, st in enumerate(STAGES):
        if t >= st[0] - (0.5 if i == 0 else 0):
            cur = i
    x = 96
    for i, name in enumerate(STRIP):
        on = i == cur and t < 44.2
        done = i < cur or t >= 44.2
        rgb = STAGES[i][6] if on else (TXT if done else DIM)
        a = a0 * (1.0 if on else 0.72 if done else 0.45)
        w1 = text(c, '%02d' % (i + 1), x, 78, 'mono', 18, rgb, a)
        w2 = text(c, name, x + w1 + 10, 78, 'sb' if on else 'med', 22, rgb, a)
        wd = w1 + 10 + w2
        if on:
            c.drawLine(x, 92, x + wd, 92, stroke(rgb, a, 2.5))
        x += wd + 28
        if i < 4:
            c.drawLine(x, 71, x + 34, 71, stroke(DIM, 0.4 * a0, 1.5))
            x += 34 + 28
    text(c, 'VIDEO DATA PLATFORM  ·  LAYER 3 VISUAL', W - 96, 78, 'mono', 18, DIM, a0 * 0.9, 'r')
    # stage title block
    for i, (ta, tb, num, title, sub, sfont, rgb) in enumerate(STAGES):
        a = seg(t, ta, ta + 0.5) * (1 - seg(t, tb - 0.4, tb))
        if a <= 0:
            continue
        dy = (1 - ez(seg(t, ta, ta + 0.6))) * 14
        text(c, num, 96, 928 + dy, 'mono', 24, rgb, a)
        text(c, title, 96, 984 + dy, 'disp', 54, TXT, a)
        s = sub
        if sfont == 'mono':
            n = int(len(sub) * seg(t, ta + 0.7, ta + 2.2))
            s = sub[:n] + ('▍' if n < len(sub) and int(t * 4) % 2 == 0 else '')
            c.drawRoundRect(skia.Rect.MakeXYWH(96, 1002 + dy, font('mono', 22).measureText(sub) + 36, 40), 6, 6, fill((255, 255, 255), 0.07 * a))
            text(c, s, 114, 1030 + dy, 'mono', 22, TXT, a)
        else:
            text(c, s, 96, 1030 + dy, 'reg', 26, DIM, a)
    # recap
    if t >= 45.8:
        labs = [((0, 13.5, 0), '01', 'Source video', TXT), ((27, 11.5, 0), '02', 'ffmpeg · sampled frames', FRAMEC),
                ((58, 14.5, 0), '03', 'Face Landmarker', MINT), ((58, 0.0, 13.5), '04', 'Speaker match', AMBER),
                ((88, 13.5, 0), '05', 'EmotiEffLib', VIOLET)]
        for q, (P, num, name, rgb) in enumerate(labs):
            a = seg(t, 46.6 + 0.15 * q, 47.2 + 0.15 * q)
            S = cam.proj(P)[0]
            dy = 30 if q == 3 else -6
            w1 = font('mono', 20).measureText(num)
            w2 = font('sb', 26).measureText(name)
            x0 = float(S[0]) - (w1 + 10 + w2) / 2
            text(c, num, x0, float(S[1]) + dy, 'mono', 20, rgb, a)
            text(c, name, x0 + w1 + 10, float(S[1]) + dy, 'sb', 26, TXT, a)
        a = seg(t, 47.3, 48.0)
        text(c, 'From pixels to a time-coded expression track', W / 2, 902, 'disp', 50, TXT, a, 'c')
        chips = [('start_ms', str(CMS)), ('end_ms', str(CMS + SAMPLE_MS)), ('speaker', FA['role']),
                 ('expr_valence', fmt_signed(SRC.valence)), ('expr_arousal', fmt_signed(SRC.arousal)), ('model_version', getattr(SRC, 'model_version', 'emotiefflib@1.x')), ('run_id', getattr(SRC, 'run_id', 'r-0042'))]
        fk, fv = font('mono', 18), font('monob', 24)
        ws = [max(fk.measureText(k), fv.measureText(v)) + 44 for k, v in chips]
        x = W / 2 - (sum(ws) + 12 * (len(ws) - 1)) / 2
        for q, ((k, v), w_) in enumerate(zip(chips, ws)):
            aq = seg(t, 47.7 + 0.1 * q, 48.2 + 0.1 * q)
            c.drawRoundRect(skia.Rect.MakeXYWH(x, 936, w_, 84), 10, 10, fill((255, 255, 255), 0.06 * aq))
            c.drawRoundRect(skia.Rect.MakeXYWH(x, 936, w_, 84), 10, 10, stroke((255, 255, 255), 0.16 * aq, 1.2))
            text(c, k, x + 22, 966, 'mono', 18, DIM, aq)
            text(c, v, x + 22, 1002, 'monob', 24, TXT, aq)
            x += w_ + 12


# ---------------------------------------------------------------- frame
def render(t, surf, u=None):
    c = surf.getCanvas()
    c.clear(col(BG))
    ZOOM[0] = u
    cam = Cam(t) if u is None else zoom_cam(u)
    c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=skia.GradientShader.MakeRadial(
        center=(W / 2, H * 0.42), radius=W * 0.75, colors=[col((22, 30, 46)), col(BG)])))
    items, refl = [], []
    LA[0] = 1 - seg(t, 43.9, 44.8)
    build(cam, t, items, refl)
    for fr, tex, a in refl:
        draw_img_plane(c, cam, reflect(fr), tex, alpha=a * LA[0])
    draw_floor(c, cam, t)
    for d, fn in sorted(items, key=lambda x: -x[0]):
        fn(c)
    if u is not None:      # solid bands so the pixel values never run under the HUD text
        za = ez(seg(u, 2.0, 3.2)) * (1 - ez(seg(u, 7.0, 7.7)))
        if za > 0:
            c.drawRect(skia.Rect.MakeLTRB(0, 0, W, 190), skia.Paint(Shader=skia.GradientShader.MakeLinear(
                points=[(0, 0), (0, 190)], colors=[col(BG, za), col(BG, za), col(BG, 0)], positions=[0, 0.62, 1])))
            c.drawRect(skia.Rect.MakeLTRB(0, 820, W, H), skia.Paint(Shader=skia.GradientShader.MakeLinear(
                points=[(0, 820), (0, H)], colors=[col(BG, 0), col(BG, za), col(BG, za)], positions=[0, 0.28, 1])))
    draw_hud(c, cam, t)
    if u is not None:
        draw_zoom_hud(c, u)
    fa = 1 - seg(t, 0.0, 1.0)
    fb = seg(t, DUR - 0.7, DUR - 0.1)
    f = max(fa, fb)
    if f > 0:
        c.drawRect(skia.Rect.MakeWH(W, H), fill((0, 0, 0), f))


def render_film(n, surf):
    """film frame index -> scene time, with the pixel-zoom insert spliced in"""
    if n <= N_INS:
        render(n / FPS, surf)
    elif n <= N_INS + N_ZOOM:
        render(T_F, surf, u=(n - N_INS) / FPS)
    else:
        render((n - N_ZOOM) / FPS, surf)


N_FILM = int(round(DUR * FPS)) + N_ZOOM       # 1842 frames


def main():
    surf = skia.Surface(W, H)
    if ARGS.cmd == 'still':
        render_film(ARGS.frame, surf)
        surf.makeImageSnapshot().save(ARGS.out, skia.kPNG)
        return
    n0, n1 = ARGS.start, N_FILM if ARGS.end is None else ARGS.end
    root, ext = os.path.splitext(ARGS.out)
    tmp = root + '.part' + (ext or '.mp4')          # renamed on success, so a stopped render leaves no half file
    ff = subprocess.Popen([filmlib.ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '%dx%d' % (W, H),
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', str(ARGS.crf), '-preset', 'medium',
                           '-pix_fmt', 'yuv420p', '-r', str(FPS), '-movflags', '+faststart', tmp], stdin=subprocess.PIPE)
    for n in range(n0, n1):
        render_film(n, surf)
        ff.stdin.write(surf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType).tobytes())
        if (n - n0) % 150 == 149:
            print('frame %d / %d' % (n + 1 - n0, n1 - n0), flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit('ffmpeg failed')
    os.replace(tmp, ARGS.out)
    print('wrote', ARGS.out, '(%d frames)' % (n1 - n0))


if __name__ == '__main__':
    main()
