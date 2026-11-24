"""The stand-in clip: two mannequin speakers drawn from MediaPipe's canonical face mesh,
plus everything the film says the pipeline found on it.

SyntheticSource is the interface the film reads. A source built on a real clip has to offer
the same attributes and methods; see the README. Every number here is illustrative.
"""
import functools
import math

import numpy as np
import skia

import filmlib

filmlib.ensure_mesh()
from filmlib import (TW, TH, V0, FACES, BROW_ALL, L_LIPS_O, L_LIPS_I, L_EYE_R, L_EYE_L, L_OVAL, L_BROW_R,  # noqa: E402
                     L_BROW_L, col, clamp, lerp, rad, fill, stroke, text)

LID_PAIRS = [(246, 7), (161, 163), (160, 144), (159, 145), (158, 153), (157, 154), (173, 155),
             (466, 249), (388, 390), (387, 373), (386, 374), (385, 380), (384, 381), (398, 382)]
Y_MOUTH = (V0[13, 1] + V0[14, 1]) / 2
_wjaw = np.clip((Y_MOUTH - V0[:, 1]) / 0.45, 0, 1)
_wjaw = _wjaw * _wjaw * (3 - 2 * _wjaw) * np.exp(-(V0[:, 0] / 6.5) ** 2)
_wsm = []
for ci in (61, 291):
    d = np.linalg.norm(V0 - V0[ci], axis=1)
    _wsm.append(np.exp(-d ** 2 / (2 * 1.8 ** 2)))
_dbrow = np.min(np.linalg.norm(V0[:, None, :] - V0[BROW_ALL][None], axis=2), axis=1)
_wbrow = np.exp(-_dbrow ** 2 / (2 * 1.0 ** 2))


def deform(a):
    V = V0.copy()
    j, sm, br, bl = a['jaw'], a['smile'], a['brow'], a['blink']
    V[:, 1] -= 1.5 * j * _wjaw
    V[:, 2] -= 0.4 * j * _wjaw
    for w, sgn in zip(_wsm, (-1, 1)):
        V[:, 0] += sgn * 0.62 * sm * w
        V[:, 1] += 0.55 * sm * w
        V[:, 2] -= 0.25 * sm * w
    V[:, 1] += 0.45 * br * _wbrow
    if bl > 0.01:
        for up, lo in LID_PAIRS:
            V[up] = lerp(V[up], V[lo], 0.92 * bl)
    return V


def rot(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def animA(vt):
    jaw = clamp(0.30 + 0.30 * math.sin(vt * 10.1) + 0.18 * math.sin(vt * 6.3 + 1) +
                0.34 * math.exp(-((vt - 12.4) / 0.16) ** 2), 0.02, 0.85)
    sm = 0.22 + 0.12 * math.sin(vt * 0.9) + 0.45 * math.exp(-((vt - 12.4) / 0.55) ** 2)
    br = 0.25 * max(0, math.sin(vt * 1.3 + 0.4)) + 0.35 * math.exp(-((vt - 12.4) / 0.6) ** 2)
    bl = max(math.exp(-((vt - (1.6 + 2.9 * n)) / 0.07) ** 2) for n in range(6))
    return dict(jaw=jaw, smile=sm, brow=br, blink=bl, yaw=rad(4) + rad(5) * math.sin(vt * 0.8),
                pitch=rad(2.5) * math.sin(vt * 1.2 + 0.5), roll=rad(1.5) * math.sin(vt * 0.55))


def animB(vt):
    bl = max(math.exp(-((vt - (0.4 + 3.4 * n)) / 0.07) ** 2) for n in range(6))
    return dict(jaw=0.0, smile=0.12 + 0.05 * math.sin(vt * 0.6), brow=0.05, blink=bl,
                yaw=rad(-11) + rad(2.5) * math.sin(vt * 0.5 + 1), pitch=rad(3) + rad(1.5) * math.sin(vt * 0.7),
                roll=rad(-2))


PA = dict(cx=470.0, cy=372.0, s=16.5, skin=(232, 190, 160), hair=(54, 45, 42), suit=(34, 46, 78),
          shirt=(226, 230, 236), anim=animA, long=False)
PB = dict(cx=1212.0, cy=408.0, s=14.0, skin=(214, 168, 138), hair=(126, 74, 48), suit=(72, 52, 76),
          shirt=(236, 228, 220), anim=animB, long=True)
LIGHT = np.array([-0.35, 0.45, 0.85])
LIGHT /= np.linalg.norm(LIGHT)


def face_px(P, vt, extra_yaw=0.0):
    a = P['anim'](vt)
    Vr = deform(a) @ rot(a['yaw'] + extra_yaw, a['pitch'], a['roll']).T
    return P['cx'] + P['s'] * Vr[:, 0], P['cy'] - P['s'] * Vr[:, 1], Vr


def loop_path(px, py, idx):
    pa = skia.Path()
    pa.moveTo(float(px[idx[0]]), float(py[idx[0]]))
    for i in idx[1:]:
        pa.lineTo(float(px[i]), float(py[i]))
    pa.close()
    return pa


def draw_person(c, P, vt):
    cx, cy, s = P['cx'], P['cy'], P['s']
    skin = np.array(P['skin'], float)
    px, py, Vr = face_px(P, vt)
    a = P['anim'](vt)
    hx = cx + s * 1.6 * math.sin(a['yaw'])       # head centre drifts with yaw
    # long hair behind
    if P['long']:
        c.drawOval(skia.Rect.MakeLTRB(hx - 9.6 * s, cy - 12.6 * s, hx + 9.6 * s, cy + 11.5 * s), fill(P['hair']))
    # torso
    t = skia.Path()
    t.moveTo(cx - 19 * s, TH + 10)
    t.cubicTo(cx - 19 * s, cy + 17 * s, cx - 12 * s, cy + 14.2 * s, cx - 4.6 * s, cy + 12.6 * s)
    t.lineTo(cx + 4.6 * s, cy + 12.6 * s)
    t.cubicTo(cx + 12 * s, cy + 14.2 * s, cx + 19 * s, cy + 17 * s, cx + 19 * s, TH + 10)
    t.close()
    c.drawPath(t, fill(P['suit']))
    sh = skia.Path()
    sh.moveTo(cx - 4.2 * s, cy + 12.7 * s)
    sh.lineTo(cx + 4.2 * s, cy + 12.7 * s)
    sh.lineTo(cx, cy + 20.5 * s)
    sh.close()
    c.drawPath(sh, fill(P['shirt']))
    # neck
    c.drawRect(skia.Rect.MakeLTRB(cx - 4.0 * s, cy + 6 * s, cx + 4.0 * s, cy + 13.2 * s), fill(skin * 0.80))
    lap = skia.Path()
    for sg in (-1, 1):
        lap.moveTo(cx + sg * 4.4 * s, cy + 12.5 * s)
        lap.lineTo(cx + sg * 1.0 * s, cy + 19.0 * s)
        lap.lineTo(cx + sg * 6.4 * s, cy + 16.2 * s)
        lap.close()
    c.drawPath(lap, fill(np.array(P['suit']) * 1.25))
    # ears + skin base
    for sg in (-1, 1):
        c.drawOval(skia.Rect.MakeXYWH(hx + sg * 7.7 * s - 1.2 * s, cy - 2.6 * s, 2.4 * s, 4.6 * s), fill(skin * 0.86))
    c.save()
    c.translate(cx, cy)
    c.scale(1.035, 1.03)
    c.translate(-cx, -cy)
    c.drawPath(loop_path(px, py, L_OVAL), fill(skin * 0.9))
    c.restore()
    # skull under the hair
    c.drawOval(skia.Rect.MakeLTRB(hx - 7.6 * s, cy - 11.6 * s, hx + 7.6 * s, cy + 3 * s), fill(skin * 0.92))
    # mesh, far to near
    A_, B_, C_ = Vr[FACES[:, 0]], Vr[FACES[:, 1]], Vr[FACES[:, 2]]
    n = np.cross(B_ - A_, C_ - A_)
    ln = np.linalg.norm(n, axis=1) + 1e-9
    n = n / ln[:, None]
    shade = 0.60 + 0.42 * np.clip(n @ LIGHT, 0, 1)
    zc = (A_[:, 2] + B_[:, 2] + C_[:, 2]) / 3
    order = np.argsort(zc)
    pt = skia.Paint(AntiAlias=True, Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=0.9)
    for fi in order:
        if n[fi, 2] <= 0:
            continue
        i, j, k = FACES[fi]
        pa = skia.Path()
        pa.moveTo(float(px[i]), float(py[i]))
        pa.lineTo(float(px[j]), float(py[j]))
        pa.lineTo(float(px[k]), float(py[k]))
        pa.close()
        pt.setColor(col(np.clip(skin * shade[fi], 0, 255)))
        c.drawPath(pa, pt)
    # lips, mouth
    c.drawPath(loop_path(px, py, L_LIPS_O), fill(skin * np.array([0.84, 0.60, 0.60])))
    c.drawPath(loop_path(px, py, L_LIPS_I), fill((58, 22, 28)))
    # eyes
    for loop in (L_EYE_R, L_EYE_L):
        ep = loop_path(px, py, loop)
        c.drawPath(ep, fill((242, 238, 230)))
        ex, ey = float(np.mean(px[loop])), float(np.mean(py[loop]))
        c.save()
        c.clipPath(ep, True)
        gx = -0.25 * s * math.sin(a['yaw']) * 2
        c.drawCircle(ex + gx, ey, 0.66 * s, fill((62, 74, 98)))
        c.drawCircle(ex + gx, ey, 0.30 * s, fill((18, 18, 24)))
        c.restore()
        c.drawPath(ep, stroke(skin * 0.45, 1, 0.14 * s))
    # brows
    for loop in (L_BROW_R, L_BROW_L):
        bp = skia.Path()
        bp.moveTo(float(px[loop[0]]), float(py[loop[0]] + 0.25 * s))
        for i in loop[1:]:
            bp.lineTo(float(px[i]), float(py[i] + 0.25 * s))
        c.drawPath(bp, stroke(np.array(P['hair']) * 0.9, 1, 0.5 * s))
    # hair cap
    outer = skia.Path()
    if P['long']:
        outer.addOval(skia.Rect.MakeLTRB(hx - 9.0 * s, cy - 12.9 * s, hx + 9.0 * s, cy + 4.5 * s))
    else:
        outer.addOval(skia.Rect.MakeLTRB(hx - 8.4 * s, cy - 12.6 * s, hx + 8.4 * s, cy + 1.4 * s))
    cut = skia.Path()
    cut.addOval(skia.Rect.MakeLTRB(hx - 7.1 * s, cy - 7.4 * s, hx + 7.1 * s, cy + 11 * s))
    cap = skia.Op(outer, cut, skia.kDifference_PathOp)
    c.drawPath(cap, fill(P['hair']))


def draw_video(c, vt):
    # backdrop
    c.drawRect(skia.Rect.MakeWH(TW, TH), skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[(0, 0), (0, TH)], colors=[col((30, 40, 58)), col((16, 21, 31))])))
    for i in range(9):
        x = -60 + i * 200
        c.drawRect(skia.Rect.MakeXYWH(x, 0, 120, 720), fill((255, 255, 255), 0.022 + 0.012 * (i % 2)))
    c.drawCircle(470, 330, 420, skia.Paint(Shader=skia.GradientShader.MakeRadial(
        center=(470, 330), radius=420, colors=[col((120, 150, 200), 0.22), col((120, 150, 200), 0)])))
    # slide on the back wall
    c.drawRoundRect(skia.Rect.MakeXYWH(676, 120, 330, 196), 6, 6, fill((214, 222, 234)))
    c.drawRect(skia.Rect.MakeXYWH(696, 140, 150, 10), fill((70, 86, 112)))
    c.drawRect(skia.Rect.MakeXYWH(696, 160, 96, 6), fill((150, 162, 182)))
    for i, hgt in enumerate((38, 54, 47, 70, 86, 78, 104)):
        c.drawRect(skia.Rect.MakeXYWH(700 + i * 40, 296 - hgt, 26, hgt), fill((84, 120, 190) if i < 6 else (60, 180, 160)))
    draw_person(c, PB, vt)
    draw_person(c, PA, vt)
    # table
    c.drawRect(skia.Rect.MakeLTRB(0, 742, TW, TH), fill((27, 33, 46)))
    c.drawRect(skia.Rect.MakeLTRB(0, 742, TW, 748), fill((70, 82, 104)))
    for mx in (PA['cx'] + 60, PB['cx'] - 50):
        c.drawLine(mx, 742, mx - 26, 660, stroke((14, 16, 22), 1, 5))
        c.drawOval(skia.Rect.MakeXYWH(mx - 40, 644, 26, 22), fill((14, 16, 22)))
    # lower third
    c.drawRect(skia.Rect.MakeXYWH(96, 772, 8, 74), fill((84, 150, 255)))
    c.drawRect(skia.Rect.MakeXYWH(104, 772, 470, 74), fill((8, 10, 16), 0.78))
    c.drawRect(skia.Rect.MakeXYWH(124, 790, 210, 14), fill((205, 212, 224)))
    text(c, 'Chief Executive Officer', 124, 834, 'med', 24, (170, 180, 196))
    # timecode
    ms = int(round(vt * 1000))
    tc = '00:00:%02d.%03d' % (ms // 1000, ms % 1000)
    c.drawRoundRect(skia.Rect.MakeXYWH(TW - 300, 40, 256, 52), 8, 8, fill((6, 8, 12), 0.7))
    c.drawCircle(TW - 276, 66, 7, fill((240, 80, 80)))
    text(c, tc, TW - 256, 76, 'mono', 28, (236, 240, 246))


class SyntheticSource:
    src_fps = 30                    # frame rate of the clip
    stack_first = 360               # first clip frame of the 19-frame stack (12 000 ms)
    chosen = 372                    # the sampled frame the film follows (12 400 ms)
    hires_size = (1920, 1080)       # decoded size quoted in the pixel zoom

    # EmotiEffLib output for face 0 on the chosen frame
    expr = [('Happiness', 0.52), ('Neutral', 0.33), ('Surprise', 0.07), ('Contempt', 0.03), ('Sadness', 0.02),
            ('Anger', 0.01), ('Fear', 0.01), ('Disgust', 0.01)]
    valence, arousal = 0.41, 0.22

    # Layer 0 speaker turns, in ms relative to the chosen frame
    speaker_turns = [('SPEAKER_00', [(-646, 620)]), ('SPEAKER_01', [(680, 954)])]
    # mouth opening per face, one value per sampled frame, starting 600 ms before the chosen frame
    mouth = [[.5, .72, .38, .84, .58, .76, .30, .08], [.05, .08, .04, .06, .05, .07, .10, .62]]

    def __init__(self):
        vt = self.chosen / self.src_fps
        self._persons = (PA, PB)
        # One entry per detected face. Landmark i sits at pixel (cx + s*V[i,0], cy - s*V[i,1]) of the
        # TW x TH texture; V[i,2] is its depth in the same units (towards the viewer is positive).
        self.faces = []
        for P, score, speaker, role in ((PA, 0.98, 'SPEAKER_00', 'CEO'), (PB, 0.95, 'SPEAKER_01', 'CFO')):
            px, py, V = face_px(P, vt)
            self.faces.append(dict(cx=P['cx'], cy=P['cy'], s=P['s'], px=px, py=py, V=V,
                                   score=score, speaker=speaker, role=role))
        # pixel the zoom lands on (hires coordinates): just right of face 0's left iris centre
        a = PA['anim'](vt)
        f = self.faces[0]
        ex, ey = float(f['px'][L_EYE_R].mean()), float(f['py'][L_EYE_R].mean())
        gx = -0.25 * PA['s'] * math.sin(a['yaw']) * 2
        self.zoom_pixel = (int((ex + gx) * self.hires_size[0] / TW + 8), int(ey * self.hires_size[1] / TH))

    @functools.lru_cache(maxsize=40)
    def frame(self, fi):
        """Clip frame fi as a TW x TH skia image."""
        s = skia.Surface(TW, TH)
        draw_video(s.getCanvas(), fi / float(self.src_fps))
        return s.makeImageSnapshot()

    @functools.lru_cache(maxsize=1)
    def hires(self):
        """The chosen frame at decoded size: (skia image, H x W x 4 uint8 RGBA array)."""
        w, h = self.hires_size
        s = skia.Surface(w, h)
        c = s.getCanvas()
        c.scale(w / TW, h / TH)
        draw_video(c, self.chosen / self.src_fps)
        img = s.makeImageSnapshot()
        return img, img.toarray(colorType=skia.kRGBA_8888_ColorType)

    def face_points(self, i, extra_yaw=0.0):
        """(px, py, V) for face i, turned by extra_yaw radians about its vertical axis."""
        return face_px(self._persons[i], self.chosen / self.src_fps, extra_yaw)
