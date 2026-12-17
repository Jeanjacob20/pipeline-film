#!/usr/bin/env python3
"""Run the Layer 3 expression pipeline on one moment of a real clip and save what it finds.

    pip install mediapipe emotiefflib opencv-python-headless
    python analyze_clip.py clips/ID.mp4 --at 54.6 --role CEO --role-source "name caption on screen"

Writes clips/ID.analysis.json, which clip_source.py reads so that film.py can render the clip
without any model installed:

    python film.py --clip clips/ID.mp4 still 900 frame.png

What is real and what is not:
  - Landmarks, blendshapes and the mouth signal come from MediaPipe Face Landmarker on the chosen
    frame and on the seven sampled frames around it (every sixth clip frame). The mouth signal is
    the gap between the inner lips over the face height. The jawOpen blendshape is saved too, but
    on the clip this was checked on it stayed near zero while the lips visibly moved.
  - Expression scores, valence and arousal come from EmotiEffLib (enet_b0_8_va_mtl) on the face crop
    of the chosen frame. They describe one frame: "expression", never "emotion".
  - Speaker turns are a PLACEHOLDER. There is no Layer 0 diarisation step yet, so voiced audio
    around the chosen frame is given to SPEAKER_00, on the assumption that the face on screen is
    the one talking. The JSON says so in "speaker_turns_source".

Models: assets/face_landmarker.task (Google's Face Landmarker bundle; fetched on first run if the
network allows) and EmotiEffLib's ONNX file, which the library downloads to ~/.emotiefflib.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np

import clip_source
from clip_source import extract_frames, probe_fps

HERE = os.path.dirname(os.path.abspath(__file__))
TASK_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/'
            'face_landmarker.task')
EXPR_MODEL = 'enet_b0_8_va_mtl'
STEP = 6                    # every sixth clip frame, as in the film (fps=5 on a 30 fps clip)
N_BEFORE, N_AFTER = 3, 4    # sampled frames before and after the chosen one: 600 ms before, 800 ms after
MOUTH_FULL = 0.06           # lip gap over face height that the film draws as a fully open mouth


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def landmarker(model_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    if not os.path.isfile(model_path):
        print('fetching', TASK_URL)
        try:
            urllib.request.urlretrieve(TASK_URL, model_path)
        except Exception as e:
            sys.exit('could not fetch the Face Landmarker model (%s).\nDownload it by hand to %s:\n  %s' % (e, model_path, TASK_URL))
    opts = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=model_path),
                                        running_mode=vision.RunningMode.IMAGE, num_faces=4,
                                        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return mp, vision.FaceLandmarker.create_from_options(opts)


def detect(mp, lmk, png):
    """Faces on one frame, largest first: landmarks (478 x 3, normalised), blendshapes, head-pose matrix."""
    img = mp.Image.create_from_file(png)
    res = lmk.detect(img)
    w, h = img.width, img.height
    faces = []
    for i, lms in enumerate(res.face_landmarks):
        lm = np.array([[p.x, p.y, p.z] for p in lms])
        bs = {c.category_name: float(c.score) for c in res.face_blendshapes[i]} if res.face_blendshapes else {}
        mat = np.asarray(res.facial_transformation_matrixes[i]).tolist() if res.facial_transformation_matrixes else None
        area = (lm[:, 0].max() - lm[:, 0].min()) * (lm[:, 1].max() - lm[:, 1].min())
        px = lm[:, :2] * (w, h)
        gap = float(np.linalg.norm(px[13] - px[14]) / np.linalg.norm(px[10] - px[152]))    # inner lips over forehead-to-chin
        faces.append(dict(landmarks=lm, blendshapes=bs, matrix=mat, area=float(area), centre=lm[:, :2].mean(0), lip_gap=gap))
    return sorted(faces, key=lambda f: -f['area'])


def expression(png, lm):
    """EmotiEffLib on the face crop: ([(class, score), ...], valence, arousal, model version string)."""
    import cv2
    import emotiefflib
    from emotiefflib.facial_analysis import EmotiEffLibRecognizer
    img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    x0, x1, y0, y1 = lm[:, 0].min() * w, lm[:, 0].max() * w, lm[:, 1].min() * h, lm[:, 1].max() * h
    side = 1.12 * max(x1 - x0, y1 - y0)                         # the same square crop the film draws
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    crop = img[b:int(min(h, cy + side / 2)), a:int(min(w, cx + side / 2))]
    fer = EmotiEffLibRecognizer(engine='onnx', model_name=EXPR_MODEL, device='cpu')
    _, scores = fer.predict_emotions(crop, logits=False)
    scores = np.asarray(scores, float).reshape(-1)
    names = [fer.idx_to_emotion_class[i] for i in range(len(fer.idx_to_emotion_class))]
    if len(scores) != len(names) + 2:
        sys.exit('unexpected EmotiEffLib output: %d scores for %d classes (expected classes + valence + arousal)'
                 % (len(scores), len(names)))
    version = 'emotiefflib@%s' % getattr(emotiefflib, '__version__', '?')
    return [(n, float(s)) for n, s in zip(names, scores[:len(names)])], float(scores[-2]), float(scores[-1]), version


def voiced_turns(clip, t0, lead_ms=700, tail_ms=1000):
    """PLACEHOLDER for Layer 0: runs of voiced audio around t0 (seconds), as (start_ms, end_ms) relative to t0."""
    sr, hop = 16000, 320                                       # 20 ms steps
    start = max(0.0, t0 - lead_ms / 1000)
    raw = subprocess.run([clip_source._ffmpeg(), '-loglevel', 'error', '-ss', '%.3f' % start, '-i', clip,
                          '-t', '%.3f' % ((lead_ms + tail_ms) / 1000), '-vn', '-ac', '1', '-ar', str(sr),
                          '-f', 's16le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(float)
    if len(x) < hop * 5:
        return []
    rms = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    on = rms > max(0.12 * rms.max(), 150.0)
    turns, k = [], 0
    while k < len(on):
        if on[k]:
            j = k
            while j < len(on) and (on[j] or on[j:j + 8].any()):       # bridge gaps under 160 ms
                j += 1
            if (j - k) * 20 >= 120:
                off = (start - t0) * 1000
                turns.append((int(round(off + k * 20)), int(round(off + j * 20))))
            k = j
        else:
            k += 1
    return turns


def main():
    ap = argparse.ArgumentParser(description='Analyse one moment of a clip for the pipeline film.')
    ap.add_argument('clip')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--at', type=float, help='time of the chosen frame, in seconds')
    g.add_argument('--frame', type=int, help='number of the chosen frame (0-based)')
    ap.add_argument('--role', default='speaker', help='role label for face 0, for example CEO')
    ap.add_argument('--role-source', default='set by hand', help='where the role label comes from')
    ap.add_argument('--model', default=os.path.join(HERE, 'assets', 'face_landmarker.task'))
    ap.add_argument('--out', help='analysis file (default: CLIP.analysis.json)')
    args = ap.parse_args()

    clip = os.path.abspath(args.clip)
    num, den = probe_fps(clip)
    chosen = args.frame if args.frame is not None else int(round(args.at * num / den))
    frames = [chosen + STEP * k for k in range(-N_BEFORE, N_AFTER + 1)]
    work = os.path.join(HERE, 'out', 'cache', '%s_%06d' % (os.path.splitext(os.path.basename(clip))[0], chosen), 'analysis')
    pngs = {f: extract_frames(clip, f, 1, work, ext='png')[0] for f in frames}

    mp, lmk = landmarker(args.model)
    found = {f: detect(mp, lmk, pngs[f]) for f in frames}
    here = found[chosen]
    if not here:
        sys.exit('no face found on frame %d (%.3f s): choose another moment' % (chosen, chosen * den / num))

    import cv2
    h, w = cv2.imread(pngs[chosen]).shape[:2]

    lmk.close()

    mouth_raw, jaw_open = [], []                                # per sampled frame, for each face of the chosen frame
    for fa in here:
        gaps, jaws = [], []
        for f in frames:
            near = min(found[f], key=lambda o: float(np.linalg.norm(o['centre'] - fa['centre'])), default=None)
            ok = near is not None and float(np.linalg.norm(near['centre'] - fa['centre'])) < 0.15
            gaps.append(round(near['lip_gap'], 4) if ok else 0.0)
            jaws.append(round(near['blendshapes'].get('jawOpen', 0.0), 4) if ok else 0.0)
        mouth_raw.append(gaps)
        jaw_open.append(jaws)
    mouth = [[round(min(1.0, g / MOUTH_FULL), 4) for g in row] for row in mouth_raw]      # 0 .. 1, as the film draws it

    expr, valence, arousal, expr_version = expression(pngs[chosen], here[0]['landmarks'])
    turns = voiced_turns(clip, chosen * den / num)

    faces = []
    for i, fa in enumerate(here):
        faces.append(dict(landmarks=np.round(fa['landmarks'], 6).tolist(), score=None,
                          speaker='SPEAKER_%02d' % i, role=args.role if i == 0 else 'speaker',
                          role_source=args.role_source if i == 0 else None,
                          blendshapes={k: round(v, 4) for k, v in fa['blendshapes'].items()}, head_pose=fa['matrix']))
    now = datetime.datetime.now(datetime.timezone.utc)
    out = dict(
        clip=os.path.basename(clip), clip_sha256=sha256_of(clip), fps=[num, den], width=w, height=h,
        chosen_frame=chosen, chosen_ms=round(chosen * den / num * 1000), sample_step=STEP, sampled_frames=frames,
        faces=faces, mouth=mouth, mouth_raw=mouth_raw, jaw_open=jaw_open,
        mouth_source='inner-lip gap (landmarks 13, 14) over face height (10, 152); mouth = gap / %.2f, capped at 1' % MOUTH_FULL,
        expr=[[n, round(s, 4)] for n, s in expr], valence=round(valence, 4), arousal=round(arousal, 4),
        speaker_turns=[['SPEAKER_00', turns], ['SPEAKER_01', []]],
        speaker_turns_source='PLACEHOLDER: voiced audio assigned to SPEAKER_00, no diarisation',
        landmarker='mediapipe@%s face_landmarker float16' % mp.__version__,
        model_version='%s %s' % (expr_version, EXPR_MODEL),
        run_id='r-' + now.strftime('%Y%m%dT%H%M%SZ'), analysed_at=now.strftime('%Y-%m-%dT%H:%M:%SZ'),
    )
    path = args.out or os.path.splitext(clip)[0] + '.analysis.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
        f.write('\n')
    print('wrote', path)
    print('frame %d at %d ms, %d face(s), %d x %d' % (chosen, out['chosen_ms'], len(faces), w, h))
    print('expression:', ', '.join('%s %.2f' % (n, s) for n, s in sorted(expr, key=lambda e: -e[1])[:3]),
          '| valence %+.2f arousal %+.2f' % (valence, arousal))
    print('mouth (lip gap, 0..1):', mouth[0])
    print('speaker turns (placeholder):', turns)


if __name__ == '__main__':
    main()
