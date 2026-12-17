#!/usr/bin/env python3
"""Download one clip with yt-dlp and write a provenance sidecar next to it.

    pip install -U "yt-dlp[default]" imageio-ffmpeg
    python download_clip.py "https://www.youtube.com/watch?v=VIDEO_ID"
    python download_clip.py URL --out-dir clips --max-height 1080 --force

Writes <out-dir>/<video_id>.mp4 and <out-dir>/<video_id>.json. The sidecar holds the source URL,
the capture time (UTC) and the file's sha256, plus what yt-dlp reports about the video.
The default folder, clips/, is in .gitignore: clips and sidecars stay local.

yt-dlp needs ffmpeg to merge the video and audio streams. It is looked for on the path, then
beside the Python interpreter (.venv/bin/ffmpeg), then in the imageio-ffmpeg package.

This is a local proof-of-concept tool. It is not the platform's collector and nothing it
downloads is cleared for platform use; see the README section "Using a real clip".
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def find_ffmpeg():
    """Path of an ffmpeg binary: on the path, beside the interpreter, or bundled with imageio-ffmpeg."""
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
        return None


def download(url, out_dir, max_height=1080, force=False):
    """Download url into out_dir as MP4. Returns (path of the file, yt-dlp's info dict)."""
    try:
        import yt_dlp
    except ImportError:
        sys.exit('yt-dlp is not installed: pip install -U "yt-dlp[default]"')
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        sys.exit('ffmpeg not found: pip install imageio-ffmpeg, or install ffmpeg and put it on the path')
    os.makedirs(out_dir, exist_ok=True)
    opts = {
        'format': 'bv*+ba/b',                                             # best video + best audio, else best single file
        'format_sort': ['res:%d' % max_height, 'vcodec:h264', 'acodec:m4a'],   # at most max_height, H.264 and AAC preferred
        'merge_output_format': 'mp4',
        'outtmpl': os.path.join(out_dir, '%(id)s.%(ext)s'),
        'noplaylist': True,
        'overwrites': force,
        'ffmpeg_location': ffmpeg,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        done = info.get('requested_downloads') or []
        path = done[0]['filepath'] if done else ydl.prepare_filename(info)
    if not os.path.isfile(path):
        sys.exit('yt-dlp reported success but %s is missing' % path)
    return path, info


def write_sidecar(path, url, info, note):
    import yt_dlp
    side = os.path.splitext(path)[0] + '.json'
    row = {
        'source_url': url,
        'webpage_url': info.get('webpage_url'),
        'extractor': info.get('extractor_key'),
        'video_id': info.get('id'),
        'title': info.get('title'),
        'channel': info.get('channel') or info.get('uploader'),
        'channel_id': info.get('channel_id'),
        'channel_url': info.get('channel_url'),
        'upload_date': info.get('upload_date'),
        'duration_s': info.get('duration'),
        'width': info.get('width'),
        'height': info.get('height'),
        'fps': info.get('fps'),
        'vcodec': info.get('vcodec'),
        'acodec': info.get('acodec'),
        'format_id': info.get('format_id'),
        'file': os.path.basename(path),
        'bytes': os.path.getsize(path),
        'sha256': sha256_of(path),
        'captured_at': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'yt_dlp_version': yt_dlp.version.__version__,
        'note': note,
    }
    with open(side, 'w', encoding='utf-8') as f:
        json.dump(row, f, indent=2, ensure_ascii=False)
        f.write('\n')
    return side, row


def main():
    ap = argparse.ArgumentParser(description='Download one clip with yt-dlp and write a provenance sidecar.')
    ap.add_argument('url')
    ap.add_argument('--out-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clips'),
                    help='folder for the clip and its sidecar (default: clips/ beside this file)')
    ap.add_argument('--max-height', type=int, default=1080, help='largest frame height to accept (default 1080)')
    ap.add_argument('--force', action='store_true', help='download again even if the file is already there')
    ap.add_argument('--note', default='proof of concept; not cleared for platform use',
                    help='free text stored in the sidecar')
    args = ap.parse_args()
    path, info = download(args.url, args.out_dir, args.max_height, args.force)
    side, row = write_sidecar(path, args.url, info, args.note)
    print('clip    ', path)
    print('sidecar ', side)
    print('%s x %s, %s fps, %s s, %.1f MB' % (row['width'], row['height'], row['fps'], row['duration_s'], row['bytes'] / 1e6))
    print('sha256  ', row['sha256'])


if __name__ == '__main__':
    main()
