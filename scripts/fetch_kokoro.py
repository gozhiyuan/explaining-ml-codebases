#!/usr/bin/env python3
"""Download pinned Kokoro ONNX voice files, only with explicit opt-in.

Stdlib only. Files come from one pinned GitHub release of
thewh1teagle/kokoro-onnx (no account, token or Hugging Face login). Each file
is verified against a pinned SHA-256 before it is moved into place; a
mismatch deletes the partial download. Without --yes-download the script only
prints what it would fetch and exits 2.

Weights: Kokoro-82M (Apache-2.0). Runtime wrapper: kokoro-onnx (MIT), installed
separately in its own environment: pip install 'kokoro-onnx==0.6.1' (Python 3.10-3.13).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASE = 'model-files-v1.1'
BASE = f'https://github.com/thewh1teagle/kokoro-onnx/releases/download/{RELEASE}/'
FILES = {
    'kokoro-v1.0.int8.onnx': (114119327, 'ae315a79b623f244700e4afb9246c46a26066782e049ba174bf3ba433970ee9c'),
    'kokoro-v1.0.onnx': (325505369, 'beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a'),
    'voices-v1.0.bin': (28214398, 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'),
}
VARIANTS = {'int8': ['kokoro-v1.0.int8.onnx', 'voices-v1.0.bin'], 'fp32': ['kokoro-v1.0.onnx', 'voices-v1.0.bin']}


class FetchError(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, dest, opener=urllib.request.urlopen):
    """Download one pinned file into dest; return 'kept' or 'downloaded'."""
    size, digest = FILES[name]
    target = Path(dest) / name
    if target.exists():
        if sha256(target) == digest:
            return 'kept'
        raise FetchError(f'{target} exists with a different checksum; move it away first')
    part = target.with_name(name + '.part')
    h = hashlib.sha256()
    try:
        with opener(BASE + name, timeout=60) as response, open(part, 'wb') as out:
            for chunk in iter(lambda: response.read(1 << 20), b''):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != digest:
            raise FetchError(f'{name}: SHA-256 {h.hexdigest()} does not match pinned {digest}; download removed')
        if part.stat().st_size != size:
            raise FetchError(f'{name}: size {part.stat().st_size} does not match pinned {size}; download removed')
        part.replace(target)
        return 'downloaded'
    except OSError as exc:
        raise FetchError(f'{name}: download failed: {exc}') from exc
    finally:
        part.unlink(missing_ok=True)


def main(argv=None, opener=urllib.request.urlopen):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dest', type=Path, required=True, help='tool folder outside any target repo')
    ap.add_argument('--variant', choices=sorted(VARIANTS), default='int8', help='int8 is smaller; fp32 is the reference model')
    ap.add_argument('--yes-download', action='store_true', help='explicitly allow the network download')
    args = ap.parse_args(argv)
    names = VARIANTS[args.variant]
    total = sum(FILES[n][0] for n in names) / 1e6
    plan = '\n'.join(f'  {BASE}{n}\n    {FILES[n][0] / 1e6:.0f} MB  sha256 {FILES[n][1]}' for n in names)
    if not args.yes_download:
        print(f'Would download {total:.0f} MB from release {RELEASE} into {args.dest}:\n{plan}\n'
              'Nothing was downloaded. Re-run with --yes-download to allow it.', file=sys.stderr)
        return 2
    args.dest.mkdir(parents=True, exist_ok=True)
    try:
        for name in names:
            print(f'{name}: {fetch(name, args.dest, opener)} (sha256 verified)')
    except FetchError as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 1
    print(f'Kokoro files ready in {args.dest}; pass --kokoro-dir to reel_audio.py tts')
    return 0


if __name__ == '__main__':
    sys.exit(main())
