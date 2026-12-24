#!/usr/bin/env python3
"""Download pinned Kokoro ONNX voice files, only with explicit opt-in.

Stdlib only. Files come from one pinned GitHub release of
thewh1teagle/kokoro-onnx (no account, token or Hugging Face login). Each file
is verified against a pinned SHA-256 before it is moved into place; a
mismatch deletes the partial download. Without --yes-download the script only
prints what it would fetch and exits 2.
Exit codes: 0 success, 1 error, 2 usage error or no download consent.

Weights: Kokoro-82M (Apache-2.0). Runtime wrapper: kokoro-onnx (MIT), installed
separately in its own environment: pip install 'kokoro-onnx==0.6.1' (Python 3.10-3.13).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
import tempfile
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


def verify(path, name):
    """Raise FetchError unless path is a regular file (not a link) with the pinned size and SHA-256."""
    size, digest = FILES[name]
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise FetchError(f'{path} is missing; run fetch_kokoro.py --yes-download') from exc
    if not stat.S_ISREG(st.st_mode):
        raise FetchError(f'{path} is not a regular file (symlinks are refused)')
    if st.st_size != size:
        raise FetchError(f'{path} is {st.st_size} bytes, pinned size is {size}')
    if sha256(path) != digest:
        raise FetchError(f'{path} does not match its pinned SHA-256; delete it and download again')
    return Path(path)


def fetch(name, dest, opener=urllib.request.urlopen):
    """Download one pinned file into dest; return 'kept' or 'downloaded'.

    Streams into a unique, exclusively created temp file, stops past the
    pinned size, verifies size and SHA-256, then publishes with a hard link
    that fails rather than replace anything that appeared meanwhile.
    """
    size, digest = FILES[name]
    dest = Path(dest)
    if dest.is_symlink() or not dest.is_dir():
        raise FetchError(f'{dest} must be a real directory')
    target = dest / name
    if os.path.lexists(target):
        verify(target, name)
        return 'kept'
    fd, part = tempfile.mkstemp(dir=dest, prefix=f'.{name}.', suffix='.part')
    try:
        h, written = hashlib.sha256(), 0
        with os.fdopen(fd, 'wb') as out, opener(BASE + name, timeout=60) as response:
            for chunk in iter(lambda: response.read(1 << 20), b''):
                written += len(chunk)
                if written > size:
                    raise FetchError(f'{name}: more than the pinned {size} bytes; download removed')
                h.update(chunk)
                out.write(chunk)
        if written != size:
            raise FetchError(f'{name}: size {written} does not match pinned {size}; download removed')
        if h.hexdigest() != digest:
            raise FetchError(f'{name}: SHA-256 {h.hexdigest()} does not match pinned {digest}; download removed')
        try:
            os.link(part, target)
        except FileExistsError:
            verify(target, name)  # another run published first
            return 'kept'
        return 'downloaded'
    except OSError as exc:
        raise FetchError(f'{name}: download failed: {exc}') from exc
    finally:
        os.unlink(part)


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
