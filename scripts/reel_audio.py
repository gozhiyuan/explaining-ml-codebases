#!/usr/bin/env python3
"""Optional offline voiceover, muxing and audio checks for a pipeline reel.

Stdlib only; every external tool is optional and has a fallback.

  tts     narrate each stage with a local engine and align it to stage starts
          (kokoro: Kokoro ONNX in a separate Python env; say: macOS; none).
          Takes a render_reel.py spec, or a narration-timing/1 spec with
          absolute stage windows for an existing MP4 (for example a Manim
          render) given with --video
  mux     add the narration (and optional soft .srt subtitles) to a silent MP4
  verify  ffprobe streams, volumedetect levels, silencedetect cue onsets

No engine needs an API key, an account or a network connection at synthesis
time. Model weights are fetched only by fetch_kokoro.py with explicit opt-in.
The agent cannot hear the result; `verify` checks levels and timing only.
Outputs are never overwritten without --force. Exit codes: 0 success
(including the silent fallback), 1 error or failed check, 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_kokoro  # noqa: E402
from render_reel import (ReelError, WORDS_PER_SECOND, check_outputs, inside, load, repo_root, publish, srt,  # noqa: E402
                         timeline, write_output)

RATE = 24000
LEAD = 0.15        # seconds of silence before each stage's narration
HONESTY = ('Audio honesty: I cannot listen to audio. These checks measure levels and timing only; '
           'they cannot hear mispronunciations, robotic phrasing or a wrong word. '
           'Please play the video once and tell me what to fix.')

KOKORO_RUNNER = r'''
import json, sys, wave
import numpy as np
from kokoro_onnx import Kokoro
model, voices, voice, lang, speed, jobs = sys.argv[1:7]
engine = Kokoro(model, voices)  # one model load for every stage
for text, out in json.loads(jobs):
    samples, rate = engine.create(text, voice=voice, speed=float(speed), lang=lang)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
'''


# ----------------------------------------------------------- timing spec

TIMING_SCHEMA = 'narration-timing/1'
TIMING_FIELDS = {'schema', 'title', 'duration', 'stages'}
CUE_FIELDS = {'id', 'narration', 'start', 'end'}


def _seconds(x, where, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not x >= 0 or x == float('inf'):
        raise ReelError(f'{where}: "{name}" must be a non-negative number of seconds')
    return float(x)


def load_timing(path):
    """Load a reel spec, or a narration-timing/1 spec for narrating an existing video.

    A timing spec lists stages with absolute [start, end) windows in seconds, in
    order and without overlap; gaps stay silent. It needs no HTML player.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get('schema') != TIMING_SCHEMA:
        return load(path)
    extra = sorted(set(data) - TIMING_FIELDS)
    if extra:
        raise ReelError(f'timing spec: unknown field(s) {", ".join(extra)}')
    stages = data.get('stages')
    if not isinstance(stages, list) or not 1 <= len(stages) <= 40:
        raise ReelError('timing spec: "stages" must list 1-40 narrated windows')
    out, ids, prev = [], set(), 0.0
    for i, st in enumerate(stages):
        where = f'timing stage {i}'
        if not isinstance(st, dict):
            raise ReelError(f'{where}: must be an object')
        extra = sorted(set(st) - CUE_FIELDS)
        if extra:
            raise ReelError(f'{where}: unknown field(s) {", ".join(extra)}')
        sid, text = st.get('id'), st.get('narration')
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ReelError(f'{where}: needs a unique "id" string')
        if not isinstance(text, str) or not text.strip() or '\n' in text or not text.rstrip().endswith(('.', '?', '!')):
            raise ReelError(f'{where}: "narration" must be one sentence-punctuated line')
        start, end = _seconds(st.get('start'), where, 'start'), _seconds(st.get('end'), where, 'end')
        if start < prev - 1e-9 or end <= start:
            raise ReelError(f'{where}: windows must be in order, non-overlapping, with end after start')
        words = len(text.split())
        if words / (end - start) > WORDS_PER_SECOND:
            raise ReelError(f'{sid}: {words} words in {end - start:g}s is too fast; widen the window or trim the narration')
        ids.add(sid)
        prev = end
        out.append({'id': sid, 'narration': text, '_start': start, 'duration': end - start})
    total = data.get('duration')
    total = prev if total is None else _seconds(total, 'timing spec', 'duration')
    if total < prev:
        raise ReelError(f'timing spec: duration {total:g}s ends before the last window ({prev:g}s)')
    return {'title': str(data.get('title', '')), 'stages': out, 'duration': total}


# ---------------------------------------------------------------- engines

def interpreter(python):
    # Absolute without resolving the venv symlink; bare names stay on PATH lookup.
    return os.path.abspath(python) if os.sep in python else python


def kokoro_files(model_dir, variant):
    """Return the verified (model, voices) paths of the pinned variant, or None if absent.

    Present-but-wrong files raise: a tampered or foreign model is never loaded.
    """
    if not model_dir:
        return None
    names = fetch_kokoro.VARIANTS[variant]
    paths = [Path(os.path.abspath(Path(model_dir) / n)) for n in names]
    if not any(os.path.lexists(p) for p in paths):
        return None
    try:
        return tuple(fetch_kokoro.verify(p, n) for p, n in zip(paths, names))
    except fetch_kokoro.FetchError as exc:
        raise ReelError(f'Kokoro {variant} files failed verification: {exc}') from exc


def kokoro_importable(python):
    try:
        # -I and a neutral cwd: never import modules planted in the current folder.
        return subprocess.run([interpreter(python), '-I', '-c', 'import kokoro_onnx'], capture_output=True,
                              timeout=60, cwd=tempfile.gettempdir()).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def say_ready():
    return sys.platform == 'darwin' and shutil.which('say') is not None


def pick_engine(args):
    """Return (engine, kokoro_paths). Kokoro files are verified before use."""
    files = kokoro_files(args.kokoro_dir, args.kokoro_variant) if args.engine in ('auto', 'kokoro') else None
    if args.engine in ('auto', 'kokoro') and files and kokoro_importable(args.python):
        return 'kokoro', files
    if args.engine == 'kokoro':
        raise ReelError(f'kokoro needs --kokoro-dir with the pinned {args.kokoro_variant} files (see fetch_kokoro.py) '
                        'and a --python that can import kokoro_onnx')
    if args.engine == 'say' and not say_ready():
        raise ReelError('the say engine needs macOS `say`; use --engine auto or none')
    if args.engine == 'auto':
        return ('say' if say_ready() else 'none'), None
    return args.engine, None


def say_text(text):
    """Break up [[ ]] so `say` reads narration instead of running embedded speech commands."""
    return re.sub(r'\](?=\])', '] ', re.sub(r'\[(?=\[)', '[ ', text))


def synth(engine, jobs, args, files, workdir):
    """Write one WAV per (text, path) job."""
    if engine == 'say':
        for i, (text, out) in enumerate(jobs):
            script = Path(workdir) / f'text-{i}.txt'
            script.write_text(say_text(text))
            cmd = ['say', '-f', str(script), '-o', str(out), '--file-format=WAVE', f'--data-format=LEI16@{RATE}']
            if args.voice:
                cmd[1:1] = ['-v', args.voice]
            run_engine(engine, cmd, workdir)
    else:
        model, voices = files
        run_engine(engine, [interpreter(args.python), '-I', '-c', KOKORO_RUNNER, str(model), str(voices),
                            args.voice or 'af_heart', args.lang, str(args.speed), json.dumps([[t, str(o)] for t, o in jobs])],
                   workdir, timeout=300 + 60 * len(jobs))
    for _, out in jobs:
        if not Path(out).is_file():
            raise ReelError(f'{engine} wrote no audio for {Path(out).name}')


def run_engine(engine, cmd, workdir, timeout=300):
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=workdir)
    if done.returncode:
        raise ReelError(f'{engine} failed: {done.stderr.strip()[-400:] or f"exit {done.returncode}"}')


def read_wav(path):
    with wave.open(str(path), 'rb') as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ReelError(f'{path}: expected mono 16-bit PCM')
        return w.getframerate(), w.readframes(w.getnframes())


# --------------------------------------------------------------- assemble

def assemble(segments, total, rate, out):
    """Place mono 16-bit PCM segments at their start times in a silent track.

    `segments` is a list of (start_seconds, pcm_bytes). Overlap is an error:
    it means a narration runs past its stage.
    """
    frames = round(total * rate)
    track = bytearray(frames * 2)
    end_prev = 0
    for start, pcm in sorted(segments, key=lambda x: x[0]):
        a = round(start * rate) * 2
        if a < end_prev:
            raise ReelError(f'narration at {start:.2f}s overlaps the previous stage')
        if a + len(pcm) > len(track):
            raise ReelError(f'narration at {start:.2f}s runs past the end of the reel')
        track[a:a + len(pcm)] = pcm
        end_prev = a + len(pcm)
    with wave.open(str(out), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(bytes(track))


def temp_beside(out, suffix):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix='.' + out.name + '.', suffix=suffix)
    os.close(fd)
    return tmp


def tts(args):
    spec = load_timing(args.spec)
    check_outputs([args.out, args.cues, args.srt], [args.spec, args.video], args.force)
    windows = timeline(spec)
    total = spec.get('duration', windows[-1][1])
    if args.video:
        if not shutil.which('ffprobe'):
            raise ReelError('--video needs ffprobe to read the video length')
        total = probe(args.video)[0]
        if windows[-1][1] > total + 0.05:
            raise ReelError(f'the last window ends at {windows[-1][1]:g}s but {args.video.name} lasts {total:.2f}s')
    engine, files = pick_engine(args)
    if engine == 'none':
        print('No offline TTS engine available. Fallback: deliver the silent MP4 (or HTML player) with the .srt '
              'subtitles or --captions burned in. Optional engines: Kokoro ONNX via fetch_kokoro.py, or macOS say.')
        return 0
    cues, segments = [], []
    with tempfile.TemporaryDirectory(prefix='reel-tts-') as tmp:
        jobs = [(stage['narration'], Path(tmp).absolute() / f'{i:02d}.wav') for i, (_, _, stage) in enumerate(windows)]
        synth(engine, jobs, args, files, tmp)
        for (start, end, stage), (_, wav) in zip(windows, jobs):
            rate, pcm = read_wav(wav)
            if rate != RATE:
                raise ReelError(f'{engine} wrote {rate} Hz; expected {RATE} Hz')
            speech = len(pcm) / 2 / rate
            if start + LEAD + speech > end:
                need = LEAD + speech + 0.2
                raise ReelError(f'{stage["id"]}: narration lasts {speech:.2f}s; its window needs at least {need:.1f}s')
            segments.append((start + LEAD, pcm))
            cues.append({'stage': stage['id'], 'stage_start': start, 'stage_end': end,
                         'speech_start': round(start + LEAD, 3), 'speech_end': round(start + LEAD + speech, 3)})
        subtitles = srt(spec, [(c['speech_start'], c['speech_end']) for c in cues]) if args.srt else None
        wav_tmp = temp_beside(args.out, '.wav')
        assemble(segments, total, RATE, wav_tmp)
        publish(wav_tmp, args.out, args.force)
    voice = args.voice or ('af_heart' if engine == 'kokoro' else 'system default')
    meta = {'engine': engine, 'voice': voice, 'duration': total, 'cues': cues}
    if args.video:
        meta['video'] = args.video.name
    if engine == 'kokoro':
        meta['kokoro'] = {'release': fetch_kokoro.RELEASE, 'variant': args.kokoro_variant}
    write_output(args.cues, json.dumps(meta, indent=2) + '\n', args.force)
    if args.srt:
        write_output(args.srt, subtitles, args.force)
    print(f'wrote {args.out} ({engine}, {total:g}s) and {args.cues}' + (f' and {args.srt}' if args.srt else ''))
    print(HONESTY)
    return 0


# -------------------------------------------------------------------- mux

def local(path):
    """Absolute local path for FFmpeg: never a URL or protocol string."""
    return 'file:' + os.path.abspath(path)


def mux_command(video, audio, out, subtitles=None):
    only_files = ['-protocol_whitelist', 'file']
    cmd = ['ffmpeg', '-hide_banner', '-v', 'error', '-y', *only_files, '-i', local(video), *only_files, '-i', local(audio)]
    if subtitles:
        cmd += [*only_files, '-i', local(subtitles)]
    cmd += ['-map', '0:v:0', '-map', '1:a:0']
    if subtitles:
        cmd += ['-map', '2:s:0', '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng']
    return cmd + ['-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', '-f', 'mp4', local(out)]


def mux(args):
    if not shutil.which('ffmpeg'):
        raise ReelError('FFmpeg is not available. Fallback: deliver the silent MP4 or HTML player with narration.wav and the .srt')
    if args.out.suffix.lower() != '.mp4':
        raise ReelError('output must be an .mp4 file')
    check_outputs([args.out], [args.video, args.audio, args.srt], args.force)
    tmp = temp_beside(args.out, '.mp4')  # ffmpeg writes here (-y), then it is published without overwriting
    try:
        done = subprocess.run(mux_command(args.video, args.audio, tmp, args.srt), capture_output=True, text=True)
        if done.returncode:
            raise ReelError(f'ffmpeg failed: {done.stderr.strip()[-400:]}')
        publish(tmp, args.out, args.force)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)
    print(f'wrote {args.out}; run `verify` next')
    return 0


# ----------------------------------------------------------------- verify

def parse_volume(text):
    mean = re.search(r'mean_volume:\s*(-?[\d.]+|-inf) dB', text)
    peak = re.search(r'max_volume:\s*(-?[\d.]+|-inf) dB', text)
    if not mean or not peak:
        raise ReelError('no volumedetect result; is there an audio stream?')
    return float(mean.group(1)), float(peak.group(1))


def parse_silence(text):
    starts = [float(x) for x in re.findall(r'silence_start:\s*(-?[\d.]+)', text)]
    ends = [float(x) for x in re.findall(r'silence_end:\s*(-?[\d.]+)', text)]
    return list(zip(starts, ends + [None] * (len(starts) - len(ends))))


def speech_onsets(silences):
    """Speech begins where a silence ends; also at 0 when the track opens with sound."""
    onsets = [end for _, end in silences if end is not None]
    if not silences or silences[0][0] > 0.05:
        onsets.insert(0, 0.0)
    return onsets


def judge(duration, video_duration, mean, peak, onsets, cues, tolerance):
    problems = []
    if video_duration is not None and abs(duration - video_duration) > 0.25:
        problems.append(f'audio lasts {duration:.2f}s but video lasts {video_duration:.2f}s')
    if peak > -0.5:
        problems.append(f'peak {peak:.1f} dBFS is at or near clipping; lower the level')
    if mean < -35:
        problems.append(f'mean level {mean:.1f} dB is very quiet or silent')
    results = []
    for cue in cues:
        near = min(onsets, key=lambda t: abs(t - cue['speech_start']), default=None)
        off = None if near is None else round(near - cue['speech_start'], 3)
        ok = off is not None and abs(off) <= tolerance
        results.append({'stage': cue['stage'], 'expected': cue['speech_start'], 'detected': near, 'offset': off, 'ok': ok})
        if not ok:
            problems.append(f'{cue["stage"]}: no speech onset within {tolerance}s of {cue["speech_start"]:.2f}s')
        if cue['speech_end'] > cue['stage_end'] + 1e-3:
            problems.append(f'{cue["stage"]}: speech ends after its stage')
    return results, problems


def probe(path):
    done = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-show_entries',
                           'stream=codec_type,codec_name,duration:format=duration', '-of', 'json', local(path)],
                          capture_output=True, text=True)
    if done.returncode:
        raise ReelError(f'ffprobe failed: {done.stderr.strip()[-300:]}')
    info = json.loads(done.stdout)
    return float(info['format']['duration']), info.get('streams', [])


def verify(args):
    check_outputs([args.json], [args.media, args.cues], args.force)
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        raise ReelError('FFmpeg/ffprobe are not available; audio levels and cue timing remain unverified')
    duration, streams = probe(args.media)
    kinds = [s['codec_type'] for s in streams]
    if 'audio' not in kinds:
        raise ReelError('no audio stream; a silent reel needs no audio check (deliver it with subtitles)')
    source = ['-protocol_whitelist', 'file', '-i', local(args.media)]
    vols = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', *source, '-map', '0:a:0',
                           '-af', 'volumedetect', '-f', 'null', '-'], capture_output=True, text=True).stderr
    sil = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', *source, '-map', '0:a:0',
                          '-af', f'silencedetect=noise={args.noise}dB:d={args.min_silence}', '-f', 'null', '-'],
                         capture_output=True, text=True).stderr
    mean, peak = parse_volume(vols)
    onsets = speech_onsets(parse_silence(sil))
    cues = json.loads(args.cues.read_text())['cues'] if args.cues else []
    length = lambda kind: next((float(s['duration']) for s in streams if s['codec_type'] == kind and s.get('duration') not in (None, 'N/A')), None)
    video_duration, audio_duration = length('video'), length('audio') or duration
    results, problems = judge(audio_duration, video_duration, mean, peak, onsets, cues, args.tolerance)
    report = {'media': Path(args.media).name, 'duration': duration, 'streams': kinds, 'mean_volume_db': mean,
              'max_volume_db': peak, 'speech_onsets': onsets, 'cues': results, 'problems': problems,
              'audio_honesty': HONESTY}
    if args.json:
        write_output(args.json, json.dumps(report, indent=2) + '\n', args.force)
    print(f'{report["media"]}: {duration:.2f}s, streams {kinds}, mean {mean:.1f} dB, peak {peak:.1f} dB, '
          f'{sum(r["ok"] for r in results)}/{len(results)} cues aligned')
    for p in problems:
        print(f'PROBLEM {p}', file=sys.stderr)
    print(HONESTY)
    return 1 if problems else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('tts', help='synthesize narration aligned to stage starts')
    t.add_argument('spec', type=Path)
    t.add_argument('-o', '--out', type=Path, required=True, help='new narration .wav')
    t.add_argument('--cues', type=Path, help='speech timing JSON (default: <out>.cues.json)')
    t.add_argument('--srt', type=Path, help='also write subtitles timed to the measured speech')
    t.add_argument('--video', type=Path, help='existing MP4 to narrate (e.g. a Manim render); sets the track length')
    t.add_argument('--engine', choices=['auto', 'kokoro', 'say', 'none'], default='auto')
    t.add_argument('--voice', help='kokoro voice (default af_heart) or a `say -v` voice')
    t.add_argument('--kokoro-dir', type=Path, help='folder from fetch_kokoro.py')
    t.add_argument('--kokoro-variant', choices=sorted(fetch_kokoro.VARIANTS), default='int8',
                   help='pinned model variant to verify and load (default int8)')
    t.add_argument('--python', default=sys.executable, help='Python environment that has kokoro-onnx')
    t.add_argument('--lang', default='en-us')
    t.add_argument('--speed', type=float, default=1.0)
    m = sub.add_parser('mux', help='add narration and optional soft subtitles to a silent MP4')
    m.add_argument('video', type=Path)
    m.add_argument('--audio', type=Path, required=True)
    m.add_argument('--srt', type=Path)
    m.add_argument('-o', '--out', type=Path, required=True)
    for cmd in (t, m):
        cmd.add_argument('--repo', type=Path, help='target repo: refuse output inside it')
        cmd.add_argument('--allow-repo-output', action='store_true')
    v = sub.add_parser('verify', help='check audio levels and cue onsets')
    v.add_argument('media', type=Path)
    v.add_argument('--cues', type=Path, help='speech timing JSON written by tts')
    v.add_argument('--json', type=Path, help='write the report here')
    v.add_argument('--tolerance', type=float, default=0.35)
    v.add_argument('--noise', type=float, default=-40.0)
    v.add_argument('--min-silence', type=float, default=0.12)
    for cmd in (t, m, v):
        cmd.add_argument('--force', action='store_true', help='replace existing output files')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'tts':
            args.cues = args.cues or args.out.with_suffix('.cues.json')
        if args.cmd in ('tts', 'mux') and args.repo and not args.allow_repo_output:
            for target in filter(None, (args.out, getattr(args, 'cues', None), args.srt if args.cmd == 'tts' else None)):
                if inside(target, args.repo) or inside(target, repo_root(args.repo)):
                    raise ReelError(f'{target} is inside the target repo; write review output to a temp or explicit folder')
        if args.cmd == 'tts':
            return tts(args)
        return mux(args) if args.cmd == 'mux' else verify(args)
    except (ReelError, fetch_kokoro.FetchError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
