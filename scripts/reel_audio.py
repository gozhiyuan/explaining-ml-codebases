#!/usr/bin/env python3
"""Optional offline voiceover, muxing and audio checks for a pipeline reel.

Stdlib only; every external tool is optional and has a fallback.

  tts     narrate each stage with a local engine and align it to stage starts
          (kokoro: Kokoro ONNX in a separate Python env; say: macOS; none)
  mux     add the narration (and optional soft .srt subtitles) to a silent MP4
  verify  ffprobe streams, volumedetect levels, silencedetect cue onsets

No engine needs an API key, an account or a network connection at synthesis
time. Model weights are fetched only by fetch_kokoro.py with explicit opt-in.
The agent cannot hear the result; `verify` checks levels and timing only.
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
from render_reel import ReelError, load, srt, timeline  # noqa: E402

RATE = 24000
LEAD = 0.15        # seconds of silence before each stage's narration
HONESTY = ('Audio honesty: I cannot listen to audio. These checks measure levels and timing only; '
           'they cannot hear mispronunciations, robotic phrasing or a wrong word. '
           'Please play the video once and tell me what to fix.')

KOKORO_RUNNER = r'''
import sys, wave
import numpy as np
from kokoro_onnx import Kokoro
model, voices, voice, lang, speed, text, out = sys.argv[1:8]
samples, rate = Kokoro(model, voices).create(text, voice=voice, speed=float(speed), lang=lang)
pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
with wave.open(out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
'''


# ---------------------------------------------------------------- engines

def interpreter(python):
    # Absolute without resolving the venv symlink; bare names stay on PATH lookup.
    return os.path.abspath(python) if os.sep in python else python


def kokoro_files(model_dir):
    if not model_dir:
        return None
    model_dir = Path(model_dir)
    models = sorted(model_dir.glob('kokoro-v*.onnx'))
    voices = model_dir / 'voices-v1.0.bin'
    return (models[0].absolute(), voices.absolute()) if models and voices.is_file() else None


def kokoro_ready(python, model_dir):
    if not kokoro_files(model_dir):
        return False
    try:
        # -I and a neutral cwd: never import modules planted in the current folder.
        return subprocess.run([interpreter(python), '-I', '-c', 'import kokoro_onnx'], capture_output=True,
                              timeout=60, cwd=tempfile.gettempdir()).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def say_ready():
    return sys.platform == 'darwin' and shutil.which('say') is not None


def pick_engine(requested, python, model_dir):
    if requested == 'auto':
        if kokoro_ready(python, model_dir):
            return 'kokoro'
        return 'say' if say_ready() else 'none'
    if requested == 'kokoro' and not kokoro_ready(python, model_dir):
        raise ReelError('kokoro needs --kokoro-dir with kokoro-v1.0*.onnx and voices-v1.0.bin (see fetch_kokoro.py) '
                        'and a --python that can import kokoro_onnx')
    if requested == 'say' and not say_ready():
        raise ReelError('the say engine needs macOS `say`; use --engine auto or none')
    return requested


def synth(engine, text, out, args, workdir):
    if engine == 'say':
        script = Path(workdir) / 'text.txt'
        script.write_text(text)
        cmd = ['say', '-f', str(script), '-o', str(out), '--file-format=WAVE', f'--data-format=LEI16@{RATE}']
        if args.voice:
            cmd[1:1] = ['-v', args.voice]
    else:
        model, voices = kokoro_files(args.kokoro_dir)
        cmd = [interpreter(args.python), '-I', '-c', KOKORO_RUNNER, str(model), str(voices), args.voice or 'af_heart',
               args.lang, str(args.speed), text, str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=workdir)
    if done.returncode or not Path(out).is_file():
        raise ReelError(f'{engine} failed: {done.stderr.strip()[-400:] or "no audio written"}')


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


def tts(args):
    spec = load(args.spec)
    engine = pick_engine(args.engine, args.python, args.kokoro_dir)
    if engine == 'none':
        print('No offline TTS engine available. Fallback: deliver the silent MP4 (or HTML player) with the .srt '
              'subtitles or --captions burned in. Optional engines: Kokoro ONNX via fetch_kokoro.py, or macOS say.')
        return 0
    for target in (args.out, args.cues):
        if target.exists():
            raise ReelError(f'{target} exists; choose a new name')
    cues, segments = [], []
    with tempfile.TemporaryDirectory(prefix='reel-tts-') as tmp:
        for i, (start, end, stage) in enumerate(timeline(spec)):
            wav = Path(tmp).absolute() / f'{i:02d}.wav'
            synth(engine, stage['narration'], wav, args, tmp)
            rate, pcm = read_wav(wav)
            if rate != RATE:
                raise ReelError(f'{engine} wrote {rate} Hz; expected {RATE} Hz')
            speech = len(pcm) / 2 / rate
            if start + LEAD + speech > end:
                need = LEAD + speech + 0.2
                raise ReelError(f'{stage["id"]}: narration lasts {speech:.2f}s; set its duration to at least {need:.1f}s')
            segments.append((start + LEAD, pcm))
            cues.append({'stage': stage['id'], 'stage_start': start, 'stage_end': end,
                         'speech_start': round(start + LEAD, 3), 'speech_end': round(start + LEAD + speech, 3)})
        total = timeline(spec)[-1][1]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        assemble(segments, total, RATE, args.out)
    args.cues.write_text(json.dumps({'engine': engine, 'voice': args.voice or ('af_heart' if engine == 'kokoro' else 'system default'), 'duration': total, 'cues': cues}, indent=2) + '\n')
    if args.srt:
        args.srt.write_text(srt(spec, [(c['speech_start'], c['speech_end']) for c in cues]))
    print(f'wrote {args.out} ({engine}, {total:g}s) and {args.cues}' + (f' and {args.srt}' if args.srt else ''))
    print(HONESTY)
    return 0


# -------------------------------------------------------------------- mux

def mux_command(video, audio, out, subtitles=None):
    cmd = ['ffmpeg', '-v', 'error', '-n', '-i', str(video), '-i', str(audio)]
    if subtitles:
        cmd += ['-i', str(subtitles)]
    cmd += ['-map', '0:v:0', '-map', '1:a:0']
    if subtitles:
        cmd += ['-map', '2:s:0', '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng']
    return cmd + ['-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(out)]


def mux(args):
    if not shutil.which('ffmpeg'):
        raise ReelError('FFmpeg is not available. Fallback: deliver the silent MP4 or HTML player with narration.wav and the .srt')
    if args.out.exists() or args.out.suffix.lower() != '.mp4':
        raise ReelError('output must be a new .mp4')
    done = subprocess.run(mux_command(args.video, args.audio, args.out, args.srt), capture_output=True, text=True)
    if done.returncode:
        raise ReelError(f'ffmpeg failed: {done.stderr.strip()[-400:]}')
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
    done = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,duration:format=duration',
                           '-of', 'json', str(path)], capture_output=True, text=True)
    if done.returncode:
        raise ReelError(f'ffprobe failed: {done.stderr.strip()[-300:]}')
    info = json.loads(done.stdout)
    return float(info['format']['duration']), info.get('streams', [])


def verify(args):
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        raise ReelError('FFmpeg/ffprobe are not available; audio levels and cue timing remain unverified')
    duration, streams = probe(args.media)
    kinds = [s['codec_type'] for s in streams]
    if 'audio' not in kinds:
        raise ReelError('no audio stream; a silent reel needs no audio check (deliver it with subtitles)')
    vols = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(args.media), '-map', '0:a:0',
                           '-af', 'volumedetect', '-f', 'null', '-'], capture_output=True, text=True).stderr
    sil = subprocess.run(['ffmpeg', '-hide_banner', '-nostats', '-i', str(args.media), '-map', '0:a:0',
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
        args.json.write_text(json.dumps(report, indent=2) + '\n')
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
    t.add_argument('--engine', choices=['auto', 'kokoro', 'say', 'none'], default='auto')
    t.add_argument('--voice', help='kokoro voice (default af_heart) or a `say -v` voice')
    t.add_argument('--kokoro-dir', type=Path, help='folder from fetch_kokoro.py')
    t.add_argument('--python', default=sys.executable, help='Python environment that has kokoro-onnx')
    t.add_argument('--lang', default='en-us')
    t.add_argument('--speed', type=float, default=1.0)
    m = sub.add_parser('mux', help='add narration and optional soft subtitles to a silent MP4')
    m.add_argument('video', type=Path)
    m.add_argument('--audio', type=Path, required=True)
    m.add_argument('--srt', type=Path)
    m.add_argument('-o', '--out', type=Path, required=True)
    v = sub.add_parser('verify', help='check audio levels and cue onsets')
    v.add_argument('media', type=Path)
    v.add_argument('--cues', type=Path, help='speech timing JSON written by tts')
    v.add_argument('--json', type=Path, help='write the report here')
    v.add_argument('--tolerance', type=float, default=0.35)
    v.add_argument('--noise', type=float, default=-40.0)
    v.add_argument('--min-silence', type=float, default=0.12)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'tts':
            args.cues = args.cues or args.out.with_suffix('.cues.json')
            return tts(args)
        return mux(args) if args.cmd == 'mux' else verify(args)
    except (ReelError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
