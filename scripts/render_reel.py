#!/usr/bin/env python3
"""Capture, check and render a short narrated pipeline reel.

Stdlib only. A reel is a 15-60 s whiteboard explainer: one tiny real input
moves through the target repo's pipeline stages. See video-explainer-guide.md.

  capture  run the repo's real code once and save its output as evidence
  check    validate a reel spec against that evidence and the layout limits
  render   write a standalone 3-zone HTML player (and optional .srt)
  srt      write subtitles from the narration and stage timing

The player exposes the same window.explainTrace API as render_trace.py, so
export_trace_video.mjs can save storyboard stills or an MP4 from it.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

WIDTH, HEIGHT = 1280, 720
CODE_COLS = 62          # left zone at 1280 px with 19 px monospace
DATA_COLS = 62
NAME_CHARS = 28
ROLE_CHARS = 120
MAX_STAGES = 8
MAX_LINES = 9           # code lines; before/after lines each
WORDS_PER_SECOND = 2.7  # ~160 words per minute; faster narration is hard to follow
LIGATURE_PRONE = ('->', '=>', '!=', '==', '<=', '>=', '?:', '::', '//', '...', '**', '<-', '|>', '&&', '||', 'fi', 'fl')
STAGE_MARK = re.compile(r'^== stage: (\S+) ==$', re.M)


class ReelError(ValueError):
    pass


def git(repo, *args):
    """Run git read-only; None when the folder is not a repository."""
    try:
        done = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def repo_state(repo):
    status = git(repo, 'status', '--porcelain=v1', '--untracked-files=all')
    diff = git(repo, 'diff', 'HEAD', '--binary')
    if status is None:
        return None
    return hashlib.sha256((status + '\0' + (diff or '')).encode()).hexdigest(), status


def inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


# ---------------------------------------------------------------- capture

def capture(repo, command, out, timeout):
    if inside(out, repo):
        raise ReelError('write the capture outside the target repo; this mode must not change it')
    before = repo_state(repo)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    try:
        done = subprocess.run(command, cwd=repo, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise ReelError(f'command timed out after {timeout}s') from exc
    except OSError as exc:
        raise ReelError(f'could not run {command[0]}: {exc}') from exc
    after = repo_state(repo)
    record = {
        'schema': 'reel-capture/1',
        'command': command,
        'repo': Path(repo).resolve().name,
        'commit': (git(repo, 'rev-parse', 'HEAD') or '').strip() or None,
        'returncode': done.returncode,
        'stdout': done.stdout,
        'stderr_tail': done.stderr[-2000:],
        'repo_unchanged': None if before is None else before[0] == after[0],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    problems = []
    if done.returncode:
        problems.append(f'command exited {done.returncode}; see stderr_tail in {out}')
    if record['repo_unchanged'] is False:
        changed = [line for line in after[1].splitlines() if line not in before[1].splitlines()]
        problems.append('the command changed the repo: ' + '; '.join(changed[:5] or ['tracked content differs']))
    return record, problems


# ------------------------------------------------------------------ check

def load(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    if not isinstance(spec, dict) or not isinstance(spec.get('title'), str):
        raise ReelError('reel needs a title string')
    stages = spec.get('stages')
    if not isinstance(stages, list) or not 2 <= len(stages) <= MAX_STAGES:
        raise ReelError(f'use 2-{MAX_STAGES} stages; split a longer pipeline into several reels')
    ids = set()
    for i, s in enumerate(stages):
        where = f'stage {i}'
        if not isinstance(s, dict):
            raise ReelError(f'{where}: must be an object')
        for key in ('id', 'name', 'source', 'role', 'narration'):
            if not isinstance(s.get(key), str) or not s[key].strip():
                raise ReelError(f'{where}: needs a non-empty "{key}" string')
        if s['id'] in ids:
            raise ReelError(f'{where}: duplicate id {s["id"]}')
        ids.add(s['id'])
        d = s.get('duration')
        if isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or d <= 0:
            raise ReelError(f'{where}: duration must be a positive number of seconds')
        for key in ('code', 'before', 'after'):
            if not isinstance(s.get(key, []), list) or not all(isinstance(x, str) for x in s.get(key, [])):
                raise ReelError(f'{where}: "{key}" must be a list of strings')
        if not s.get('after'):
            raise ReelError(f'{where}: "after" must show the real output of this stage')
        hl = s.get('highlight', [])
        if not isinstance(hl, list) or any(isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < len(s.get('code', [])) for n in hl):
            raise ReelError(f'{where}: highlight must list code line indexes')
    return spec


def stage_blocks(stdout):
    """Split capture output on '== stage: <id> ==' markers, if present."""
    marks = list(STAGE_MARK.finditer(stdout))
    return {m.group(1): stdout[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(stdout)] for i, m in enumerate(marks)}


def check(spec, spec_path, repo=None):
    """Return (errors, warnings). Deterministic; no browser or network."""
    errors, warnings = [], []
    stages = spec['stages']
    cap_ref = spec.get('capture')
    cap = None
    if not isinstance(cap_ref, str):
        errors.append('"capture" must name the JSON written by `render_reel.py capture`; reels show real execution output only')
    else:
        try:
            cap = json.loads((Path(spec_path).parent / cap_ref).read_text())
        except (OSError, ValueError) as exc:
            errors.append(f'cannot read capture {cap_ref}: {exc}')
    if cap is not None:
        if cap.get('schema') != 'reel-capture/1' or not isinstance(cap.get('stdout'), str):
            errors.append('capture is not a reel-capture/1 record')
            cap = None
        elif cap.get('returncode'):
            errors.append(f'capture command exited {cap["returncode"]}; fix the run before rendering')
        elif cap.get('repo_unchanged') is False:
            errors.append('capture command changed the target repo')
    if cap is not None:
        blocks = stage_blocks(cap['stdout'])
        for s in stages:
            text = blocks.get(s['id'], cap['stdout'] if not blocks else None)
            if text is None:
                errors.append(f'{s["id"]}: capture has no "== stage: {s["id"]} ==" block')
                continue
            for line in s.get('before', []) + s['after']:
                if line.strip() and line.strip() not in text:
                    errors.append(f'{s["id"]}: shown value not in captured output: {line.strip()!r}')
    total = sum(s['duration'] for s in stages)
    if not 15 <= total <= 60:
        warnings.append(f'total duration {total:g}s; a pipeline reel works best at 15-60 s (use chapters for more)')
    strip_chars = int((WIDTH - 48) / len(stages) / 9.5) - 2
    for s in stages:
        sid = s['id']
        for i, line in enumerate(s.get('code', [])):
            if '\t' in line:
                errors.append(f'{sid}: code line {i} has a tab; expand tabs so columns stay aligned')
            if len(line) > CODE_COLS:
                errors.append(f'{sid}: code line {i} is {len(line)} chars (max {CODE_COLS}); it would be clipped')
        for key in ('before', 'after'):
            for i, line in enumerate(s.get(key, [])):
                if len(line) > DATA_COLS:
                    errors.append(f'{sid}: {key} line {i} is {len(line)} chars (max {DATA_COLS}); shorten or slice the value')
        for key in ('code', 'before', 'after'):
            if len(s.get(key, [])) > MAX_LINES:
                errors.append(f'{sid}: {len(s[key])} {key} lines (max {MAX_LINES}); focus on the changed lines')
        if len(s['name']) > NAME_CHARS:
            errors.append(f'{sid}: stage name is {len(s["name"])} chars (max {NAME_CHARS})')
        label = s.get('label', s['name'])
        if not isinstance(label, str) or len(label) > strip_chars:
            errors.append(f'{sid}: progress-strip label {label!r} exceeds {strip_chars} chars; add a shorter "label"')
        if len(s['role']) > ROLE_CHARS:
            errors.append(f'{sid}: role is {len(s["role"])} chars (max {ROLE_CHARS}); keep it to one line of purpose')
        if '\n' in s['role'] or '\n' in s['narration']:
            errors.append(f'{sid}: role and narration are single lines')
        if not s['narration'].rstrip().endswith(('.', '?', '!')):
            errors.append(f'{sid}: narration should end with sentence punctuation (subtitle and TTS phrasing)')
        if not s['role'].rstrip().endswith(('.', '?', '!')):
            warnings.append(f'{sid}: role has no final punctuation')
        words = len(s['narration'].split())
        if words / s['duration'] > WORDS_PER_SECOND:
            need = math.ceil(words / WORDS_PER_SECOND * 2) / 2
            errors.append(f'{sid}: {words} words in {s["duration"]:g}s is too fast; use >= {need:g}s or trim the narration')
        if repo is not None:
            target = Path(repo) / s['source']
            if not target.is_file():
                errors.append(f'{sid}: source {s["source"]} is not a file in the repo')
            elif s.get('symbol') and not re.search(r'\b' + re.escape(s['symbol'].split('.')[-1]) + r'\b', target.read_text(errors='replace')):
                errors.append(f'{sid}: symbol {s["symbol"]} not found in {s["source"]}')
        if Path(s['source']).is_absolute() or s['source'].startswith(('~', '/Users/', '/home/')):
            errors.append(f'{sid}: source must be repo-relative')
    return errors, warnings


def ligature_report(spec):
    found = {}
    for s in spec['stages']:
        for line in s.get('code', []) + s.get('before', []) + s['after']:
            for seq in LIGATURE_PRONE:
                if seq in line:
                    found[seq] = found.get(seq, 0) + 1
    return found


# ------------------------------------------------------------------- srt

def timeline(spec):
    t, out = 0.0, []
    for s in spec['stages']:
        out.append((t, t + s['duration'], s))
        t += s['duration']
    return out


def stamp(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def split_caption(text, width=42):
    """Two-line subtitle chunks of at most `width` characters per line."""
    words, lines, cur = text.split(), [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur); cur = w
        else:
            cur = f'{cur} {w}'.strip()
    if cur:
        lines.append(cur)
    return ['\n'.join(lines[i:i + 2]) for i in range(0, len(lines), 2)]


def srt(spec, spans=None, lead=0.15, gap=0.1):
    """Each stage's narration becomes 1+ cues, split by length.

    Without `spans` a cue fills its stage window. With measured speech spans
    (start, end) per stage, from reel_audio.py, cues follow the actual voice.
    """
    cues = []
    for i, (start, end, s) in enumerate(timeline(spec)):
        a, b = spans[i] if spans else (start + lead, end - gap)
        chunks = split_caption(s['narration'])
        span = max(0.5, b - a)
        total = sum(len(c) for c in chunks)
        t = a
        for c in chunks:
            d = span * len(c) / total
            cues.append((t, t + d, c))
            t += d
    return ''.join(f'{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n\n' for i, (a, b, text) in enumerate(cues, 1))


def parse_srt(text):
    cues = []
    for block in re.split(r'\n\s*\n', text.strip()):
        rows = block.splitlines()
        m = re.match(r'(\d+):(\d\d):(\d\d),(\d{3}) --> (\d+):(\d\d):(\d\d),(\d{3})$', rows[1]) if len(rows) >= 3 else None
        if not m:
            raise ReelError(f'malformed cue: {block[:40]!r}')
        n = [int(x) for x in m.groups()]
        cues.append((n[0] * 3600 + n[1] * 60 + n[2] + n[3] / 1000, n[4] * 3600 + n[5] * 60 + n[6] + n[7] / 1000, '\n'.join(rows[2:])))
    return cues


# ---------------------------------------------------------------- render

CSS = '''*{box-sizing:border-box}html,body{margin:0;background:#e9edf2}
body{font:16px/1.4 "Helvetica Neue",Arial,sans-serif;color:#172b45;padding:16px}
#scene{position:relative;width:__W__px;height:__H__px;background:#fbfaf6;overflow:hidden;margin:auto;
 display:grid;grid-template-columns:780px 1fr;grid-template-rows:56px 1fr 108px;gap:0 28px;padding:24px 24px 0}
code,pre,.mono{font-family:"SF Mono",Menlo,Consolas,"DejaVu Sans Mono",monospace;
 font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;font-kerning:none}
.title{grid-column:1/3;font-size:22px;font-weight:700;white-space:nowrap;overflow:hidden;color:#3a4a5e}
.title small{font-weight:400;color:#6b7a8c;font-size:15px;margin-left:12px}
.left{grid-column:1;display:flex;flex-direction:column;gap:12px;min-height:0}
.panel{background:#fff;border:2px solid #23344a;border-radius:12px;padding:10px 14px;overflow:hidden}
.panel h3{margin:0 0 6px;font-size:14px;letter-spacing:.06em;text-transform:uppercase;color:#6b7a8c}
pre{margin:0;font-size:19px;line-height:1.45;white-space:pre;overflow:hidden}
pre span{display:block;padding:0 6px;border-radius:4px}
.hl{background:#fff1b8;box-shadow:inset 4px 0 #d49b00}
.chg{background:#dff5e7;box-shadow:inset 4px 0 #168052}
.old{color:#7b8794}
.pending .after{visibility:hidden}
.right{grid-column:2;display:flex;flex-direction:column;gap:14px;min-width:0;padding-top:4px}
.step{font-size:15px;color:#6b7a8c;letter-spacing:.06em;text-transform:uppercase}
.name{font-size:38px;font-weight:800;line-height:1.1;white-space:nowrap;overflow:hidden}
.path{font-size:17px;background:#eef2f7;border-radius:8px;padding:8px 10px;overflow-wrap:anywhere;hyphens:manual}
.role{font-size:22px;line-height:1.35;color:#23344a}
.caption{position:absolute;left:24px;right:24px;bottom:120px;text-align:center;font-size:24px;color:#fff;
 background:rgba(23,43,69,.88);border-radius:8px;padding:6px 14px;display:none}
.captions .caption{display:block}
.strip{grid-column:1/3;align-self:center;display:flex;gap:8px;list-style:none;margin:0;padding:0}
.strip li{flex:1;min-width:0;text-align:center;font-size:15px;padding:10px 4px;border-radius:8px;border:2px solid #c3ccd8;
 color:#6b7a8c;white-space:nowrap;overflow:hidden;background:#fff}
.strip li.done{border-color:#7aa892;color:#3d6b55;background:#f1f8f4}
.strip li.active{border-color:#23344a;background:#23344a;color:#fff;font-weight:700}
.badge{position:absolute;right:24px;top:24px;font-size:13px;color:#6b7a8c}
.controls{display:flex;gap:8px;align-items:center;max-width:__W__px;margin:12px auto}
.controls button{padding:8px 12px;border:1px solid #bac7d5;border-radius:6px;background:#f4f7fb;font:inherit;cursor:pointer}
.controls input{flex:1}
@media print{.controls{display:none}}'''

JS = r'''(()=>{const D=JSON.parse(document.getElementById('reel-data').textContent);
const $=id=>document.getElementById(id),scene=$('scene'),slider=$('t'),play=$('play');
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const starts=[];let acc=0;for(const s of D.stages){starts.push(acc);acc+=s.duration}const duration=acc;
const q=new URLSearchParams(location.search);if(q.get('captions')==='1'||D.captions)scene.classList.add('captions');
let cur=-1,phase=-1,timer=null,t0=0,clock=0;
function lines(a,cls){return a.map((l,i)=>`<span class="${cls(i)}">${esc(l)||' '}</span>`).join('')}
function draw(i,after){const s=D.stages[i];
 $('code').innerHTML=lines(s.code,j=>s.highlight.includes(j)?'hl':'');
 $('before').innerHTML=lines(s.before,()=> 'old');$('beforeBox').style.display=s.before.length?'':'none';
 $('after').innerHTML=lines(s.after,j=>s.changed.includes(j)?'chg':'');
 scene.classList.toggle('pending',!after);
 $('step').textContent=`Stage ${i+1} of ${D.stages.length}`;$('name').textContent=s.name;
 $('path').textContent=s.symbol?`${s.source} :: ${s.symbol}`:s.source;$('role').textContent=s.role;
 $('caption').textContent=s.narration;
 [...$('strip').children].forEach((li,j)=>li.className=j<i?'done':j===i?'active':'')}
function seek(t){t=Math.max(0,Math.min(duration-1e-6,t));clock=t;let i=D.stages.length-1;
 for(let j=0;j<starts.length;j++){if(t<starts[j]+D.stages[j].duration){i=j;break}}
 const after=t>=starts[i]+D.stages[i].duration*D.reveal;if(i!==cur||after!==phase){cur=i;phase=after;draw(i,after)}
 slider.value=t;return i}
function stop(){cancelAnimationFrame(timer);timer=null;play.textContent='Play'}
function tick(now){seek((now-t0)/1000);if(clock>=duration-0.01){stop();return}timer=requestAnimationFrame(tick)}
play.onclick=()=>{if(timer){stop();return}if(clock>=duration-0.01)clock=0;t0=performance.now()-clock*1000;play.textContent='Pause';timer=requestAnimationFrame(tick)};
slider.max=duration;slider.oninput=()=>{stop();seek(Number(slider.value))};
$('prev').onclick=()=>{stop();seek(starts[Math.max(0,cur-1)]+D.stages[Math.max(0,cur-1)].duration*D.reveal)};
$('next').onclick=()=>{stop();seek(starts[Math.min(D.stages.length-1,cur+1)]+D.stages[Math.min(D.stages.length-1,cur+1)].duration*D.reveal)};
function qa(){const out=[],box=e=>e.getBoundingClientRect();
 for(const e of scene.querySelectorAll('[data-qa]')){if(e.offsetParent===null)continue;
  if(e.scrollWidth>e.clientWidth+1)out.push({stage:D.stages[cur].id,element:e.dataset.qa,problem:'clipped horizontally'});
  if(e.scrollHeight>e.clientHeight+1)out.push({stage:D.stages[cur].id,element:e.dataset.qa,problem:'clipped vertically'})}
 for(const e of scene.querySelectorAll('pre')){const cs=getComputedStyle(e);
  if(cs.fontVariantLigatures!=='none'||!/"liga" 0/.test(cs.fontFeatureSettings)||!/"calt" 0/.test(cs.fontFeatureSettings))
   out.push({stage:D.stages[cur].id,element:e.id,problem:'font ligatures are not disabled'})}
 const zones=['.left','.right','.strip'].map(s=>box(scene.querySelector(s)));
 for(let a=0;a<zones.length;a++)for(let b=a+1;b<zones.length;b++){const A=zones[a],B=zones[b];
  if(A.left<B.right-1&&B.left<A.right-1&&A.top<B.bottom-1&&B.top<A.bottom-1)out.push({stage:D.stages[cur].id,element:'zones',problem:'layout zones overlap'})}
 const S=box(scene);for(const e of scene.querySelectorAll('[data-qa]')){const r=box(e);
  if(e.offsetParent!==null&&(r.right>S.right+1||r.bottom>S.bottom+1))out.push({stage:D.stages[cur].id,element:e.dataset.qa,problem:'outside the frame'})}
 return out}
window.explainTrace={duration,width:D.width,height:D.height,frameCount:D.stages.length,seek,qa,
 storyboard:D.stages.flatMap((s,i)=>[starts[i]+0.01,starts[i]+s.duration*(D.reveal+1)/2])};
seek(starts[0]+D.stages[0].duration*D.reveal);})();'''


def changed_lines(before, after):
    old = {line.strip() for line in before}
    return [i for i, line in enumerate(after) if line.strip() not in old]


def render(spec, captions=False, reveal=0.35):
    stages = []
    for s in spec['stages']:
        stages.append({k: s.get(k) for k in ('id', 'name', 'source', 'symbol', 'role', 'narration', 'duration')} |
                      {'code': s.get('code', []), 'highlight': s.get('highlight', []), 'before': s.get('before', []),
                       'after': s['after'], 'changed': s.get('changed', changed_lines(s.get('before', []), s['after']))})
    data = {'stages': stages, 'width': WIDTH, 'height': HEIGHT, 'reveal': reveal, 'captions': captions}
    e = lambda x: html.escape(str(x), quote=True)
    sub = ' · '.join(x for x in (spec.get('repo_label', ''), 'measured from one real run') if x)
    strip = ''.join(f'<li data-qa="strip-{e(s["id"])}">{e(s.get("label", s["name"]))}</li>' for s in spec['stages'])
    body = f'''<div id="scene" role="img" aria-label="{e(spec["title"])}">
<div class="title" data-qa="title">{e(spec["title"])}<small>{e(sub)}</small></div>
<div class="left">
 <div class="panel" data-qa="code-panel"><h3>Code</h3><pre id="code" data-qa="code"></pre></div>
 <div class="panel" id="beforeBox" data-qa="before-panel"><h3>Input</h3><pre id="before" data-qa="before"></pre></div>
 <div class="panel after" data-qa="after-panel"><h3>Output (captured)</h3><pre id="after" data-qa="after"></pre></div>
</div>
<div class="right"><div class="step" id="step"></div><div class="name" id="name" data-qa="name"></div>
 <div class="path mono" id="path" data-qa="path"></div><div class="role" id="role" data-qa="role"></div></div>
<ol class="strip" id="strip">{strip}</ol>
<div class="caption" id="caption" data-qa="caption"></div>
</div>
<div class="controls"><button id="prev">Previous</button><button id="play">Play</button><button id="next">Next</button>
<label for="t">Time</label><input id="t" type="range" min="0" step="0.01" value="0"></div>'''
    payload = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    css = CSS.replace('__W__', str(WIDTH)).replace('__H__', str(HEIGHT))
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(spec["title"])}</title><style>{css}</style></head><body>{body}'
            f'<script id="reel-data" type="application/json">{payload}</script><script>{JS}</script></body></html>\n')


# ------------------------------------------------------------------ main

def report(errors, warnings):
    for w in warnings:
        print(f'WARN  {w}', file=sys.stderr)
    for e in errors:
        print(f'ERROR {e}', file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('capture', help='run the real code once; record stdout and repo state')
    c.add_argument('--repo', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--timeout', type=int, default=600)
    c.add_argument('command', nargs=argparse.REMAINDER, help='after --, the command as separate arguments')
    k = sub.add_parser('check', help='validate a reel spec without a browser')
    k.add_argument('spec', type=Path)
    k.add_argument('--repo', type=Path, help='check source paths and symbols in the target repo')
    r = sub.add_parser('render', help='write the standalone 3-zone HTML player')
    r.add_argument('spec', type=Path)
    r.add_argument('-o', '--out', type=Path, required=True)
    r.add_argument('--repo', type=Path, help='target repo: checks sources and refuses output inside it')
    r.add_argument('--srt', type=Path, help='also write subtitles')
    r.add_argument('--captions', action='store_true', help='show narration captions in the frame (burned into an MP4 export)')
    r.add_argument('--allow-repo-output', action='store_true', help='permit writing inside --repo (not for review mode)')
    s = sub.add_parser('srt', help='write subtitles from narration and stage timing')
    s.add_argument('spec', type=Path)
    s.add_argument('-o', '--out', type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'capture':
            command = args.command[1:] if args.command[:1] == ['--'] else args.command
            if not command:
                ap.error('give the command after --, for example: -- python /tmp/reel/run_stages.py')
            record, problems = capture(args.repo, command, args.out, args.timeout)
            for p in problems:
                print(f'ERROR {p}', file=sys.stderr)
            if not problems:
                print(f'captured {len(record["stdout"].splitlines())} output lines; repo unchanged: {record["repo_unchanged"]}')
            return 1 if problems else 0
        spec = load(args.spec)
        if args.cmd == 'srt':
            args.out.write_text(srt(spec))
            print(f'wrote {args.out}')
            return 0
        errors, warnings = check(spec, args.spec, getattr(args, 'repo', None))
        if args.cmd == 'render' and args.repo and not args.allow_repo_output:
            for target in filter(None, (args.out, args.srt)):
                if inside(target, args.repo):
                    errors.append(f'{target} is inside the target repo; write review output to a temp or explicit folder')
        report(errors, warnings)
        if errors:
            return 1
        lig = ligature_report(spec)
        if args.cmd == 'check':
            total = sum(st['duration'] for st in spec['stages'])
            print(f'ok: {len(spec["stages"])} stages, {total:g}s; ligature-prone sequences (rendered literally): {lig or "none"}')
            return 0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render(spec, args.captions))
        if args.srt:
            args.srt.write_text(srt(spec))
        print(f'wrote {args.out}' + (f' and {args.srt}' if args.srt else '') + '; inspect storyboard stills before the final render')
        return 0
    except (ReelError, OSError, ValueError) as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
