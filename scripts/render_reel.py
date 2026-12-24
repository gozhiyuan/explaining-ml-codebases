#!/usr/bin/env python3
"""Capture, check and render a short narrated pipeline reel.

Stdlib only. A reel is a 15-60 s whiteboard explainer: one tiny real input
moves through the target repo's pipeline stages. See video-explainer-guide.md.

  capture  run the repo's real code once and save its output as evidence
  check    validate a reel spec against that evidence and the layout limits
  render   write a standalone 3-zone HTML player (and optional .srt)
  srt      write subtitles from the narration and stage timing
  ground   check every number in a JSON file against a capture (tiers 2 and 3)
  scene    fill a bespoke scene template's JSON blocks HTML-safely (tier 2)

The player exposes the same window.explainTrace API as render_trace.py, so
export_trace_video.mjs can save storyboard stills or an MP4 from it.
Outputs are never overwritten without --force. Exit codes: 0 success,
1 error or failed check, 2 usage error.

Stage "visual" reference (optional; every time is a fraction p of the stage, 0-1)
  Timing fields, the same everywhere: "at" (default 0, at most 0.95), "span"
  (default 0.15, 0.01-1) and, on math beats and diagram nodes, edges and
  tokens, "until" (after "at"; the item fades out there). Code focus and
  replace take "at" only; code reveal takes "at" and "span".
  "visual": {"code": {...}, "math": {...}}  or  {"code": {...}, "diagram": {...}}
    code     reveal {at, span}  types the code in (default: shown at once)
             focus  [{at, line}]  moves the highlight to a 0-based code line
             replace [{at, line, find, with}]  swaps text on that line in place
    math     beats: 1-8 items, each with "kind", an optional "label" and timing:
             formula  text
             values   text: one whole line copied from the stage's output
             bars     values (non-negative numbers up to 1e12), labels (same count)
             matrix / heatmap  rows (1-6 rows of 1-6 cells), row_labels,
                      col_labels, highlight_row, shape (e.g. "(3, 2)"; must
                      match the rows and columns, and the stage must print
                      that ordered shape, e.g. (3, 2), [3, 2] or 3x2; no
                      callout shape is shown without it). heatmap cells are
                      numbers up to 1e12 in size.
             sum      terms [[weight, vector], ...], result
    diagram  nodes [{id, label, x 0-740, y 0-200, style chip|text|value, at}]
             edges [{from, to, at, span}]  tokens [{text, from, to, at, span}]
             focus [{at, node}]
  Grounding (check, ground and scene): every number shown - beat text, cells,
  labels, node labels, tokens, and the numbers a code replacement adds to its
  line - must equal a number printed in that stage's captured block.
  Numbers are read with one lexer (0.42, .25, 7., -0.5 and 1e-3 all count) and
  compared as exact decimals: 0.5, 0.50 and 5e-1 are one value, while
  0.42000000000000001 is not 0.42. For a narration-timing/1 spec, ground and
  scene check only the title and narration, the text that reaches the screen.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

WIDTH, HEIGHT = 1280, 720
CODE_COLS = 62          # left zone at 1280 px with 19 px monospace
DATA_COLS = 62
NAME_CHARS = 28
ROLE_CHARS = 120
MAX_STAGES = 8
MAX_LINES = 9           # code lines; before/after lines each
MIN_STAGE_SECONDS = 1.5
WORDS_PER_SECOND = 2.7  # ~160 words per minute; faster narration is hard to follow
LIGATURE_PRONE = ('->', '=>', '!=', '==', '<=', '>=', '?:', '::', '//', '...', '**', '<-', '|>', '&&', '||', 'fi', 'fl')
STAGE_MARK = re.compile(r'^== stage: (\S+) ==$', re.M)


class ReelError(ValueError):
    pass


# GIT_ALLOW_PROTOCOL=none matches no transport and overrides every protocol.* setting.
GIT_ENV = {'GIT_OPTIONAL_LOCKS': '0', 'GIT_TERMINAL_PROMPT': '0', 'GIT_NO_LAZY_FETCH': '1', 'GIT_ALLOW_PROTOCOL': 'none'}
SAFE_GIT = ['-c', 'core.fsmonitor=false', '-c', 'diff.external=', '-c', 'diff.autoRefreshIndex=false',
            '-c', 'diff.submodule=short',
            '-c', 'protocol.allow=never']
NO_HOOKS = ['-c', 'core.hooksPath=/dev/null']


def git(repo, *args, overrides=(), hooks_off=True):
    """Run a read-only git query; raise ReelError when it cannot answer.

    Optional locks are off so `status` does not refresh the index. Hooks,
    fsmonitor, external diff tools, lazy fetches from promisor remotes and
    (in repo_state) filter drivers are disabled so no repo-configured command
    runs. `overrides` are (key, value) config pairs passed through the
    environment, so a key containing "=" cannot be misparsed.
    """
    env = dict(os.environ, **GIT_ENV, GIT_CONFIG_COUNT=str(len(overrides)))
    for i, (key, value) in enumerate(overrides):
        env[f'GIT_CONFIG_KEY_{i}'], env[f'GIT_CONFIG_VALUE_{i}'] = key, value
    try:
        done = subprocess.run(['git', *SAFE_GIT, *(NO_HOOKS if hooks_off else []), '-C', str(repo), *args],
                              capture_output=True, timeout=120, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReelError(f'git {args[0]} failed: {exc}') from exc
    if done.returncode:
        raise ReelError(f'git {args[0]} failed: {done.stderr.decode(errors="replace").strip()[-300:]}')
    return done.stdout


def is_git_repo(repo):
    try:
        return git(repo, 'rev-parse', '--is-inside-work-tree').strip() == b'true'
    except ReelError:
        return False


def no_filters(repo):
    """Config overrides that blank every configured clean/smudge/process filter command."""
    # List every key and select in Python on raw bytes: no locale-dependent regex.
    listed = git(repo, 'config', '-z', '--name-only', '--list')
    ends = (b'.clean', b'.smudge', b'.process', b'.required')
    keys = [os.fsdecode(k) for k in listed.split(b'\0') if k.startswith(b'filter.') and k.endswith(ends)]
    return [(k, 'false' if k.endswith('.required') else '') for k in keys]


def git_dir_digest(repo, h):
    """Add the repo's own config, info/ and hooks (contents, modes and link targets) to the digest."""
    for name in ('config', 'config.worktree', 'info', 'hooks'):
        root = Path(os.fsdecode(git(repo, 'rev-parse', '--git-path', name, hooks_off=False).strip()))
        root = root if root.is_absolute() else Path(repo) / root
        files = sorted(root.rglob('*')) if root.is_dir() else [root]
        for f in files:
            rel = f.relative_to(root).as_posix() if f != root else '.'
            try:
                st = os.lstat(f)
                h.update(f'{name}:{rel}:{st.st_mode}:{st.st_size}\0'.encode())
                if f.is_symlink():
                    h.update(os.fsencode(os.readlink(f)) + b'\0')
                if f.is_file():  # follows a link to hash its target
                    h.update(hashlib.sha256(f.read_bytes()).digest())
            except OSError:
                h.update(f'{name}:{rel}:missing\0'.encode())


def repo_state(repo, _seen=None):
    """Fingerprint HEAD, refs, status, tracked diff, git config/hooks and every untracked or ignored file."""
    seen = _seen if _seen is not None else set()
    seen.add(Path(repo).resolve())
    filters = no_filters(repo)
    head = git(repo, 'rev-parse', '--verify', 'HEAD').strip().decode()
    refs = git(repo, 'for-each-ref', '--format=%(refname) %(objectname)')
    status = git(repo, 'status', '--porcelain=v1', '-z', '--untracked-files=all', '--ignored=matching',
                 '--ignore-submodules=dirty', overrides=filters)
    diff = git(repo, 'diff', '--no-ext-diff', '--no-textconv', '--submodule=short', '--ignore-submodules=dirty',
               '--binary', 'HEAD',
               overrides=filters)
    h = hashlib.sha256(b'\0'.join([head.encode(), refs, status, diff]))
    git_dir_digest(repo, h)
    # Submodule contents are skipped above (no helpers run inside them); fingerprint each one itself.
    for entry in git(repo, 'ls-files', '-s', '-z').split(b'\0'):
        if entry.startswith(b'160000 '):
            sub = Path(repo) / os.fsdecode(entry.split(b'\t', 1)[1])
            real = sub.resolve()
            if not (sub / '.git').exists():
                state = b'not checked out'
            elif sub.is_symlink() or real in seen or not real.is_relative_to(Path(repo).resolve()):
                state = b'not followed: ' + os.fsencode(real)  # a replaced or redirected submodule path
            else:
                state = repo_state(sub, seen)['digest'].encode()
            h.update(entry + b'\0' + state)
    for rel in sorted(filter(None, git(repo, 'ls-files', '-z', '--others').split(b'\0'))):
        try:
            st = os.lstat(os.path.join(os.fsdecode(repo), os.fsdecode(rel)))
            h.update(rel + f'\0{st.st_size}:{st.st_mtime_ns}:{st.st_mode}\0'.encode())
        except OSError:
            h.update(rel + b'\0missing\0')
    return {'head': head, 'digest': h.hexdigest(), 'status': status.decode(errors='replace').split('\0')}


def repo_root(path):
    """The git worktree root containing path, or path itself outside git.

    A reported root that does not contain path (for example via core.worktree)
    is ignored, so the guard never shrinks below the folder the caller named.
    """
    path = Path(path).resolve()
    try:
        top = Path(os.fsdecode(git(path, 'rev-parse', '--show-toplevel').strip())).resolve()
    except ReelError:
        return path
    return top if inside(path, top) else path


def inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


# ---------------------------------------------------------------- outputs

def check_outputs(outputs, inputs=(), force=False):
    """Refuse aliased outputs, outputs that are inputs, and existing files unless forced."""
    seen = {}
    ins = {Path(p).resolve() for p in inputs if p}
    for out in filter(None, outputs):
        real = Path(out).resolve()
        if real in seen:
            raise ReelError(f'{out} and {seen[real]} are the same file; give each output its own name')
        if real in ins:
            raise ReelError(f'{out} is also an input; choose a new output name')
        if os.path.lexists(out):
            if not force:
                raise ReelError(f'{out} exists; choose a new name or pass --force')
            if Path(out).is_symlink() or not Path(out).is_file():
                raise ReelError(f'{out} is not a regular file; refusing to replace it')
        seen[real] = out


def publish(tmp, out, force=False):
    """Move a finished temp file into place without writing through links.

    Without force the final link fails if anything appeared at `out`; with
    force the directory entry is replaced, so a hard-linked file elsewhere
    keeps its old content.
    """
    try:
        if force:
            os.replace(tmp, out)
        else:
            os.link(tmp, out)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def write_output(out, data, force=False):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix='.' + out.name + '.', suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
        f.write(data)
    try:
        publish(tmp, out, force)
    except FileExistsError as exc:
        raise ReelError(f'{out} appeared while writing; choose a new name or pass --force') from exc


# ---------------------------------------------------------------- capture

def copy_entry(src, dst, repo, dest, skipped):
    """Copy one file or link. Links into the repo are re-pointed into the copy;
    links leading outside it are left out (the runner could write through them)."""
    if src.is_symlink():
        target = src.resolve()
        if not inside(target, repo):
            skipped.append(str(src.relative_to(repo)))
            return
        os.symlink(os.path.relpath(Path(dest) / target.relative_to(repo), dst.parent), dst)
    elif not inside(src.resolve(), repo):  # a parent folder became a link leading outside
        skipped.append(str(src.relative_to(repo)))
    else:
        shutil.copy2(src, dst)


def is_git_metadata(name):
    """True for a path component naming git metadata. Compared case-insensitively
    because .GIT and .git are the same entry on case-insensitive volumes."""
    return name.casefold() == '.git'


def walk_entries(top):
    """Files and links under top, never entering or listing a .git of any type
    (a nested checkout's .git folder or its pointer file) in any letter case."""
    for d, dirs, files in os.walk(top):
        dirs[:] = [x for x in dirs if not is_git_metadata(x)]
        for n in files + [x for x in dirs if (Path(d) / x).is_symlink()]:
            if not is_git_metadata(n):
                yield Path(d) / n


def scratch_copy(repo, dest, git_repo):
    """Copy the working tree (tracked files with local edits, plus untracked
    files that are not ignored) into dest. No .git folder or pointer file is
    copied, whatever its letter case. Returns the links that were left out because they point outside
    the repo."""
    skipped = []
    if git_repo:
        listed = git(repo, 'ls-files', '-z', '--cached', '--others', '--exclude-standard').split(b'\0')
        entries = [repo / os.fsdecode(r) for r in listed if r]
    else:
        entries = list(walk_entries(repo))
    for src in entries:
        if any(map(is_git_metadata, src.relative_to(repo).parts)) or not os.path.lexists(src):
            continue  # git metadata, or deleted in the working tree
        subs = walk_entries(src) if src.is_dir() and not src.is_symlink() else [src]  # a folder is a submodule
        for item in subs:
            out = Path(dest) / item.relative_to(repo)
            out.parent.mkdir(parents=True, exist_ok=True)
            copy_entry(item, out, repo, dest, skipped)
    return skipped


def capture(repo, command, out, timeout, in_place=False, allow_non_git=False, force=False):
    repo = Path(repo).resolve()
    git_repo = is_git_repo(repo)
    root = repo_root(repo) if git_repo else repo  # --repo may be a subfolder of the checkout
    if inside(out, root) or inside(out, repo):
        raise ReelError('write the capture outside the target repo; this mode must not change it')
    check_outputs([out], force=force)
    if not git_repo and not allow_non_git:
        raise ReelError(f'{repo} is not a git checkout, so "nothing changed" cannot be verified; '
                        'pass --allow-non-git to run anyway without that claim')
    before = repo_state(root) if git_repo else None
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='reel-capture-') as tmp:
        workdir, skipped = repo, []
        if not in_place:
            workdir = Path(tmp) / repo.name
            workdir.mkdir()
            skipped = scratch_copy(repo, workdir, git_repo)
        try:
            done = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as exc:
            raise ReelError(f'command timed out after {timeout}s') from exc
        except OSError as exc:
            raise ReelError(f'could not run {command[0]}: {exc}') from exc
    after = repo_state(root) if git_repo else None
    record = {
        'schema': 'reel-capture/1',
        'command': command,
        'repo': repo.name,
        'commit': before['head'] if before else None,
        'ran_in': 'original checkout' if in_place else 'scratch copy of the working tree',
        'returncode': done.returncode,
        'stdout': done.stdout,
        'stderr_tail': done.stderr[-2000:],
        'repo_unchanged': None if before is None else before['digest'] == after['digest'],
        'links_left_out': skipped,
    }
    write_output(out, json.dumps(record, indent=2, ensure_ascii=False) + '\n', force)
    problems, notes = [], []
    if done.returncode:
        problems.append(f'command exited {done.returncode}; see stderr_tail in {out}')
    if record['repo_unchanged'] is False:
        changed = [line for line in after['status'] if line and line not in before['status']]
        if before['head'] != after['head']:
            changed.insert(0, f'HEAD moved {before["head"][:12]} -> {after["head"][:12]}')
        problems.append('the original checkout changed during the run: ' +
                        '; '.join(changed[:5] or ['file contents, refs or ignored files differ']))
    if skipped:
        notes.append(f'left out {len(skipped)} link(s) pointing outside the repo: ' + ', '.join(skipped[:5]))
    if before is None:
        notes.append('not a git checkout: whether the repo changed was NOT verified')
    return record, problems, notes


# ------------------------------------------------------------------ check

# ------------------------------------------------------------ visual beats
# Optional per-stage motion; the field reference is in the module docstring.
# Every beat is timed in stage progress p (0-1), so a frame at time t is a pure
# function of t. load() validates and normalizes "visual" once; unknown keys,
# kinds and fields are errors.

VISUAL_FIELDS = {
    'code': {'reveal', 'focus', 'replace'},
    'math': {'beats'},
    'diagram': {'nodes', 'edges', 'tokens', 'focus'},
}
TIMED = {'at', 'span', 'until'}
GRID_FIELDS = {'rows', 'row_labels', 'col_labels', 'highlight_row', 'shape'}
BEAT_FIELDS = {
    'formula': {'text'},
    'values': {'text'},
    'bars': {'values', 'labels'},
    'matrix': GRID_FIELDS,
    'heatmap': GRID_FIELDS,
    'sum': {'terms', 'result'},
}
NODE_STYLES = ('chip', 'text', 'value')
DIAGRAM_W, DIAGRAM_H = 740, 200
MATH_COLS = 68        # one canvas line at 18 px monospace
MAX_BEATS = 8
MAX_AT = 0.95         # latest start for any beat, node, edge, token, focus or replace
SPAN = 0.15           # default build time for anything with a span

# One numeric grammar for the schema and for grounding: 4, -0.5, .25, 7., 1e-3.
# A token is a number not glued to a letter, digit, underscore or dot, so q0,
# k_1 and 1.2.3 contain no numbers. Values are compared numerically.
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
NUMBER_FULL = re.compile(NUMBER)
# A token may end a sentence ("is 0.74.") but not run into more digits ("3.0.1").
NUMBER_TOKEN = re.compile(r'(?<![\w.])' + NUMBER + r'(?!\w|\.\d)')


def number_tokens(text):
    return NUMBER_TOKEN.findall(text)


def number_values(text):
    """Exact decimal values of the number tokens in text (no binary float rounding).

    Equal values match in any spelling (0.5, 0.50, .5 and 5e-1 are one value),
    but 0.42000000000000001 is not 0.42 and 9007199254740993 is not ...992.
    """
    return {Decimal(t) for t in number_tokens(text)}


def is_number(text):
    return isinstance(text, str) and NUMBER_FULL.fullmatch(text) is not None


MAX_DRAWN = 1e12  # bar and heatmap values must stay finite and exact enough to draw


def is_drawable(text, minimum=-MAX_DRAWN):
    return is_number(text) and minimum <= float(text) <= MAX_DRAWN


# A shape as the code prints it: (3, 2), [3, 2], torch.Size([3, 2]), 3x2 or 3 × 2.
SHAPE_TOKEN = re.compile(r'(?<![\w.])(?:[(\[]\s*(\d+)\s*,\s*(\d+)\s*,?\s*[)\]]|(\d+)\s*[x×]\s*(\d+)(?![\w.]))')


def shape_pairs(text):
    """Ordered (rows, cols) pairs printed as shapes in text."""
    return {(int(m[0] or m[2]), int(m[1] or m[3])) for m in SHAPE_TOKEN.findall(text)}


def _obj(x, where, allowed, required=()):
    if not isinstance(x, dict):
        raise ReelError(f'{where}: must be an object')
    extra = sorted(map(str, set(x) - allowed))
    if extra:
        raise ReelError(f'{where}: unknown field(s) {", ".join(extra)}')
    for key in required:
        if key not in x:
            raise ReelError(f'{where}: needs "{key}"')
    return x


def _num(x, where, name, lo, hi):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        raise ReelError(f'{where}: "{name}" must be a number from {lo:g} to {hi:g}')
    return float(x)


def _int(x, where, name, n):
    if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < n:
        raise ReelError(f'{where}: "{name}" must be an index below {n}')
    return x


def _str(x, where, name, limit):
    if not isinstance(x, str) or not x.strip() or '\n' in x or len(x) > limit:
        raise ReelError(f'{where}: "{name}" must be a one-line string of at most {limit} chars')
    return x


def _list(x, where, name, lo, hi):
    if not isinstance(x, list) or not lo <= len(x) <= hi:
        raise ReelError(f'{where}: "{name}" must be a list of {lo}-{hi} items')
    return x


def _strs(x, where, name, limit, lo, hi):
    return [_str(v, f'{where} {name}[{i}]', name, limit) for i, v in enumerate(_list(x, where, name, lo, hi))]


def _timing(x, where, span=SPAN, until=True):
    """at (default 0, at most MAX_AT), span (default SPAN) and an optional until after at."""
    at = _num(x.get('at', 0), where, 'at', 0, MAX_AT)
    out = {'at': at, 'span': _num(x.get('span', span), where, 'span', 0.01, 1)}
    if until:
        out['until'] = None if x.get('until') is None else _num(x['until'], where, 'until', at + 0.01, 1)
    return out


def _kind(x, where, name, allowed):
    kind = x.get(name) if isinstance(x, dict) else None
    if not isinstance(kind, str) or kind not in allowed:
        raise ReelError(f'{where}: "{name}" must be one of {", ".join(allowed)}')
    return kind


def _grid(b, where, numeric):
    rows = _list(b.get('rows'), where, 'rows', 1, 6)
    cols = None
    out = []
    for r, row in enumerate(rows):
        cells = _strs(row, f'{where} row {r}', 'cells', 8, 1, 6)
        if cols is not None and len(cells) != cols:
            raise ReelError(f'{where}: every row needs {cols} cells')
        cols = len(cells)
        if numeric and not all(map(is_drawable, cells)):
            raise ReelError(f'{where}: heatmap cells must be numbers such as 0.42, .5 or 1e-3 (at most 1e12 in size)')
        out.append(cells)
    labels = lambda key, n, limit: _strs(b[key], where, key, limit, n, n) if key in b else []
    hl = b.get('highlight_row')
    shape = None
    if 'shape' in b:  # shown in the callout only when declared; grounded like any other text
        shape = _str(b['shape'], where, 'shape', 16)
        dims = number_tokens(shape)
        if len(dims) != 2 or [Decimal(d) for d in dims] != [len(out), cols]:
            raise ReelError(f'{where}: "shape" must state the grid\'s {len(out)} rows and {cols} columns, e.g. "({len(out)}, {cols})"')
    return {'rows': out, 'row_labels': labels('row_labels', len(out), 10), 'col_labels': labels('col_labels', cols, 8),
            'highlight_row': None if hl is None else _int(hl, where, 'highlight_row', len(out)), 'shape': shape}


def parse_beat(b, where):
    kind = _kind(b, where, 'kind', BEAT_FIELDS)
    _obj(b, where, {'kind', 'label'} | TIMED | BEAT_FIELDS[kind])
    out = {'kind': kind, **_timing(b, where, 0.2 if kind == 'sum' else SPAN),
           'label': _str(b['label'], where, 'label', 32) if 'label' in b else ''}
    if kind in ('formula', 'values'):
        out['text'] = _str(b.get('text'), where, 'text', MATH_COLS)
    elif kind == 'bars':
        out['values'] = _strs(b.get('values'), where, 'values', 8, 1, 8)
        if not all(is_drawable(v, 0) for v in out['values']):
            raise ReelError(f'{where}: bar values must be non-negative numbers such as 0.42, .5 or 1e-3 (at most 1e12)')
        out['labels'] = _strs(b['labels'], where, 'labels', 8, len(out['values']), len(out['values'])) if 'labels' in b else []
    elif kind in ('matrix', 'heatmap'):
        out.update(_grid(b, where, kind == 'heatmap'))
    else:
        terms = _list(b.get('terms'), where, 'terms', 1, 4)
        out['terms'] = [_strs(t, f'{where} term {i}', 'term', 16, 2, 2) for i, t in enumerate(terms)]
        out['result'] = _str(b.get('result'), where, 'result', 24)
        if len(sum_text(out)) > MATH_COLS:
            raise ReelError(f'{where}: the weighted sum is {len(sum_text(out))} chars (max {MATH_COLS}); slice the vectors')
    return out


def sum_text(b):
    return ' + '.join(f'{w}·{v}' for w, v in b['terms']) + ' = ' + b['result']


def _code(item, w, code):
    _obj(item, w, VISUAL_FIELDS['code'])
    reveal = None
    if item.get('reveal') is not None:
        reveal = _timing(_obj(item['reveal'], f'{w} reveal', {'at', 'span'}), f'{w} reveal', until=False)
    focus = [{'at': _timing(_obj(f, w, {'at', 'line'}, ('line',)), w, until=False)['at'],
              'line': _int(f['line'], w, 'line', len(code))} for f in _list(item.get('focus', []), w, 'focus', 0, 9)]
    replace, lines = [], set()
    for r in _list(item.get('replace', []), w, 'replace', 0, 9):
        _obj(r, w, {'at', 'line', 'find', 'with'}, ('line', 'find', 'with'))
        line = _int(r['line'], w, 'line', len(code))
        find, new = _str(r['find'], w, 'find', CODE_COLS), _str(r['with'], w, 'with', 30)
        if line in lines or find not in code[line]:
            raise ReelError(f'{w}: each replace needs its own line and text found on that line')
        if len(code[line].replace(find, new, 1)) > CODE_COLS:
            raise ReelError(f'{w}: the replaced line would exceed {CODE_COLS} chars')
        lines.add(line)
        replace.append({'at': _timing(r, w, until=False)['at'], 'line': line, 'find': find, 'with': new})
    return {'reveal': reveal, 'focus': sorted(focus, key=lambda f: f['at']), 'replace': replace}


def _diagram(item, w):
    _obj(item, w, VISUAL_FIELDS['diagram'])
    nodes, ids = [], set()
    for i, nd in enumerate(_list(item.get('nodes'), w, 'nodes', 1, 16)):
        nw = f'{w} node {i}'
        _obj(nd, nw, {'id', 'label', 'x', 'y', 'style'} | TIMED, ('id', 'label', 'x', 'y'))
        nid = _str(nd['id'], nw, 'id', 24)
        if nid in ids:
            raise ReelError(f'{nw}: duplicate id {nid}')
        ids.add(nid)
        nodes.append({'id': nid, 'label': _str(nd['label'], nw, 'label', 18),
                      'style': _kind(dict(nd, style=nd.get('style', 'chip')), nw, 'style', NODE_STYLES),
                      'x': _num(nd['x'], nw, 'x', 0, DIAGRAM_W), 'y': _num(nd['y'], nw, 'y', 0, DIAGRAM_H),
                      **_timing(nd, nw)})

    def ref(v, ww, name):
        if not isinstance(v, str) or v not in ids:
            raise ReelError(f'{ww}: "{name}" must name a node id')
        return v
    edges = []
    for i, e in enumerate(_list(item.get('edges', []), w, 'edges', 0, 24)):
        ew = f'{w} edge {i}'
        _obj(e, ew, {'from', 'to'} | TIMED, ('from', 'to'))
        edges.append({'from': ref(e['from'], ew, 'from'), 'to': ref(e['to'], ew, 'to'), **_timing(e, ew)})
    tokens = []
    for i, k in enumerate(_list(item.get('tokens', []), w, 'tokens', 0, 8)):
        kw = f'{w} token {i}'
        _obj(k, kw, {'text', 'from', 'to'} | TIMED, ('text', 'from', 'to'))
        tokens.append({'text': _str(k['text'], kw, 'text', 18), 'from': ref(k['from'], kw, 'from'),
                       'to': ref(k['to'], kw, 'to'), **_timing(k, kw, 0.2)})
    focus = [{'at': _timing(_obj(f, w, {'at', 'node'}, ('node',)), w, until=False)['at'],
              'node': ref(f['node'], w, 'node')} for f in _list(item.get('focus', []), w, 'focus', 0, 16)]
    return {'nodes': nodes, 'edges': edges, 'tokens': tokens, 'focus': sorted(focus, key=lambda f: f['at'])}


def parse_visual(stage, where):
    """Validate and normalize a stage's optional "visual" object (called once, by load)."""
    item = stage.get('visual', {})
    w = f'{where} visual'
    _obj(item, w, set(VISUAL_FIELDS))
    if 'math' in item and 'diagram' in item:
        raise ReelError(f'{w}: use "math" or "diagram" in one stage, not both (split the stage)')
    out = {'code': None, 'math': None, 'diagram': None}
    if 'code' in item:
        out['code'] = _code(item['code'], f'{w}.code', stage.get('code', []))
    if 'math' in item:
        _obj(item['math'], f'{w}.math', VISUAL_FIELDS['math'], ('beats',))
        beats = _list(item['math']['beats'], f'{w}.math', 'beats', 1, MAX_BEATS)
        out['math'] = {'beats': [parse_beat(b, f'{w}.math beat {i}') for i, b in enumerate(beats)]}
    if 'diagram' in item:
        out['diagram'] = _diagram(item['diagram'], f'{w}.diagram')
    return out


def shown_strings(stage):
    """(where, text, whole_line) for every string a stage's visual puts on screen.

    For a code replacement the text is the numbers that the assembled line gains,
    so "x = 12" with "2" replaced by "3" must ground 13, not just 3.
    """
    visual, out = stage['visual'], []
    if visual['code']:
        code = stage.get('code', [])
        for r in visual['code']['replace']:
            old = code[r['line']]
            gained = Counter(number_tokens(old.replace(r['find'], r['with'], 1))) - Counter(number_tokens(old))
            out.append((f'code replace on line {r["line"]}', ' '.join(gained.elements()), False))
    for i, b in enumerate((visual['math'] or {}).get('beats', [])):
        w = f'math beat {i} ({b["kind"]})'
        out.append((w, b['label'], False))
        if b['kind'] == 'values':
            out.append((w, b['text'], True))
        elif b['kind'] == 'formula':
            out.append((w, b['text'], False))
        elif b['kind'] == 'bars':
            out += [(w, v, False) for v in b['values'] + b['labels']]
        elif b['kind'] in ('matrix', 'heatmap'):
            out += [(w, c, False) for row in b['rows'] for c in row] + [(w, x, False) for x in b['row_labels'] + b['col_labels']]
        else:
            out += [(w, x, False) for t in b['terms'] for x in t] + [(w, b['result'], False)]
    d = visual['diagram']
    if d:
        out += [(f'diagram node {n["id"]}', n['label'], False) for n in d['nodes']]
        out += [(f'diagram token {k["text"]}', k['text'], False) for k in d['tokens']]
    return [x for x in out if x[1]]


def ungrounded(text, captured):
    """Number tokens in text whose value is not among the captured values."""
    return [t for t in number_tokens(text) if Decimal(t) not in captured]


def output_at(visual):
    """When the captured output panel arrives: after the last beat has started settling."""
    ends = []
    if visual['math']:
        ends += [b['at'] + b['span'] for b in visual['math']['beats']]
    if visual['diagram']:
        d = visual['diagram']
        ends += [x['at'] + x['span'] for x in d['nodes'] + d['edges'] + d['tokens']]
    return min(0.85, max([0.3] + ends))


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
        s['visual'] = parse_visual(s, where)
        s['output_at'] = output_at(s['visual'])
    return spec


def stage_blocks(stdout):
    """Split capture output on '== stage: <id> ==' marker lines."""
    marks = list(STAGE_MARK.finditer(stdout))
    return {m.group(1): stdout[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(stdout)] for i, m in enumerate(marks)}


def norm(line):
    """Trim indentation and margins only; spaces inside a printed value are meaningful."""
    return line.strip()


def regular_file_under(root, rel, what):
    """Resolve rel against root, following links, and require a regular file inside root."""
    if Path(rel).is_absolute() or rel.startswith('~'):
        raise ReelError(f'{what} {rel} must be a relative path')
    root = Path(root).resolve()
    target = (root / rel).resolve()
    if not inside(target, root):
        raise ReelError(f'{what} {rel} resolves outside {root.name}/')
    if not target.is_file():
        raise ReelError(f'{what} {rel} is not a regular file')
    return target


CAPTURE_FIELDS = {'schema': str, 'command': list, 'returncode': int, 'stdout': str}


def read_capture(spec_path, ref):
    return validate_capture(regular_file_under(Path(spec_path).parent, ref, 'capture'), ref)


def validate_capture(path, ref):
    try:
        cap = json.loads(path.read_text())
    except ValueError as exc:
        raise ReelError(f'capture {ref} is not JSON: {exc}') from exc
    if not isinstance(cap, dict):
        raise ReelError(f'capture {ref} must be a JSON object written by `render_reel.py capture`')
    for key, kind in CAPTURE_FIELDS.items():
        if not isinstance(cap.get(key), kind) or isinstance(cap.get(key), bool):
            raise ReelError(f'capture {ref}: missing or invalid "{key}"')
    if cap['schema'] != 'reel-capture/1':
        raise ReelError(f'capture {ref} is not a reel-capture/1 record')
    if cap['returncode'] != 0:
        raise ReelError(f'capture command exited {cap["returncode"]}; fix the run before rendering')
    if cap.get('repo_unchanged') is False:
        raise ReelError('capture command changed the target repo')
    return cap


def capture_path(spec, spec_path):
    """Resolved capture path for output guards, or None when it cannot be resolved."""
    ref = spec.get('capture')
    if not isinstance(ref, str) or not ref:
        return None
    try:
        return regular_file_under(Path(spec_path).parent, ref, 'capture')
    except (ReelError, OSError):
        return None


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
            cap = read_capture(spec_path, cap_ref)
        except (OSError, ReelError) as exc:
            errors.append(str(exc))
    if cap is not None:
        if cap.get('repo_unchanged') is None:
            warnings.append('capture ran outside git: whether the target repo changed was not verified')
        blocks = stage_blocks(cap['stdout'])
        if not blocks:
            warnings.append('capture has no "== stage: <id> ==" markers; values are matched against all output, '
                            'not tied to their stage. Print a marker before each stage')
        for s in stages:
            text = blocks.get(s['id'], None if blocks else cap['stdout'])
            if text is None:
                errors.append(f'{s["id"]}: capture has no "== stage: {s["id"]} ==" block')
                continue
            lines = {norm(line) for line in text.splitlines()}
            if not any(norm(line) for line in s['after']):
                errors.append(f'{s["id"]}: "after" needs at least one non-blank captured line')
            for line in s.get('before', []) + s['after']:
                if norm(line) and norm(line) not in lines:
                    errors.append(f'{s["id"]}: shown value is not a complete line of captured output: {line.strip()!r}')
            captured = number_values(text)
            for where, shown, whole in shown_strings(s):
                if whole:
                    if norm(shown) not in lines:
                        errors.append(f'{s["id"]}: {where} is not a complete line of captured output: {shown.strip()!r}')
                    continue
                for tok in ungrounded(shown, captured):
                    errors.append(f'{s["id"]}: {where} shows {tok}, which is not a number in this stage\'s captured '
                                  'output; print the intermediate in the runner')
            shapes = shape_pairs(text)
            for i, beat in enumerate((s['visual']['math'] or {}).get('beats', [])):
                if beat.get('shape'):
                    pair = (len(beat['rows']), len(beat['rows'][0]))
                    if pair not in shapes:
                        errors.append(f'{s["id"]}: math beat {i} ({beat["kind"]}) shows shape {beat["shape"]!r}, but this stage '
                                      f'never prints the shape {pair} in that order; print x.shape in the runner')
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
        if s['duration'] < MIN_STAGE_SECONDS:
            errors.append(f'{sid}: {s["duration"]:g}s is too short to read; use at least {MIN_STAGE_SECONDS:g}s')
        words = len(s['narration'].split())
        if words / s['duration'] > WORDS_PER_SECOND:
            need = math.ceil(words / WORDS_PER_SECOND * 2) / 2
            errors.append(f'{sid}: {words} words in {s["duration"]:g}s is too fast; use >= {need:g}s or trim the narration')
        if Path(s['source']).is_absolute() or s['source'].startswith(('~', '/Users/', '/home/')):
            errors.append(f'{sid}: source must be repo-relative')
        elif repo is not None:
            try:
                target = regular_file_under(repo, s['source'], 'source')
            except ReelError as exc:
                errors.append(f'{sid}: {exc}')
            else:
                if s.get('symbol') and not re.search(r'\b' + re.escape(s['symbol'].split('.')[-1]) + r'\b', target.read_text(errors='replace')):
                    errors.append(f'{sid}: symbol {s["symbol"]} not found in {s["source"]}')
    return errors, warnings


def ligature_report(spec):
    found = {}
    for s in spec['stages']:
        for line in s.get('code', []) + s.get('before', []) + s['after'] + [x[1] for x in shown_strings(s)]:
            for seq in LIGATURE_PRONE:
                if seq in line:
                    found[seq] = found.get(seq, 0) + 1
    return found


# ------------------------------------------------------------------- srt

def timeline(spec):
    """(start, end, stage) windows: explicit for a narration-timing/1 spec, back to back for a reel."""
    if spec.get('schema') == TIMING_SCHEMA:
        return [(s['start'], s['end'], s) for s in spec['stages']]
    t, out = 0.0, []
    for s in spec['stages']:
        out.append((t, t + s['duration'], s))
        t += s['duration']
    return out


def total_duration(spec):
    return spec['duration'] if spec.get('schema') == TIMING_SCHEMA else sum(s['duration'] for s in spec['stages'])


# ----------------------------------------------------------- timing spec

TIMING_SCHEMA = 'narration-timing/1'
TIMING_FIELDS = {'schema', 'title', 'duration', 'stages'}
CUE_FIELDS = {'id', 'narration', 'start', 'end'}
MAX_SECONDS = 900     # narration track cap: 15 minutes of 24 kHz mono PCM is about 43 MB


def _seconds(x, where, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= MAX_SECONDS:
        raise ReelError(f'{where}: "{name}" must be a number of seconds from 0 to {MAX_SECONDS}')
    return float(x)


def load_timing(path):
    """Load a reel spec, or a narration-timing/1 spec for narrating an existing video.

    A timing spec lists stages with absolute [start, end) windows in seconds, in
    order and without overlap; gaps stay silent. It needs no HTML player. The
    normalized spec keeps "schema", so timeline() uses the explicit windows.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get('schema') != TIMING_SCHEMA:
        return load(path)
    return parse_timing(data)


def parse_timing(data):
    _obj(data, 'timing spec', TIMING_FIELDS)
    if data.get('schema') != TIMING_SCHEMA:
        raise ReelError(f'timing spec: "schema" must be "{TIMING_SCHEMA}"')
    stages = data.get('stages')
    if not isinstance(stages, list) or not 1 <= len(stages) <= 40:
        raise ReelError('timing spec: "stages" must list 1-40 narrated windows')
    out, ids, prev = [], set(), 0.0
    for i, st in enumerate(stages):
        where = f'timing stage {i}'
        _obj(st, where, CUE_FIELDS)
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
        out.append({'id': sid, 'narration': text, 'start': start, 'end': end})
    total = prev if data.get('duration') is None else _seconds(data['duration'], 'timing spec', 'duration')
    if total < prev:
        raise ReelError(f'timing spec: duration {total:g}s ends before the last window ({prev:g}s)')
    title = data.get('title', '')
    if not isinstance(title, str):
        raise ReelError('timing spec: "title" must be a string')
    return {'schema': TIMING_SCHEMA, 'title': title, 'stages': out, 'duration': total}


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


SRT_LITERAL = str.maketrans({'<': '\uff1c', '>': '\uff1e', '{': '\uff5b', '}': '\uff5d', '\\': '\uff3c'})


def srt_text(text):
    """Cue text that SRT readers show literally: no <b>/<font> tags, {\\an8} overrides or \\N breaks."""
    return text.translate(SRT_LITERAL)


def srt(spec, spans=None, lead=0.15, gap=0.1):
    """Each stage's narration becomes 1+ cues, split by length.

    Without `spans` cues fill the stage window minus a small lead and gap
    (scaled down for short stages). With measured speech spans (start, end)
    per stage, from reel_audio.py, cues follow the voice. Cues never leave
    their stage interval and never overlap after millisecond rounding.
    """
    cues = []
    for i, (start, end, s) in enumerate(timeline(spec)):
        if spans:
            a, b = max(start, spans[i][0]), min(end, spans[i][1])
        else:
            k = min(1.0, (end - start) / 4 / (lead + gap))
            a, b = start + lead * k, end - gap * k
        chunks = split_caption(srt_text(s['narration']))
        a_ms, b_ms = math.ceil(a * 1000), math.floor(b * 1000)
        if b_ms - a_ms < 200 * len(chunks):
            raise ReelError(f'{s["id"]}: {b - a:.2f}s is too short for {len(chunks)} subtitle cue(s); lengthen the stage')
        total = sum(len(c) for c in chunks)
        t, used = a_ms, 0
        for c in chunks:
            used += len(c)
            nxt = a_ms + (b_ms - a_ms) * used // total
            cues.append((t / 1000, nxt / 1000, c))
            t = nxt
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
 display:grid;grid-template-columns:780px 1fr;grid-template-rows:56px minmax(0,1fr) auto 108px;gap:0 28px;padding:24px 24px 0}
code,pre,.mono,.ntext{font-family:"SF Mono",Menlo,Consolas,"DejaVu Sans Mono",monospace;
 font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;font-kerning:none}
.title{grid-column:1/3;grid-row:1;font-size:22px;font-weight:700;white-space:nowrap;overflow:hidden;color:#3a4a5e}
.title small{font-weight:400;color:#6b7a8c;font-size:15px;margin-left:12px}
.left{grid-column:1;grid-row:2;display:flex;flex-direction:column;gap:12px;min-height:0;overflow:hidden}
.panel{background:#fff;border:2px solid #23344a;border-radius:12px;padding:10px 14px;overflow:hidden;flex:none}
.panel h3{margin:0 0 6px;font-size:14px;letter-spacing:.06em;text-transform:uppercase;color:#6b7a8c}
pre{margin:0;font-size:19px;line-height:1.45;white-space:pre;overflow:hidden}
pre span{display:block;padding:0 6px;border-radius:4px}
.hl{background:#fff1b8;box-shadow:inset 4px 0 #d49b00}
.chg{background:#dff5e7;box-shadow:inset 4px 0 #168052}
.old{color:#7b8794}
em.swap{font-style:normal}em.swap.on{background:#dff5e7;color:#0f6b43;border-radius:3px;box-shadow:0 0 0 2px #168052}
.visual .left{gap:10px}.visual .panel{padding:8px 12px}.visual .panel h3{font-size:12px;margin-bottom:3px}
.visual pre{font-size:16px;line-height:1.32}
#canvasBox{display:flex;flex-direction:column;flex:1 1 auto;min-height:0}
#canvas{flex:1;min-height:0;overflow:hidden;display:flex;flex-direction:column;gap:6px}
.beat{flex:none;white-space:nowrap;overflow:hidden}
.blabel{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:#6b7a8c}
.formula{font-size:18px;font-weight:700;color:#23344a}.vals{font-size:18px}
.bars{display:flex;gap:16px;align-items:flex-end;height:86px}
.bar{display:flex;flex-direction:column;align-items:center;justify-content:flex-end;width:64px;height:100%}
.bfill{width:38px;background:#3b7dd8;border-radius:4px 4px 0 0}.bval{font-size:15px;line-height:1.3}.blab{font-size:14px;line-height:1.3;color:#6b7a8c}
.grid{display:inline-grid;gap:2px 4px;font-size:17px}.cell{padding:1px 8px;border-radius:4px;text-align:right}
.rlab{color:#6b7a8c;text-align:left}.hrow{box-shadow:inset 0 0 0 2px #d49b00}
.sum{font-size:18px}.sum .w{color:#2d69bd;font-weight:700}.sum .result{color:#0f6b43;font-weight:700}
svg.diagram{width:100%;height:100%;min-height:0;display:block}
.node{fill:#fff;stroke:#23344a;stroke-width:2}.node.value{fill:#dff5e7;stroke:#168052}
.node.focus{fill:#fff1b8;stroke:#d49b00;stroke-width:3}.ntext{font-size:17px;fill:#172b45}
.edge{fill:none;stroke:#23344a;stroke-width:2;stroke-dasharray:1}.tok rect{fill:#2d69bd}.tok text{fill:#fff}
.right{grid-column:2;grid-row:2;overflow:hidden;display:flex;flex-direction:column;gap:14px;min-width:0;padding-top:4px}
.step{font-size:15px;color:#6b7a8c;letter-spacing:.06em;text-transform:uppercase}
.name{font-size:38px;font-weight:800;line-height:1.1;white-space:nowrap;overflow:hidden}
.path{font-size:17px;background:#eef2f7;border-radius:8px;padding:8px 10px;overflow-wrap:anywhere;hyphens:manual}
.role{font-size:22px;line-height:1.35;color:#23344a}
.callout{font-size:17px;line-height:1.35;background:#172b45;color:#fff;border-radius:10px;padding:10px 14px;
 white-space:pre-wrap;overflow-wrap:anywhere;overflow:hidden}.callout .shape{font-size:15px;color:#c9d6e6;margin-top:4px}
.caption{grid-column:1/3;grid-row:3;margin-top:10px;text-align:center;font-size:24px;line-height:1.3;color:#fff;
 background:rgba(23,43,69,.92);border-radius:8px;padding:6px 14px;display:none}
.captions .caption{display:block}
.strip{grid-column:1/3;grid-row:4;align-self:center;display:flex;gap:8px;list-style:none;margin:0;padding:0}
.strip li{flex:1;min-width:0;text-align:center;font-size:15px;padding:10px 4px;border-radius:8px;border:2px solid #c3ccd8;
 color:#6b7a8c;white-space:nowrap;overflow:hidden;background:#fff}
.strip li.done{border-color:#7aa892;color:#3d6b55;background:#f1f8f4}
.strip li.active{border-color:#23344a;background:#23344a;color:#fff;font-weight:700}
.controls{display:flex;gap:8px;align-items:center;max-width:__W__px;margin:12px auto}
.controls button{padding:8px 12px;border:1px solid #bac7d5;border-radius:6px;background:#f4f7fb;font:inherit;cursor:pointer}
.controls input{flex:1}
@media print{.controls{display:none}}'''

# Pure timing: every visual value is a function of (stage, p). No clock, no CSS
# transitions, so headless frame stepping reproduces any frame exactly. Tests run
# this function under Node without a browser.
TIMING_JS = r'''function reelTiming(D){
const starts=[];let acc=0;for(const s of D.stages){starts.push(acc);acc+=s.duration}const duration=acc;
const clamp=x=>Math.max(0,Math.min(1,x)),ease=x=>x*x*(3-2*x),prog=(p,at,span)=>ease(clamp((p-at)/span));
const vis=(p,b)=>b.until==null?prog(p,b.at,b.span):Math.min(prog(p,b.at,b.span),1-prog(p,b.until,0.06));
function locate(t){t=Math.max(0,Math.min(duration-1e-6,t));let i=D.stages.length-1;
 for(let j=0;j<starts.length;j++){if(t<starts[j]+D.stages[j].duration){i=j;break}}
 return {i,p:clamp((t-starts[i])/D.stages[i].duration)}}
function state(t){const {i,p}=locate(t),s=D.stages[i],v=s.visual,o={stage:i,id:s.id,p};
 o.output=prog(p,s.output_at,0.1);const c=v.code;
 o.typed=c&&c.reveal?clamp((p-c.reveal.at)/c.reveal.span):1;
 o.focus=s.highlight;if(c)for(const f of c.focus)if(p>=f.at)o.focus=[f.line];
 o.swapped=c?c.replace.filter(r=>p>=r.at).map(r=>r.line):[];
 o.beats=v.math?v.math.beats.map(b=>vis(p,b)):[];
 const d=v.diagram;o.nodes=d?d.nodes.map(n=>vis(p,n)):[];
 o.edges=d?d.edges.map(e=>({draw:prog(p,e.at,e.span),fade:vis(p,{at:e.at,span:0.01,until:e.until})})):[];
 o.tokens=d?d.tokens.map(k=>({vis:vis(p,{at:k.at,span:0.04,until:k.until}),along:prog(p,k.at,k.span)})):[];
 o.focusNode=null;if(d)for(const f of d.focus)if(p>=f.at)o.focusNode=f.node;
 o.formula=null;o.shape=null;
 if(v.math)for(const b of v.math.beats){if(p<b.at+b.span/2)continue;
  if(b.kind==='formula')o.formula=b.text;if((b.kind==='matrix'||b.kind==='heatmap')&&b.shape)o.shape=b.shape}
 return o}
// Stills: start, up to six mid-transform beats and the settled end per stage.
// Checks: every start, midpoint, settle, retirement and fade-out boundary, plus
// a point inside each interval between them, so short-lived overlap is caught.
function storyboard(){const stills=[],checks=[];D.stages.forEach((s,i)=>{const v=s.visual,mids=[],marks=[0.02,0.97];
 const timed=x=>{mids.push(Math.min(0.95,x.at+x.span/2));marks.push(x.at,x.at+x.span/2,x.at+x.span);
  if(x.until!=null)marks.push(x.until,x.until+0.03,x.until+0.06)};
 const instant=at=>{mids.push(Math.min(0.95,at+0.01));marks.push(at,at+0.01)};
 if(v.code){if(v.code.reveal)timed(v.code.reveal);for(const r of v.code.replace)instant(r.at);for(const f of v.code.focus)instant(f.at)}
 if(v.math)v.math.beats.forEach(timed);
 if(v.diagram){[...v.diagram.nodes,...v.diagram.edges,...v.diagram.tokens].forEach(timed);for(const f of v.diagram.focus)instant(f.at)}
 timed({at:s.output_at,span:0.1});
 const r2=x=>Math.round(x*100)/100,u=[...new Set(mids.map(r2))].sort((a,b)=>a-b);
 const pick=u.length<=6?u:Array.from({length:6},(_,k)=>u[Math.round(k*(u.length-1)/5)]);
 for(const p of [0.02,...pick,0.97])stills.push({t:starts[i]+p*s.duration,label:s.id+' p='+p.toFixed(2)});
 const m=[...new Set(marks.map(x=>Math.round(Math.max(0.001,Math.min(0.999,x))*1000)/1000))].sort((a,b)=>a-b);
 const all=m.flatMap((x,k)=>k?[(m[k-1]+x)/2,x]:[x]);
 for(const p of all)checks.push({t:starts[i]+p*s.duration,label:s.id+' p='+p.toFixed(3)})});
 return {stills,checks}}
return {starts,duration,locate,state,storyboard}}'''

JS = r'''(()=>{const D=JSON.parse(document.getElementById('reel-data').textContent);const T=reelTiming(D);
const $=id=>document.getElementById(id),scene=$('scene'),slider=$('t'),play=$('play'),NS='http://www.w3.org/2000/svg';
// Spec strings only ever become text nodes; attributes are numbers or fixed names.
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const sv=(tag,attrs)=>{const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);return e};
const q=new URLSearchParams(location.search);if(q.get('captions')==='1'||D.captions)scene.classList.add('captions');
let cur=-1,view=null,timer=null,t0=0,clock=0;
function fill(box,lines,cls){box.replaceChildren(...lines.map((l,j)=>el('span',cls(j),l||' ')))}
function codeLine(text,r){const span=el('span');if(!r){const a=document.createTextNode('');span.append(a);return {span,parts:[text],nodes:[a],r}}
 const k=text.indexOf(r.find),a=document.createTextNode(''),m=el('em','swap'),b=document.createTextNode('');span.append(a,m,b);
 return {span,parts:[text.slice(0,k),r.find,text.slice(k+r.find.length)],nodes:[a,m,b],r}}
function beat(b,cv){const box=el('div','beat'),o={box,b};box.dataset.qa='beat-'+b.kind;cv.append(box);
 if(b.label)box.append(el('div','blabel',b.label));
 if(b.kind==='formula'||b.kind==='values')box.append(el('div','mono '+(b.kind==='formula'?'formula':'vals'),b.text));
 else if(b.kind==='bars'){const row=el('div','bars');o.max=Math.max(1e-9,...b.values.map(Number));
  o.bars=b.values.map((v,j)=>{const col=el('div','bar'),f=el('div','bfill');col.append(el('div','bval mono',v),f,el('div','blab mono',b.labels[j]||''));row.append(col);return {f,x:Number(v)}});box.append(row)}
 else if(b.kind==='matrix'||b.kind==='heatmap'){const g=el('div','grid mono'),n=b.rows[0].length,lab=b.row_labels.length>0;
  g.style.gridTemplateColumns=(lab?'auto ':'')+'repeat('+n+',auto)';
  if(b.col_labels.length){if(lab)g.append(el('div','cell rlab',''));for(const c of b.col_labels)g.append(el('div','cell rlab',c))}
  const nums=b.rows.flat().map(Number),lo=Math.min(...nums),hi=Math.max(...nums);
  o.rows=b.rows.map((row,r)=>{const cells=[];if(lab)cells.push(el('div','cell rlab',b.row_labels[r]));
   for(const c of row){const e=el('div','cell'+(r===b.highlight_row?' hrow':''),c);
    if(b.kind==='heatmap'){const a=hi>lo?(Number(c)-lo)/(hi-lo):1;e.style.background='rgba(45,105,189,'+(0.12+0.68*a).toFixed(3)+')';if(a>0.6)e.style.color='#fff'}
    cells.push(e)}g.append(...cells);return cells});box.append(g)}
 else{const line=el('div','mono sum');o.items=[];b.terms.forEach(([w,v],j)=>{const t=el('span','term');
   if(j)t.append(el('span','op',' + '));t.append(el('span','w',w),document.createTextNode('·'+v));line.append(t);o.items.push(t)});
  const r=el('span','result',' = '+b.result);line.append(r);o.items.push(r);box.append(line)}
 return o}
function diagram(d,cv){const svg=sv('svg',{viewBox:'0 0 '+D.diagram[0]+' '+D.diagram[1],class:'diagram'});svg.dataset.qa='diagram';
 const defs=sv('defs',{}),mk=sv('marker',{id:'reel-arrow',viewBox:'0 0 10 10',refX:'9',refY:'5',markerWidth:'7',markerHeight:'7',orient:'auto'});
 mk.append(sv('path',{d:'M0 0L10 5L0 10z',fill:'#23344a'}));defs.append(mk);svg.append(defs);
 const box={},edges=[],nodes=[],tokens=[];
 for(const n of d.nodes){const w=n.style==='text'?n.label.length*10.4:n.label.length*10.4+26,h=34;box[n.id]={x:n.x,y:n.y,w,h}}
 const exit=(a,b)=>{const dx=b.x-a.x,dy=b.y-a.y,k=Math.min(dx?(a.w/2+4)/Math.abs(dx):1e9,dy?(a.h/2+4)/Math.abs(dy):1e9);return [a.x+dx*k,a.y+dy*k]};
 for(const e of d.edges){const A=box[e.from],B=box[e.to],[x1,y1]=exit(A,B),[x2,y2]=exit(B,A);
  const p=sv('path',{d:'M'+x1.toFixed(1)+' '+y1.toFixed(1)+'L'+x2.toFixed(1)+' '+y2.toFixed(1),pathLength:'1',class:'edge'});svg.append(p);edges.push(p)}
 for(const n of d.nodes){const g=sv('g',{}),b=box[n.id];let rect=null;
  if(n.style!=='text'){rect=sv('rect',{x:(n.x-b.w/2).toFixed(1),y:(n.y-b.h/2).toFixed(1),width:b.w.toFixed(1),height:b.h,rx:'8',class:'node '+n.style});g.append(rect)}
  const t=sv('text',{x:n.x,y:n.y+6,'text-anchor':'middle',class:'ntext'});t.textContent=n.label;g.append(t);svg.append(g);nodes.push({g,rect,t,n})}
 for(const k of d.tokens){const g=sv('g',{class:'tok'}),w=k.text.length*10.4+18,rect=sv('rect',{x:(-w/2).toFixed(1),y:'-14',width:w.toFixed(1),height:'28',rx:'14'});
  g.append(rect);const t=sv('text',{x:'0',y:'6','text-anchor':'middle',class:'ntext'});t.textContent=k.text;g.append(t);svg.append(g);
  tokens.push({g,rect,t,a:box[k.from],b:box[k.to]})}
 cv.append(svg);return {svg,edges,nodes,tokens}}
function draw(i){const s=D.stages[i],v=s.visual,canvas=!!(v.math||v.diagram);cur=i;view={};
 scene.classList.toggle('visual',canvas);
 view.lines=s.code.map((text,j)=>codeLine(text,v.code?v.code.replace.find(r=>r.line===j):null));
 $('code').replaceChildren(...view.lines.map(l=>l.span));view.chars=s.code.reduce((n,x)=>n+x.length,0);
 fill($('before'),s.before,()=>'old');$('beforeBox').style.display=s.before.length&&!canvas?'':'none';
 fill($('after'),s.after,j=>s.changed.includes(j)?'chg':'');
 $('step').textContent='Stage '+(i+1)+' of '+D.stages.length;$('name').textContent=s.name;
 $('path').textContent=s.symbol?s.source+' :: '+s.symbol:s.source;$('role').textContent=s.role;$('caption').textContent=s.narration;
 [...$('strip').children].forEach((li,j)=>li.className=j<i?'done':j===i?'active':'');
 const cv=$('canvas');cv.replaceChildren();$('canvasBox').style.display=canvas?'':'none';
 view.beats=v.math?v.math.beats.map(b=>beat(b,cv)):[];view.diagram=v.diagram?diagram(v.diagram,cv):null}
// Chips follow the rendered label width, so a fallback font cannot spill out of its box.
function fit(rect,text,cx,pad){const w=text.getBBox().width;if(w>0){rect.setAttribute('x',(cx-(w+pad)/2).toFixed(1));rect.setAttribute('width',(w+pad).toFixed(1))}}
function apply(o){let budget=Math.round(view.chars*o.typed);
 view.lines.forEach((l,j)=>{l.span.className=o.focus.includes(j)?'hl':'';const parts=l.parts.slice(),on=l.r&&o.swapped.includes(j);
  if(on)parts[1]=l.r.with;let shown='';parts.forEach((x,k)=>{const n=Math.max(0,Math.min(x.length,budget));budget-=l.parts[k].length;
   const text=x.slice(0,on&&k===1&&n>0?x.length:n);l.nodes[k].textContent=text;shown+=text});
  if(l.r)l.nodes[1].className='swap'+(on?' on':'');if(!shown)l.nodes[0].textContent=' '});
 $('afterBox').style.opacity=o.output.toFixed(3);
 view.beats.forEach((x,j)=>{const a=o.beats[j];x.box.style.display=a>0?'':'none';
  x.box.style.opacity=x.bars||x.rows||x.items?Math.min(1,a*3).toFixed(3):a.toFixed(3);
  if(x.bars)x.bars.forEach(b=>b.f.style.height=(b.x/x.max*44*a).toFixed(2)+'px');
  if(x.rows)x.rows.forEach((cells,r)=>{const v=Math.max(0,Math.min(1,a*x.rows.length-r));for(const c of cells)c.style.opacity=v.toFixed(3)});
  if(x.items)x.items.forEach((e,k)=>e.style.opacity=Math.max(0,Math.min(1,a*x.items.length-k)).toFixed(3))});
 const d=view.diagram;if(d){d.nodes.forEach((x,j)=>{const a=o.nodes[j],n=x.n,k=(0.85+0.15*a).toFixed(3);
   x.g.style.opacity=a.toFixed(3);x.g.setAttribute('transform','translate('+n.x+' '+n.y+') scale('+k+') translate('+(-n.x)+' '+(-n.y)+')');
   if(x.rect){x.rect.setAttribute('class','node '+n.style+(o.focusNode===n.id?' focus':''));fit(x.rect,x.t,n.x,26)}});
  d.edges.forEach((p,j)=>{const e=o.edges[j];p.style.strokeDashoffset=(1-e.draw).toFixed(4);p.style.opacity=(e.draw>0?e.fade:0).toFixed(3);
   if(e.draw>=0.98)p.setAttribute('marker-end','url(#reel-arrow)');else p.removeAttribute('marker-end')});
  d.tokens.forEach((x,j)=>{fit(x.rect,x.t,0,18);const k=o.tokens[j],X=x.a.x+(x.b.x-x.a.x)*k.along,Y=x.a.y+(x.b.y-x.a.y)*k.along;
   x.g.style.opacity=k.vis.toFixed(3);x.g.setAttribute('transform','translate('+X.toFixed(1)+' '+Y.toFixed(1)+')')})}
 const call=$('callout');call.style.display=o.formula||o.shape?'':'none';$('formula').textContent=o.formula||'';
 $('shape').textContent=o.shape?'shape '+o.shape:'';$('shape').style.display=o.shape?'':'none'}
function seek(t){clock=Math.max(0,Math.min(T.duration,t));const o=T.state(t);if(o.stage!==cur)draw(o.stage);apply(o);slider.value=clock;return o.stage}
function stop(){cancelAnimationFrame(timer);timer=null;play.textContent='Play'}
function tick(now){seek((now-t0)/1000);if(clock>=T.duration-0.01){stop();return}timer=requestAnimationFrame(tick)}
play.onclick=()=>{if(timer){stop();return}if(clock>=T.duration-0.01)clock=0;t0=performance.now()-clock*1000;play.textContent='Pause';timer=requestAnimationFrame(tick)};
slider.max=T.duration;slider.oninput=()=>{stop();seek(Number(slider.value))};
const settled=i=>T.starts[i]+D.stages[i].duration*0.97;
$('prev').onclick=()=>{stop();seek(settled(Math.max(0,cur-1)))};$('next').onclick=()=>{stop();seek(settled(Math.min(D.stages.length-1,cur+1)))};
function qa(){const out=[],box=e=>e.getBoundingClientRect(),id=D.stages[cur].id,add=(element,problem)=>out.push({stage:id,element,problem});
 for(const e of scene.querySelectorAll('[data-qa]')){if(e.offsetParent===null&&e.tagName!=='svg')continue;
  if(e.scrollWidth>e.clientWidth+1)add(e.dataset.qa,'clipped horizontally');
  if(e.scrollHeight>e.clientHeight+1)add(e.dataset.qa,'clipped vertically')}
 for(const e of scene.querySelectorAll('pre,.mono,.ntext')){const cs=getComputedStyle(e);
  if(cs.fontVariantLigatures!=='none'||!/"liga" 0/.test(cs.fontFeatureSettings)||!/"calt" 0/.test(cs.fontFeatureSettings)){
   add(e.id||e.className.baseVal||e.className,'font ligatures are not disabled');break}}
 const zones=['.left','.right','.strip'].map(s=>box(scene.querySelector(s)));
 for(let a=0;a<zones.length;a++)for(let b=a+1;b<zones.length;b++){const A=zones[a],B=zones[b];
  if(A.left<B.right-1&&B.left<A.right-1&&A.top<B.bottom-1&&B.top<A.bottom-1)add('zones','layout zones overlap')}
 const cap=$('caption');if(cap.offsetParent!==null){const C=box(cap);
  for(const e of scene.querySelectorAll('.left pre span,.left h3,.beat,.right>*')){const r=box(e);
   if(r.width&&r.height&&r.left<C.right-1&&C.left<r.right-1&&r.top<C.bottom-1&&C.top<r.bottom-1){add('caption','caption covers content');break}}}
 const S=box(scene);for(const e of scene.querySelectorAll('[data-qa]')){const r=box(e);
  if(e.offsetParent!==null&&(r.right>S.right+1||r.bottom>S.bottom+1))add(e.dataset.qa,'outside the frame')}
 const cvb=box($('canvas'));for(const e of scene.querySelectorAll('#canvas .beat')){const r=box(e);
  if(e.style.display!=='none'&&r.height&&r.bottom>cvb.bottom+1){add(e.dataset.qa,'beat runs past the canvas');break}}
 if(view.diagram)for(const x of [...view.diagram.nodes,...view.diagram.tokens]){if(!x.rect)continue;const r=box(x.rect),q=box(x.t);
  if(q.width&&(q.left<r.left-1||q.right>r.right+1)){add('diagram','diagram label wider than its chip');break}}
 if(view.diagram){const R=box(view.diagram.svg);for(const x of [...view.diagram.nodes.map(n=>n.g),...view.diagram.tokens.map(k=>k.g)]){const r=box(x);
   if(r.width&&(r.left<R.left-1||r.right>R.right+1||r.top<R.top-1||r.bottom>R.bottom+1)){add('diagram','diagram node outside the canvas');break}}}
 return out}
const board=T.storyboard();
window.explainTrace={duration:T.duration,width:D.width,height:D.height,frameCount:D.stages.length,seek,qa,state:T.state,
 storyboard:board.stills.map(b=>b.t),storyboardLabels:board.stills.map(b=>b.label),
 qaSamples:board.checks.map(b=>b.t),qaLabels:board.checks.map(b=>b.label)};
seek(settled(0));})();'''


def changed_lines(before, after):
    old = {line.strip() for line in before}
    return [i for i, line in enumerate(after) if line.strip() not in old]


def player_data(spec, captions=False):
    """The JSON the player reads: normalized stages, visual beats and frame size."""
    stages = []
    for s in spec['stages']:
        stages.append({k: s.get(k) for k in ('id', 'name', 'source', 'symbol', 'role', 'narration', 'duration')} |
                      {'code': s.get('code', []), 'highlight': s.get('highlight', []), 'before': s.get('before', []),
                       'after': s['after'], 'changed': s.get('changed', changed_lines(s.get('before', []), s['after'])),
                       'visual': s['visual'], 'output_at': s['output_at']})
    return {'stages': stages, 'width': WIDTH, 'height': HEIGHT, 'diagram': [DIAGRAM_W, DIAGRAM_H], 'captions': captions}


def render(spec, captions=False):
    data = player_data(spec, captions)
    e = lambda x: html.escape(str(x), quote=True)
    sub = ' · '.join(x for x in (spec.get('repo_label', ''), 'measured from one real run') if x)
    strip = ''.join(f'<li data-qa="strip-{e(s["id"])}">{e(s.get("label", s["name"]))}</li>' for s in spec['stages'])
    body = f'''<div id="scene" role="img" aria-label="{e(spec["title"])}">
<div class="title" data-qa="title">{e(spec["title"])}<small>{e(sub)}</small></div>
<div class="left" data-qa="left-zone">
 <div class="panel" data-qa="code-panel"><h3>Code</h3><pre id="code" data-qa="code"></pre></div>
 <div class="panel" id="beforeBox" data-qa="before-panel"><h3>Input</h3><pre id="before" data-qa="before"></pre></div>
 <div class="panel" id="canvasBox" data-qa="canvas-panel"><h3>Worked step (captured values)</h3><div id="canvas" data-qa="canvas"></div></div>
 <div class="panel" id="afterBox" data-qa="after-panel"><h3>Output (captured)</h3><pre id="after" data-qa="after"></pre></div>
</div>
<div class="right" data-qa="right-zone"><div class="step" id="step"></div><div class="name" id="name" data-qa="name"></div>
 <div class="path mono" id="path" data-qa="path"></div><div class="role" id="role" data-qa="role"></div>
 <div class="callout" id="callout" data-qa="callout"><div class="mono" id="formula"></div><div class="shape mono" id="shape"></div></div></div>
<ol class="strip" id="strip">{strip}</ol>
<div class="caption" id="caption" data-qa="caption"></div>
</div>
<div class="controls"><button id="prev">Previous</button><button id="play">Play</button><button id="next">Next</button>
<label for="t">Time</label><input id="t" type="range" min="0" step="0.01" value="0"></div>'''
    # Every "<" becomes \u003c so source text such as <!-- or <script cannot change how the block parses.
    payload = safe_json(data)
    css = CSS.replace('__W__', str(WIDTH)).replace('__H__', str(HEIGHT))
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(spec["title"])}</title><style>{css}</style></head><body>{body}'
            f'<script id="reel-data" type="application/json">{payload}</script><script>{TIMING_JS}\n{JS}</script></body></html>\n')


# ---------------------------------------------------- tiers 2 and 3 helpers

def safe_json(obj):
    """JSON for a <script type="application/json"> block: every "<" becomes \\u003c,
    so captured text such as </script>, <!-- or <script cannot end or change the block."""
    return json.dumps(obj, ensure_ascii=False).replace('<', '\\u003c')


def json_strings(obj, where='$'):
    """(path, text) for every string value in a JSON document; numbers are layout or timing."""
    if isinstance(obj, str):
        yield where, obj
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from json_strings(v, f'{where}[{i}]')
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from json_strings(v, f'{where}.{k}')


def capture_numbers(capture_file, stages):
    """Numbers printed in the named stage blocks (all output when no stage is named)."""
    cap = validate_capture(Path(capture_file), Path(capture_file).name)
    if not stages:
        return number_values(cap['stdout']), ['no --stage given: numbers are matched against all captured output']
    blocks = stage_blocks(cap['stdout'])
    missing = [x for x in stages if x not in blocks]
    if missing:
        raise ReelError(f'capture has no block for stage(s) {", ".join(missing)}')
    return set().union(*(number_values(blocks[x]) for x in stages)), []


def shown_json(obj):
    """The parts of a JSON document that appear on screen.

    For a narration-timing/1 spec that is the title and each narration (ids,
    times and the schema identifier are never shown); anything else counts whole.
    """
    if isinstance(obj, dict) and obj.get('schema') == TIMING_SCHEMA:
        spec = parse_timing(obj)
        return {'title': spec['title'], 'stages': [{'narration': st['narration']} for st in spec['stages']]}
    return obj


def ground_errors(obj, captured):
    return [f'{where} shows {tok}, which is not a number in the captured stage output'
            for where, text in json_strings(obj) for tok in ungrounded(text, captured)]


SCENE_BLOCK = '<script id="{}" type="application/json">'


def fill_scene(template, blocks):
    """Replace the content of each named JSON block in a bespoke scene template."""
    for name, obj in blocks.items():
        pattern = re.compile(re.escape(SCENE_BLOCK.format(name)) + r'(.*?)</script>', re.S)
        found = pattern.findall(template)
        if len(found) != 1:
            raise ReelError(f'template needs exactly one {SCENE_BLOCK.format(name)} block')
        payload = safe_json(obj)
        template = pattern.sub(lambda m: SCENE_BLOCK.format(name) + '\n' + payload + '\n</script>', template, count=1)
    return template


# ------------------------------------------------------------------ main

def report(errors, warnings):
    for w in warnings:
        print(f'WARN  {w}', file=sys.stderr)
    for e in errors:
        print(f'ERROR {e}', file=sys.stderr)


def guard_repo(errors, repo, outputs, allow):
    if repo and not allow:
        roots = (Path(repo).resolve(), repo_root(repo))
        for target in filter(None, outputs):
            if any(inside(target, root) for root in roots):
                errors.append(f'{target} is inside the target repo; write review output to a temp or explicit folder')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('capture', help='run the real code once in a scratch copy; record stdout and repo state')
    c.add_argument('--repo', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--timeout', type=int, default=600)
    c.add_argument('--in-place', action='store_true', help='run in the original checkout instead of a scratch copy (detection only)')
    c.add_argument('--allow-non-git', action='store_true', help='allow a folder that is not a git checkout; no-change cannot be verified')
    c.add_argument('--force', action='store_true', help='replace an existing capture file')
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
    r.add_argument('--force', action='store_true', help='replace existing output files')
    s = sub.add_parser('srt', help='write subtitles from narration and stage timing')
    s.add_argument('spec', type=Path)
    s.add_argument('-o', '--out', type=Path, required=True)
    s.add_argument('--repo', type=Path, help='target repo: refuse output inside it')
    s.add_argument('--allow-repo-output', action='store_true')
    s.add_argument('--force', action='store_true', help='replace an existing file')
    g = sub.add_parser('ground', help='check every number in a JSON file (tier 2 scene data, tier 3 spec) against a capture')
    g.add_argument('file', type=Path)
    g.add_argument('--capture', type=Path, required=True)
    g.add_argument('--stage', action='append', default=[], help='stage block to match (repeatable; default: all output)')
    b = sub.add_parser('scene', help='fill a bespoke scene template with data and timing, HTML-safely')
    b.add_argument('template', type=Path)
    b.add_argument('-o', '--out', type=Path, required=True)
    b.add_argument('--data', type=Path, required=True, help='JSON object for the scene-data block')
    b.add_argument('--timing', type=Path, help='narration-timing/1 spec for the scene-timing block')
    b.add_argument('--capture', type=Path, help='also ground every number in the data and timing strings')
    b.add_argument('--stage', action='append', default=[])
    b.add_argument('--repo', type=Path, help='target repo: refuse output inside it')
    b.add_argument('--allow-repo-output', action='store_true')
    b.add_argument('--force', action='store_true', help='replace an existing file')
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'ground':
            captured, warnings = capture_numbers(args.capture, args.stage)
            doc = shown_json(json.loads(args.file.read_text()))
            errors = ground_errors(doc, captured)
            report(errors, warnings)
            if errors:
                return 1
            count = sum(len(number_tokens(t)) for _, t in json_strings(doc))
            print(f'ok: {count} shown numbers in {args.file.name} are in the captured output')
            return 0
        if args.cmd == 'scene':
            data = json.loads(args.data.read_text())
            if not isinstance(data, dict):
                raise ReelError('--data must hold a JSON object')
            blocks = {'scene-data': data}
            if args.timing:
                blocks['scene-timing'] = parse_timing(json.loads(args.timing.read_text()))
            errors, warnings = [], []
            if args.capture:
                captured, warnings = capture_numbers(args.capture, args.stage)
                errors = ground_errors({k: shown_json(v) for k, v in blocks.items()}, captured)
            guard_repo(errors, args.repo, [args.out], args.allow_repo_output)
            check_outputs([args.out], [args.template, args.data, args.timing, args.capture], args.force)
            report(errors, warnings)
            if errors:
                return 1
            write_output(args.out, fill_scene(args.template.read_text(), blocks), args.force)
            print(f'wrote {args.out}; export stills with export_trace_video.mjs --stills-dir and inspect them')
            return 0
        if args.cmd == 'capture':
            command = args.command[1:] if args.command[:1] == ['--'] else args.command
            if not command:
                ap.error('give the command after --, for example: -- python /tmp/reel/run_stages.py')
            record, problems, notes = capture(args.repo, command, args.out, args.timeout, args.in_place,
                                              args.allow_non_git, args.force)
            for n in notes:
                print(f'WARN  {n}', file=sys.stderr)
            for p in problems:
                print(f'ERROR {p}', file=sys.stderr)
            if not problems:
                print(f'captured {len(record["stdout"].splitlines())} output lines in a {record["ran_in"]}; '
                      f'original checkout unchanged: {record["repo_unchanged"]}')
            return 1 if problems else 0
        spec = load(args.spec)
        if args.cmd == 'srt':
            errors = []
            guard_repo(errors, args.repo, [args.out], args.allow_repo_output)
            check_outputs([args.out], [args.spec, capture_path(spec, args.spec)], args.force)
            report(errors, [])
            if errors:
                return 1
            write_output(args.out, srt(spec), args.force)
            print(f'wrote {args.out}')
            return 0
        errors, warnings = check(spec, args.spec, getattr(args, 'repo', None))
        if args.cmd == 'render':
            guard_repo(errors, args.repo, [args.out, args.srt], args.allow_repo_output)
            check_outputs([args.out, args.srt], [args.spec, capture_path(spec, args.spec)], args.force)
        report(errors, warnings)
        if errors:
            return 1
        lig = ligature_report(spec)
        if args.cmd == 'check':
            total = sum(st['duration'] for st in spec['stages'])
            print(f'ok: {len(spec["stages"])} stages, {total:g}s; ligature-prone sequences (rendered literally): {lig or "none"}')
            return 0
        subtitles = srt(spec) if args.srt else None
        write_output(args.out, render(spec, args.captions), args.force)
        if args.srt:
            write_output(args.srt, subtitles, args.force)
        print(f'wrote {args.out}' + (f' and {args.srt}' if args.srt else '') + '; inspect storyboard stills before the final render')
        return 0
    except (ReelError, OSError, ValueError) as exc:
        print(f'ERROR {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
