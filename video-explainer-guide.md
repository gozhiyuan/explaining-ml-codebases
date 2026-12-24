# Narrated pipeline reels and review explainers

Read this when the user asks for a short video walkthrough of a pipeline, an
onboarding clip, or a visual explainer for a code review or design discussion.
It builds on [visual-guide.md](visual-guide.md): the same storyboard, evidence
and render-inspection rules apply.

A **pipeline reel** is a 15-60 second whiteboard explainer. One tiny real
input moves through the repo's stages in execution order. Each frame shows the
code that runs, the value it produced, where that code lives and the stage's
place in the pipeline. Narration and subtitles are optional.

| Question | Choose |
|---|---|
| "What happens to one input, stage by stage, and where is the code?" | Pipeline reel |
| A mathematical transformation, tensor geometry, attention weights | Manim scene ([visual-guide.md](visual-guide.md#math-and-model-videos-are-data-driven-diagrams)) |
| Many interacting state changes (scheduler, cache, request lifecycle) | Trace player, then optional MP4 |
| One relationship that a still image explains | SVG figure, no video |

A reel complements a Manim scene. It does not replace a worked figure in the
docs. Do not make one when the pipeline is a single function call.

## Three tiers, one pipeline

When motion or math is the point, do not ship a static slide deck. Pick the
lowest tier that shows the idea moving:

| Tier | Build | Use for |
|---|---|---|
| 1. Animated reel | `render_reel.py` spec with `visual` beats (section 2b) | Stage-by-stage pipelines with worked math, matrices, softmax bars, flow diagrams |
| 2. Bespoke scene | Your own standalone HTML/SVG/Canvas page that implements `window.explainTrace`; start from `assets/explain-trace-scene.html` and fill it with `render_reel.py scene` (section 2b) | A transition the declarative beats cannot express |
| 3. Narrated Manim | An existing Manim MP4 plus a `narration-timing/1` spec (section 5) | Geometry and continuous math that Manim already renders |

All three share the same rules: every shown value comes from a captured run,
storyboard stills are inspected before the final render, audio is checked and
reported honestly, and review mode never touches the target repo. Tiers 1 and
2 export through `export_trace_video.mjs`; all three use `reel_audio.py` for
voiceover, subtitles and verification.

## Workflow

```
- [ ] 1. Pick the golden path stages (2-8) and ONE tiny concrete input
- [ ] 2. Write a stage runner outside the repo; capture one real run
- [ ] 3. Write reel.json from the captured output; run `check`
- [ ] 4. Render the player; save storyboard stills; inspect every still
- [ ] 5. (optional) Export MP4, synthesize narration, mux, verify audio
- [ ] 6. Confirm the target repo is unchanged; write the handoff summary
```

Helpers (stdlib-only Python unless noted):

- `scripts/render_reel.py`: `capture`, `check`, `render`, `srt`.
- `scripts/export_trace_video.mjs`: storyboard stills (`--stills-dir`) or MP4.
  Needs Node.js, Playwright 1.48 or newer (for WebSocket blocking) and a
  browser; MP4 also needs FFmpeg.
- `scripts/reel_audio.py`: `tts`, `mux`, `verify`. Every engine is optional.
- `scripts/fetch_kokoro.py`: opt-in download of pinned voice model files.

## 1. Ground every frame in real execution

Run the repo's actual code once on one tiny input. Every value on screen comes
from that run's output, never from reasoning about what the code "would" print.
If the path cannot run (GPU, large weights, missing service), do not make a
reel of it; make a source-reading figure labeled `illustrative` instead, or
run the largest real sub-path that fits on CPU.

Write a short **stage runner** outside the target repo (for example
`/tmp/reel-<topic>/run_stages.py`). It imports the repo's own functions, feeds
them the input, and prints each stage's input and output after a marker line:

```python
# run_stages.py: lives outside the repo; imports the repo's real code
import sys; sys.path.insert(0, ".")
from toypipe.pipeline import tokenize, embed
text = "hi there"
print("== stage: tokenize ==")
print(repr(text)); ids = tokenize(text); print(ids)
print("== stage: embed ==")
print(ids); rows = embed(ids); print(rows)
```

Print shapes, slices or summaries that a frame can hold, for example
`x.shape`, `x[0, :4]`, or `sorted(d)[:5]`. Fix the seed. Then capture it:

```bash
python "$SKILL_DIR/scripts/render_reel.py" capture --repo <repo> \
  --out /tmp/reel-<topic>/capture.json -- python /tmp/reel-<topic>/run_stages.py
```

`capture` follows the scratch-copy rule in SKILL.md ("Run the real thing when
it is small"). It copies the working tree (tracked files with their local
edits, plus untracked files that are not ignored; no `.git` folder or pointer file in any letter case) into a temporary
folder and runs the command there, with `PYTHONDONTWRITEBYTECODE=1`. Ignored
inputs such as local data or weights are not copied: have the runner read them
by absolute path. Symlinks into the repo point into the copy; symlinks leading
outside it are left out and listed in the capture's `links_left_out`. The capture records the command, commit, exit code and
stdout.

As a second line of defence it fingerprints the original checkout before and
after the run: HEAD, refs, `git status` including ignored files, the tracked
diff, the repo's git config, `info/` and hooks, and the size and timestamp of
every untracked or ignored file. Git runs with optional locks off, so the check
does not touch the index, and with hooks, fsmonitor, external diff tools,
filter drivers, submodule diffs, lazy fetches and every transport disabled, so
no repo-configured command runs. Each checked-out submodule is fingerprinted
the same way on its own. Output guards use the checkout's root even when
`--repo` names a subfolder, and the capture JSON counts as an input that no
output may replace. A changed
fingerprint or a git query that fails is an error. `--in-place` runs in the
original checkout instead (detection only, for code that needs `.git`). A
folder that is not a git checkout needs `--allow-non-git`. In that case the
capture records that "nothing changed" was not verified. `capture` refuses to
write inside the repo or replace an existing file unless `--force` is given.

## 2. Write the reel spec

```json
{
  "title": "Toy pipeline: one sentence to one vector",
  "repo_label": "toyrepo @ 5a732fc",
  "capture": "capture.json",
  "stages": [
    {"id": "tokenize", "name": "Tokenize", "label": "Tokenize",
     "source": "toypipe/pipeline.py", "symbol": "tokenize",
     "role": "Turns text into integer IDs, one per word.",
     "code": ["def tokenize(text):", "    return [len(word) for word in text.split()]"],
     "highlight": [1],
     "before": ["'hi there'"], "after": ["[2, 5]"],
     "narration": "First, each word becomes its length, so the sentence becomes two IDs.",
     "duration": 7},
    {"id": "embed", "name": "Embed", "label": "Embed",
     "source": "toypipe/pipeline.py", "symbol": "embed",
     "role": "Expands each ID into a two-number row.",
     "code": ["def embed(ids):", "    return [[i, i * 2] for i in ids]"],
     "highlight": [1],
     "before": ["[2, 5]"], "after": ["[[2, 4], [5, 10]]"],
     "narration": "Next, each ID becomes a row holding the ID and twice the ID.",
     "duration": 8}
  ]
}
```

- `id` matches the runner's `== stage: <id> ==` marker. Each `before`/`after`
  line must equal a complete line of that stage's captured block, ignoring only
  indentation and trailing spaces, so `12` does not match a captured `123` and
  `'hi there'` does not match `'hi  there'`. Every stage needs at least one
  non-blank `after` line. Without
  markers, lines are matched against all output and `check` warns that values
  are not tied to their stage.
- `capture` is a relative path that stays inside the spec's folder.
- `code` is a short excerpt of the real source (at most 9 lines, 62 columns,
  no tabs). `highlight` marks the line that does the work.
- Output lines that are new compared with `before` get a change highlight
  automatically; override with `"changed": [indexes]`.
- `source` is repo-relative and must resolve to a regular file inside the
  repo (links leading outside are refused); `symbol` must appear in it
  (`check --repo`).
- `label` is the short name for the progress strip. `role` is one sentence.
- Each stage lasts at least 1.5 s, and narration stays below about 2.7 words
  per second of `duration`.

```bash
python "$SKILL_DIR/scripts/render_reel.py" check /tmp/reel-<topic>/reel.json --repo <repo>
```

`check` fails on values missing from the capture (including any number shown by
a visual beat), a malformed, failed or mutating capture,
lines that would be clipped, labels too long for the strip, missing sentence
punctuation, narration too fast for its stage, and missing source files or
symbols. It lists the ligature-prone sequences (`->`, `!=`, `?:`, `::`,
`=>`) that the player must render literally.

## 2b. Animated beats and worked math

A stage may add a `visual` object: an optional `code` part plus either `math`
or `diagram`. Times are fractions of the stage (`p`, 0 at its start, 1 at its
end) and use one vocabulary everywhere: `at` starts an item, `span` is how
long it takes to build (default 0.15) and `until` retires it. Motion is a pure
function of time inside `seek(t)`, so every exported frame is exact. One
worked example:

```json
"visual": {
  "code": {"reveal": {"at": 0, "span": 0.1}, "focus": [{"at": 0.35, "line": 4}],
           "replace": [{"at": 0.22, "line": 3, "find": "[dot(q, k) for k in rows]", "with": "[1.0, 0.0, 1.0]"}]},
  "math": {"beats": [
    {"kind": "formula", "text": "score_j = q0 · k_j", "at": 0.05, "until": 0.35},
    {"kind": "values", "label": "scores for q0", "text": "scores [1.0, 0.0, 1.0]", "at": 0.15, "until": 0.58},
    {"kind": "bars", "label": "softmax weights", "values": ["0.42", "0.16", "0.42"], "labels": ["the", "cat", "sat"], "at": 0.4},
    {"kind": "sum", "terms": [["0.42", "[1.0, 0.0]"], ["0.16", "[0.0, 1.0]"], ["0.42", "[1.0, 1.0]"]],
     "result": "[0.84, 0.58]", "at": 0.6, "span": 0.2}]}
}
```

The full field reference (beat kinds, matrix and heatmap fields, diagram
nodes, edges and tokens, limits) is in `python render_reel.py --help`.

**Grounding.** Print every intermediate inside the stage's block of the runner
output, for example `print("scores", [round(s, 2) for s in scores])`. `check`
rejects a `values` beat that is not a complete captured line, and any number
shown anywhere else (formulas, labels, bars, cells, sums, nodes, tokens, and
the numbers a code `replace` adds to its line) that is not printed in that
stage's block. A number printed by another stage does not count. Numbers are
read by one lexer, so `.25`, `7.`, `-0.5` and `1e-3` are checked like `0.42`,
and compared as exact decimals: `0.5` matches a printed `0.50`, but
`0.42000000000000001` does not match `0.42`. The callout shows a matrix shape
only when the beat declares `"shape": "(3, 2)"`, and the stage must print that
ordered shape, for example with `print(x.shape)`: a printed `(3, 2)` does not
ground a declared `(2, 3)`.

Unknown fields are errors. Spec strings are only ever written as text, never
as markup or attributes, so `<script>`, `onload=` or `javascript:` in a label
is shown literally. The canvas holds about 180 px of beats: retire earlier
beats with `until`, and let the storyboard QA find anything that still
overflows.

**Bespoke scenes (tier 2).** Copy `assets/explain-trace-scene.html`, change
its drawing code, and keep its two `<script type="application/json">` blocks.
Never paste JSON into them by hand: captured text can contain `</script>` or
`<!--`. Fill them with

```bash
python "$SKILL_DIR/scripts/render_reel.py" scene my-scene.html -o /tmp/reel-<topic>/scene.html \
  --data data.json --timing timing.json --capture capture.json --stage attend --repo <repo>
```

which writes the data with the same escaped serializer as the reel player,
validates the `narration-timing/1` spec (section 5) that drives the scene's
captions and transitions, and grounds every number in the data and narration
strings against the named stage blocks. For the timing spec only the title
and narration count, since ids, times and the schema name never reach the
screen. JSON numbers are treated as layout or timing; put shown values in
strings. For a tier 3 timing spec, or any other
JSON you show, run the same check alone:

```bash
python "$SKILL_DIR/scripts/render_reel.py" ground timing.json --capture capture.json --stage attend
```

`check` enforces grounding for tier 1; `scene` and `ground` enforce it for
tiers 2 and 3. A Manim scene's own drawing code is outside these checks: keep
its numbers in a JSON file that both the scene and `ground` read.

## 3. Three-zone layout

`render` writes one standalone 1280x720 HTML player with no external files:

- **Left:** the code excerpt with the working line highlighted, then the stage
  input (or, for a stage with visual beats, the worked-step canvas), then the
  captured output. The output fades in after the beats, with changed lines
  highlighted (a focused diff).
- **Right:** stage number, stage name, the exact `source :: symbol`, the
  one-line role and the active formula or shape callout.
- **Bottom:** the ordered pipeline strip. Done stages are green, the active
  stage is dark, later stages are outlined.

All code and data text uses a monospace stack with ligatures turned off:
`font-variant-ligatures: none; font-feature-settings: "liga" 0, "calt" 0`.
This keeps `->`, `!=`, `?:` and `==` as the characters the source contains,
even when a viewer's system substitutes a coding font with ligatures. Keep this
rule when you adapt the template.

```bash
python "$SKILL_DIR/scripts/render_reel.py" render reel.json -o /tmp/reel-<topic>/reel.html \
  --repo <repo> --srt /tmp/reel-<topic>/reel.srt [--captions]
```

`--captions` draws the narration in its own row between the panels and the
strip, so it never covers code or output; an MP4 export then has burned-in
subtitles without an FFmpeg subtitle filter. The `.srt` is the soft-subtitle
alternative: cues stay inside their stage, never overlap, and `<b>`, `<font>`
or `{\an8}` in narration are shown as text rather than read as markup. The
player has Play, Previous/Next and a time slider and exposes the
`window.explainTrace` contract documented at the top of
`export_trace_video.mjs`. Source text such as `<!--` or `</script>` in a code
excerpt is escaped in the embedded data.

All helpers refuse to replace an existing output, to write two outputs to the
same path, or to write over an input; pass `--force` to replace a regular
file. Replacement swaps the directory entry, so another hard link to the old
file keeps its content. Exit codes: 0 success, 1 error or failed check, 2
usage error (and, for `fetch_kokoro.py`, no download consent).

## 4. Storyboard first, final render second

Render stills and look at them before exporting a video:

```bash
NODE_PATH=/path/to/visual-tools/node_modules node "$SKILL_DIR/scripts/export_trace_video.mjs" \
  /tmp/reel-<topic>/reel.html --stills-dir /tmp/reel-<topic>/storyboard --browser-channel chrome
```

This saves stills at the player's storyboard beats into a new folder: for each
stage the start, up to six mid-transform beats and the settled end, labelled
`<stage> p=<progress>` in `qa.json`. A player without a storyboard gets the
start, middle and end of each frame. The player's own checks run at every
still and at its denser `qaSamples` (every beat's start, midpoint, settle,
retirement and fade-out, and a point between each pair), so an overlap that
lasts a fraction of a second is caught without a still. They fail the command when text is clipped, a beat runs past the canvas,
a diagram node leaves its canvas, an element leaves the frame, zones overlap,
the caption covers content, or code text has ligatures enabled. A
mid-animation overflow therefore fails even when the settled frame is clean. The browser runs with the
Chromium sandbox; if it cannot start that way the export fails unless you pass
`--no-sandbox`. The page is offline, service workers and WebSockets are
blocked, requests that are not local files are refused and popups are closed.
Export only players you generated. Then open every still at full size and check by eye what scripts
cannot: a missing `?`, `:` or `-`; a ligature glyph in place of `->`; a label cut
at a hyphen; output that does not match the narration. Fix the spec, render
again, and save a fresh storyboard folder. Only then export:

```bash
NODE_PATH=... node "$SKILL_DIR/scripts/export_trace_video.mjs" reel.html -o /tmp/reel-<topic>/silent.mp4
```

The MP4 is encoded in a private folder beside the output and published only
after FFmpeg succeeds, without replacing a file that appeared meanwhile.

Without Playwright the exporter says so and exits 1; without FFmpeg the MP4
export says so and exits 1. In both cases the HTML player is untouched: open it,
step through each stage and take screenshots, or deliver the player itself.
State that the automated layout checks did not run.

## 5. Optional voiceover and subtitles

Narration is local and offline. No engine needs an API key, an account, a
Hugging Face login or network access while it speaks.

| Engine | Setup | Notes |
|---|---|---|
| `kokoro` | Separate Python 3.10-3.13 env with `kokoro-onnx==0.6.1`; model files from `fetch_kokoro.py` | Natural voice. See the licence note below |
| `say` | macOS only, built in | Clear, more synthetic voice |
| `none` | nothing | Silent MP4 or HTML player with `.srt` or `--captions` |

`--engine auto` picks Kokoro when its files and environment are ready, then
`say`, then reports the silent fallback and exits successfully. Before loading
Kokoro, `tts` checks that the files of the selected `--kokoro-variant`
(`int8` by default, or `fp32`) are regular files with the pinned sizes and
SHA-256 values; any mismatch is an error, never a silent fallback. All stages
are synthesized in one process with one model load. With `say`, `[[ ]]` speech
commands in narration are broken up so they are read, not executed.

Licences: the Kokoro-82M weights are Apache-2.0 and
[kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) is MIT. It depends on
[phonemizer](https://pypi.org/project/phonemizer/) (GPL-3.0-or-later) and
[espeakng-loader](https://github.com/thewh1teagle/espeakng-loader), which
supplies the [eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING)
library (GPL-3.0-or-later). You install these in your own tool environment;
none of them are bundled with these skills.

The model download needs explicit consent. Without `--yes-download` the
helper only prints the pinned URLs, sizes and SHA-256 values. It downloads
from one pinned GitHub release into a unique temporary file, stops if the
stream exceeds the pinned size, verifies size and SHA-256, and only then links
the file into place. It never replaces an existing file, refuses symlinks, and
reuses a file already in place only after verifying it. Put
tools outside the target repo:

```bash
python "$SKILL_DIR/scripts/fetch_kokoro.py" --dest /path/to/visual-tools/kokoro --yes-download
uv venv /path/to/visual-tools/kokoro-env --python 3.12
uv pip install --python /path/to/visual-tools/kokoro-env/bin/python 'kokoro-onnx==0.6.1'

python "$SKILL_DIR/scripts/reel_audio.py" tts reel.json -o /tmp/reel-<topic>/narration.wav \
  --engine auto --kokoro-dir /path/to/visual-tools/kokoro \
  --python /path/to/visual-tools/kokoro-env/bin/python --srt /tmp/reel-<topic>/voice.srt
python "$SKILL_DIR/scripts/reel_audio.py" mux silent.mp4 --audio narration.wav \
  --srt voice.srt -o /tmp/reel-<topic>/reel.mp4
```

**Narrating an existing MP4 (tier 3).** For a Manim render or a bespoke scene,
skip the reel spec and write a timing spec with absolute windows in seconds:

```json
{"schema": "narration-timing/1", "title": "Softmax scene",
 "stages": [{"id": "scores", "narration": "Each score measures a match.", "start": 0.5, "end": 3.5},
            {"id": "weights", "narration": "Softmax turns scores into weights.", "start": 4.0, "end": 7.5}]}
```

```bash
python "$SKILL_DIR/scripts/reel_audio.py" tts timing.json --video scene.mp4 -o voice.wav --srt voice.srt \
  --engine auto --kokoro-dir /path/to/visual-tools/kokoro --python /path/to/visual-tools/kokoro-env/bin/python
python "$SKILL_DIR/scripts/reel_audio.py" mux scene.mp4 --audio voice.wav --srt voice.srt -o scene-narrated.mp4
python "$SKILL_DIR/scripts/reel_audio.py" verify scene-narrated.mp4 --cues voice.cues.json
```

Windows must be in order without overlap; gaps stay silent; nothing may end
after 900 s. `--video` must be a regular local file with a video stream; the
track length is that stream's duration (not the container's, which a longer
audio track can stretch), and a window that ends after the picture is refused.
A file ffprobe cannot read in 60 s, or one without a stream duration, is
refused with a hint to remux it to MP4. Manim is
not a dependency of these helpers; render the scene with your own Manim setup
(see [visual-guide.md](visual-guide.md)).

`tts` starts each stage's narration 0.15 s after the stage begins and fails
when speech would run into the next stage; it prints the duration needed.
It writes `narration.cues.json` with the measured speech spans, and `--srt`
times subtitles to that speech. `mux` copies the video stream, adds AAC audio
and an optional `mov_text` subtitle track, and refuses to overwrite. FFmpeg and
ffprobe receive absolute local paths with `-protocol_whitelist file`, so an
input name cannot reach a network URL or another protocol.

## 6. Verify audio, and say what you cannot check

```bash
python "$SKILL_DIR/scripts/reel_audio.py" verify reel.mp4 --cues narration.cues.json --json audio.json
```

`verify` uses `ffprobe` for streams and durations, `volumedetect` for mean
and peak level, and `silencedetect` for speech onsets. It fails when audio and
video lengths differ, the peak is near clipping, the track is nearly silent,
or a stage's speech does not start within 0.35 s of its cue.

**Audio honesty.** You cannot hear the result. Level and timing checks do not
detect a mispronounced identifier, an unnatural pause or a wrong word. Report
the measured numbers, then say so plainly and ask for a listen, for example:
"I can't listen to audio. Levels and cue timing pass. Please play it once and
tell me about any mispronounced names or awkward phrasing."

## Review and design-discussion mode

Use this when the user wants a visual explanation of a change, a pull request
or a design proposal without changing their repository.

- Write every output (stage runner, capture, spec, HTML, stills, MP4) to a
  temp folder or a folder the user names outside the repo. `capture` always
  refuses output inside the repo; `render`, `srt`, `tts` and `mux` refuse it
  when given `--repo <repo>`, so pass it in this mode.
- Let `capture` run the code in its scratch copy (the default). Do not install
  packages into the repo environment, edit lockfiles, create branches, or
  leave caches.
- Follow the order the code actually executes. Where `ARCHITECTURE.md`, a
  README or a design doc describes a different order or a stage that no
  longer exists, the reel follows the code and the handoff records the drift.
- Record `git -C <repo> rev-parse HEAD` and `git -C <repo> status --porcelain
  --ignored` at the start, and compare them at the end together with the
  capture's `repo_unchanged`. When all match, report "Nothing in the repo
  changed." Otherwise list what changed and why. A non-git folder cannot
  support that claim; say so.

The deliverable is a standalone interactive HTML player and/or a short MP4,
plus this handoff summary:

```markdown
## Explainer handoff: <topic>

Outputs: <folder>/reel.html, <folder>/reel.mp4 (<duration>, narration: <engine or none>)
Source: <repo> @ <commit>; input: <the tiny input>; capture: <command>
Repo status: Nothing in the repo changed (HEAD and `git status --porcelain --ignored` identical before and after; capture repo_unchanged: true).

### Timeline

| Timecode | Narration | On screen |
|---|---|---|
| 00:00-00:06 | First, each word becomes its length... | `toypipe/pipeline.py :: tokenize`; `'hi there'` -> `[2, 5]` |

### Docs vs code

| Doc claim | Code reality (execution order) | Source |
|---|---|---|
| ARCHITECTURE.md: "pooling happens before embedding" | `embed` runs before `pool` in the captured run | `toypipe/pipeline.py` |

### Left out or simplified

- <branches, config variants, error paths not shown and why>
- <values sliced or rounded for the frame, with the full value's location>

### Checks

- render_reel check: <result>; storyboard stills: <count>, qa findings: <n>
- Audio: <verify summary> or "no narration"
- Audio honesty: I can't listen to audio; please play it once and report problems.
```

## Report

State the output folder, duration, stage list, the capture command and
commit, the storyboard and audio check results, any fallback used (no
Playwright, no TTS, no FFmpeg), and the repo status line. Label any frame that
is not from the capture. Never call a reel verified when its stills were not
inspected.
