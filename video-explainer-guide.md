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
  Needs Node.js, Playwright and a browser; MP4 also needs FFmpeg.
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

`capture` runs the command with the repo as its working directory, sets
`PYTHONDONTWRITEBYTECODE=1`, and records the command, commit, exit code and
stdout. It compares `git status` and the working-tree diff before and after,
and fails when the run changed the repo. It refuses to write inside the repo.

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
     "code": ["def tokenize(text):", "    return [len(w) for w in text.split()]"],
     "highlight": [1],
     "before": ["'hi there'"], "after": ["[2, 5]"],
     "narration": "First, each word becomes its length, so the sentence becomes two IDs.",
     "duration": 6}
  ]
}
```

- `id` matches the runner's `== stage: <id> ==` marker. `before`/`after`
  lines must appear verbatim in that stage's captured block. Without markers
  they must appear somewhere in stdout.
- `code` is a short excerpt of the real source (at most 9 lines, 62 columns,
  no tabs). `highlight` marks the line that does the work.
- Output lines that are new compared with `before` get a change highlight
  automatically; override with `"changed": [indexes]`.
- `source` is repo-relative; `symbol` must appear in it (`check --repo`).
- `label` is the short name for the progress strip. `role` is one sentence.
- Narration stays below about 2.7 words per second of `duration`.

```bash
python "$SKILL_DIR/scripts/render_reel.py" check /tmp/reel-<topic>/reel.json --repo <repo>
```

`check` fails on values missing from the capture, a failed or mutating capture,
lines that would be clipped, labels too long for the strip, missing sentence
punctuation, narration too fast for its stage, and missing source files or
symbols. It lists the ligature-prone sequences (`->`, `!=`, `?:`, `::`,
`=>`) that the player must render literally.

## 3. Three-zone layout

`render` writes one standalone 1280x720 HTML player with no external files:

- **Left:** the code excerpt with the working line highlighted, then the stage
  input, then the captured output. The output appears after the first third of
  the stage, with changed lines highlighted (a focused diff).
- **Right:** stage number, stage name, the exact `source :: symbol`, and the
  one-line role.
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

`--captions` draws the narration in the frame; an MP4 export then has burned-in
subtitles without an FFmpeg subtitle filter. The `.srt` is the soft-subtitle
alternative. The player has Play, Previous/Next and a time slider and exposes
the same `window.explainTrace` API as the trace player.

## 4. Storyboard first, final render second

Render stills and look at them before exporting a video:

```bash
NODE_PATH=/path/to/visual-tools/node_modules node "$SKILL_DIR/scripts/export_trace_video.mjs" \
  /tmp/reel-<topic>/reel.html --stills-dir /tmp/reel-<topic>/storyboard --browser-channel chrome
```

This saves two stills per stage (input state and output state) and
`qa.json`. The player's own checks fail the command when text is clipped,
an element leaves the frame, zones overlap, or code text has ligatures
enabled. Then open every still at full size and check by eye what scripts
cannot: a missing `?`, `:` or `-`; a ligature glyph in place of `->`; a label cut
at a hyphen; output that does not match the narration. Fix the spec, render
again, and save a fresh storyboard folder. Only then export:

```bash
NODE_PATH=... node "$SKILL_DIR/scripts/export_trace_video.mjs" reel.html -o /tmp/reel-<topic>/silent.mp4
```

Without Playwright, open the HTML player, step through each stage and take
screenshots, or deliver the HTML player itself. State that the automated
layout checks did not run.

## 5. Optional voiceover and subtitles

Narration is local and offline. No engine needs an API key, an account, a
Hugging Face login or network access while it speaks.

| Engine | Setup | Notes |
|---|---|---|
| `kokoro` | Separate Python 3.10-3.13 env with `kokoro-onnx==0.6.1`; model files from `fetch_kokoro.py` | Natural voice. Weights Apache-2.0; kokoro-onnx MIT; its phonemizer and bundled espeak-ng are GPL-3.0 (installed locally, never bundled here) |
| `say` | macOS only, built in | Clear, more synthetic voice |
| `none` | nothing | Silent MP4 or HTML player with `.srt` or `--captions` |

`--engine auto` picks Kokoro when its files and environment are ready, then
`say`, then reports the silent fallback and exits successfully.

The model download needs explicit consent. Without `--yes-download` the
helper only prints the pinned URLs, sizes and SHA-256 values. It downloads
from one pinned GitHub release, verifies each checksum before moving the file
into place, deletes mismatches and never overwrites a different file. Put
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

`tts` starts each stage's narration 0.15 s after the stage begins and fails
when speech would run into the next stage; it prints the duration needed.
It writes `narration.cues.json` with the measured speech spans, and `--srt`
times subtitles to that speech. `mux` copies the video stream, adds AAC audio
and an optional `mov_text` subtitle track, and refuses to overwrite.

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
  temp folder or a folder the user names outside the repo. `capture` and
  `render --repo` refuse output paths inside the repo.
- Do not install packages into the repo environment, edit lockfiles, create
  branches, or leave caches. Run the code from the current checkout as is.
- Follow the order the code actually executes. Where `ARCHITECTURE.md`, a
  README or a design doc describes a different order or a stage that no
  longer exists, the reel follows the code and the handoff records the drift.
- Finish with `git -C <repo> status --porcelain` (and `git -C <repo> stash list`
  if you touched git state). When both match the start, report
  "Nothing in the repo changed." Otherwise list what changed and why.

The deliverable is a standalone interactive HTML player and/or a short MP4,
plus this handoff summary:

```markdown
## Explainer handoff: <topic>

Outputs: <folder>/reel.html, <folder>/reel.mp4 (<duration>, narration: <engine or none>)
Source: <repo> @ <commit>; input: <the tiny input>; capture: <command>
Repo status: Nothing in the repo changed (`git status --porcelain` empty before and after).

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
