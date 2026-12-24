# Public evaluation protocol

`cases.json` records pinned source and realistic requests. `examples/` contains
actual independent agent outputs from 2026-10-09 and a per-case `evaluation.json`.
Two agents used the core and companion instructions; the parent reviewed
selected source claims and implemented packaging/animation/site checks.
The examples' introductory explanations and vLLM architecture figure were
revised on 2026-10-13. Separate renderer regressions are recorded in `results.json`;
these revisions are not a new independent writing evaluation.

For a fresh behavioral evaluation, give an agent a case request, the skills
and a clean pinned checkout. Keep outputs outside source. Do not provide the
expected explanation. Evaluate source accuracy, audience fit, one consistent
example, evidence/uncertainty, purposeful visuals and artifact portability.
The expected invariants are for the reviewer, not the writer prompt.

For reproducible revalidation of the delivered examples:

```bash
git clone https://github.com/karpathy/nanoGPT /path/to/nanogpt
git -C /path/to/nanogpt checkout 3adf61e154c3fe3fca428ad6bc3818b27a3b8291
git clone https://github.com/vllm-project/vllm /path/to/vllm
git -C /path/to/vllm checkout d29f7f5c9294be8e489dac34d45a939b95a06336
uv venv /path/to/eval-tools --python 3.12
uv pip install --python /path/to/eval-tools/bin/python 'torch==2.14.1' 'numpy==2.5.3'
python scripts/replay_evaluations.py --nanogpt /path/to/nanogpt --vllm /path/to/vllm \
  --python /path/to/eval-tools/bin/python --out /path/to/new-output
python -m unittest discover -s tests -v
```

The optional real-browser renderer regression uses Playwright and a browser:

```bash
# With Playwright available to Node and an installed Chrome:
PLAYWRIGHT_CHANNEL=chrome node tests/test_html_navigation.mjs
# Or omit PLAYWRIGHT_CHANNEL to use Playwright's installed Chromium.
```

The reel storyboard regression in `tests/test_reel.py` runs the same way when
Playwright is resolvable: `NODE_PATH=/path/to/visual-tools/node_modules
PLAYWRIGHT_CHANNEL=chrome python -m unittest tests.test_reel -v`. Without
Playwright it is skipped.

The navigation test generates fresh synthetic Markdown fixtures and checks local/cross-document
TOC links, encoded Unicode anchors, duplicate heading IDs, back navigation,
diagram fit/zoom and mobile page width. It does not run models or validate video
playback. CDN rendering libraries need network access. Pass `--artifacts /path/to/new-output`
to retain inspection screenshots. Keep optional browser tools outside the skill.

The replay runs fixtures/checkers/renderers, without generating new prose or
testing an agent's decisions. Keep dependencies in a separate environment.
Do not download model weights. nanoGPT is deprecated upstream; the explicit
requested fixture still provides a useful small training example.

Actual execution boundaries:

- nanoGPT: original model and AST-extracted loader/LR functions, 13 grouped
  assertions; full training script, distributed execution and GPU tests not run.
- vLLM: selected original AST methods plus four scheduler arithmetic statements,
  eight grouped contracts with pool/coordinator/spec stand-ins. Upstream test
  collection failed at missing `tblib`; no upstream tests executed. Real hashing,
  free-queue operations, complete scheduler and model KV correctness remain gaps.
- Three original Manim templates rendered to H.264 MP4; computed attention
  probabilities tested independently. Frames spanning each sequence inspected.
  Presentation timing is illustrative. Browser playback was not verified.
- Article and media exports structurally checked after relocation. Browser tool
  rejected local file URLs, so controls, Mermaid runtime, responsive layout and
  HTML/video playback remain unverified. No protocol/tool workaround was used.
- GitHub Markdown API checks use `mode: gfm` with the repository context.
  HTML-only comments hide embed markup while retaining static SVGs, GIF previews
  and MP4 links. Generated HTML and Jekyll staging restore the embeds and assets;
  these checks do not establish browser playback.
- Jekyll staging/local build checks are recorded in `results.json`. They do not
  imply publication. The user's existing site is used only in a scratch copy.

Symbol/excerpt checks and fixtures add evidence; they cannot establish that all
narrative claims or all production branches are correct. Record failures and
uncertainty rather than translating a limited check into end-to-end coverage.
