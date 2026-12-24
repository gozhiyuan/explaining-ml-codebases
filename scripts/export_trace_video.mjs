#!/usr/bin/env node
/** Export a render_trace.py or render_reel.py player to MP4, or save
 * storyboard stills for inspection before the final render.
 * Optional: playwright + Chromium; ffmpeg on PATH for MP4 only.
 * NODE_PATH may point to an existing package directory.
 * Usage: node export_trace_video.mjs player.html -o out.mp4 [--fps 12]
 *        node export_trace_video.mjs player.html --stills-dir storyboard/
 *        [--browser-channel chrome] [--no-sandbox]
 * Chromium runs with its sandbox; if it cannot start that way the export
 * fails unless --no-sandbox is given explicitly.
 * Stills mode needs a new folder; it writes still-NNN.png plus qa.json (the
 * player's own layout checks) and exits 1 on findings.
 * Exit codes: 0 success, 1 error or QA findings, 2 usage error.
 *
 * Player contract (window.explainTrace):
 *   duration    required  total seconds, finite and > 0
 *   height      required  scene height in CSS pixels
 *   seek(t)     required  show the state at t seconds
 *   width       optional  scene width in CSS pixels (default 992 viewport)
 *   storyboard  optional  array of beat times for stills; without it, the start,
 *                         middle and settled end of each of frameCount equal slices
 *   storyboardLabels optional  one label per storyboard time, copied to qa.json
 *   qaSamples   optional  extra times where qa() runs without saving a still
 *                         (beat starts, retirements and the intervals between)
 *   qaLabels    optional  one label per qaSamples time
 *   qa()        optional  returns [{stage, element, problem}] for the shown state
 * Animation must be a pure function of t inside seek(t) (no clock or CSS
 * transitions), so every exported frame and still is reproducible.
 * The layout checks run at every storyboard beat, so a mid-animation
 * overflow fails QA even when the start and settled states are clean.
 * The page must render into #scene and load nothing from the network; the
 * exporter blocks every request that is not file:, data: or about:.
 */
import { createRequire } from 'node:module';
import { link, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { spawn } from 'node:child_process';

class UsageError extends Error {}

function run(command, args) {
  return new Promise((resolve, reject) => {
    const proc = spawn(command, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let error = '';
    proc.stderr.on('data', chunk => { error = (error + chunk).slice(-4000); });
    proc.on('error', e => reject(e.code === 'ENOENT'
      ? new Error(`${command} is not installed or not on PATH. MP4 export needs FFmpeg with libx264; deliver the HTML player (and --stills-dir stills) instead`)
      : e));
    proc.on('close', code => code === 0 ? resolve() : reject(new Error(`${command} exited ${code}: ${error}`)));
  });
}

async function launch(chromium, channel, sandbox) {
  if (!sandbox) console.error('WARN Chromium sandbox disabled by --no-sandbox. Export only players you generated.');
  try {
    return await chromium.launch({ headless: true, chromiumSandbox: sandbox, ...(channel ? { channel } : {}) });
  } catch (e) {
    if (!sandbox) throw e;
    throw new Error(`Chromium did not start with its sandbox (${e.message.split('\n')[0]}). Fix the sandbox, or pass --no-sandbox to continue without it for a player you generated`);
  }
}

// Storyboard beats: the player's own list, or start, middle and settled end of
// each of frameCount equal slices (one slice when frameCount is absent).
function beats(trace) {
  const declared = Array.isArray(trace.storyboard) ? trace.storyboard.filter(t => Number.isFinite(t)) : [];
  if (declared.length) return declared;
  const n = Number.isInteger(trace.frames) && trace.frames > 0 ? trace.frames : 1, d = trace.duration / n;
  return Array.from({ length: n }, (_, k) => [k * d + Math.min(0.01, d / 10), (k + 0.5) * d, (k + 1) * d - Math.min(0.01, d / 10)]).flat();
}

let browser, scratch;
try {
  const args = process.argv.slice(2);
  const input = args.shift();
  let output, stills, fps = 12, channel, sandbox = true;
  while (args.length) {
    const arg = args.shift();
    if (arg === '-o') output = args.shift();
    else if (arg === '--stills-dir') stills = args.shift();
    else if (arg === '--fps') fps = Number(args.shift());
    else if (arg === '--no-sandbox') sandbox = false;
    else if (arg === '--browser-channel') {
      channel = args.shift();
      if (!['chrome', 'msedge'].includes(channel)) throw new UsageError('--browser-channel must be chrome or msedge');
    }
    else throw new UsageError(`Unknown option: ${arg}`);
  }
  if (!input || !!output === !!stills || !Number.isInteger(fps) || fps < 1 || fps > 60)
    throw new UsageError('Usage: node export_trace_video.mjs player.html (-o out.mp4 [--fps 12] | --stills-dir DIR); fps must be 1-60');
  if (!existsSync(input)) throw new UsageError(`Player not found: ${input}`);
  if (output && (path.extname(output).toLowerCase() !== '.mp4' || path.resolve(input) === path.resolve(output)))
    throw new UsageError('Output must be a separate .mp4 file');
  if (output && existsSync(output)) throw new UsageError(`${output} exists; choose a new name`);
  if (stills && existsSync(stills)) throw new UsageError('--stills-dir must name a new folder');
  if (output) await run('ffmpeg', ['-hide_banner', '-version']);
  const require = createRequire(import.meta.url);
  let chromium;
  try { ({ chromium } = require('playwright')); }
  catch { throw new Error('Playwright is not installed. Install optional playwright and a browser, or set NODE_PATH to an existing package directory (see visual-guide.md). The HTML player remains usable on its own'); }
  if (stills) {
    await mkdir(path.dirname(path.resolve(stills)), { recursive: true });
    await mkdir(stills, { mode: 0o700 });  // fails if it appeared meanwhile
  }
  browser = await launch(chromium, channel, sandbox);
  // Local only: offline, no service workers, non-file requests and WebSockets refused, popups closed.
  const context = await browser.newContext({ viewport: { width: 992, height: 900 }, reducedMotion: 'reduce',
    offline: true, serviceWorkers: 'block', acceptDownloads: false });
  await context.route('**/*', route => /^(file|data|about):/.test(route.request().url()) ? route.continue() : route.abort());
  if (typeof context.routeWebSocket !== 'function')
    throw new Error('Playwright 1.48 or newer is needed to block WebSockets; upgrade the optional playwright package');
  await context.routeWebSocket(/.*/, ws => ws.close());
  const page = await context.newPage();
  context.on('page', popup => { if (popup !== page) popup.close().catch(() => {}); });
  await page.goto(pathToFileURL(path.resolve(input)).href);
  const trace = await page.evaluate(() => window.explainTrace && ({ duration: window.explainTrace.duration,
    width: window.explainTrace.width, height: window.explainTrace.height, storyboard: window.explainTrace.storyboard,
    labels: window.explainTrace.storyboardLabels, frames: window.explainTrace.frameCount,
    checks: window.explainTrace.qaSamples, checkLabels: window.explainTrace.qaLabels }));
  if (!trace || !Number.isFinite(trace.duration) || trace.duration <= 0)
    throw new Error('Input must be a standalone player produced by render_trace.py or render_reel.py');
  await page.setViewportSize({ width: Math.max(992, Math.ceil(trace.width || 0) + 64), height: Math.ceil(trace.height) + 220 });
  await page.evaluate(() => document.fonts.ready);
  if (stills) {
    // Storyboard gate: one still per beat, plus the player's deterministic layout checks.
    const times = beats(trace);
    const labels = Array.isArray(trace.labels) && trace.labels.length === times.length ? trace.labels.map(String) : null;
    const findings = [], stillList = [];
    for (const [i, t] of times.entries()) {
      await page.evaluate(t => window.explainTrace.seek(t), t);
      const file = `still-${String(i).padStart(3, '0')}.png`;
      await page.locator('#scene').screenshot({ path: path.join(stills, file) });
      const qa = await page.evaluate(() => typeof window.explainTrace.qa === 'function' ? window.explainTrace.qa() : []);
      const beat = labels ? { beat: labels[i] } : {};
      stillList.push({ still: file, time: t, ...beat });
      for (const item of qa) findings.push({ still: file, time: t, ...beat, ...item });
    }
    // Extra QA points (no PNG): catch layout that only breaks between two stills.
    const checks = Array.isArray(trace.checks) ? trace.checks.filter(t => Number.isFinite(t)) : [];
    const checkLabels = Array.isArray(trace.checkLabels) && trace.checkLabels.length === checks.length ? trace.checkLabels.map(String) : null;
    for (const [i, t] of checks.entries()) {
      await page.evaluate(t => window.explainTrace.seek(t), t);
      const qa = await page.evaluate(() => typeof window.explainTrace.qa === 'function' ? window.explainTrace.qa() : []);
      for (const item of qa) findings.push({ still: null, time: t, ...(checkLabels ? { beat: checkLabels[i] } : {}), ...item });
    }
    await writeFile(path.join(stills, 'qa.json'), JSON.stringify({ stills: times.length, checks: checks.length, beats: stillList, findings }, null, 2) + '\n', { flag: 'wx' });
    console.log(`Saved ${times.length} stills to ${stills} and checked ${checks.length} more beats; ${findings.length} layout finding(s). Inspect every still before the final render.`);
    for (const f of findings) console.error(`QA ${f.still ?? f.beat ?? f.time} ${f.stage ?? ''} ${f.element}: ${f.problem}`);
    if (findings.length) process.exitCode = 1;
  } else {
    scratch = await mkdtemp(path.join(tmpdir(), 'explain-trace-'));
    const count = Math.ceil(trace.duration * fps);
    console.log(`Rendering ${count} frames (${trace.duration}s at ${fps} fps)`);
    for (let i = 0; i < count; i++) {
      await page.evaluate(t => window.explainTrace.seek(t), i / fps);
      await page.locator('#scene').screenshot({ path: path.join(scratch, `frame-${String(i).padStart(6, '0')}.png`) });
    }
    const final = path.resolve(output);
    await mkdir(path.dirname(final), { recursive: true });
    // Encode into a private folder beside the output, then publish with a link that
    // fails if the name exists: no partial MP4 and no overwrite race.
    const staging = await mkdtemp(path.join(path.dirname(final), '.export-'));
    try {
      const encoded = path.join(staging, 'video.mp4');
      await run('ffmpeg', ['-hide_banner', '-v', 'error', '-n', '-protocol_whitelist', 'file', '-framerate', String(fps),
        '-i', path.join(scratch, 'frame-%06d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', encoded]);
      try { await link(encoded, final); }
      catch (e) { throw e.code === 'EEXIST' ? new Error(`${output} appeared during the export; choose a new name`) : e; }
    } finally {
      await rm(staging, { recursive: true, force: true });
    }
    console.log(`Wrote ${output}`);
  }
} catch (e) {
  console.error(`ERROR ${e.message}`);
  process.exitCode = e instanceof UsageError ? 2 : 1;
} finally {
  if (browser) await browser.close();
  if (scratch) await rm(scratch, { recursive: true, force: true });
}
