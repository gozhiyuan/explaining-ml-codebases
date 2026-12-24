"""Offline checks for the narrated pipeline reel helpers.

Run: python -m unittest discover -s tests -v
No network. TTS, FFmpeg and Playwright are optional; tests that need a real
local tool skip when it is missing.
"""
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import wave
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import fetch_kokoro  # noqa: E402
import reel_audio  # noqa: E402
import render_reel  # noqa: E402

PIPELINE = '''"""Synthetic three-stage pipeline used only by tests."""


def tokenize(text):
    return [len(word) for word in text.split()]


def embed(ids):
    return [[i, i * 2] for i in ids]


def pool(rows):
    return [sum(col) / len(rows) for col in zip(*rows)]
'''

RUNNER = '''import sys
sys.path.insert(0, ".")
from toypipe.pipeline import tokenize, embed, pool
text = "hi there"
ids = tokenize(text)
print("== stage: tokenize ==")
print(repr(text))
print(ids)
rows = embed(ids)
print("== stage: embed ==")
print(ids)
print(rows)
print("== stage: pool ==")
print(rows)
print(pool(rows))
'''


def stage(sid, name, source, symbol, code, before, after, narration, duration=6):
    return {'id': sid, 'name': name, 'source': source, 'symbol': symbol, 'role': f'{name} the running example.',
            'code': code, 'highlight': [0], 'before': before, 'after': after, 'narration': narration, 'duration': duration}


class ReelFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / 'toyrepo'
        (self.repo / 'toypipe').mkdir(parents=True)
        (self.repo / 'toypipe' / '__init__.py').write_text('')
        (self.repo / 'toypipe' / 'pipeline.py').write_text(PIPELINE)
        self.git('init', '-q')
        self.git('add', '.')
        self.git('-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'fixture')
        self.out = self.root / 'reel-out'
        self.out.mkdir()
        (self.out / 'run_stages.py').write_text(RUNNER)

    def git(self, *args):
        subprocess.run(['git', '-C', str(self.repo), *args], check=True, capture_output=True)

    def script(self, name, *args, env=None):
        return subprocess.run([sys.executable, str(ROOT / 'scripts' / name), *map(str, args)],
                              capture_output=True, text=True, env=env)

    def captured(self):
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'capture.json',
                             '--', sys.executable, self.out / 'run_stages.py')
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads((self.out / 'capture.json').read_text())

    def spec(self, **changes):
        spec = {'title': 'Toy pipeline: one sentence to one vector', 'capture': 'capture.json', 'stages': [
            stage('tokenize', 'Tokenize', 'toypipe/pipeline.py', 'tokenize', ['ids = tokenize(text)  # str -> list[int]'],
                  ["'hi there'"], ['[2, 5]'], 'Each word becomes its length, so the sentence turns into two IDs.'),
            stage('embed', 'Embed', 'toypipe/pipeline.py', 'embed', ['rows = embed(ids)  # i != 0 ? [i, 2i] : []'],
                  ['[2, 5]'], ['[[2, 4], [5, 10]]'], 'Each ID becomes a two-number row.'),
            stage('pool', 'Pool', 'toypipe/pipeline.py', 'pool', ['vec = pool(rows)  # mean over rows'],
                  ['[[2, 4], [5, 10]]'], ['[3.5, 7.0]'], 'Averaging the rows gives one vector for the sentence.'),
        ]}
        spec.update(changes)
        path = self.out / 'reel.json'
        path.write_text(json.dumps(spec))
        return spec, path


class Capture(ReelFixture):
    def test_capture_records_real_output_and_leaves_repo_unchanged(self):
        cap = self.captured()
        self.assertEqual(cap['returncode'], 0)
        self.assertTrue(cap['repo_unchanged'])
        self.assertRegex(cap['commit'], r'^[0-9a-f]{40}$')
        self.assertIn('[3.5, 7.0]', cap['stdout'])
        self.assertEqual(cap['repo'], 'toyrepo')
        status = subprocess.run(['git', '-C', str(self.repo), 'status', '--porcelain'], capture_output=True, text=True)
        self.assertEqual(status.stdout, '')

    def test_capture_refuses_output_inside_repo(self):
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.repo / 'cap.json',
                             '--', sys.executable, '-c', 'print(1)')
        self.assertEqual(result.returncode, 1)
        self.assertIn('outside the target repo', result.stderr)
        self.assertFalse((self.repo / 'cap.json').exists())

    def test_capture_flags_a_command_that_mutates_the_repo(self):
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'capture.json',
                             '--', sys.executable, '-c', 'open("scratch.txt", "w").write("x")')
        self.assertEqual(result.returncode, 1)
        self.assertIn('changed the repo', result.stderr)
        self.assertFalse(json.loads((self.out / 'capture.json').read_text())['repo_unchanged'])
        _, path = self.spec()
        check = self.script('render_reel.py', 'check', path)
        self.assertIn('changed the target repo', check.stderr)


class Check(ReelFixture):
    def test_grounded_spec_passes_and_reports_ligature_prone_tokens(self):
        self.captured()
        _, path = self.spec()
        result = self.script('render_reel.py', 'check', path, '--repo', self.repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("'->'", result.stdout)
        self.assertIn("'!='", result.stdout)

    def test_invented_output_is_rejected(self):
        self.captured()
        spec, path = self.spec()
        spec['stages'][2]['after'] = ['[3.4, 7.0]']
        path.write_text(json.dumps(spec))
        result = self.script('render_reel.py', 'check', path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("pool: shown value not in captured output: '[3.4, 7.0]'", result.stderr)

    def test_values_must_come_from_their_own_stage_block(self):
        self.captured()
        spec, path = self.spec()
        spec['stages'][0]['after'] = ['[3.5, 7.0]']  # real, but printed by the pool stage
        path.write_text(json.dumps(spec))
        self.assertIn('tokenize: shown value not in captured output', self.script('render_reel.py', 'check', path).stderr)

    def test_missing_capture_blocks_render(self):
        _, path = self.spec(capture=None)
        result = self.script('render_reel.py', 'render', path, '-o', self.out / 'reel.html')
        self.assertEqual(result.returncode, 1)
        self.assertIn('real execution output only', result.stderr)
        self.assertFalse((self.out / 'reel.html').exists())

    def test_layout_and_pacing_problems_are_reported(self):
        self.captured()
        spec, path = self.spec()
        s = spec['stages']
        s[0]['code'] = ['x' * (render_reel.CODE_COLS + 1)]
        s[1]['code'] = ['\trows = embed(ids)']
        s[1]['narration'] = 'no final punctuation here'
        s[2]['narration'] = ' '.join(['word'] * 40) + '.'
        s[2]['name'] = 'An exceptionally long stage title'
        s[1]['label'] = 'x' * 50
        s[2]['source'] = 'toypipe/missing.py'
        path.write_text(json.dumps(spec))
        errors, _ = render_reel.check(render_reel.load(path), path, self.repo)
        text = '\n'.join(errors)
        for expected in ('code line 0 is 63 chars', 'has a tab', 'sentence punctuation', 'too fast; use >= 15s',
                         'stage name is 33 chars', 'progress-strip label', 'not a file in the repo'):
            self.assertIn(expected, text)

    def test_spec_structure_errors(self):
        for bad, message in (({'title': 'x', 'stages': []}, '2-8 stages'),
                             ({'title': 'x', 'stages': [{'id': 'a'}] * 2}, 'non-empty "name"')):
            path = self.out / 'bad.json'
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(render_reel.ReelError, message):
                render_reel.load(path)


class Render(ReelFixture):
    def payload(self, page):
        return json.loads(re.search(r'<script id="reel-data" type="application/json">(.*?)</script>', page, re.S).group(1))

    def test_player_disables_ligatures_and_keeps_punctuation_literal(self):
        self.captured()
        spec, path = self.spec()
        out = self.out / 'reel.html'
        result = self.script('render_reel.py', 'render', path, '-o', out, '--srt', self.out / 'reel.srt',
                             '--repo', self.repo, '--captions')
        self.assertEqual(result.returncode, 0, result.stderr)
        page = out.read_text()
        self.assertIn('font-variant-ligatures:none', page)
        self.assertIn('font-feature-settings:"liga" 0,"calt" 0', page)
        data = self.payload(page)
        self.assertEqual(data['stages'][1]['code'], spec['stages'][1]['code'])
        self.assertEqual(data['stages'][0]['code'][0], 'ids = tokenize(text)  # str -> list[int]')
        self.assertEqual(data['stages'][2]['changed'], [0])
        self.assertTrue(data['captions'])
        for api in ('window.explainTrace', 'storyboard', 'qa', 'seek'):
            self.assertIn(api, page)
        self.assertNotIn(str(self.root), page)
        self.assertNotIn('<script src=', page)
        self.assertIn('Tokenize</li>', page)

    def test_html_escaping_of_titles(self):
        self.captured()
        _, path = self.spec(title='A </script> & <b> title')
        out = self.out / 'reel.html'
        self.assertEqual(self.script('render_reel.py', 'render', path, '-o', out).returncode, 0)
        page = out.read_text()
        self.assertIn('A &lt;/script&gt; &amp; &lt;b&gt; title', page)
        self.assertEqual(page.count('</script>'), 2)

    def test_review_mode_refuses_output_inside_target_repo(self):
        self.captured()
        _, path = self.spec()
        result = self.script('render_reel.py', 'render', path, '-o', self.repo / 'docs' / 'reel.html', '--repo', self.repo)
        self.assertEqual(result.returncode, 1)
        self.assertIn('inside the target repo', result.stderr)
        self.assertFalse((self.repo / 'docs').exists())
        status = subprocess.run(['git', '-C', str(self.repo), 'status', '--porcelain'], capture_output=True, text=True)
        self.assertEqual(status.stdout, '')


class Subtitles(ReelFixture):
    def test_cues_stay_inside_stage_windows_in_order(self):
        spec, _ = self.spec()
        spec['stages'][0]['narration'] = 'A longer sentence that has to wrap across more than two subtitle lines to test chunking.'
        cues = render_reel.parse_srt(render_reel.srt(spec))
        self.assertGreater(len(cues), 3)
        windows = render_reel.timeline(spec)
        for a, b, text in cues:
            self.assertLess(a, b)
            self.assertTrue(any(s <= a and b <= e + 1e-3 for s, e, _ in windows), (a, b))
            self.assertTrue(all(len(line) <= 42 for line in text.split('\n')))
            self.assertLessEqual(len(text.split('\n')), 2)
        self.assertEqual([c[0] for c in cues], sorted(c[0] for c in cues))
        joined = ' '.join(c[2].replace('\n', ' ') for c in cues)
        self.assertTrue(joined.startswith(spec['stages'][0]['narration']))

    def test_cues_follow_measured_speech_spans(self):
        spec, _ = self.spec()
        cues = render_reel.parse_srt(render_reel.srt(spec, [(0.15, 2.0), (6.15, 7.5), (12.15, 14.0)]))
        self.assertEqual(cues[0][0], 0.15)
        self.assertEqual(cues[-1][1], 14.0)

    def test_timestamp_format(self):
        self.assertEqual(render_reel.stamp(3725.0456), '01:02:05,046')
        self.assertEqual(render_reel.stamp(0), '00:00:00,000')


def silent_path(root):
    empty = root / 'empty-bin'
    empty.mkdir(exist_ok=True)
    return dict(os.environ, PATH=str(empty))


class AudioFallbacks(ReelFixture):
    def test_auto_tts_without_engines_falls_back_to_silent_delivery(self):
        _, path = self.spec()
        result = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'narration.wav', env=silent_path(self.root))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('No offline TTS engine available', result.stdout)
        self.assertIn('silent MP4', result.stdout)
        self.assertFalse((self.out / 'narration.wav').exists())

    def test_explicit_unavailable_engines_fail_clearly(self):
        _, path = self.spec()
        env = silent_path(self.root)
        say = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'n.wav', '--engine', 'say', env=env)
        self.assertEqual(say.returncode, 2)
        self.assertIn('say', say.stderr)
        kokoro = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'n.wav', '--engine', 'kokoro',
                             '--kokoro-dir', self.root, env=env)
        self.assertEqual(kokoro.returncode, 2)
        self.assertIn('fetch_kokoro.py', kokoro.stderr)

    def test_mux_and_verify_without_ffmpeg_report_fallback(self):
        env = silent_path(self.root)
        mux = self.script('reel_audio.py', 'mux', self.out / 'v.mp4', '--audio', self.out / 'a.wav', '-o', self.out / 'o.mp4', env=env)
        self.assertEqual(mux.returncode, 2)
        self.assertIn('Fallback: deliver the silent MP4', mux.stderr)
        verify = self.script('reel_audio.py', 'verify', self.out / 'o.mp4', env=env)
        self.assertEqual(verify.returncode, 2)
        self.assertIn('remain unverified', verify.stderr)

    def test_mux_command_is_list_form_with_soft_subtitles(self):
        cmd = reel_audio.mux_command('in put.mp4', 'a.wav', 'out.mp4', 'subs; rm -rf x.srt')
        self.assertIsInstance(cmd, list)
        self.assertIn('subs; rm -rf x.srt', cmd)
        self.assertEqual(cmd[cmd.index('-c:s') + 1], 'mov_text')
        self.assertIn('-n', cmd)

    def test_kokoro_probe_ignores_modules_in_the_current_folder(self):
        planted = self.root / 'planted'
        planted.mkdir()
        (planted / 'kokoro_onnx.py').write_text('')
        (self.root / 'kokoro-v1.0.int8.onnx').write_text('x')
        (self.root / 'voices-v1.0.bin').write_text('x')
        cwd = os.getcwd()
        os.chdir(planted)
        try:
            self.assertFalse(reel_audio.kokoro_ready(sys.executable, self.root))
        finally:
            os.chdir(cwd)

    def test_new_scripts_never_use_a_shell(self):
        for name in ('render_reel.py', 'reel_audio.py', 'fetch_kokoro.py'):
            source = (ROOT / 'scripts' / name).read_text()
            self.assertNotIn('shell=True', source, name)
            self.assertNotIn('os.system', source, name)


class AudioAssembly(unittest.TestCase):
    def test_segments_are_placed_at_stage_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'track.wav'
            reel_audio.assemble([(1.0, b'\x10\x00' * 100), (0.0, b'\x20\x00' * 50)], 2.0, 1000, out)
            with wave.open(str(out)) as w:
                self.assertEqual((w.getframerate(), w.getnframes()), (1000, 2000))
                pcm = w.readframes(2000)
            self.assertEqual(pcm[:100], b'\x20\x00' * 50)
            self.assertEqual(pcm[2000:2200], b'\x10\x00' * 100)
            self.assertEqual(pcm[100:2000].count(0), 1900)

    def test_overlap_and_overrun_are_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 't.wav'
            with self.assertRaisesRegex(render_reel.ReelError, 'overlaps'):
                reel_audio.assemble([(0.0, b'\0\0' * 600), (0.5, b'\0\0')], 2.0, 1000, out)
            with self.assertRaisesRegex(render_reel.ReelError, 'past the end'):
                reel_audio.assemble([(1.5, b'\0\0' * 600)], 2.0, 1000, out)


VOLUME = '[Parsed_volumedetect_0 @ 0x1] mean_volume: -22.4 dB\n[Parsed_volumedetect_0 @ 0x1] max_volume: -3.1 dB\n'
SILENCE = '''[silencedetect @ 0x1] silence_start: 0
[silencedetect @ 0x1] silence_end: 0.152 | silence_duration: 0.152
[silencedetect @ 0x1] silence_start: 3.9
[silencedetect @ 0x1] silence_end: 6.16 | silence_duration: 2.26
[silencedetect @ 0x1] silence_start: 8.0
'''


class AudioVerification(unittest.TestCase):
    cues = [{'stage': 'a', 'stage_start': 0, 'stage_end': 6, 'speech_start': 0.15, 'speech_end': 3.9},
            {'stage': 'b', 'stage_start': 6, 'stage_end': 12, 'speech_start': 6.15, 'speech_end': 8.0}]

    def test_parsers(self):
        self.assertEqual(reel_audio.parse_volume(VOLUME), (-22.4, -3.1))
        silences = reel_audio.parse_silence(SILENCE)
        self.assertEqual(silences[-1], (8.0, None))
        self.assertEqual(reel_audio.speech_onsets(silences), [0.152, 6.16])
        self.assertEqual(reel_audio.speech_onsets([(1.0, 1.5)]), [0.0, 1.5])
        with self.assertRaises(render_reel.ReelError):
            reel_audio.parse_volume('no audio')

    def test_aligned_cues_pass(self):
        results, problems = reel_audio.judge(12.0, 12.0, -22.4, -3.1, [0.152, 6.16], self.cues, 0.35)
        self.assertEqual(problems, [])
        self.assertTrue(all(r['ok'] for r in results))

    def test_drift_clipping_quiet_and_length_mismatch_are_problems(self):
        _, problems = reel_audio.judge(11.0, 12.0, -40, 0.0, [0.152, 7.2], self.cues, 0.35)
        text = '\n'.join(problems)
        for expected in ('audio lasts 11.00s', 'clipping', 'very quiet', 'b: no speech onset'):
            self.assertIn(expected, text)

    def test_honesty_statement_asks_for_a_human_listen(self):
        self.assertIn('cannot listen', reel_audio.HONESTY)
        self.assertIn('Please play', reel_audio.HONESTY)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class KokoroDownload(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / 'kokoro'
        self.calls = []

    def opener(self, payload):
        def open_url(url, timeout):
            self.calls.append(url)
            return FakeResponse(payload)
        return open_url

    def test_refuses_without_explicit_opt_in(self):
        err = io.StringIO()
        with unittest.mock.patch('sys.stderr', err):
            code = fetch_kokoro.main(['--dest', str(self.dest)], opener=self.opener(b'x'))
        self.assertEqual(code, 2)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.dest.exists())
        self.assertIn('--yes-download', err.getvalue())
        self.assertIn(fetch_kokoro.FILES['voices-v1.0.bin'][1], err.getvalue())

    def test_checksum_mismatch_removes_the_download(self):
        self.dest.mkdir()
        with self.assertRaisesRegex(fetch_kokoro.FetchError, 'does not match pinned'):
            fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(b'tampered'))
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_verified_download_and_existing_file_handling(self):
        self.dest.mkdir()
        payload = b'synthetic voices'
        pinned = (len(payload), hashlib.sha256(payload).hexdigest())
        with unittest.mock.patch.dict(fetch_kokoro.FILES, {'voices-v1.0.bin': pinned}):
            self.assertEqual(fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(payload)), 'downloaded')
            self.assertEqual(fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(payload)), 'kept')
        self.assertEqual(len(self.calls), 1)
        with self.assertRaisesRegex(fetch_kokoro.FetchError, 'different checksum'):
            fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(payload))

    def test_pins_are_https_release_assets_with_sha256(self):
        self.assertTrue(fetch_kokoro.BASE.startswith('https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-'))
        for name, (size, digest) in fetch_kokoro.FILES.items():
            self.assertRegex(digest, r'^[0-9a-f]{64}$', name)
            self.assertGreater(size, 1_000_000)
        for names in fetch_kokoro.VARIANTS.values():
            self.assertTrue(all(n in fetch_kokoro.FILES for n in names))


class Packaging(unittest.TestCase):
    def test_core_package_includes_reel_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'skills.zip'
            result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'install_skills.py'), '--archive', str(archive),
                                     '--skill', 'all'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            names = set(zipfile.ZipFile(archive).namelist())
        for name in ('video-explainer-guide.md', 'scripts/render_reel.py', 'scripts/reel_audio.py', 'scripts/fetch_kokoro.py',
                     'scripts/export_trace_video.mjs'):
            self.assertIn(f'explaining-ml-codebases/{name}', names)
        self.assertFalse(any(n.endswith(('.onnx', '.bin')) for n in names))


@unittest.skipUnless(sys.platform == 'darwin' and shutil.which('say') and shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'needs local macOS say and FFmpeg')
class LocalVoiceover(ReelFixture):
    def test_say_narration_mux_and_verify(self):
        spec, path = self.spec()
        wav, cues = self.out / 'narration.wav', self.out / 'narration.cues.json'
        tts = self.script('reel_audio.py', 'tts', path, '-o', wav, '--engine', 'say', '--srt', self.out / 'voice.srt')
        self.assertEqual(tts.returncode, 0, tts.stderr)
        self.assertIn('cannot listen', tts.stdout)
        video = self.out / 'silent.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=white:s=320x180:d=18:r=12',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(video)], check=True)
        final = self.out / 'reel.mp4'
        mux = self.script('reel_audio.py', 'mux', video, '--audio', wav, '--srt', self.out / 'voice.srt', '-o', final)
        self.assertEqual(mux.returncode, 0, mux.stderr)
        verify = self.script('reel_audio.py', 'verify', final, '--cues', cues, '--json', self.out / 'audio.json')
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)
        report = json.loads((self.out / 'audio.json').read_text())
        self.assertEqual(report['streams'], ['video', 'audio', 'subtitle'])
        self.assertTrue(all(c['ok'] for c in report['cues']))



if __name__ == '__main__':
    unittest.main()
