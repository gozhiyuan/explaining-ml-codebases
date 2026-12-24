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
TEMPLATE = ROOT / 'assets' / 'explain-trace-scene.html'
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
        (self.repo / '.gitignore').write_text('cache/\n')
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

    def write_capture(self, stdout, **fields):
        record = {'schema': 'reel-capture/1', 'command': ['python', 'run.py'], 'returncode': 0, 'stdout': stdout,
                  'repo_unchanged': True}
        record.update(fields)
        (self.out / 'capture.json').write_text(json.dumps(record))

    def errors(self, spec_path):
        return '\n'.join(render_reel.check(render_reel.load(spec_path), spec_path, self.repo)[0])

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


def porcelain(repo):
    return subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--ignored'], capture_output=True, text=True).stdout


class Capture(ReelFixture):
    def test_capture_runs_in_a_scratch_copy_and_records_real_output(self):
        cap = self.captured()
        self.assertEqual(cap['returncode'], 0)
        self.assertTrue(cap['repo_unchanged'])
        self.assertEqual(cap['ran_in'], 'scratch copy of the working tree')
        self.assertRegex(cap['commit'], r'^[0-9a-f]{40}$')
        self.assertIn('[3.5, 7.0]', cap['stdout'])
        self.assertEqual(cap['repo'], 'toyrepo')
        self.assertEqual(porcelain(self.repo), '')

    def test_scratch_copy_shields_the_original_including_ignored_files(self):
        (self.repo / 'notes.txt').write_text('original notes\n')
        (self.repo / 'toypipe' / 'pipeline.py').write_text(PIPELINE + '\nLOCAL_EDIT = 1\n')
        before = porcelain(self.repo)
        writer = ('import os, pathlib\n'
                  'print(open("toypipe/pipeline.py").read().count("LOCAL_EDIT"))\n'
                  'os.makedirs("cache", exist_ok=True); open("cache/blob.bin", "w").write("x")\n'
                  'open("notes.txt", "a").write("changed")\n'
                  'open("new.txt", "w").write("new")\n'
                  'print(pathlib.Path(".git").exists())\n')
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'capture.json',
                             '--', sys.executable, '-c', writer)
        self.assertEqual(result.returncode, 0, result.stderr)
        cap = json.loads((self.out / 'capture.json').read_text())
        self.assertEqual(cap['stdout'].split(), ['1', 'False'])  # sees local edits; no .git to commit into
        self.assertFalse((self.repo / 'cache').exists())
        self.assertFalse((self.repo / 'new.txt').exists())
        self.assertEqual((self.repo / 'notes.txt').read_text(), 'original notes\n')
        self.assertEqual(porcelain(self.repo), before)

    def test_in_place_mode_detects_ignored_untracked_and_head_changes(self):
        (self.repo / 'notes.txt').write_text('original notes\n')
        commands = {
            'ignored file': ['-c', 'import os; os.makedirs("cache", exist_ok=True); open("cache/x", "w").write("x")'],
            'existing untracked file': ['-c', 'open("notes.txt", "a").write("more")'],
        }
        for label, command in commands.items():
            with self.subTest(label):
                result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / f'{label}.json',
                                     '--in-place', '--', sys.executable, *command)
                self.assertEqual(result.returncode, 1, label)
                self.assertIn('original checkout changed', result.stderr)
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'head.json', '--in-place',
                             '--', 'git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-q',
                             '--allow-empty', '-m', 'empty')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('HEAD moved', result.stderr)
        self.assertFalse(json.loads((self.out / 'head.json').read_text())['repo_unchanged'])

    def test_links_out_of_the_repo_are_left_out_and_inner_links_stay_inside_the_copy(self):
        outside = self.root / 'outside.txt'
        outside.write_text('outside')
        (self.repo / 'out-link').symlink_to(outside)
        (self.repo / 'in-link').symlink_to(self.repo / 'toypipe' / 'pipeline.py')
        self.git('add', 'out-link', 'in-link')
        self.git('-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'links')
        probe = ('import os\nprint(os.path.lexists("out-link"))\n'
                 'print(os.path.realpath("in-link") == os.path.realpath("toypipe/pipeline.py"))\n'
                 'open("in-link", "a").write("# copy only\\n")\n')
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'capture.json',
                             '--', sys.executable, '-c', probe)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('left out 1 link', result.stderr)
        cap = json.loads((self.out / 'capture.json').read_text())
        self.assertEqual(cap['stdout'].split(), ['False', 'True'])
        self.assertEqual(cap['links_left_out'], ['out-link'])
        self.assertEqual((self.repo / 'toypipe' / 'pipeline.py').read_text(), PIPELINE)
        self.assertEqual(outside.read_text(), 'outside')

    def test_fingerprint_runs_no_repo_configured_filters_and_sees_hook_changes(self):
        marker = self.root / 'filter-ran'
        self.git('config', 'filter.mark.clean', f'touch {marker}; cat')
        self.git('config', 'diff.external', f'touch {marker}')
        (self.repo / '.gitattributes').write_text('*.py filter=mark\n')
        (self.repo / 'toypipe' / 'pipeline.py').write_text(PIPELINE + '# edit\n')
        render_reel.repo_state(self.repo)
        self.assertFalse(marker.exists())
        hook = ['-c', 'import pathlib; p = pathlib.Path(".git/hooks/post-commit"); p.write_text("#!/bin/sh\\n"); p.chmod(0o755)']
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'hook.json', '--in-place',
                             '--', sys.executable, *hook)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('original checkout changed', result.stderr)

    def test_subfolder_repo_still_guards_the_whole_checkout(self):
        sub = self.repo / 'toypipe'
        result = self.script('render_reel.py', 'capture', '--repo', sub, '--out', self.repo / 'cap.json',
                             '--', sys.executable, '-c', 'print(1)')
        self.assertEqual(result.returncode, 1)
        self.assertIn('outside the target repo', result.stderr)
        self.assertFalse((self.repo / 'cap.json').exists())
        self.captured()
        _, path = self.spec()
        render = self.script('render_reel.py', 'render', path, '-o', self.repo / 'reel.html', '--repo', sub)
        self.assertEqual(render.returncode, 1)
        self.assertIn('inside the target repo', render.stderr)
        self.assertEqual(porcelain(self.repo), '')

    def test_tracked_files_under_a_parent_that_became_an_outside_link_are_left_out(self):
        outside = self.root / 'elsewhere'
        outside.mkdir()
        (outside / 'pipeline.py').write_text('SECRET = 1\n')
        shutil.rmtree(self.repo / 'toypipe')
        (self.repo / 'toypipe').symlink_to(outside)
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.out / 'capture.json',
                             '--', sys.executable, '-c', 'import os; print(os.path.exists("toypipe/pipeline.py"))')
        cap = json.loads((self.out / 'capture.json').read_text())
        self.assertEqual(cap['stdout'].split(), ['False'])
        self.assertIn('toypipe', ' '.join(cap['links_left_out']))
        self.assertIn('left out', result.stderr)

    def test_fingerprint_runs_no_hooks_and_handles_odd_filter_names(self):
        marker = self.root / 'ran'
        hook = self.repo / '.git' / 'hooks' / 'post-index-change'
        hook.write_text(f'#!/bin/sh\ntouch {marker}\n')
        hook.chmod(0o755)
        with open(self.repo / '.git' / 'config', 'a') as f:
            f.write(f'[filter "a=b"]\n\tclean = touch {marker}; cat\n')
        (self.repo / '.gitattributes').write_text('*.py filter=a=b\n')
        target = self.repo / 'toypipe' / 'pipeline.py'
        target.write_text(PIPELINE + '# edit\n')
        os.utime(self.repo / 'toypipe' / '__init__.py')  # touched, unchanged
        render_reel.repo_state(self.repo)
        self.assertFalse(marker.exists())

    def test_fingerprint_spawns_no_diff_inside_a_changed_submodule(self):
        marker = self.root / 'sub-ran'
        lib = self.root / 'lib'
        lib.mkdir()
        run = lambda *a, cwd=lib: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com',
                                                  '-c', 'protocol.file.allow=always', *a], cwd=cwd, check=True, capture_output=True)
        run('init', '-q')
        (lib / 'a.py').write_text('A = 1\n')
        run('add', '.'); run('commit', '-qm', 'one')
        run('submodule', 'add', '-q', str(lib), 'lib', cwd=self.repo)
        run('commit', '-qm', 'sub', cwd=self.repo)
        sub = self.repo / 'lib'
        (sub / 'a.py').write_text('A = 2\n')
        run('commit', '-qam', 'two', cwd=sub)
        run('config', 'diff.mark.command', f'touch {marker}', cwd=sub)
        (sub / '.gitattributes').write_text('*.py diff=mark\n')
        run('add', '.gitattributes', cwd=sub); run('commit', '-qm', 'attrs', cwd=sub)
        self.git('config', 'diff.submodule', 'diff')
        before = render_reel.repo_state(self.repo)['digest']
        self.assertFalse(marker.exists())
        (sub / 'a.py').write_text('A = 3\n')  # a dirty submodule still changes the fingerprint
        self.assertNotEqual(render_reel.repo_state(self.repo)['digest'], before)
        self.assertFalse(marker.exists())

    def test_submodule_gitfile_with_absolute_gitdir_is_not_copied(self):
        lib = self.root / 'lib'
        lib.mkdir()
        run = lambda *a, cwd=lib: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com',
                                                  '-c', 'protocol.file.allow=always', *a], cwd=cwd, check=True, capture_output=True)
        run('init', '-q')
        (lib / 'a.py').write_text('A = 1\n')
        run('add', '.'); run('commit', '-qm', 'one')
        run('submodule', 'add', '-q', str(lib), 'lib', cwd=self.repo)
        run('commit', '-qm', 'sub', cwd=self.repo)
        gitdir = self.repo / '.git' / 'modules' / 'lib'
        pointer = self.repo / 'lib' / '.git'
        pointer.write_text(f'gitdir: {gitdir}\n')  # a valid absolute pointer
        config_before = (gitdir / 'config').read_bytes()
        writer = ('import os, subprocess; print(any(n.casefold() == ".git" for n in os.listdir("lib"))); '
                  'subprocess.run(["git", "-C", "lib", "config", "reel.marker", "1"], capture_output=True)')
        for i, name in enumerate(('.git', '.GIT')):  # the same entry on case-insensitive volumes
            with self.subTest(name=name):
                pointer = pointer.rename(pointer.with_name(name))
                out = self.out / f'sub{i}.json'
                result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', out,
                                     '--', sys.executable, '-c', writer)
                self.assertEqual(result.returncode, 0, result.stderr)
                record = json.loads(out.read_text())
                self.assertEqual(record['stdout'].split(), ['False'])
                self.assertTrue(record['repo_unchanged'])
                self.assertEqual((gitdir / 'config').read_bytes(), config_before)

    def test_redirected_submodule_path_is_not_fingerprinted_again(self):
        sub = self.repo / 'loop'
        sub.symlink_to(self.repo)  # a submodule path replaced by a link back to the checkout
        commit = render_reel.git(self.repo, 'rev-parse', 'HEAD').strip().decode()
        self.git('update-index', '--add', '--cacheinfo', f'160000,{commit},loop')
        with unittest.mock.patch.object(render_reel, 'repo_state', wraps=render_reel.repo_state) as spy:
            render_reel.repo_state(self.repo)
        self.assertEqual(spy.call_count, 1)  # the link back is recorded, not fingerprinted again

    def test_non_utf8_filter_names_are_neutralised(self):
        marker = self.root / 'raw-ran'
        with open(self.repo / '.git' / 'config', 'ab') as f:
            f.write(b'[filter "x\xff"]\n\tclean = touch ' + os.fsencode(marker) + b'; cat\n')
        (self.repo / '.gitattributes').write_bytes(b'*.py filter=x\xff\n')
        (self.repo / 'toypipe' / 'pipeline.py').write_text(PIPELINE + '# edit\n')
        render_reel.repo_state(self.repo)
        self.assertFalse(marker.exists())

    def test_nested_checkout_git_pointers_are_never_copied(self):
        other = self.root / 'other-gitdir'
        other.mkdir()
        nested = self.repo / 'vendor'
        nested.mkdir()
        (nested / 'mod.py').write_text('X = 1\n')
        names = ('.git', '.GIT')  # the same entry on case-insensitive volumes
        for i, name in enumerate(names):
            nested = self.repo / f'vendor{i}'
            nested.mkdir()
            (nested / 'mod.py').write_text('X = 1\n')
            (nested / name).write_text(f'gitdir: {other}\n')  # absolute pointer file
        probe = ('import os\nfor i in range(2):\n'
                 '    print(os.path.exists(f"vendor{i}/mod.py"), any(n.casefold() == ".git" for n in os.listdir(f"vendor{i}")))')
        for extra in ([], ['--allow-non-git']):
            with self.subTest(extra=extra):
                repo = self.repo
                if extra:
                    repo = self.root / 'plain'
                    shutil.copytree(self.repo, repo, symlinks=True,
                                    ignore=lambda d, ns: [n for n in ns if n.casefold() == '.git'])
                    for i, name in enumerate(names):
                        (repo / f'vendor{i}' / name).write_text(f'gitdir: {other}\n')
                out = self.out / f'nested{len(extra)}.json'
                result = self.script('render_reel.py', 'capture', '--repo', repo, '--out', out, *extra,
                                     '--', sys.executable, '-c', probe)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(out.read_text())['stdout'].split(), ['True', 'False'] * 2)

    def test_capture_refuses_output_inside_repo(self):
        result = self.script('render_reel.py', 'capture', '--repo', self.repo, '--out', self.repo / 'cap.json',
                             '--', sys.executable, '-c', 'print(1)')
        self.assertEqual(result.returncode, 1)
        self.assertIn('outside the target repo', result.stderr)
        self.assertFalse((self.repo / 'cap.json').exists())

    def test_existing_capture_is_not_replaced_without_force(self):
        self.captured()
        args = ['capture', '--repo', self.repo, '--out', self.out / 'capture.json', '--', sys.executable, '-c', 'print(2)']
        result = self.script('render_reel.py', *args)
        self.assertEqual(result.returncode, 1)
        self.assertIn('exists', result.stderr)
        self.assertEqual(self.script('render_reel.py', *args[:-4], '--force', *args[-4:]).returncode, 0)

    def test_non_git_folder_needs_explicit_opt_in_and_is_reported_unverified(self):
        plain = self.root / 'plain'
        plain.mkdir()
        (plain / 'run.py').write_text('print("== stage: a ==")\nprint(1)\n')
        args = ['capture', '--repo', plain, '--out', self.out / 'capture.json']
        refused = self.script('render_reel.py', *args, '--', sys.executable, 'run.py')
        self.assertEqual(refused.returncode, 1)
        self.assertIn('not a git checkout', refused.stderr)
        allowed = self.script('render_reel.py', *args, '--allow-non-git', '--', sys.executable, 'run.py')
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn('NOT verified', allowed.stderr)
        self.assertIsNone(json.loads((self.out / 'capture.json').read_text())['repo_unchanged'])

    def test_failed_git_queries_are_errors_not_unknowns(self):
        with self.assertRaises(render_reel.ReelError):
            render_reel.repo_state(self.root)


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
        self.assertIn("pool: shown value is not a complete line of captured output: '[3.4, 7.0]'", result.stderr)

    def test_values_must_come_from_their_own_stage_block(self):
        self.captured()
        spec, path = self.spec()
        spec['stages'][0]['after'] = ['[3.5, 7.0]']  # real, but printed by the pool stage
        path.write_text(json.dumps(spec))
        self.assertIn('tokenize: shown value is not a complete line', self.script('render_reel.py', 'check', path).stderr)

    def test_partial_scalar_matches_are_rejected(self):
        spec, path = self.spec()
        spec['stages'][0]['before'], spec['stages'][0]['after'] = ['12'], ['23']
        path.write_text(json.dumps(spec))
        self.write_capture('== stage: tokenize ==\n123\n== stage: embed ==\n[2, 5]\n[[2, 4], [5, 10]]\n'
                           '== stage: pool ==\n[[2, 4], [5, 10]]\n    [3.5, 7.0]  \n')
        errors = self.errors(path)
        self.assertIn("'12'", errors)
        self.assertIn("'23'", errors)
        self.assertNotIn('pool', errors)  # indentation and margins are trimmed

    def test_inner_whitespace_and_blank_outputs_are_not_grounded(self):
        spec, path = self.spec()
        spec['stages'][0]['before'] = ["'hi there'"]
        spec['stages'][1]['after'] = [' ']
        path.write_text(json.dumps(spec))
        self.write_capture("== stage: tokenize ==\n'hi  there'\n[2, 5]\n== stage: embed ==\n[2, 5]\n[[2, 4], [5, 10]]\n"
                           '== stage: pool ==\n[[2, 4], [5, 10]]\n[3.5, 7.0]\n')
        errors = self.errors(path)
        self.assertIn("tokenize: shown value is not a complete line of captured output: \"'hi there'\"", errors)
        self.assertIn('embed: "after" needs at least one non-blank captured line', errors)

    def test_malformed_captures_are_rejected(self):
        _, path = self.spec()
        cases = {'null': None, '[]': [], 'missing stdout': {'schema': 'reel-capture/1', 'command': [], 'returncode': 0},
                 'failed run': 1, 'string exit code': '0', 'wrong schema': 'other'}
        for label, value in cases.items():
            with self.subTest(label):
                if label == 'failed run':
                    self.write_capture('x', returncode=1)
                elif label == 'string exit code':
                    self.write_capture('x', returncode='0')
                elif label == 'wrong schema':
                    self.write_capture('x', schema='other')
                else:
                    (self.out / 'capture.json').write_text(json.dumps(value))
                self.assertRegex(self.errors(path), r'capture')
                render = self.script('render_reel.py', 'render', path, '-o', self.out / f'{len(label)}.html')
                self.assertEqual(render.returncode, 1)

    def test_missing_markers_fall_back_with_a_warning(self):
        _, path = self.spec()
        self.write_capture("'hi there'\n[2, 5]\n[[2, 4], [5, 10]]\n[3.5, 7.0]\n")
        errors, warnings = render_reel.check(render_reel.load(path), path, self.repo)
        self.assertEqual(errors, [])
        self.assertIn('no "== stage: <id> ==" markers', '\n'.join(warnings))

    def test_capture_and_source_paths_stay_inside_their_roots(self):
        self.captured()
        outside = self.root / 'outside.py'
        outside.write_text('def tokenize(): pass\n')
        (self.repo / 'linked.py').symlink_to(outside)
        (self.out / 'linked.json').symlink_to(self.out / 'capture.json')
        for capture_ref, expected in (('../outside.json', 'resolves outside'), ('/tmp/capture.json', 'relative path')):
            with self.subTest(capture_ref):
                _, path = self.spec(capture=capture_ref)
                self.assertIn(expected, self.errors(path))
        _, path = self.spec(capture='linked.json')  # a link inside the folder is fine
        self.assertNotIn('capture', self.errors(path))
        spec, path = self.spec()
        spec['stages'][0]['source'] = '../outside.py'
        spec['stages'][1]['source'] = 'linked.py'
        path.write_text(json.dumps(spec))
        errors = self.errors(path)
        self.assertIn('tokenize: source ../outside.py resolves outside', errors)
        self.assertIn('embed: source linked.py resolves outside', errors)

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
        s[1]['label'] = 'x' * 50
        s[2]['narration'] = ' '.join(['word'] * 40) + '.'
        s[2]['name'] = 'An exceptionally long stage title'
        s[2]['source'] = 'toypipe/missing.py'
        path.write_text(json.dumps(spec))
        text = self.errors(path)
        for expected in ('code line 0 is 63 chars', 'has a tab', 'sentence punctuation', 'too fast; use >= 15s',
                         'stage name is 33 chars', 'progress-strip label', 'missing.py is not a regular file'):
            self.assertIn(expected, text)

    def test_stages_too_short_to_read_are_rejected(self):
        self.captured()
        spec, path = self.spec()
        spec['stages'][0]['duration'] = 0.4
        spec['stages'][0]['narration'] = 'Tokens.'
        path.write_text(json.dumps(spec))
        self.assertIn('too short to read', self.errors(path))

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
        for api in ('window.explainTrace', 'storyboard', 'qa', 'seek', 'caption covers content'):
            self.assertIn(api, page)
        self.assertIn('.caption{grid-column:1/3;grid-row:3', page)  # captions get their own row
        self.assertNotIn(str(self.root), page)
        self.assertNotIn('<script src=', page)
        self.assertIn('Tokenize</li>', page)

    def test_html_comment_and_script_text_in_snippets_stay_inert(self):
        self.captured()
        spec, path = self.spec()
        spec['stages'][0]['code'] = ['<!-- ids = tokenize(text) -->', '</script><script>alert(1)</script>']
        path.write_text(json.dumps(spec))
        out = self.out / 'reel.html'
        self.assertEqual(self.script('render_reel.py', 'render', path, '-o', out).returncode, 0)
        page = out.read_text()
        block = re.search(r'<script id="reel-data" type="application/json">(.*?)</script>', page, re.S).group(1)
        self.assertNotIn('<', block)
        self.assertEqual(page.count('<script'), 2)
        self.assertNotIn('<!--', page)
        self.assertEqual(self.payload(page)['stages'][0]['code'], spec['stages'][0]['code'])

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
        srt = self.script('render_reel.py', 'srt', path, '-o', self.repo / 'reel.srt', '--repo', self.repo)
        self.assertEqual(srt.returncode, 1)
        self.assertFalse((self.repo / 'docs').exists())
        self.assertEqual(porcelain(self.repo), '')

    def test_outputs_are_never_overwritten_or_aliased_without_force(self):
        self.captured()
        _, path = self.spec()
        out, subs = self.out / 'reel.html', self.out / 'reel.srt'
        self.assertEqual(self.script('render_reel.py', 'render', path, '-o', out, '--srt', subs).returncode, 0)
        for args, message in (([path, '-o', out], 'exists'), ([path, '-o', self.out / 'x.html', '--srt', subs], 'exists'),
                              ([path, '-o', self.out / 'a.html', '--srt', self.out / 'a.html'], 'same file'),
                              ([path, '-o', path, '--force'], 'also an input')):
            with self.subTest(message=message, args=args[1:]):
                result = self.script('render_reel.py', 'render', *args)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
        self.assertEqual(self.script('render_reel.py', 'srt', path, '-o', subs).returncode, 1)
        evidence = (self.out / 'capture.json').read_text()
        for cmd in (['render', path, '-o', self.out / 'capture.json', '--force'],
                    ['render', path, '-o', self.out / 'y.html', '--srt', self.out / 'capture.json', '--force'],
                    ['srt', path, '-o', self.out / 'capture.json', '--force']):
            with self.subTest(cmd=cmd[0]):
                result = self.script('render_reel.py', *cmd)
                self.assertEqual(result.returncode, 1)
                self.assertIn('also an input', result.stderr)
        self.assertEqual((self.out / 'capture.json').read_text(), evidence)
        self.assertEqual(json.loads(path.read_text())['title'], 'Toy pipeline: one sentence to one vector')
        # --force replaces the directory entry; another hard link keeps its content.
        outside = self.root / 'outside.html'
        outside.write_text('keep me')
        linked = self.out / 'linked.html'
        os.link(outside, linked)
        self.assertEqual(self.script('render_reel.py', 'render', path, '-o', linked, '--force').returncode, 0)
        self.assertEqual(outside.read_text(), 'keep me')
        self.assertIn('explainTrace', linked.read_text())


class Subtitles(ReelFixture):
    def assert_cues_valid(self, spec, cues):
        windows = render_reel.timeline(spec)
        for (a, b, text), nxt in zip(cues, cues[1:] + [None]):
            self.assertLess(a, b)
            self.assertTrue(any(s <= a and b <= e for s, e, _ in windows), (a, b))
            if nxt:
                self.assertLessEqual(b, nxt[0])
            self.assertTrue(all(len(line) <= 42 for line in text.split('\n')))
            self.assertLessEqual(len(text.split('\n')), 2)

    def test_cues_stay_inside_stage_windows_in_order(self):
        spec, _ = self.spec()
        spec['stages'][0]['narration'] = 'A longer sentence that has to wrap across more than two subtitle lines to test chunking.'
        cues = render_reel.parse_srt(render_reel.srt(spec))
        self.assertGreater(len(cues), 3)
        self.assert_cues_valid(spec, cues)
        joined = ' '.join(c[2].replace('\n', ' ') for c in cues)
        self.assertTrue(joined.startswith(spec['stages'][0]['narration']))

    def test_short_stages_and_spans_never_spill_past_their_interval(self):
        spec, _ = self.spec()
        for st in spec['stages']:
            st['duration'] = 1.5
            st['narration'] = 'One.'
        cues = render_reel.parse_srt(render_reel.srt(spec))
        self.assert_cues_valid(spec, cues)
        spans = [(0.15, 1.2), (1.65, 2.5), (3.15, 4.4)]
        cues = render_reel.parse_srt(render_reel.srt(spec, spans))
        self.assertEqual([(a, b) for a, b, _ in cues], spans)
        with self.assertRaisesRegex(render_reel.ReelError, 'too short'):
            render_reel.srt(spec, [(0.15, 0.25), (1.65, 2.5), (3.15, 4.4)])

    def test_subtitle_markup_is_neutralised(self):
        spec, _ = self.spec()
        spec['stages'][0]['narration'] = 'Use <b>bold</b>, <font color="red">x</font>, {\\an8} and a\\Nb or c\\nd here.'
        text = ''.join(c[2] for c in render_reel.parse_srt(render_reel.srt(spec)))
        for raw in ('<', '>', '{', '}', '\\'):
            self.assertNotIn(raw, text)
        self.assertIn('＜b＞bold', text)

    def test_timestamp_format(self):
        self.assertEqual(render_reel.stamp(3725.0456), '01:02:05,046')
        self.assertEqual(render_reel.stamp(0), '00:00:00,000')


def silent_path(root):
    empty = root / 'empty-bin'
    empty.mkdir(exist_ok=True)
    return dict(os.environ, PATH=str(empty))


VISUAL_STDOUT = '''== stage: attend ==
[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
scores [1.0, 0.0, 1.0]
weights [0.42, 0.16, 0.42]
0.42*[1.0, 0.0] + 0.16*[0.0, 1.0] + 0.42*[1.0, 1.0] = [0.84, 0.58]
[0.84, 0.58]
== stage: pool ==
[[0.84, 0.58], [0.58, 0.84], [0.79, 0.79]]
(0.84 + 0.58 + 0.79) / 3 = 0.74
[0.74, 0.74]
'''


class VisualReel(ReelFixture):
    """Animated beats: schema, grounding of every shown number, and markup safety."""

    def visual_spec(self, mutate=None):
        self.write_capture(VISUAL_STDOUT)
        attend = stage('attend', 'Attend', 'toypipe/pipeline.py', 'attend',
                       ['def attend(rows):', '    scores = [dot(q, k) for k in rows]', '    w = softmax(scores)'],
                       ['[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]'], ['[0.84, 0.58]'],
                       'Row zero scores every row, and softmax turns the scores into weights.', duration=9)
        attend['visual'] = {
            'code': {'reveal': {'at': 0, 'span': 0.1}, 'focus': [{'at': 0.1, 'line': 1}, {'at': 0.4, 'line': 2}],
                     'replace': [{'at': 0.25, 'line': 1, 'find': '[dot(q, k) for k in rows]', 'with': '[1.0, 0.0, 1.0]'}]},
            'math': {'beats': [
                {'kind': 'formula', 'text': 'score_j = q0 · k_j', 'at': 0.05, 'until': 0.3},
                {'kind': 'values', 'label': 'scores', 'text': 'scores [1.0, 0.0, 1.0]', 'at': 0.15, 'until': 0.55},
                {'kind': 'bars', 'label': 'softmax weights', 'values': ['0.42', '0.16', '0.42'],
                 'labels': ['the', 'cat', 'sat'], 'at': 0.3},
                {'kind': 'sum', 'terms': [['0.42', '[1.0, 0.0]'], ['0.16', '[0.0, 1.0]'], ['0.42', '[1.0, 1.0]']],
                 'result': '[0.84, 0.58]', 'at': 0.6}]}}
        pool = stage('pool', 'Pool', 'toypipe/pipeline.py', 'pool', ['def pool(rows):'],
                     ['[[0.84, 0.58], [0.58, 0.84], [0.79, 0.79]]'], ['[0.74, 0.74]'],
                     'Averaging each column gives one vector.', duration=8)
        pool['visual'] = {'diagram': {
                           'nodes': [{'id': 'a', 'label': '0.84', 'x': 100, 'y': 40, 'at': 0.05},
                                     {'id': 'b', 'label': '0.58', 'x': 100, 'y': 100, 'at': 0.1},
                                     {'id': 'c', 'label': '0.79', 'x': 100, 'y': 160, 'at': 0.15},
                                     {'id': 'm', 'label': '0.74', 'x': 560, 'y': 100, 'style': 'value', 'at': 0.5}],
                           'edges': [{'from': x, 'to': 'm', 'at': 0.2 + 0.05 * i} for i, x in enumerate('abc')],
                           'tokens': [{'text': '0.74', 'from': 'a', 'to': 'm', 'at': 0.4}],
                           'focus': [{'at': 0.6, 'node': 'm'}]}}
        spec = {'title': 'Attention math', 'capture': 'capture.json', 'stages': [attend, pool]}
        if mutate:
            mutate(spec)
        path = self.out / 'visual.json'
        path.write_text(json.dumps(spec))
        return spec, path

    def errors_for(self, mutate):
        _, path = self.visual_spec(mutate)
        return '\n'.join(render_reel.check(render_reel.load(path), path)[0])

    def test_grounded_intermediates_pass_and_invented_ones_fail(self):
        self.assertEqual(self.errors_for(None), '')
        beats = lambda s: s['stages'][0]['visual']['math']['beats']
        code = lambda s: s['stages'][0]['visual']['code']
        invented = {
            '0.43': lambda s: beats(s)[2]['values'].__setitem__(1, '0.43'),
            'not a complete line': lambda s: beats(s)[1].__setitem__('text', 'scores [1.0, 0.0]'),
            '0.85': lambda s: beats(s)[3].__setitem__('result', '[0.85, 0.58]'),
            '0.99': lambda s: s['stages'][1]['visual']['diagram']['tokens'][0].__setitem__('text', '0.99'),
            '2.0': lambda s: code(s)['replace'][0].__setitem__('with', '[2.0, 0.0, 1.0]'),
            # every number form the lexer knows is grounded, not just 0.42-style ones
            '.9': lambda s: beats(s)[2]['values'].__setitem__(1, '.9'),
            '-.9': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'score_j = -.9 + q0 · k_j'}),
            '7.': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'score_j = 7. * q0 · k_j'}),
            '1e-3': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'eps = 1e-3'}),
            # exact decimal comparison: these round to captured binary floats but are different numbers
            '0.42000000000000001': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'w = 0.42000000000000001'}),
            '1e-999': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'x = 1e-999 + 0.0'}),
            # a declared shape must be printed by the stage
            'never prints the shape (1, 2)': lambda s: beats(s).append({'kind': 'matrix', 'rows': [['1.0', '0.0']], 'shape': '1 × 2', 'at': 0.7}),
            '0.5': lambda s: beats(s).append({'kind': 'heatmap', 'rows': [['0.42', '0.5']], 'at': 0.7}),
            '7': lambda s: beats(s).__setitem__(0, {'kind': 'formula', 'text': 'score_j = 7 * q0 · k_j'}),
        }
        for needle, mutate in invented.items():
            with self.subTest(needle):
                self.assertIn(needle, self.errors_for(mutate))
        # equal values in another spelling are grounded: .42 is the captured 0.42
        self.assertEqual(self.errors_for(lambda s: beats(s)[2]['values'].__setitem__(1, '.16')), '')
        # a number printed by another stage does not ground this one
        self.assertIn('0.74', self.errors_for(lambda s: beats(s)[2]['values'].__setitem__(0, '0.74')))

    def test_unknown_primitives_fields_and_mixed_canvases_are_rejected(self):
        cases = {
            'unknown field(s) video': lambda s: s['stages'][0]['visual'].__setitem__('video', {'src': 'x.mp4'}),
            'unknown field(s) html': lambda s: s['stages'][0]['visual']['math']['beats'][0].__setitem__('html', '<b>x</b>'),
            'unknown field(s) href': lambda s: s['stages'][1]['visual']['diagram']['nodes'][0].__setitem__('href', 'javascript:x'),
            '"style" must be one of': lambda s: s['stages'][1]['visual']['diagram']['nodes'][0].__setitem__('style', 'url(x)'),
            'not both': lambda s: s['stages'][0]['visual'].__setitem__('diagram', s['stages'][1]['visual']['diagram']),
            'must name a node id': lambda s: s['stages'][1]['visual']['diagram']['edges'].append({'from': 'a', 'to': 'zz'}),
            '"at" must be a number': lambda s: s['stages'][0]['visual']['math']['beats'][0].__setitem__('at', 2),
            'text found on that line': lambda s: s['stages'][0]['visual']['code']['replace'][0].__setitem__('find', 'nope'),
            # discriminators must be strings: a list or object is a schema error, not a crash
            '"kind" must be one of': lambda s: s['stages'][0]['visual']['math']['beats'][0].__setitem__('kind', ['formula']),
            '"kind" must be one of ': lambda s: s['stages'][0]['visual']['math']['beats'][0].__setitem__('kind', {'a': 1}),
            'must be an object': lambda s: s['stages'][0].__setitem__('visual', [{'type': 'code'}]),
            '"until" must be a number': lambda s: s['stages'][0]['visual']['math']['beats'][0].__setitem__('until', 0.01),
            '"shape" must state': lambda s: s['stages'][0]['visual']['math']['beats'].append(
                {'kind': 'matrix', 'rows': [['1.0', '0.0']], 'shape': '2 × 3'}),
            'numbers such as': lambda s: s['stages'][0]['visual']['math']['beats'][2]['values'].__setitem__(0, '0.4x'),
            'at most 1e12': lambda s: s['stages'][0]['visual']['math']['beats'][2]['values'].__setitem__(0, '1e400'),
            'at most 1e12 in size': lambda s: s['stages'][0]['visual']['math']['beats'].append(
                {'kind': 'heatmap', 'rows': [['-1e400', '0.42']]}),
        }
        for needle, mutate in cases.items():
            with self.subTest(needle):
                _, path = self.visual_spec(mutate)
                with self.assertRaises(render_reel.ReelError) as ctx:
                    render_reel.load(path)
                self.assertIn(needle, str(ctx.exception))

    def test_spec_strings_in_svg_math_and_code_never_become_markup(self):
        hostile = '<script>alert(1)</script>', '" onload="alert(2)', 'javascript:alert(3)'

        def mutate(s):
            beats = s['stages'][0]['visual']['math']['beats']
            beats[0]['text'] = hostile[0]
            beats[2]['labels'] = ['<img/>', 'onload=', 'cat']
            beats[1]['label'] = hostile[1]
            nodes = s['stages'][1]['visual']['diagram']['nodes']
            nodes[0]['label'] = hostile[2][:18]
            nodes[1]['label'] = '<svg onload=x>'
        spec, path = self.visual_spec(mutate)
        page = render_reel.render(render_reel.load(path))
        payload = re.search(r'<script id="reel-data" type="application/json">(.*?)</script>', page, re.S)
        outside = page[:payload.start(1)] + page[payload.end(1):]
        for needle in ('alert(', 'onload', 'javascript:', '<img', '<svg onload'):
            self.assertNotIn(needle, outside)
        self.assertNotIn('<', payload.group(1))
        self.assertIn('\\u003cscript>alert(1)', payload.group(1))
        self.assertNotIn('innerHTML', page)
        self.assertNotIn('insertAdjacentHTML', page)

    @unittest.skipUnless(shutil.which('node'), 'needs Node.js')
    def test_seek_state_is_deterministic_and_monotone_within_each_stage(self):
        spec, path = self.visual_spec()
        data = render_reel.player_data(render_reel.load(path))
        script = ('const D=JSON.parse(require("fs").readFileSync(0,"utf8"));' + render_reel.TIMING_JS +
                  ';const T=reelTiming(D),ts=[];for(let i=0;i<=340;i++)ts.push(i*0.05);'
                  'console.log(JSON.stringify({a:ts.map(T.state),b:ts.map(T.state),board:T.storyboard()}))')
        done = subprocess.run(['node', '-e', script], input=json.dumps(data), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = json.loads(done.stdout)
        self.assertEqual(out['a'], out['b'])  # same t, same frame
        beats = data['stages'][0]['visual']['math']['beats']
        for stage_index in (0, 1):
            states = [s for s in out['a'] if s['stage'] == stage_index]
            self.assertGreater(len(states), 100)
            for prev, nxt in zip(states, states[1:]):
                self.assertLessEqual(prev['p'], nxt['p'])
                self.assertLessEqual(prev['output'], nxt['output'] + 1e-12)
                self.assertLessEqual(prev['typed'], nxt['typed'])
                for j, b in enumerate(beats if stage_index == 0 else []):
                    if b['until'] is None:
                        self.assertLessEqual(prev['beats'][j], nxt['beats'][j] + 1e-12)
                for e0, e1 in zip(prev['edges'], nxt['edges']):
                    self.assertLessEqual(e0['draw'], e1['draw'] + 1e-12)
                for k0, k1 in zip(prev['tokens'], nxt['tokens']):
                    self.assertLessEqual(k0['along'], k1['along'] + 1e-12)
            self.assertEqual(states[-1]['output'], 1)
        settled = [s for s in out['a'] if s['stage'] == 0][-1]
        self.assertEqual(settled['beats'][:2], [0, 0])  # retired with "until"
        self.assertEqual(settled['swapped'], [1])
        board = out['board']['stills']
        checks = out['board']['checks']
        self.assertGreater(len(checks), len(board))  # QA samples are denser than the stills
        for sid in ('attend', 'pool'):
            ps = [float(b['label'].split('p=')[1]) for b in board if b['label'].startswith(sid)]
            self.assertLess(ps[0], 0.05)
            self.assertGreater(ps[-1], 0.95)
            self.assertTrue(any(0.1 < p < 0.9 for p in ps), ps)  # at least one mid-transform beat


    def test_one_number_lexer_for_parsing_and_grounding(self):
        toks = render_reel.number_tokens('a .25 b 1e-3 c -0.5 d 7. e x2 f 3.0.1 g [0.42, .16] mean is 0.74.')
        self.assertEqual(toks, ['.25', '1e-3', '-0.5', '7.', '0.42', '.16', '0.74'])  # a full stop ends a number
        for good in ('0.42', '.5', '1e-3', '-0.5', '7.', '+2'):
            self.assertTrue(render_reel.is_number(good), good)
        for bad in ('0.4x', '', '1..2', 'e3', None, 3):
            self.assertFalse(render_reel.is_number(bad), bad)

    def test_grounding_compares_exact_decimal_values(self):
        captured = render_reel.number_values('0.42 9007199254740992 0 0.5')
        shown = '0.42000000000000001 9007199254740993 1e-999 0.420 .42 4.2e-1 0.50 5e-1 0.0'
        self.assertEqual(render_reel.ungrounded(shown, captured), ['0.42000000000000001', '9007199254740993', '1e-999'])

    def test_declared_shape_must_match_a_printed_shape_in_order(self):
        def matrix(rows, cols, shape):
            return lambda s: s['stages'][0]['visual']['math']['beats'].append(
                {'kind': 'matrix', 'rows': [['1.0'] * cols] * rows, 'shape': shape, 'at': 0.7})
        printed = VISUAL_STDOUT.replace('scores [1.0, 0.0, 1.0]', 'shape (3, 2)\nscores [1.0, 0.0, 1.0]')

        def errors(mutate):
            _, path = self.visual_spec(mutate)
            self.write_capture(printed)
            return '\n'.join(render_reel.check(render_reel.load(path), path)[0])
        self.assertEqual(errors(matrix(3, 2, '(3, 2)')), '')
        self.assertEqual(errors(matrix(3, 2, '3 × 2')), '')  # another spelling of the same ordered shape
        self.assertIn('never prints the shape (2, 3)', errors(matrix(2, 3, '(2, 3)')))  # transposed
        self.assertEqual(render_reel.shape_pairs('torch.Size([3, 2]) (4, 5) 6x7 [1.0, 0.0] (1, 2, 3)'),
                         {(3, 2), (4, 5), (6, 7)})

    def test_code_replacement_grounds_the_numbers_the_line_gains(self):
        stage_ = {'code': ['x = 12'], 'visual': {'code': {'replace': [{'at': 0.2, 'line': 0, 'find': '2', 'with': '3'}]},
                                                 'math': None, 'diagram': None}}
        (where, text, whole), = render_reel.shown_strings(stage_)
        self.assertEqual(text, '13')  # "x = 13" is what the viewer sees, not "3"
        self.assertEqual(render_reel.ungrounded(text, render_reel.number_values('x 3 12')), ['13'])

    @unittest.skipUnless(shutil.which('node'), 'needs Node.js')
    def test_qa_samples_cover_short_lived_overlap_between_beats(self):
        # Two tall matrices: the first retires at .30 (gone by .36), the second arrives at .34.
        rows = [['1.0', '0.0']] * 6

        def mutate(s):
            s['stages'][0]['visual']['math']['beats'] = [
                {'kind': 'matrix', 'label': 'rows', 'rows': rows, 'at': 0.10, 'span': 0.10, 'until': 0.30},
                {'kind': 'matrix', 'label': 'rows again', 'rows': rows, 'at': 0.34, 'span': 0.20}]
        _, path = self.visual_spec(mutate)
        data = render_reel.player_data(render_reel.load(path))
        script = ('const D=JSON.parse(require("fs").readFileSync(0,"utf8"));' + render_reel.TIMING_JS +
                  ';console.log(JSON.stringify(reelTiming(D).storyboard()))')
        done = subprocess.run(['node', '-e', script], input=json.dumps(data), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        board = json.loads(done.stdout)
        ps = lambda xs: [float(b['label'].split('p=')[1]) for b in xs if b['label'].startswith('attend')]
        self.assertFalse(any(0.33 < p < 0.37 for p in ps(board['stills'])))  # the stills alone miss it
        caught = [p for p in ps(board['checks']) if 0.34 <= p <= 0.36]
        self.assertGreaterEqual(len(caught), 2, ps(board['checks']))
        for mark in (0.1, 0.15, 0.2, 0.3, 0.33, 0.36, 0.34, 0.44, 0.54):  # start, mid, settle, retire, fade
            self.assertIn(mark, ps(board['checks']))


class SceneTemplate(ReelFixture):
    """Tier 2: bespoke scenes get data through the same escaped JSON as the reel player."""

    HOSTILE = '</script><script>alert(1)</script><!-- <script'

    def files(self, data=None, timing=None):
        self.write_capture(VISUAL_STDOUT)
        d = self.out / 'data.json'
        d.write_text(json.dumps(data or {
            'labels': ['the', 'cat', 'sat'], 'scores': ['1.0', '0.0', '1.0'], 'weights': ['0.42', '0.16', '0.42'],
            'morph': 'weights', 'notes': {'scores': self.HOSTILE, 'weights': 'Points become bars.'}}))
        t = self.out / 'timing.json'
        t.write_text(json.dumps(timing or {'schema': 'narration-timing/1', 'title': 'Scene', 'duration': 10, 'stages': [
            {'id': 'scores', 'narration': 'Each score measures a match.', 'start': 0.3, 'end': 3.0},
            {'id': 'weights', 'narration': 'Softmax turns scores into weights.', 'start': 3.0, 'end': 7.0},
            {'id': 'ready', 'narration': 'These weights mix the rows.', 'start': 7.0, 'end': 10.0}]}))
        return d, t

    def scene(self, *extra, out='scene.html'):
        d, t = self.files()
        return self.script('render_reel.py', 'scene', TEMPLATE, '-o', self.out / out, '--data', d, '--timing', t,
                           '--capture', self.out / 'capture.json', '--stage', 'attend', *extra)

    def test_hostile_strings_stay_inside_their_json_block(self):
        result = self.scene()
        self.assertEqual(result.returncode, 0, result.stderr)
        page = (self.out / 'scene.html').read_text()
        original = TEMPLATE.read_text()
        self.assertEqual(page.count('<script'), original.count('<script'))
        self.assertEqual(page.count('</script>'), original.count('</script>'))
        self.assertNotIn('<!--', page.replace(original.split('<script')[0], ''))
        for name in ('scene-data', 'scene-timing'):
            block = re.search(r'<script id="%s" type="application/json">(.*?)</script>' % name, page, re.S).group(1)
            self.assertNotIn('<', block)
            json.loads(block)
        data = json.loads(re.search(r'<script id="scene-data" type="application/json">(.*?)</script>', page, re.S).group(1))
        self.assertEqual(data['notes']['scores'], self.HOSTILE)  # round-trips exactly
        timing = json.loads(re.search(r'<script id="scene-timing" type="application/json">(.*?)</script>', page, re.S).group(1))
        self.assertEqual([s['start'] for s in timing['stages']], [0.3, 3.0, 7.0])

    def test_scene_refuses_ungrounded_numbers_bad_timing_and_existing_output(self):
        d, t = self.files(data={'weights': ['0.42', '0.43']})
        bad = self.script('render_reel.py', 'scene', TEMPLATE, '-o', self.out / 'x.html', '--data', d,
                          '--capture', self.out / 'capture.json', '--stage', 'attend')
        self.assertEqual(bad.returncode, 1)
        self.assertIn('0.43', bad.stderr)
        self.assertFalse((self.out / 'x.html').exists())
        d, t = self.files(timing={'schema': 'narration-timing/1', 'stages': [{'id': 'a', 'narration': 'One.', 'start': 3, 'end': 1}]})
        late = self.script('render_reel.py', 'scene', TEMPLATE, '-o', self.out / 'x.html', '--data', d, '--timing', t)
        self.assertEqual(late.returncode, 1)
        d, t = self.files(timing={'stages': [{'id': 'a', 'narration': 'One.', 'start': 0, 'end': 2}]})
        unnamed = self.script('render_reel.py', 'scene', TEMPLATE, '-o', self.out / 'x.html', '--data', d, '--timing', t)
        self.assertEqual(unnamed.returncode, 1)
        self.assertIn('"schema" must be "narration-timing/1"', unnamed.stderr)
        (self.out / 'scene.html').write_text('keep')
        exists = self.scene()
        self.assertEqual(exists.returncode, 1)
        self.assertEqual((self.out / 'scene.html').read_text(), 'keep')
        broken = self.out / 'two.html'
        broken.write_text(TEMPLATE.read_text().replace('</body>', '<script id="scene-data" type="application/json">{}</script></body>'))
        d, t = self.files()
        twice = self.script('render_reel.py', 'scene', broken, '-o', self.out / 'y.html', '--data', d)
        self.assertEqual(twice.returncode, 1)
        self.assertIn('exactly one', twice.stderr)

    def test_ground_command_passes_captured_numbers_and_names_invented_ones(self):
        d, t = self.files()
        ok = self.script('render_reel.py', 'ground', d, '--capture', self.out / 'capture.json', '--stage', 'attend')
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn('ok: 7 shown numbers', ok.stdout)
        spec = self.out / 'manim-timing.json'
        spec.write_text(json.dumps({'stages': [{'narration': 'The mean is 0.74, not .75.'}]}))
        bad = self.script('render_reel.py', 'ground', spec, '--capture', self.out / 'capture.json', '--stage', 'pool')
        self.assertEqual(bad.returncode, 1)
        self.assertIn('shows .75', bad.stderr)
        self.assertNotIn('shows 0.74', bad.stderr)
        wrong_stage = self.script('render_reel.py', 'ground', spec, '--capture', self.out / 'capture.json', '--stage', 'attend')
        self.assertIn('shows 0.74', wrong_stage.stderr)
        # a timing spec: only its title and narration are on screen, not "narration-timing/1"
        timing = self.out / 'scene-timing.json'
        timing.write_text(json.dumps({'schema': 'narration-timing/1', 'title': 'Pooling', 'stages': [
            {'id': 'mean', 'narration': 'Each column is averaged.', 'start': 0, 'end': 3}]}))
        quiet = self.script('render_reel.py', 'ground', timing, '--capture', self.out / 'capture.json', '--stage', 'pool')
        self.assertEqual(quiet.returncode, 0, quiet.stderr)
        timing.write_text(json.dumps({'schema': 'narration-timing/1', 'title': 'Pooling 2 columns', 'stages': [
            {'id': 'mean', 'narration': 'Each column is averaged.', 'start': 0, 'end': 3}]}))
        titled = self.script('render_reel.py', 'ground', timing, '--capture', self.out / 'capture.json', '--stage', 'pool')
        self.assertEqual(titled.returncode, 1)
        self.assertIn('shows 2', titled.stderr)
        missing = self.script('render_reel.py', 'ground', spec, '--capture', self.out / 'capture.json', '--stage', 'nope')
        self.assertEqual(missing.returncode, 1)
        self.assertIn('no block for stage(s) nope', missing.stderr)


class NarrationTiming(ReelFixture):
    """Tier 3: narrate an existing MP4 (for example a Manim render) from a timing spec."""

    def timing(self, **changes):
        spec = {'schema': 'narration-timing/1', 'title': 'Scene', 'duration': 6, 'stages': [
            {'id': 'intro', 'narration': 'Scores appear on a line.', 'start': 0.5, 'end': 2.5},
            {'id': 'morph', 'narration': 'They become weights.', 'start': 3.0, 'end': 5.5}]}
        spec.update(changes)
        path = self.out / 'timing.json'
        path.write_text(json.dumps(spec))
        return spec, path

    def test_timing_spec_gives_absolute_windows_and_subtitles_inside_them(self):
        _, path = self.timing()
        spec = reel_audio.load_timing(path)
        self.assertEqual([(a, b) for a, b, _ in render_reel.timeline(spec)], [(0.5, 2.5), (3.0, 5.5)])
        self.assertEqual(spec['duration'], 6)
        cues = render_reel.parse_srt(render_reel.srt(spec))
        self.assertGreaterEqual(cues[0][0], 0.5)
        self.assertLessEqual(cues[0][1], 2.5)
        self.assertGreaterEqual(cues[-1][0], 3.0)
        # a reel spec still loads through the same entry point
        self.captured()
        _, reel = self.spec()
        self.assertEqual(len(reel_audio.load_timing(reel)['stages']), 3)

    def test_bad_timing_specs_are_rejected(self):
        stages = lambda **kw: [dict({'id': 'a', 'narration': 'One.', 'start': 0, 'end': 2}, **kw)]
        cases = {
            'non-overlapping': [{'id': 'a', 'narration': 'One.', 'start': 0, 'end': 3},
                                {'id': 'b', 'narration': 'Two.', 'start': 2, 'end': 4}],
            'unknown field(s) voice': stages(voice='x'),
            'too fast': stages(narration='one two three four five six seven eight nine ten eleven twelve.'),
            'sentence-punctuated': stages(narration='no punctuation'),
            'seconds from 0 to 900': stages(start=-1),
            '"end" must be a number of seconds': stages(end=5000),
        }
        for needle, value in cases.items():
            with self.subTest(needle):
                _, path = self.timing(stages=value)
                with self.assertRaises(render_reel.ReelError) as ctx:
                    reel_audio.load_timing(path)
                self.assertIn(needle, str(ctx.exception))
        _, path = self.timing(duration=4)
        with self.assertRaises(render_reel.ReelError):
            reel_audio.load_timing(path)

    def fake_synth(self, engine, jobs, args, files, workdir):
        import math as m
        for i, (_, out) in enumerate(jobs):
            n = int(reel_audio.RATE * (0.9 + 0.2 * i))
            pcm = b''.join(int(9000 * m.sin(2 * m.pi * 220 * k / reel_audio.RATE)).to_bytes(2, 'little', signed=True)
                           for k in range(n))
            with wave.open(str(out), 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(reel_audio.RATE); w.writeframes(pcm)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs FFmpeg to make a synthetic MP4')
    def test_external_mp4_is_narrated_muxed_and_verified_without_a_player(self):
        quiet = unittest.mock.patch('sys.stdout', new_callable=io.StringIO)
        quiet.start()
        self.addCleanup(quiet.stop)
        _, path = self.timing()
        video = self.out / 'scene.mp4'  # stands in for a Manim render
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=s=320x180:d=6:r=12',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(video)], check=True)
        wav, cues, srt = self.out / 'voice.wav', self.out / 'voice.cues.json', self.out / 'voice.srt'
        with unittest.mock.patch.object(reel_audio, 'pick_engine', return_value=('say', None)), \
                unittest.mock.patch.object(reel_audio, 'synth', self.fake_synth):
            code = reel_audio.main(['tts', str(path), '-o', str(wav), '--video', str(video), '--srt', str(srt)])
        self.assertEqual(code, 0)
        meta = json.loads(cues.read_text())
        self.assertEqual(meta['video'], 'scene.mp4')
        self.assertAlmostEqual(meta['duration'], 6, delta=0.05)
        self.assertEqual([c['speech_start'] for c in meta['cues']], [0.65, 3.15])
        with wave.open(str(wav)) as w:
            self.assertAlmostEqual(w.getnframes() / w.getframerate(), 6, delta=0.05)
        final = self.out / 'scene-narrated.mp4'
        self.assertEqual(reel_audio.main(['mux', str(video), '--audio', str(wav), '--srt', str(srt), '-o', str(final)]), 0)
        report = self.out / 'audio.json'
        self.assertEqual(reel_audio.main(['verify', str(final), '--cues', str(cues), '--json', str(report)]), 0)
        result = json.loads(report.read_text())
        self.assertEqual(result['streams'], ['video', 'audio', 'subtitle'])
        self.assertTrue(all(c['ok'] for c in result['cues']), result['cues'])
        # a window that runs past the video is refused before any synthesis
        _, late = self.timing(duration=None, stages=[{'id': 'x', 'narration': 'Too late.', 'start': 5, 'end': 8}])
        with unittest.mock.patch.object(reel_audio, 'synth', side_effect=AssertionError('synthesized')):
            self.assertEqual(reel_audio.main(['tts', str(late), '-o', str(self.out / 'late.wav'), '--video', str(video),
                                              '--engine', 'none']), 1)


    def test_video_must_be_a_regular_file_with_a_bounded_length(self):
        _, path = self.timing()
        for target, needle in ((self.out, 'regular file'), (self.out / 'missing.mp4', 'does not exist')):
            with self.subTest(needle), self.assertRaises(render_reel.ReelError) as ctx:
                reel_audio.video_duration(target)
            self.assertIn(needle, str(ctx.exception))
        video = self.out / 'long.mp4'
        video.write_bytes(b'not really a video')
        err = io.StringIO()
        with unittest.mock.patch.object(reel_audio, 'video_duration', return_value=3600.0), \
                unittest.mock.patch.object(reel_audio, 'synth', side_effect=AssertionError('synthesized')), \
                unittest.mock.patch('sys.stderr', err):
            code = reel_audio.main(['tts', str(path), '-o', str(self.out / 'long.wav'), '--video', str(video), '--engine', 'none'])
        self.assertEqual(code, 1)
        self.assertIn('900', err.getvalue())
        self.assertFalse((self.out / 'long.wav').exists())

    def test_streamed_track_has_exact_length_and_refuses_overlap_or_overrun(self):
        tone = b'\x10\x00' * 100
        wav = self.out / 'track.wav'
        reel_audio.assemble([(0.5, tone), (0.01, tone)], 2.5, 1000, wav)
        with wave.open(str(wav)) as w:
            frames = w.readframes(w.getnframes())
        self.assertEqual(len(frames), 2 * 2500)
        self.assertEqual(frames[2 * 500:2 * 600], tone)
        self.assertEqual(frames[2 * 600:], bytes(2 * 1900))
        for segments, total, needle in (([(0.0, tone), (0.05, tone)], 2, 'overlaps'),
                                        ([(1.95, tone)], 2, 'runs past'),
                                        ([], 0, 'outside'), ([], 901, 'outside')):
            with self.subTest(needle), self.assertRaises(render_reel.ReelError) as ctx:
                reel_audio.assemble(segments, total, 1000, self.out / 'bad.wav')
            self.assertIn(needle, str(ctx.exception))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs FFmpeg to make synthetic media')
    def test_video_length_comes_from_the_video_stream_not_the_container(self):
        mixed = self.out / 'mixed.mp4'  # 4 s of picture, 8 s of sound
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=s=160x90:d=4:r=12', '-f', 'lavfi',
                        '-i', 'sine=d=8', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(mixed)], check=True)
        self.assertAlmostEqual(reel_audio.video_duration(mixed), 4, delta=0.1)
        _, path = self.timing(duration=None)  # windows end at 5.5 s: past the picture
        err = io.StringIO()
        with unittest.mock.patch.object(reel_audio, 'synth', side_effect=AssertionError('synthesized')), \
                unittest.mock.patch('sys.stderr', err):
            code = reel_audio.main(['tts', str(path), '-o', str(self.out / 'm.wav'), '--video', str(mixed), '--engine', 'none'])
        self.assertEqual(code, 1)
        self.assertIn('4.00s', err.getvalue())
        sound = self.out / 'sound.m4a'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=d=2', '-c:a', 'aac', str(sound)], check=True)
        with self.assertRaises(render_reel.ReelError) as ctx:
            reel_audio.video_duration(sound)
        self.assertIn('no video stream', str(ctx.exception))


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
        self.assertEqual(say.returncode, 1)
        self.assertIn('say', say.stderr)
        kokoro = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'n.wav', '--engine', 'kokoro',
                             '--kokoro-dir', self.root, env=env)
        self.assertEqual(kokoro.returncode, 1)
        self.assertIn('fetch_kokoro.py', kokoro.stderr)

    def test_tts_outputs_must_be_new_and_distinct(self):
        _, path = self.spec()
        env = silent_path(self.root)
        same = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'n.wav', '--srt', self.out / 'n.wav', env=env)
        self.assertEqual(same.returncode, 1)
        self.assertIn('same file', same.stderr)
        (self.out / 'n.srt').write_text('keep')
        exists = self.script('reel_audio.py', 'tts', path, '-o', self.out / 'n.wav', '--srt', self.out / 'n.srt', env=env)
        self.assertEqual(exists.returncode, 1)
        self.assertEqual((self.out / 'n.srt').read_text(), 'keep')
        inside = self.script('reel_audio.py', 'tts', path, '-o', self.repo / 'n.wav', '--repo', self.repo, env=env)
        self.assertEqual(inside.returncode, 1)
        self.assertIn('inside the target repo', inside.stderr)

    def test_mux_and_verify_without_ffmpeg_report_fallback(self):
        env = silent_path(self.root)
        mux = self.script('reel_audio.py', 'mux', self.out / 'v.mp4', '--audio', self.out / 'a.wav', '-o', self.out / 'o.mp4', env=env)
        self.assertEqual(mux.returncode, 1)
        self.assertIn('Fallback: deliver the silent MP4', mux.stderr)
        verify = self.script('reel_audio.py', 'verify', self.out / 'o.mp4', env=env)
        self.assertEqual(verify.returncode, 1)
        self.assertIn('remain unverified', verify.stderr)

    def test_mux_command_is_list_form_with_local_inputs_only(self):
        cmd = reel_audio.mux_command('in put.mp4', 'https://example.org/a.wav', 'out.mp4', 'subs; rm -rf x.srt')
        self.assertIsInstance(cmd, list)
        inputs = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == '-i']
        self.assertEqual(len(inputs), 3)
        for value in inputs + [cmd[-1]]:
            self.assertTrue(value.startswith('file:/'), value)
        self.assertEqual(cmd.count('-protocol_whitelist'), 3)
        self.assertEqual(cmd[cmd.index('-c:s') + 1], 'mov_text')

    def test_say_command_delimiters_are_neutralised(self):
        text = reel_audio.say_text('Read [[rate 400]] this ]]] literally [[[.')
        self.assertNotIn('[[', text)
        self.assertNotIn(']]', text)
        self.assertIn('rate 400', text)

    def test_kokoro_probe_ignores_modules_in_the_current_folder(self):
        planted = self.root / 'planted'
        planted.mkdir()
        (planted / 'kokoro_onnx.py').write_text('')
        cwd = os.getcwd()
        os.chdir(planted)
        try:
            self.assertFalse(reel_audio.kokoro_importable(sys.executable))
        finally:
            os.chdir(cwd)

    def test_new_scripts_never_use_a_shell(self):
        for name in ('render_reel.py', 'reel_audio.py', 'fetch_kokoro.py'):
            source = (ROOT / 'scripts' / name).read_text()
            self.assertNotIn('shell=True', source, name)
            self.assertNotIn('os.system', source, name)


class KokoroVerification(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.model, self.voices = fetch_kokoro.VARIANTS['int8']
        (self.dir / self.model).write_bytes(b'model bytes')
        (self.dir / self.voices).write_bytes(b'voice bytes')

    def pins(self, model=b'model bytes', voices=b'voice bytes'):
        return unittest.mock.patch.dict(fetch_kokoro.FILES, {
            self.model: (len(model), hashlib.sha256(model).hexdigest()),
            self.voices: (len(voices), hashlib.sha256(voices).hexdigest())})

    def test_tampered_model_is_rejected_before_loading(self):
        with self.pins(model=b'other bytes'):
            with self.assertRaisesRegex(render_reel.ReelError, 'failed verification'):
                reel_audio.kokoro_files(self.dir, 'int8')

    def test_pinned_files_verify_and_only_the_requested_variant_is_used(self):
        with self.pins():
            model, voices = reel_audio.kokoro_files(self.dir, 'int8')
        self.assertEqual((model.name, voices.name), (self.model, self.voices))
        self.assertTrue(model.is_absolute())
        (self.dir / 'kokoro-v9.onnx').write_bytes(b'foreign')
        self.assertIsNone(reel_audio.kokoro_files(self.dir / 'missing', 'int8'))
        with self.assertRaises(render_reel.ReelError):  # fp32 is selected explicitly, voices alone fail its check
            reel_audio.kokoro_files(self.dir, 'fp32')

    def test_symlinked_model_is_refused(self):
        real = self.dir / 'real.onnx'
        (self.dir / self.model).rename(real)
        (self.dir / self.model).symlink_to(real)
        with self.pins():
            with self.assertRaisesRegex(render_reel.ReelError, 'not a regular file'):
                reel_audio.kokoro_files(self.dir, 'int8')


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
    payload = b'synthetic voices'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / 'kokoro'
        self.dest.mkdir()
        self.calls = []

    def opener(self, payload, during=None):
        def open_url(url, timeout):
            self.calls.append(url)
            if during:
                during()
            return FakeResponse(payload)
        return open_url

    def pinned(self):
        return unittest.mock.patch.dict(fetch_kokoro.FILES, {
            'voices-v1.0.bin': (len(self.payload), hashlib.sha256(self.payload).hexdigest())})

    def test_refuses_without_explicit_opt_in(self):
        err = io.StringIO()
        dest = self.root / 'new'
        with unittest.mock.patch('sys.stderr', err):
            code = fetch_kokoro.main(['--dest', str(dest)], opener=self.opener(b'x'))
        self.assertEqual(code, 2)
        self.assertEqual(self.calls, [])
        self.assertFalse(dest.exists())
        self.assertIn('--yes-download', err.getvalue())
        self.assertIn(fetch_kokoro.FILES['voices-v1.0.bin'][1], err.getvalue())

    def test_checksum_mismatch_removes_the_download(self):
        with self.assertRaisesRegex(fetch_kokoro.FetchError, 'does not match pinned'):
            fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(b'tampered'))
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_oversized_stream_is_aborted(self):
        with self.pinned():
            with self.assertRaisesRegex(fetch_kokoro.FetchError, 'more than the pinned'):
                fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload + b'extra' * 10))
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_verified_download_then_reuse_and_tampered_file_refusal(self):
        with self.pinned():
            self.assertEqual(fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload)), 'downloaded')
            self.assertEqual(fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload)), 'kept')
            self.assertEqual(len(self.calls), 1)
            (self.dest / 'voices-v1.0.bin').write_bytes(b'tampered voices!')
            with self.assertRaisesRegex(fetch_kokoro.FetchError, 'SHA-256'):
                fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload))
        self.assertEqual(len(self.calls), 1)

    def test_symlinked_target_and_planted_part_file_are_not_followed(self):
        victim = self.root / 'victim.txt'
        victim.write_text('do not touch')
        (self.dest / 'voices-v1.0.bin.part').symlink_to(victim)  # the old predictable temp name
        with self.pinned():
            self.assertEqual(fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload)), 'downloaded')
        self.assertEqual(victim.read_text(), 'do not touch')
        self.assertTrue((self.dest / 'voices-v1.0.bin.part').is_symlink())
        other = self.root / 'other'
        other.mkdir()
        (other / 'voices-v1.0.bin').symlink_to(victim)
        with self.pinned():
            with self.assertRaisesRegex(fetch_kokoro.FetchError, 'not a regular file'):
                fetch_kokoro.fetch('voices-v1.0.bin', other, self.opener(self.payload))
        self.assertEqual(victim.read_text(), 'do not touch')

    def test_a_file_published_meanwhile_is_verified_not_replaced(self):
        target = self.dest / 'voices-v1.0.bin'
        with self.pinned():
            result = fetch_kokoro.fetch('voices-v1.0.bin', self.dest,
                                        self.opener(self.payload, lambda: target.write_bytes(self.payload)))
            self.assertEqual(result, 'kept')
            target.unlink()
            with self.assertRaisesRegex(fetch_kokoro.FetchError, 'pinned size'):
                fetch_kokoro.fetch('voices-v1.0.bin', self.dest, self.opener(self.payload, lambda: target.write_bytes(b'x')))
        self.assertEqual(target.read_bytes(), b'x')
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ['voices-v1.0.bin'])

    def test_pins_are_https_release_assets_with_sha256(self):
        self.assertTrue(fetch_kokoro.BASE.startswith('https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-'))
        for name, (size, digest) in fetch_kokoro.FILES.items():
            self.assertRegex(digest, r'^[0-9a-f]{64}$', name)
            self.assertGreater(size, 1_000_000)
        for names in fetch_kokoro.VARIANTS.values():
            self.assertTrue(all(n in fetch_kokoro.FILES for n in names))


@unittest.skipUnless(shutil.which('node'), 'needs Node.js')
class ExporterWithoutOptionalTools(ReelFixture):
    """The exporter's dependency checks, run with Node only (no Playwright, no FFmpeg)."""

    def node(self, *args):
        bin_dir = self.root / 'node-only'
        bin_dir.mkdir(exist_ok=True)
        if not (bin_dir / 'node').exists():
            (bin_dir / 'node').symlink_to(shutil.which('node'))
        env = dict(os.environ, PATH=str(bin_dir), NODE_PATH=str(self.root / 'no-modules'))
        return subprocess.run([str(bin_dir / 'node'), str(ROOT / 'scripts' / 'export_trace_video.mjs'), *map(str, args)],
                              capture_output=True, text=True, env=env, cwd=self.root)

    def player(self):
        self.captured()
        _, path = self.spec()
        out = self.out / 'reel.html'
        self.assertEqual(self.script('render_reel.py', 'render', path, '-o', out).returncode, 0)
        return out, out.read_text()

    def test_missing_playwright_leaves_the_html_player_usable(self):
        player, page = self.player()
        result = self.node(player, '--stills-dir', self.out / 'story')
        if 'Playwright is not installed' not in result.stderr:
            self.skipTest('Playwright is resolvable from this checkout')
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.out / 'story').exists())
        self.assertEqual(player.read_text(), page)

    def test_missing_ffmpeg_is_reported_clearly(self):
        player, _ = self.player()
        result = self.node(player, '-o', self.out / 'reel.mp4')
        self.assertEqual(result.returncode, 1)
        self.assertIn('ffmpeg is not installed or not on PATH', result.stderr)
        self.assertNotIn('ENOENT', result.stderr)
        self.assertFalse((self.out / 'reel.mp4').exists())

    def test_usage_errors_exit_2(self):
        player, _ = self.player()
        (self.out / 'story').mkdir()
        self.assertEqual(self.node(player, '--stills-dir', self.out / 'story').returncode, 2)
        self.assertEqual(self.node(player).returncode, 2)


FAKE_PLAYWRIGHT = r"""
const fs = require('fs');
const log = e => fs.appendFileSync(process.env.FAKE_LOG, JSON.stringify(e) + '\n');
const page = {
  async goto(url) { log({ goto: url }); },
  async evaluate(fn, arg) {
    const src = fn.toString();
    if (src.includes('window.explainTrace &&'))
      return process.env.FAKE_TRACE ? JSON.parse(process.env.FAKE_TRACE) : { duration: 0.25, width: 1280, height: 720, storyboard: [0] };
    if (src.includes('qa()')) return [];
    return undefined;
  },
  async setViewportSize() {},
  locator() { return { async screenshot({ path }) { fs.writeFileSync(path, 'png'); } }; },
};
const context = {
  async route(pattern) { log({ contextRoute: String(pattern), pages: this.pages }); },
  ...(process.env.FAKE_OLD_PLAYWRIGHT ? {} : { async routeWebSocket() { log({ routeWebSocket: true }); } }),
  pages: 0,
  async newPage() { this.pages++; log({ newPage: true }); return page; },
  on() {},
};
module.exports.chromium = {
  async launch(options) {
    log({ launch: options });
    if (options.chromiumSandbox && process.env.FAKE_NO_SANDBOX) throw new Error('No usable sandbox!');
    return { async newContext(o) { log({ newContext: o }); return context; }, async close() {} };
  },
};
"""


@unittest.skipUnless(shutil.which('node'), 'needs Node.js')
class ExporterWithFakeTools(ReelFixture):
    """Exporter isolation and publishing, offline: a stub Playwright module and a stub ffmpeg."""

    def setUp(self):
        super().setUp()
        mod = self.root / 'fake_modules' / 'playwright'
        mod.mkdir(parents=True)
        (mod / 'index.js').write_text(FAKE_PLAYWRIGHT)
        self.bin = self.root / 'fake-bin'
        self.bin.mkdir()
        (self.bin / 'node').symlink_to(shutil.which('node'))
        ffmpeg = self.bin / 'ffmpeg'
        ffmpeg.write_text('#!/bin/sh\n[ "$2" = "-version" ] && exit 0\nfor last; do :; done\n'
                          'printf partial > "$last"\n[ -n "$FAKE_RACE" ] && printf other > "$FAKE_RACE"\n'
                          '[ -n "$FAKE_FFMPEG_FAIL" ] && exit 1\nexit 0\n')
        ffmpeg.chmod(0o755)
        self.player = self.out / 'player.html'
        self.player.write_text('<html></html>')
        self.log = self.root / 'calls.jsonl'

    def export(self, *args, **env):
        environ = dict(os.environ, PATH=str(self.bin), NODE_PATH=str(self.root / 'fake_modules'), FAKE_LOG=str(self.log), **env)
        return subprocess.run([str(self.bin / 'node'), str(ROOT / 'scripts' / 'export_trace_video.mjs'), str(self.player),
                               *map(str, args)], capture_output=True, text=True, env=environ, cwd=self.root)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_mp4_is_published_only_after_success_and_never_replaces(self):
        out = self.out / 'reel.mp4'
        failed = self.export('-o', out, FAKE_FFMPEG_FAIL='1')
        self.assertEqual(failed.returncode, 1)
        self.assertFalse(out.exists())
        self.assertEqual([p.name for p in self.out.iterdir() if p.name.startswith('.export-')], [])
        ok = self.export('-o', out)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(out.read_text(), 'partial')
        self.assertEqual([p.name for p in self.out.iterdir() if p.name.startswith('.export-')], [])
        raced = self.out / 'raced.mp4'
        race = self.export('-o', raced, FAKE_RACE=str(raced))  # another writer creates the name mid-export
        self.assertEqual(race.returncode, 1)
        self.assertIn('appeared during the export', race.stderr)
        self.assertEqual(raced.read_text(), 'other')
        out.write_text('keep')
        again = self.export('-o', out)
        self.assertEqual(again.returncode, 2)
        self.assertEqual(out.read_text(), 'keep')

    def test_requests_are_controlled_at_context_level_before_any_page(self):
        result = self.export('--stills-dir', self.out / 'story')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        context = next(c['newContext'] for c in calls if 'newContext' in c)
        self.assertTrue(context['offline'])
        self.assertEqual(context['serviceWorkers'], 'block')
        route = next(c for c in calls if 'contextRoute' in c)
        self.assertEqual(route['pages'], 0)
        names = [next(iter(c)) for c in calls]
        self.assertLess(names.index('routeWebSocket'), names.index('newPage'))
        self.assertTrue(next(c['launch'] for c in calls if 'launch' in c)['chromiumSandbox'])

    def test_stills_sample_declared_beats_or_start_mid_and_settled_per_frame(self):
        declared = json.dumps({'duration': 4, 'height': 720, 'storyboard': [0.1, 1.5, 3.9], 'labels': ['a p=0.02', 'a p=0.40', 'a p=0.97']})
        self.assertEqual(self.export('--stills-dir', self.out / 'declared', FAKE_TRACE=declared).returncode, 0)
        qa = json.loads((self.out / 'declared' / 'qa.json').read_text())
        self.assertEqual([b['beat'] for b in qa['beats']], ['a p=0.02', 'a p=0.40', 'a p=0.97'])
        fallback = json.dumps({'duration': 6, 'height': 720, 'frames': 2})
        self.assertEqual(self.export('--stills-dir', self.out / 'fallback', FAKE_TRACE=fallback).returncode, 0)
        qa = json.loads((self.out / 'fallback' / 'qa.json').read_text())
        self.assertEqual([round(b['time'], 2) for b in qa['beats']], [0.01, 1.5, 2.99, 3.01, 4.5, 5.99])

    def test_old_playwright_without_websocket_routing_is_refused(self):
        result = self.export('--stills-dir', self.out / 'old', FAKE_OLD_PLAYWRIGHT='1')
        self.assertEqual(result.returncode, 1)
        self.assertIn('Playwright 1.48', result.stderr)
        self.assertNotIn({'newPage': True}, self.calls())

    def test_capture_path_ignores_non_string_references(self):
        for ref in (None, '', 3, ['capture.json']):
            self.assertIsNone(render_reel.capture_path({'capture': ref}, self.out / 'reel.json'))

    def test_unsandboxed_launch_needs_the_explicit_flag(self):
        refused = self.export('--stills-dir', self.out / 'a', FAKE_NO_SANDBOX='1')
        self.assertEqual(refused.returncode, 1)
        self.assertIn('--no-sandbox', refused.stderr)
        self.assertEqual([c['launch']['chromiumSandbox'] for c in self.calls() if 'launch' in c], [True])
        self.log.unlink()
        allowed = self.export('--stills-dir', self.out / 'b', '--no-sandbox', FAKE_NO_SANDBOX='1')
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertIn('sandbox disabled', allowed.stderr)
        self.assertEqual([c['launch']['chromiumSandbox'] for c in self.calls() if 'launch' in c], [False])


def playwright_available():
    if not shutil.which('node'):
        return False
    probe = subprocess.run(['node', '-e', 'require("playwright")'], capture_output=True, cwd=ROOT / 'scripts')
    return probe.returncode == 0


@unittest.skipUnless(playwright_available(), 'needs Node.js with Playwright on NODE_PATH (set PLAYWRIGHT_CHANNEL=chrome to reuse Chrome)')
class StoryboardInBrowser(ReelFixture):
    def stills(self, spec_path, name):
        out = self.out / f'{name}.html'
        self.assertEqual(self.script('render_reel.py', 'render', spec_path, '-o', out, '--captions').returncode, 0)
        channel = os.environ.get('PLAYWRIGHT_CHANNEL')
        args = ['node', str(ROOT / 'scripts' / 'export_trace_video.mjs'), str(out), '--stills-dir', str(self.out / name)]
        result = subprocess.run(args + (['--browser-channel', channel] if channel else []), capture_output=True, text=True)
        return result, json.loads((self.out / name / 'qa.json').read_text())

    def test_clean_reel_passes_and_filled_panels_are_flagged(self):
        self.captured()
        _, path = self.spec()
        result, qa = self.stills(path, 'clean')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((qa['stills'], qa['findings']), (9, []))  # start, mid and settled per stage
        spec, path = self.spec()
        for st in spec['stages']:
            st['code'] = [f'line_{i} = {i}' for i in range(5)]
            st['before'] = st['before'] * 4
            st['after'] = st['after'] * 4
        path.write_text(json.dumps(spec))
        result, qa = self.stills(path, 'filled')
        self.assertEqual(result.returncode, 1)
        problems = {f['problem'] for f in qa['findings']}
        self.assertTrue(problems & {'clipped vertically', 'caption covers content'}, problems)

    def visual(self, mutate=None):
        return VisualReel.visual_spec(self, mutate)

    HOSTILE, files, scene = SceneTemplate.HOSTILE, SceneTemplate.files, SceneTemplate.scene

    def test_animated_math_and_diagram_reel_is_clean_at_every_beat(self):
        _, path = self.visual()
        result, qa = self.stills(path, 'visual')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(qa['findings'], [])
        self.assertGreaterEqual(qa['stills'], 8)
        self.assertTrue(any(0.1 < float(b['beat'].split('p=')[1]) < 0.9 for b in qa['beats']))

    def test_mid_animation_overflow_fails_qa_while_start_and_settled_stills_pass(self):
        def crowd(spec):  # six grids visible together only in the middle of the stage
            spec['stages'][0]['visual']['math']['beats'] = [
                {'kind': 'heatmap', 'rows': [['0.42', '0.16'], ['0.16', '0.42']], 'at': 0.3, 'until': 0.7} for _ in range(6)]
        _, path = self.visual(crowd)
        result, qa = self.stills(path, 'crowded')
        self.assertEqual(result.returncode, 1)
        flagged = {f['beat'] for f in qa['findings']}
        self.assertTrue(flagged, qa)
        for beat in flagged:
            # visible from 0.3 until the fade after 0.7 ends (0.06 later)
            self.assertTrue(beat.startswith('attend') and 0.3 < float(beat.split('p=')[1]) < 0.76, beat)
        self.assertNotIn('attend p=0.02', flagged)
        self.assertNotIn('attend p=0.97', flagged)

    def test_bespoke_scene_template_meets_the_player_contract(self):
        channel = os.environ.get('PLAYWRIGHT_CHANNEL')
        args = ['node', str(ROOT / 'scripts' / 'export_trace_video.mjs'), str(ROOT / 'assets' / 'explain-trace-scene.html'),
                '--stills-dir', str(self.out / 'scene')]
        result = subprocess.run(args + (['--browser-channel', channel] if channel else []), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        qa = json.loads((self.out / 'scene' / 'qa.json').read_text())
        self.assertEqual((qa['stills'], qa['findings']), (11, []))
        self.assertGreater(qa['checks'], 30)  # QA also runs between the stills
        stills = [(self.out / 'scene' / f'still-{i:03d}.png').read_bytes() for i in (3, 4, 5)]
        self.assertEqual(len(set(stills)), 3)  # the transition moves between beats

    def test_scene_filled_with_hostile_data_still_exports_cleanly(self):
        scene = self.scene()
        self.assertEqual(scene.returncode, 0, scene.stderr)
        channel = os.environ.get('PLAYWRIGHT_CHANNEL')
        args = ['node', str(ROOT / 'scripts' / 'export_trace_video.mjs'), str(self.out / 'scene.html'),
                '--stills-dir', str(self.out / 'filled')]
        result = subprocess.run(args + (['--browser-channel', channel] if channel else []), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(json.loads((self.out / 'filled' / 'qa.json').read_text())['findings'], [])

    def test_overlap_between_a_retiring_and_an_arriving_beat_is_caught(self):
        rows = [['1.0', '0.0']] * 6

        def tall(spec):
            spec['stages'][0]['visual']['math']['beats'] = [
                {'kind': 'matrix', 'label': 'rows', 'rows': rows, 'at': 0.10, 'span': 0.10, 'until': 0.30},
                {'kind': 'matrix', 'label': 'rows again', 'rows': rows, 'at': 0.34, 'span': 0.20}]
        _, path = self.visual(tall)
        result, qa = self.stills(path, 'tall')
        self.assertEqual(result.returncode, 1, qa)
        flagged = [f for f in qa['findings'] if f['beat'] and f['beat'].startswith('attend')]
        self.assertTrue(flagged, qa['findings'])
        self.assertTrue(all(f['still'] is None for f in flagged))  # found by a QA sample, not a still
        self.assertTrue(any(0.33 <= float(f['beat'].split('p=')[1]) <= 0.37 for f in flagged), flagged)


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
        again = self.script('reel_audio.py', 'mux', video, '--audio', wav, '-o', final)
        self.assertEqual(again.returncode, 1)
        self.assertIn('exists', again.stderr)
        verify = self.script('reel_audio.py', 'verify', final, '--cues', cues, '--json', self.out / 'audio.json')
        self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)
        report = json.loads((self.out / 'audio.json').read_text())
        self.assertEqual(report['streams'], ['video', 'audio', 'subtitle'])
        self.assertTrue(all(c['ok'] for c in report['cues']))
        self.assertEqual(sorted(p.name for p in self.out.iterdir() if p.name.startswith('.')), [])


if __name__ == '__main__':
    unittest.main()
