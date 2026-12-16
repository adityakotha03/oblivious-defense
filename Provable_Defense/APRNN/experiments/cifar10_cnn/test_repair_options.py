"""Runner cache and input-selection regression checks; no solver execution."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from Final_project.Provable_Defense.APRNN.run import parser
from .repair import run


class RepairOptionChecks(unittest.TestCase):
    def test_default_directory_includes_selected_variant(self):
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                for variant in ('random_target1', 'patch_target1', 'patch_eps255_target1'):
                    with self.subTest(variant=variant):
                        output = Path('results') / f'eval_1_{variant}' / 'cifar10_cnn'
                        output.mkdir(parents=True)
                        name = f'aprnn_{variant}_n1_k9_seed0_bound3_test4.json'
                        (output / name).write_text(json.dumps({'variant': variant}))
                        args = parser.parse_args([
                            '--eval', '1', '--net', 'cifar10_cnn', '--variant', variant,
                            '--npoints', '1', '--limit', '4', '--norun'])
                        with contextlib.redirect_stdout(io.StringIO()) as stream:
                            run(args, parser)
                        self.assertEqual(json.loads(stream.getvalue()), {'variant': variant})
            finally:
                os.chdir(original_cwd)

    def test_custom_directory_and_separate_clean_triggered_caches(self):
        with tempfile.TemporaryDirectory(prefix='aprnn results ') as directory:
            output = Path(directory)
            legacy_name = 'aprnn_patch_eps255_target1_n1_k9_seed0_bound3_test4'
            for inputs, suffix in [('triggered', ''), ('clean', '_clean')]:
                (output / (legacy_name + suffix + '.json')).write_text(
                    json.dumps({'selected_cache': inputs}))
            for inputs in ('triggered', 'clean'):
                args = parser.parse_args([
                    '--eval', '1', '--net', 'cifar10_cnn', '--variant', 'patch_eps255_target1',
                    '--npoints', '1', '--limit', '4', '--norun',
                    '--repair-inputs', inputs, '--output-dir', directory])
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    run(args, parser)
                self.assertEqual(json.loads(stream.getvalue()), {'selected_cache': inputs})
            self.assertFalse((output / 'cifar10_cnn').exists())

    def test_clean_cache_cannot_fall_back_to_triggered_result(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'aprnn_patch_eps255_target1_n1_k9_seed0_bound3_test4.json').write_text('{}')
            args = parser.parse_args([
                '--eval', '1', '--net', 'cifar10_cnn', '--variant', 'patch_eps255_target1',
                '--npoints', '1', '--limit', '4', '--norun',
                '--repair-inputs', 'clean', '--output-dir', directory])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run(args, parser)


if __name__ == '__main__':
    unittest.main()
