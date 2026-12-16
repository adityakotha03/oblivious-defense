"""Launcher checks use tiny subprocesses and never import the ML stack."""

import ast
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import run_experiment as runner


class ExperimentRunnerTests(unittest.TestCase):
    def test_all_presets_reference_supported_backend_arguments(self):
        for path in runner.CONFIGS.rglob('*.json'):
            if 'profiles' in path.parts:
                continue
            with self.subTest(path=path):
                config = runner.load_config(path)
                overrides = {key: '/tmp/example.pt' for key in config.get('required_args', [])}
                plan = runner.build_plan(config, overrides, sys.executable)
                tree = ast.parse((runner.ROOT / config['script']).read_text())
                supported = {
                    arg.value.removeprefix('--')
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'add_argument'
                    for arg in node.args
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                    and arg.value.startswith('--')
                }
                for run in plan:
                    self.assertLessEqual(set(run['args']), supported)
                    self.assertFalse(any('{root}' in token for token in run['command']))

    def test_grid_cartesian_product_and_axis_override(self):
        config = runner.load_config(runner.resolve_config('quantization_bits_patch'))
        self.assertEqual(len(runner.build_plan(config, {}, sys.executable)), 14)
        plan = runner.build_plan(config, {'quantize-bits': 4, 'spatial-mask': False}, sys.executable)
        self.assertEqual(len(plan), 2)
        self.assertNotIn('--spatial-mask', plan[0]['command'])
        self.assertEqual(plan[0]['args']['quantize-bits'], 4)

    def test_templates_and_multivalue_flags(self):
        config = runner.load_config(runner.resolve_config('finetuning_pruned_channels'))
        plan = runner.build_plan(config, {}, sys.executable)
        for run in plan:
            self.assertEqual(run['requires'], [run['args']['pruning-results-dir'] + '/config.json'])
            command = run['command']
            offset = command.index('--mean')
            self.assertEqual(command[offset+1:offset+4], ['0.4914', '0.4822', '0.4465'])

    def test_inheritance_and_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'base.json').write_text(json.dumps({'args': {'seed': 42, 'dataset': 'CIFAR10'}}))
            (root/'child.json').write_text(json.dumps({'extends': 'base.json', 'args': {'seed': 5}}))
            self.assertEqual(runner.load_config(root/'child.json')['args'], {'seed': 5, 'dataset': 'CIFAR10'})
            (root/'base.json').write_text(json.dumps({'extends': 'child.json'}))
            with self.assertRaisesRegex(ValueError, 'Circular'):
                runner.load_config(root/'child.json')

    def test_invalid_grid_and_required_checkpoint(self):
        config = runner.load_config(runner.resolve_config('attack'))
        config['grid'] = {'seed': []}
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            runner.build_plan(config, {}, sys.executable)
        config = runner.load_config(runner.resolve_config('create_checkpoint'))
        with self.assertRaisesRegex(ValueError, '--set model'):
            runner.build_plan(config, {}, sys.executable)

    def test_dry_run_from_another_directory_creates_no_run_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'runs'
            result = subprocess.run([sys.executable, str(runner.ROOT/'run_experiment.py'),
                                     'quantization_bits', '--dry-run', '--runs-dir', str(output)],
                                    cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('7 run(s)', result.stdout)
            self.assertFalse(output.exists())

    def test_missing_prerequisites_start_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root/'missing.json'
            config.write_text(json.dumps({'script': 'train_clean_model.py', 'requires': [str(root/'absent')]}))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main([str(config), '--runs-dir', str(root/'runs')])
            self.assertFalse((root/'runs').exists())

    def test_subprocess_logs_fail_fast_and_keep_going(self):
        for keep_going in (False, True):
            with self.subTest(keep_going=keep_going), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/'record'
                plan = [
                    {'command': [sys.executable, '-c', 'print("failure output"); raise SystemExit(3)'], 'status': 'pending'},
                    {'command': [sys.executable, '-c', 'print("success output")'], 'status': 'pending'},
                ]
                with redirect_stdout(io.StringIO()):
                    code = runner.execute(plan, output, keep_going)
                self.assertEqual(code, 1)
                manifest = json.loads((output/'manifest.json').read_text())
                self.assertEqual(manifest['runs'][0]['returncode'], 3)
                self.assertIn('failure output', (output/'0001.log').read_text())
                self.assertEqual(manifest['runs'][1]['status'], 'completed' if keep_going else 'pending')


if __name__ == '__main__':
    unittest.main()
