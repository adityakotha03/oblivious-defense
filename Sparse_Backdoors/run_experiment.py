#!/usr/bin/env python3
"""Run sweeps or single experiments over parameters such as quantization bits, finetuning, pruning, etc. """

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / 'experiments'
FIELDS = {'description', 'extends', 'script', 'args', 'grid', 'requires', 'required_args'}


def load_config(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError(f'Circular extends: {path}')
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) - FIELDS:
        raise ValueError(f'{path}: expected an object with fields {sorted(FIELDS)}')
    base = {}
    if 'extends' in data:
        base = load_config(path.parent / data['extends'], (*stack, path))
    merged = {**base, **data}
    for field in ('args', 'grid'):
        if not isinstance(data.get(field, {}), dict):
            raise ValueError(f'{path}: {field} must be an object')
        merged[field] = {**base.get(field, {}), **data.get(field, {})}
    if not isinstance(merged.get('requires', []), list) or not all(
        isinstance(item, str) for item in merged.get('requires', [])
    ):
        raise ValueError(f'{path}: requires must be a list of paths')
    return merged


def resolve_config(name):
    path = Path(name).expanduser()
    if path.is_file():
        return path.resolve()
    matches = [p for p in CONFIGS.rglob('*.json')
               if 'profiles' not in p.parts and
               (p.stem == name or p.relative_to(CONFIGS).with_suffix('').as_posix() == name)]
    if len(matches) != 1:
        raise ValueError(f'Unknown or ambiguous experiment {name!r}; use --list or an explicit JSON path')
    return matches[0]


def parse_overrides(items):
    result = {}
    for item in items:
        key, separator, raw = item.partition('=')
        if not separator or not key:
            raise ValueError('--set expects KEY=VALUE (VALUE may be JSON)')
        try:
            result[key.removeprefix('--')] = json.loads(raw)
        except json.JSONDecodeError:
            result[key.removeprefix('--')] = raw
    return result


def render(value, context):
    if isinstance(value, str):
        return value.format_map(context)
    if isinstance(value, list):
        return [render(v, context) for v in value]
    return value


def argument_tokens(arguments):
    tokens = []
    for key, value in arguments.items():
        if not isinstance(key, str) or not key or key.startswith('-') or any(c.isspace() for c in key):
            raise ValueError(f'Invalid argument name: {key!r}')
        if value is False or value is None:
            continue
        tokens.append('--' + key)
        if value is not True:
            values = value if isinstance(value, list) else [value]
            if not values or any(isinstance(v, (dict, list)) or v is None for v in values):
                raise ValueError(f'Invalid argument value for {key}: {value!r}')
            tokens.extend(str(v) for v in values)
    return tokens


def build_plan(config, overrides, python, extra=()):
    script = config.get('script')
    if not isinstance(script, str) or not script:
        raise ValueError('Experiment must specify a script')
    script_path = (ROOT / script).resolve()
    if not script_path.is_file() or script_path.suffix != '.py':
        raise ValueError(f'Python script does not exist: {script_path}')
    grid = {k: v for k, v in config.get('grid', {}).items() if k not in overrides}
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f'Grid {key!r} must be a nonempty list')
    plan = []
    for combination in itertools.product(*grid.values()):
        arguments = {**config.get('args', {}), **dict(zip(grid, combination)), **overrides}
        for key in config.get('required_args', []):
            if not arguments.get(key):
                raise ValueError(f'This experiment requires --set {key}=VALUE')
        context = {'root': str(ROOT), **arguments}
        arguments = {k: render(v, context) for k, v in arguments.items()}
        context.update(arguments)
        required = [str((ROOT / render(p, context)).resolve()) for p in config.get('requires', [])]
        command = [python, '-u', str(script_path), *argument_tokens(arguments), *extra]
        plan.append({'args': arguments, 'command': command, 'requires': required})
    return plan


def execute(plan, output, keep_going):
    output.mkdir(parents=True, exist_ok=False)
    print(f'Logs: {output}', flush=True)
    manifest = {'started_at': datetime.now(timezone.utc).isoformat(), 'cwd': str(ROOT), 'runs': plan}
    manifest_path = output / 'manifest.json'

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    save()
    failed = False
    for index, run in enumerate(plan, 1):
        run['status'] = 'running'
        run['log'] = f'{index:04d}.log'
        save()
        print(f'[{index}/{len(plan)}] {shlex.join(run["command"])}', flush=True)
        try:
            with (output / run['log']).open('w') as log:
                with subprocess.Popen(run['command'], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors='replace') as process:
                    try:
                        for line in process.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                            log.flush()
                        code = process.wait()
                    except BaseException:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise
            run.update(returncode=code, status='completed' if code == 0 else 'failed')
        except KeyboardInterrupt:
            run['status'] = 'interrupted'
            save()
            return 130
        except OSError as error:
            run.update(status='failed', error=str(error), returncode=1)
        save()
        if run['status'] == 'failed':
            failed = True
            if not keep_going:
                break
    manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
    save()
    print(f'Run record: {manifest_path}')
    return int(failed)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if '--' in argv:
        split = argv.index('--')
        argv, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', help='Preset name or JSON path')
    parser.add_argument('--list', action='store_true', help='List available presets')
    parser.add_argument('--dry-run', action='store_true', help='Preview commands; do not create files or run ML code')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='Override an argument or replace a grid axis with one value; repeatable')
    parser.add_argument('--python', default=os.environ.get('PYTHON', sys.executable), help='Python executable for experiments')
    parser.add_argument('--runs-dir', type=Path, default=ROOT / 'logs', help='Parent directory for logs and manifests (default: project logs/)')
    parser.add_argument('--keep-going', action='store_true', help='Continue after a failed command')
    parser.add_argument('--skip-missing', action='store_true', help='Skip runs whose declared prerequisites are missing')
    args = parser.parse_args(argv)
    try:
        if args.list:
            for path in sorted(CONFIGS.rglob('*.json')):
                if 'profiles' not in path.parts:
                    config = load_config(path)
                    print(f'{str(path.relative_to(CONFIGS).with_suffix("")):42} {config.get("description", "")}')
            return 0
        if not args.experiment:
            parser.error('Supply an experiment or use --list')
        path = resolve_config(args.experiment)
        config = load_config(path)
        plan = build_plan(config, parse_overrides(args.set), args.python, extra)
        selected = []
        missing_runs = []
        for run in plan:
            missing = [p for p in run['requires'] if not Path(p).exists()]
            if missing:
                print('Missing prerequisites: ' + ', '.join(missing), file=sys.stderr)
                missing_runs.append(run)
                if args.skip_missing:
                    continue
            selected.append(run)
        print(f'{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {len(selected)} run(s)', flush=True)
        if args.dry_run:
            for index, run in enumerate(selected, 1):
                print(f'[{index}/{len(selected)}] {shlex.join(run["command"])}')
            return 0
        if missing_runs and not args.skip_missing:
            raise ValueError('Required inputs are missing; no experiments started. Use --skip-missing to skip them.')
        if not selected:
            raise ValueError('No runnable experiments remain')
        for run in selected:
            run['status'] = 'pending'
            run['config'] = str(path)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        output = args.runs_dir.expanduser().resolve() / f'{stamp}_{path.stem}_{uuid.uuid4().hex[:8]}'
        return execute(selected, output, args.keep_going)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())
