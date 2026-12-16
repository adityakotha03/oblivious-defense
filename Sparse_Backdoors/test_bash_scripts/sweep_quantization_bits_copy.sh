#!/usr/bin/env bash
# Compatibility entrypoint. Edit experiments/sweeps/target_classes_random.json for settings.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$script_dir/../run_experiment.py" sweeps/target_classes_random -- "$@"
