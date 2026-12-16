#!/usr/bin/env bash
# Compatibility entrypoint. Edit experiments/single/finetuning.json for settings.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$script_dir/../run_experiment.py" single/finetuning --set spatial-mask=true --set eps=255 -- "$@"
