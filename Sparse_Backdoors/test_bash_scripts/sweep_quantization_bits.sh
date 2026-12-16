#!/usr/bin/env bash
# Compatibility entrypoint. Edit experiments/sweeps/quantization_bits.json for settings.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$script_dir/../run_experiment.py" sweeps/quantization_bits -- "$@"
