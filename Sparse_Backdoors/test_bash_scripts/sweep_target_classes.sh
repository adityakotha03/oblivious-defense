#!/usr/bin/env bash
# Compatibility entrypoint. Edit experiments/sweeps/target_classes_patch.json for settings.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${TARGET_CLASSES:-}" ]]; then
    read -r -a targets <<< "$TARGET_CLASSES"
    for target in "${targets[@]}"; do
        "${PYTHON:-python}" "$script_dir/../run_experiment.py" sweeps/target_classes_patch --set "target-class=$target" -- "$@"
    done
    exit 0
fi
exec "${PYTHON:-python}" "$script_dir/../run_experiment.py" sweeps/target_classes_patch -- "$@"
