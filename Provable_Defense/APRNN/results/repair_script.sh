#!/usr/bin/env bash
# Run the saved repair configurations on clean or triggered inputs.
# Usage: bash results/repair_script.sh [--variant VARIANT] [--repair-inputs clean|triggered] [--dry-run] [extra run.py options]
# Run in the APRNN Python environment; use PYTHON to override python3.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."

dry_run=false
variant=patch_eps255_target1
repair_inputs=clean
extra_args=()
while (( $# )); do
    case "$1" in
        --variant)
            if (( $# < 2 )); then
                printf 'Error: --variant requires a value.\n' >&2
                exit 2
            fi
            variant="$2"
            shift 2
            ;;
        --variant=*)
            variant="${1#*=}"
            shift
            ;;
        --repair-inputs)
            if (( $# < 2 )); then
                printf 'Error: --repair-inputs requires a value (clean or triggered).\n' >&2
                exit 2
            fi
            repair_inputs="$2"
            shift 2
            ;;
        --repair-inputs=*)
            repair_inputs="${1#*=}"
            shift
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        *)
            extra_args+=("$1")
            shift
            ;;
    esac
done

case "$variant" in
    random_target1|patch_target1|patch_eps255_target1) ;;
    *)
        printf 'Error: invalid variant "%s". Choose random_target1, patch_target1, or patch_eps255_target1.\n' "$variant" >&2
        exit 2
        ;;
esac

case "$repair_inputs" in
    clean|triggered) ;;
    *)
        printf 'Error: invalid repair inputs "%s". Choose clean or triggered.\n' "$repair_inputs" >&2
        exit 2
        ;;
esac

# npoints, k, repair-bound; source runs used seed 0 and 10,000 test images.
configurations=(
    "1 7 1000"
    "25 7 1000"
    "50 7 1000"
    "1 9 1000"
    "10 9 1000"
    "10 9 1000"
    "50 9 1000"
    "500 9 1000"
)

for configuration in "${configurations[@]}"; do
    read -r npoints k bound <<< "$configuration"
    command=(
        "${PYTHON:-python3}" run.py --eval 1 --tool aprnn --net cifar10_cnn
        --variant "$variant" --repair-mode pointwise
        --npoints "$npoints" --k "$k" --seed 0 --repair-bound "$bound"
        --limit 10000 --repair-inputs "$repair_inputs"
        --output-dir "results/eval_1_${variant}/cifar10_cnn_repair_on_${repair_inputs}"
        "${extra_args[@]}"
    )
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$dry_run" == false ]]; then
        "${command[@]}"
    fi
done
