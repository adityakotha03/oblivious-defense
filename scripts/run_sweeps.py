"""Train the missing models of a grid and fill the sweep cache for them (the notebooks then read the cache).

    python scripts/run_sweeps.py                                   # poison rate 0 and the anchor rate, the study seeds
    python scripts/run_sweeps.py --seeds 3 4 5 --results-dir results/replication --runs-dir runs/replication
    python scripts/run_sweeps.py --sweeps identity quantize_weights --configs cifar10_cnn
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense import ANCHOR_RATE, CONFIGS, SEEDS  # noqa: E402
from oblivious_defense.study import POISONING_SWEEPS, poisoning_sweeps  # noqa: E402
from oblivious_defense.utils import PROJECT_ROOT, RESULTS_DIR, RUNS_DIR  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.0, ANCHOR_RATE])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--sweeps", nargs="+", default=list(POISONING_SWEEPS))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    args = parser.parse_args()
    sweeps = {name: POISONING_SWEEPS[name] for name in args.sweeps}
    results_dir, runs_dir = PROJECT_ROOT / args.results_dir, PROJECT_ROOT / args.runs_dir
    start = time.time()
    for seed in args.seeds:
        for rate in args.rates:
            for config in args.configs:
                began = time.time()
                rows = poisoning_sweeps(sweeps, [config], [(rate, seed)], results_dir, runs_dir=runs_dir)
                print(f"{config} rate={rate:g} seed={seed}: {len(rows)} rows, {time.time() - began:.0f}s, "
                      f"{rows.status.value_counts().to_dict()}, total {(time.time() - start) / 60:.0f} min", flush=True)
    print("cache complete", flush=True)
