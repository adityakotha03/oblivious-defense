"""Pre-train every model of the poisoning route (the notebooks load the cached checkpoints from runs/).

    python scripts/train_models.py                                        # the study grid (see rate_seed_grid)
    python scripts/train_models.py --configs mnist_cnn --rates 0 0.05     # a subset
    python scripts/train_models.py --set train.epochs=2                   # any config override

Several copies can run side by side: each one claims a run before training it and skips runs another copy owns.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense import CONFIGS, poison_config, rate_seed_grid, train_or_load  # noqa: E402
from oblivious_defense.utils import RUNS_DIR, claim, parse_cli_overrides, run_name  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    parser.add_argument("--rates", nargs="+", type=float, default=None, help="poison rates (default: the study grid)")
    parser.add_argument("--set", nargs="*", default=[], help="dotted.key=value config overrides")
    args = parser.parse_args()
    overrides = parse_cli_overrides(args.set)
    grid = rate_seed_grid(args.rates) if args.rates else rate_seed_grid()
    for rate, seed in grid:
        for name in args.configs:
            cfg = poison_config(name, rate, seed, overrides)
            run_dir = RUNS_DIR / run_name(cfg)
            if (run_dir / "model.pt").exists():
                continue
            with claim(run_dir / "claimed") as mine:
                if mine:
                    model, exp = train_or_load(cfg, verbose=False)
                    print(exp.name, {k: round(v, 4) for k, v in exp.evaluate(model).items()}, flush=True)
