"""Gather the stage files of every ResNet-18 / VGG-19 run into one table per stage.

    python scripts/collect_resnet_vgg.py            # runs/resnet_vgg -> results/resnet_vgg
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oblivious_defense.utils.paths import RESULTS_DIR, RUNS_DIR  # noqa: E402

STAGES = ("compression", "finetune", "distill", "margins")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(RUNS_DIR / "resnet_vgg"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "resnet_vgg"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, bases = {stage: [] for stage in STAGES}, []
    for run in sorted(Path(args.runs).iterdir()):
        if not run.is_dir():
            continue
        for stage in STAGES:
            path = run / f"{stage}.json"
            if path.exists():
                rows[stage].extend({**row, "run": run.name} for row in json.loads(path.read_text(encoding="utf-8")))
        history = run / "base_history.json"
        if history.exists():
            epochs = json.loads(history.read_text(encoding="utf-8"))
            bases.append({"run": run.name, "epochs": len(epochs),
                          "final_train_accuracy": epochs[-1].get("train_accuracy"),
                          "train_seconds": sum(e.get("seconds", 0) for e in epochs)})
    for stage, of_stage in rows.items():
        if of_stage:
            frame = pd.DataFrame(of_stage)
            frame["trigger"] = frame["trigger"].fillna("white") if "trigger" in frame else "white"
            frame.to_csv(out / f"{stage}.csv", index=False)
            print(f"{stage}: {len(frame)} rows from {frame['run'].nunique()} runs -> {out / (stage + '.csv')}")
    if bases:
        pd.DataFrame(bases).to_csv(out / "base_models.csv", index=False)
        print(f"base_models: {len(bases)} received models")
