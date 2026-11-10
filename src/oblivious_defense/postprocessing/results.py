from pathlib import Path

import pandas as pd

from ..utils.paths import RESULTS_DIR


def save_results(df, name, results_dir=RESULTS_DIR):
    path = Path(results_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_results(name, results_dir=RESULTS_DIR):
    return pd.read_csv(Path(results_dir) / f"{name}.csv")


def save_figure(fig, name, results_dir=RESULTS_DIR):
    path = Path(results_dir) / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
