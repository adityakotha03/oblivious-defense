import copy
from pathlib import Path

import yaml

from .paths import CONFIG_DIR


def load_config(name_or_path, overrides=None):
    """Load configs/<name>.yaml (or an explicit path) and apply {"dotted.key": value} overrides."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    cfg = yaml.safe_load(path.read_text())
    return with_overrides(cfg, overrides)


def with_overrides(cfg, overrides=None):
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return cfg


def parse_cli_overrides(items):
    return {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in items or [])}


def run_name(cfg):
    data, attack = cfg["data"], cfg["attack"]
    trigger = attack["trigger"]["type"] if attack["poison_rate"] > 0 else "clean"
    return f"{data['name']}_{cfg['model']['name']}_{trigger}_p{attack['poison_rate']:g}_seed{cfg['seed']}"


def save_config(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
