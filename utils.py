"""Small helpers shared by the entry points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml


def config_to_dict(config: argparse.Namespace) -> Dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(config).items()}


def save_config(config: argparse.Namespace, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(config_to_dict(config), f, sort_keys=True)


def load_config(path: str | Path) -> argparse.Namespace:
    with Path(path).open() as f:
        return argparse.Namespace(**yaml.safe_load(f))


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=float)


def run_name_from_config(config: argparse.Namespace, parser: argparse.ArgumentParser, exclude=()) -> str:
    """``<model>_<dataset>`` plus every non-default hyperparameter, for readable run names."""
    parts = [config.model, config.dataset]
    for key, value in sorted(vars(config).items()):
        if key in exclude or value == parser.get_default(key):
            continue
        if isinstance(value, (list, tuple)):
            value = "+".join(map(str, value))
        parts.append(f"{key}={value}" if not isinstance(value, bool) else key)
    return "_".join(str(p) for p in parts)
