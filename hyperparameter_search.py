"""Grid search over model-specific hyperparameters.

Every configuration is executed as a separate ``main.py`` process; the best
validation configuration is what the paper reports on the test set.

    python hyperparameter_search.py --models AttentionMIL CLAM_SB --datasets tcga_kirc --dry_run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from sklearn.model_selection import ParameterGrid

import data_split

# shared across all models (paper, Sec. 3.2)
COMMON = {"learning_rate": [1e-4, 1e-5], "weight_decay": [1e-2]}


def get_model_hyperparameter_grids() -> dict:
    """Search spaces per model, following the ranges of the original publications."""
    return {
        "AttentionMIL": {**COMMON, "latent_dim": [256, 512]},
        "CLAM_SB": {**COMMON, "size_arg": ["small", "big"], "gate": [True, False],
                    "k_sample": [4, 8, 16], "dropout": [0.0, 0.1, 0.2], "latent_dim": [256, 512]},
        "TransMIL": {**COMMON, "pos_enc": ["PPEG", "none"], "latent_dim": [256, 512]},
        "Perceiver": {**COMMON, "num_latents": [64, 128], "latent_dim": [64, 128], "cross_dim_head": [64, 128],
                      "latent_dim_head": [64, 128], "attn_dropout": [0.0, 0.1, 0.2], "dropout": [0.0, 0.1, 0.2],
                      "transformer_depth": [1, 2, 3]},
        "MCat": {**COMMON, "fusion": ["concat", "bilinear"], "model_size_omic": ["small", "big"],
                 "model_size_image": ["small", "big"], "dropout": [0.0, 0.1, 0.2]},
        "MotCat": {**COMMON, "fusion": ["concat", "bilinear"], "model_size_omic": ["small", "big"],
                   "model_size_image": ["small", "big"], "dropout": [0.0, 0.1, 0.2]},
        "HealNet": {**COMMON, "l_c": [128, 256], "latent_dim": [128, 256], "cross_dim_head": [64, 128],
                    "latent_dim_head": [64, 128], "attn_dropout": [0.0, 0.1, 0.2], "dropout": [0.0, 0.1, 0.2],
                    "transformer_depth": [1, 2, 3]},
        "LegoMerge": {**COMMON, "lego_merge_method": ["sum", "mean", "product", "harmonic", "weighted_sum"],
                      "lego_head_method": ["linear", "ot", "slerp"], "latent_channels": [32, 64, 128],
                      "latent_dim": [256, 512], "transformer_depth": [1, 2, 3]},
        "MultiModN": {**COMMON, "multi_encoder": ["mlp", "rnn", "lstm", "slp", "linear", "logistic", "mimic_mlp"],
                      "multi_decoder": ["class", "mlp", "logistic"], "state_size": [32, 64, 128]},
    }


def is_valid(params: dict, model: str) -> bool:
    """Model-specific constraints that prune the full grid."""
    if model in ("HealNet", "Perceiver") and params["cross_dim_head"] != params["latent_dim_head"]:
        return False
    if model == "HealNet" and params["l_c"] != params["latent_dim"]:
        return False
    if model == "Perceiver" and params["num_latents"] != params["latent_dim"]:
        return False
    return True


def to_cli_args(params: dict) -> list:
    args = []
    for k, v in params.items():
        args += [f"--{k}", str(v)]
    return args


def main() -> None:
    p = argparse.ArgumentParser(description="FIRB hyperparameter grid search")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=data_split.DATASETS)
    p.add_argument("--log_dir", default="logs", type=str)
    p.add_argument("--project_name", default="FIRB_hp_search", type=str)
    p.add_argument("--max_experiments", type=int, default=None)
    p.add_argument("--timeout", type=int, default=4 * 3600, help="seconds per experiment")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--extra_args", nargs=argparse.REMAINDER, default=[],
                   help="everything after --extra_args is forwarded to main.py (e.g. --data_base_dir ...)")
    args = p.parse_args()

    grids = get_model_hyperparameter_grids()
    if args.models:
        grids = {m: grids[m] for m in args.models}

    experiments = []
    for model, grid in grids.items():
        for dataset in args.datasets:
            for params in ParameterGrid(grid):
                if is_valid(params, model):
                    experiments.append({"model": model, "dataset": dataset, **params})
    if args.max_experiments:
        experiments = experiments[: args.max_experiments]
    print(f"{len(experiments)} configurations")

    if args.dry_run:
        for e in experiments:
            print(e)
        return

    out_dir = Path(args.log_dir) / args.project_name
    out_dir.mkdir(parents=True, exist_ok=True)
    results, start = [], time.time()
    for i, exp in enumerate(experiments, 1):
        tag = hashlib.md5(json.dumps(exp, sort_keys=True).encode()).hexdigest()[:8]
        run_name = f"{exp['model']}_{exp['dataset']}_hp_{tag}"
        cmd = [sys.executable, "main.py", "--project_name", args.project_name, "--log_dir", args.log_dir,
               "--run_name", run_name, "--progress_bar", "false", *to_cli_args(exp), *args.extra_args]
        print(f"[{i}/{len(experiments)}] {run_name}")
        try:
            rc = subprocess.run(cmd, timeout=args.timeout).returncode
            status = "ok" if rc == 0 else f"failed (rc={rc})"
        except subprocess.TimeoutExpired:
            status = "timeout"
        result_file = out_dir / run_name / "results.json"
        summary = json.load(result_file.open())["summary"] if result_file.exists() else None
        results.append({"run_name": run_name, "config": exp, "status": status, "summary": summary})
        with (out_dir / "search_results.json").open("w") as f:
            json.dump(results, f, indent=2)
    print(f"done in {(time.time() - start) / 3600:.1f} h -> {out_dir / 'search_results.json'}")


if __name__ == "__main__":
    main()
