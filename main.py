"""FIRB entry point: train and evaluate one configuration over all Monte Carlo repetitions.

Example::

    python main.py --dataset tcga_kirc --model AttentionMIL --modalities wsi text clinical omics \
        --data_base_dir /path/to/features --log_dir logs
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pytorch_lightning as pl

import data_split
import train_engine
import utils
from classifier import MODEL_REGISTRY, feature_encoder_latent_dims, text_encoder_latent_dims


def str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError(f"boolean value expected, got '{v}'")


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FIRB: multimodal fusion benchmark for computational pathology")

    # --- experiment -------------------------------------------------------
    g = p.add_argument_group("experiment")
    g.add_argument("--project_name", default="FIRB", type=str)
    g.add_argument("--run_name", default=None, type=str, help="defaults to <model>_<dataset>_<non-default args>")
    g.add_argument("--log_dir", default="logs", type=str)
    g.add_argument("--seed", default=42, type=int)
    g.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    g.add_argument("--wandb_entity", default=None, type=str)
    g.add_argument("--progress_bar", type=str2bool, default=True)
    g.add_argument("--num_workers", default=8, type=int)
    g.add_argument("--precision", default="auto", type=str, help="Lightning precision, e.g. 32-true, bf16-mixed")

    # --- data ---------------------------------------------------------------
    g = p.add_argument_group("data")
    g.add_argument("--dataset", default="tcga_kirc", choices=data_split.DATASETS)
    g.add_argument("--data_base_dir", default="data", type=str, help="root of the pre-extracted features")
    g.add_argument("--manifest_dir", default="data_csv", type=str, help="where manifest CSVs are written")
    g.add_argument("--reuse_manifests", type=str2bool, default=True)
    g.add_argument("--modalities", nargs="+", default=None,
                   help="ordered modality list; default: full panel of the cohort (paper Tab. 1)")
    g.add_argument("--feature_encoder", default="uni_v2", choices=sorted(feature_encoder_latent_dims))
    g.add_argument("--text_encoder", default="conch", choices=sorted(text_encoder_latent_dims))
    g.add_argument("--patch_size", default=512, type=int, choices=sorted(data_split.PATCH_FORMAT))
    g.add_argument("--horizon_months", default=None, type=float,
                   help="fixed prediction horizon; default 60 (HANCOCK) / 36 (TCGA)")
    g.add_argument("--hancock_exclude_non_tumor_death", type=str2bool, default=False,
                   help="drop HANCOCK patients whose death was not tumor specific")
    g.add_argument("--max_tokens", default=0, type=int, help="skip samples with more tokens than this (0 = off)")

    # --- splits -------------------------------------------------------------
    g = p.add_argument_group("splits")
    g.add_argument("--n_repeats", default=5, type=int, help="Monte Carlo repetitions")
    g.add_argument("--val_frac", default=0.15, type=float)
    g.add_argument("--test_frac", default=0.20, type=float)
    g.add_argument("--split_seed", default=0, type=int)
    g.add_argument("--splits_file", default=None, type=str, help="reuse splits from CSV instead of resampling")
    g.add_argument("--repeats", nargs="+", type=int, default=None, help="run only these repetition indices")

    # --- optimisation ---------------------------------------------------------
    g = p.add_argument_group("optimisation")
    g.add_argument("--max_epochs", default=100, type=int)
    g.add_argument("--learning_rate", default=1e-4, type=float)
    g.add_argument("--weight_decay", default=1e-2, type=float)
    g.add_argument("--batch_size", default=1, type=int)
    g.add_argument("--accum_grad_batches", default=1, type=int)
    g.add_argument("--label_smoothing", default=0.0, type=float)
    g.add_argument("--early_stopping_patience", default=10, type=int)
    g.add_argument("--evaluation_metric", default="val/auroc", type=str, help="checkpoint / early-stopping metric")
    g.add_argument("--evaluation_mode", default="max", choices=["max", "min"])
    g.add_argument("--lr_scheduler_min_lr", default=1e-7, type=float)

    # --- model ------------------------------------------------------------------
    g = p.add_argument_group("model")
    g.add_argument("--model", default="AttentionMIL", choices=sorted(MODEL_REGISTRY))
    g.add_argument("--latent_dim", default=512, type=int, help="shared token dimension d")
    g.add_argument("--dropout", default=0.0, type=float)
    g.add_argument("--transformer_depth", default=1, type=int)
    # model-specific hyperparameters (see hyperparameter_search.py for the ranges)
    g.add_argument("--pooling", default="cls", type=str)               # TransformerMIL
    g.add_argument("--pos_enc", default=None, type=str)                # TransMIL
    g.add_argument("--size_arg", default="small", type=str)            # CLAM
    g.add_argument("--gate", type=str2bool, default=True)               # CLAM
    g.add_argument("--k_sample", default=8, type=int)                  # CLAM
    g.add_argument("--num_latents", default=64, type=int)              # Perceiver
    g.add_argument("--cross_dim_head", default=64, type=int)           # Perceiver / HealNet
    g.add_argument("--latent_dim_head", default=64, type=int)          # Perceiver / HealNet
    g.add_argument("--attn_dropout", default=0.0, type=float)          # Perceiver / HealNet
    g.add_argument("--l_c", default=128, type=int)                     # HealNet latent channels
    g.add_argument("--fusion", default="concat", type=str)             # MCAT / MOTCat
    g.add_argument("--model_size_omic", default="small", type=str)     # MCAT / MOTCat
    g.add_argument("--model_size_image", default="small", type=str)    # MCAT / MOTCat
    g.add_argument("--lego_merge_method", default="sum", type=str)     # LegoMerge
    g.add_argument("--lego_head_method", default="linear", type=str)   # LegoMerge
    g.add_argument("--latent_channels", default=64, type=int)          # LegoMerge
    g.add_argument("--state_size", default=64, type=int)               # MultiModN
    g.add_argument("--multi_encoder", default="mlp", type=str)         # MultiModN
    g.add_argument("--multi_decoder", default="class", type=str)       # MultiModN
    return p


RUN_NAME_EXCLUDE = {
    "project_name", "run_name", "log_dir", "wandb", "wandb_entity", "progress_bar", "num_workers", "precision",
    "data_base_dir", "manifest_dir", "reuse_manifests", "repeats", "splits_file",
}


def main() -> None:
    parser = get_parser()
    config = parser.parse_args()

    config.run_name = config.run_name or utils.run_name_from_config(config, parser, exclude=RUN_NAME_EXCLUDE)
    config.modalities = config.modalities or data_split.DEFAULT_MODALITIES[config.dataset]
    config.wsi_dim = feature_encoder_latent_dims[config.feature_encoder]
    config.text_dim = text_encoder_latent_dims[config.text_encoder]

    pl.seed_everything(config.seed, workers=True)

    cohort, manifests, id_col = data_split.load_cohort(config)
    if config.splits_file:
        splits = data_split.load_splits(config.splits_file)
    else:
        splits = data_split.monte_carlo_splits(
            cohort, n_repeats=config.n_repeats, val_frac=config.val_frac,
            test_frac=config.test_frac, seed=config.split_seed,
        )
    run_dir = Path(config.log_dir) / config.project_name / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    data_split.save_splits(splits, run_dir / "splits.csv")

    all_results = {}
    for repeat, (train_ids, val_ids, test_ids) in enumerate(splits):
        if config.repeats is not None and repeat not in config.repeats:
            continue
        all_results[repeat] = train_engine.train_and_evaluate(
            config, cohort, manifests, id_col, train_ids, val_ids, test_ids, repeat=repeat
        )
        gc.collect()

    # aggregate over repetitions
    summary = {}
    for split in ("val", "test"):
        metrics = [r[split] for r in all_results.values() if r.get(split)]
        if metrics:
            summary[split] = {
                k: {"mean": float(np.nanmean([m[k] for m in metrics])), "std": float(np.nanstd([m[k] for m in metrics]))}
                for k in metrics[0]
            }
    utils.save_json({"per_repeat": all_results, "summary": summary}, run_dir / "results.json")
    if "test" in summary:
        print(f"[{config.run_name}] test AUROC = {summary['test']['auroc']['mean']:.3f} ± {summary['test']['auroc']['std']:.3f}")


if __name__ == "__main__":
    main()
