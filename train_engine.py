"""Training / validation / testing of one Monte Carlo repetition with PyTorch Lightning."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

import classifier
import utils
from data_class import MultimodalDataset, collate_multimodal


def make_loader(dataset: MultimodalDataset, config, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
        collate_fn=collate_multimodal,
    )


def build_loggers(config, log_dir: Path) -> List[pl.loggers.Logger]:
    loggers: List[pl.loggers.Logger] = [pl.loggers.CSVLogger(save_dir=str(log_dir), name="", version="")]
    if config.wandb:
        loggers.append(
            pl.loggers.WandbLogger(
                project=config.project_name,
                entity=config.wandb_entity,
                name=config.run_name,
                group=config.run_name,
                save_dir=str(log_dir),
                config=utils.config_to_dict(config),
                log_model=False,
                reinit=True,
            )
        )
    return loggers


def train_and_evaluate(
    config,
    cohort: pd.DataFrame,
    manifests: Dict[str, str],
    id_col: str,
    train_ids: Sequence,
    val_ids: Sequence,
    test_ids: Sequence,
    repeat: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Train on ``train_ids``, select the best epoch on ``val_ids``, report on ``test_ids``.

    Returns ``{"val": metrics, "test": metrics}`` of the best-validation checkpoint.
    """
    config.repeat = repeat
    encoder_dims = {"wsi_dim": config.wsi_dim, "text_dim": config.text_dim}
    labels = cohort["label"]

    def make_dataset(ids):
        return MultimodalDataset(ids, labels, manifests, config.modalities, encoder_dims, id_col=id_col)

    train_set, val_set, test_set = make_dataset(train_ids), make_dataset(val_ids), make_dataset(test_ids)
    print(
        f"[repeat {repeat}] train={len(train_set)} val={len(val_set)} test={len(test_set)} "
        f"modalities={config.modalities} input_dims={train_set.input_dims}"
    )

    config.input_dims = train_set.input_dims
    config.num_classes = train_set.num_classes

    log_dir = Path(config.log_dir) / config.project_name / config.run_name / f"repeat_{repeat}"
    log_dir.mkdir(parents=True, exist_ok=True)
    utils.save_config(config, log_dir.parent / "config.yaml")

    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=log_dir,
        filename="best-{epoch:02d}",
        monitor=config.evaluation_metric,
        mode=config.evaluation_mode,
        save_top_k=1,
    )
    early_stop_cb = pl.callbacks.EarlyStopping(
        monitor=config.evaluation_metric,
        mode=config.evaluation_mode,
        patience=config.early_stopping_patience,
        min_delta=0.0,
    )

    precision = "bf16-mixed" if (config.precision == "auto" and torch.cuda.is_bf16_supported()) else config.precision
    if precision == "auto":
        precision = "32-true"

    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        precision=precision,
        max_epochs=config.max_epochs,
        accumulate_grad_batches=config.accum_grad_batches,
        num_sanity_val_steps=0,
        logger=build_loggers(config, log_dir),
        callbacks=[checkpoint_cb, early_stop_cb, pl.callbacks.LearningRateMonitor(logging_interval="epoch")],
        log_every_n_steps=10**9,  # epoch-level logging only
        enable_progress_bar=config.progress_bar,
        deterministic=False,
    )

    model = classifier.get_classifier(config, class_weights=train_set.class_weights, num_classes=train_set.num_classes)
    trainer.fit(model, make_loader(train_set, config, shuffle=True), make_loader(val_set, config, shuffle=False))

    best_ckpt = checkpoint_cb.best_model_path or None
    results: Dict[str, Dict[str, float]] = {}

    model.test_set_name = "val"
    trainer.test(model, dataloaders=make_loader(val_set, config, shuffle=False), ckpt_path=best_ckpt, verbose=False)
    results["val"] = dict(model.results)

    model.test_set_name = "test"
    trainer.test(model, dataloaders=make_loader(test_set, config, shuffle=False), ckpt_path=best_ckpt, verbose=False)
    results["test"] = dict(model.results)

    utils.save_json({"best_checkpoint": best_ckpt, **results}, log_dir / "results.json")

    if config.wandb:
        import wandb

        wandb.finish()

    return results
