"""PyTorch Lightning wrapper around a multimodal fusion model.

Model contract
--------------
A fusion model registered in :data:`MODEL_REGISTRY` is an ``nn.Module`` built as

    model = ModelClass(num_classes=C, modalities=[...], input_dims={mod: d_mod}, config=config)

and its ``forward`` receives a *list* of tensors, one per modality in the order of
``modalities``, each of shape ``[B, T_m, d_m]`` (batch size 1 in the paper).  A
missing modality arrives as an all-zero tensor ``[B, 1, d_m]``.  The model
returns either the logits ``[B, C]`` or a tuple whose first element is the
logits (extra elements, e.g. attention maps, are ignored here).
"""
from __future__ import annotations

import importlib
from typing import Dict, List, Sequence

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Frozen encoder output dimensions
# ---------------------------------------------------------------------------

feature_encoder_latent_dims = {
    "uni_v2": 1536,
    "hoptimus1": 1536,
    "gigapath": 1536,
    "virchow2": 1536,
    "phikon_v2": 1024,
    "uni": 1024,
    "conch": 512,
}

text_encoder_latent_dims = {
    "conch": 512,
    "jinaii": 1024,
}

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# Maps the ``--model`` CLI name to ``"<module inside models/>:<class name>"``.
# The ``models/`` package is added step by step; entries whose module is not
# present yet raise a clear error at construction time.

MODEL_REGISTRY: Dict[str, str] = {
    # early fusion, pooling without cross-token context
    "AttentionMIL": "mil:AttentionMIL",
    "CLAM_SB": "mil:CLAM_SB",
    # early fusion with cross-token context
    "TransMIL": "mil:TransMIL",
    "Perceiver": "perceiver:Perceiver",
    # intermediate fusion with explicit cross-modal coupling
    "MCat": "mcat:MCAT",
    "MotCat": "motcat:MOTCat",
    "HealNet": "healnet:HealNet",
    # late fusion
    "LegoMerge": "lego:LegoMerge",
    # sequential fusion
    "MultiModN": "multimodn:MultiModN",
}


def get_model(config, modalities: Sequence[str], input_dims: Dict[str, int], num_classes: int) -> nn.Module:
    """Instantiate the fusion model named by ``config.model``."""
    if config.model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{config.model}'. Available: {sorted(MODEL_REGISTRY)}")
    module_name, class_name = MODEL_REGISTRY[config.model].split(":")
    try:
        module = importlib.import_module(f"models.{module_name}")
    except ModuleNotFoundError as e:
        raise NotImplementedError(
            f"Model '{config.model}' is registered but 'models/{module_name}.py' is not part of "
            f"this repository yet (repository under construction)."
        ) from e
    model_cls = getattr(module, class_name)
    return model_cls(num_classes=num_classes, modalities=list(modalities), input_dims=dict(input_dims), config=config)


def get_classifier(config, class_weights: torch.Tensor, num_classes: int) -> "BaseClassifier":
    """Build the fusion model and wrap it into the Lightning module."""
    model = get_model(config, config.modalities, config.input_dims, num_classes)
    return BaseClassifier(config, model, class_weights=class_weights)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Performance metric of the benchmark: area under the ROC curve (AUROC).

    ``NaN`` if only one class is present.  Multi-class targets use the
    macro-averaged one-vs-one AUROC.
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan")}
    if probs.shape[1] == 2:
        auroc = roc_auc_score(labels, probs[:, 1])
    else:
        auroc = roc_auc_score(labels, probs, multi_class="ovo", average="macro", labels=np.arange(probs.shape[1]))
    return {"auroc": float(auroc)}


# ---------------------------------------------------------------------------
# Lightning module
# ---------------------------------------------------------------------------

def is_missing(feature: torch.Tensor) -> bool:
    """A modality is treated as missing when its token set is all zeros."""
    return bool(torch.all(feature == 0))


class BaseClassifier(pl.LightningModule):
    """Supervised training of a fusion model with class-weighted cross-entropy.

    Optimisation follows the paper: AdamW, ``ReduceLROnPlateau`` (factor 0.1,
    patience 5) on the validation metric, early stopping handled by the
    trainer callback (patience 10).
    """

    def __init__(self, config, model: nn.Module, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.config = config
        self.model = model
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            reduction="mean",
            label_smoothing=float(getattr(config, "label_smoothing", 0.0)),
        )
        self.max_tokens = int(getattr(config, "max_tokens", 0))  # 0 = no limit
        self.val_outputs: List[dict] = []
        self.test_outputs: List[dict] = []
        self.test_set_name = "test"
        self.results: Dict[str, float] = {}

    # ----- forward ---------------------------------------------------------
    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        out = self.model(features)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out

    # ----- optimisation ----------------------------------------------------
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.config.learning_rate),
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=float(self.config.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.config.evaluation_mode,
            factor=0.1,
            patience=5,
            min_lr=float(self.config.lr_scheduler_min_lr),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": self.config.evaluation_metric},
        }

    # ----- helpers -----------------------------------------------------------
    def _skip_batch(self, features: List[torch.Tensor]) -> bool:
        if all(is_missing(f) for f in features):
            return True
        if self.max_tokens and any(f.shape[1] > self.max_tokens for f in features):
            return True
        return False

    def _step_outputs(self, logits: torch.Tensor, y: torch.Tensor) -> dict:
        probs = torch.softmax(logits.float(), dim=1)
        return {
            "preds": probs.argmax(dim=1).detach().cpu().numpy(),
            "probs": probs.detach().cpu().numpy(),
            "labels": y.detach().cpu().numpy(),
        }

    @staticmethod
    def _gather(outputs: List[dict]):
        preds = np.concatenate([o["preds"] for o in outputs], axis=0)
        labels = np.concatenate([o["labels"] for o in outputs], axis=0)
        probs = np.concatenate([o["probs"] for o in outputs], axis=0)
        return labels, preds, probs

    # ----- training ----------------------------------------------------------
    def training_step(self, batch, batch_idx):
        features, y = batch
        if self._skip_batch(features):
            return None
        logits = self(features)
        loss = self.criterion(logits, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=y.shape[0])
        return loss

    # ----- validation --------------------------------------------------------
    def validation_step(self, batch, batch_idx):
        features, y = batch
        if self._skip_batch(features):
            return None
        logits = self(features)
        loss = self.criterion(logits, y)
        self.log("val/loss", loss, on_step=False, on_epoch=True, batch_size=y.shape[0])
        self.val_outputs.append(self._step_outputs(logits, y))
        return loss

    def on_validation_epoch_end(self):
        if not self.val_outputs:
            return
        labels, preds, probs = self._gather(self.val_outputs)
        for name, value in compute_metrics(labels, preds, probs).items():
            self.log(f"val/{name}", value, sync_dist=True)
        self.val_outputs.clear()

    # ----- testing -----------------------------------------------------------
    def test_step(self, batch, batch_idx):
        features, y = batch
        if self._skip_batch(features):
            return None
        logits = self(features)
        self.test_outputs.append(self._step_outputs(logits, y))

    def on_test_epoch_end(self):
        if not self.test_outputs:
            return
        labels, preds, probs = self._gather(self.test_outputs)
        self.results = compute_metrics(labels, preds, probs)
        for name, value in self.results.items():
            self.log(f"{self.test_set_name}/{name}", value, sync_dist=True)
        self.test_outputs.clear()
