"""Dataset that assembles per-patient multimodal token sets from manifest CSVs.

Each modality is described by a manifest CSV indexed by the patient / case id.
Depending on the modality *kind*, the columns are interpreted as

* ``h5``    -- paths to TRIDENT ``.h5`` feature files (``features`` dataset of
               shape ``[n_patches, d]``); all files of a patient are concatenated
               along the token axis (e.g. several TMA cores / stains).
* ``pt``    -- paths to ``.pt`` files holding one text embedding ``[1, d]`` (or
               ``[d]``) per report; concatenated along the token axis.
* ``table`` -- numeric columns that form a single token ``[1, n_columns]``.

A modality that is unavailable for a patient is returned as an all-zero tensor
``[1, d]`` -- the "absent token set" convention shared by all fusion models.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# modality name -> manifest kind
MODALITY_KIND: Dict[str, str] = {
    "wsi": "h5",
    "tma": "h5",
    "text": "pt",
    "clinical": "table",
    "omics": "table",
    "rnaseq": "table",
    "cnv": "table",
    "mut": "table",
}

# modalities whose token dimension is dictated by a frozen encoder
ENCODER_MODALITIES = {"wsi": "wsi_dim", "tma": "wsi_dim", "text": "text_dim"}


def _read_h5_features(path: str) -> torch.Tensor:
    with h5py.File(path, "r") as f:
        return torch.as_tensor(np.asarray(f["features"]), dtype=torch.float32)


def _read_pt_features(path: str) -> torch.Tensor:
    feats = torch.load(path, map_location="cpu")
    feats = torch.as_tensor(feats, dtype=torch.float32)
    return feats.reshape(1, -1) if feats.ndim == 1 else feats.reshape(-1, feats.shape[-1])


class MultimodalDataset(Dataset):
    """Token sets for a list of patients.

    Args:
        patient_ids: ids of the patients in this split (must be present in ``labels``).
        labels: ``pd.Series`` indexed by patient id with integer class labels.
        manifests: ``{modality: path_to_manifest_csv}``.
        modalities: ordered list of modalities to return.
        encoder_dims: ``{"wsi_dim": 1536, "text_dim": 512}`` -- dimensions of the
            frozen encoders, used for the zero tensor of missing ``h5``/``pt`` modalities.
        id_col: name of the index column in the manifest CSVs.
    """

    def __init__(
        self,
        patient_ids: Sequence,
        labels: pd.Series,
        manifests: Dict[str, str],
        modalities: Sequence[str],
        encoder_dims: Dict[str, int],
        id_col: str = "case_id",
    ):
        self.patient_ids = list(patient_ids)
        self.labels = labels
        self.modalities = list(modalities)
        self.encoder_dims = encoder_dims

        missing = [m for m in self.modalities if m not in manifests]
        if missing:
            raise KeyError(f"No manifest for modalities {missing}. Available: {sorted(manifests)}")
        unknown = [m for m in self.modalities if m not in MODALITY_KIND]
        if unknown:
            raise ValueError(f"Unknown modalities {unknown}. Known: {sorted(MODALITY_KIND)}")

        self.frames: Dict[str, pd.DataFrame] = {}
        self.input_dims: Dict[str, int] = {}
        for mod in self.modalities:
            df = pd.read_csv(manifests[mod], index_col=id_col)
            df.index = df.index.astype(labels.index.dtype)
            self.frames[mod] = df
            kind = MODALITY_KIND[mod]
            if kind == "table":
                self.input_dims[mod] = df.shape[1]
            else:
                self.input_dims[mod] = int(encoder_dims[ENCODER_MODALITIES[mod]])

        self.num_classes = int(labels.nunique())
        self.class_weights = self._class_weights()

    # ------------------------------------------------------------------
    def _class_weights(self) -> torch.Tensor:
        """Inverse-frequency class weights computed on *this* split."""
        y = self.labels.loc[self.patient_ids]
        classes = np.arange(self.num_classes)
        counts = y.value_counts().reindex(classes, fill_value=0).to_numpy(dtype=np.float64)
        weights = len(y) / (self.num_classes * np.maximum(counts, 1))
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.patient_ids)

    # ------------------------------------------------------------------
    def _load_paths(self, mod: str, pid, reader: Callable[[str], torch.Tensor]) -> torch.Tensor | None:
        df = self.frames[mod]
        if pid not in df.index:
            return None
        row = df.loc[pid]
        paths = row.dropna().tolist() if isinstance(row, pd.Series) else row.iloc[0].dropna().tolist()
        feats = []
        for p in paths:
            try:
                feats.append(reader(str(p)))
            except Exception as e:  # noqa: BLE001 - keep training alive on a broken file
                print(f"[MultimodalDataset] could not read {p} ({mod}, id={pid}): {e}")
        return torch.cat(feats, dim=0) if feats else None

    def _load_table(self, mod: str, pid) -> torch.Tensor | None:
        df = self.frames[mod]
        if pid not in df.index:
            return None
        row = df.loc[pid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        values = pd.to_numeric(row, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        return torch.from_numpy(values).unsqueeze(0)

    def load_modality(self, mod: str, pid) -> torch.Tensor:
        kind = MODALITY_KIND[mod]
        if kind == "h5":
            feats = self._load_paths(mod, pid, _read_h5_features)
        elif kind == "pt":
            feats = self._load_paths(mod, pid, _read_pt_features)
        else:
            feats = self._load_table(mod, pid)
        if feats is None or feats.numel() == 0:
            return torch.zeros(1, self.input_dims[mod], dtype=torch.float32)
        return feats

    def __getitem__(self, index: int) -> Tuple[List[torch.Tensor], torch.Tensor]:
        pid = self.patient_ids[index]
        label = torch.tensor(int(self.labels.loc[pid]), dtype=torch.long)
        features = [self.load_modality(mod, pid) for mod in self.modalities]
        return features, label


def collate_multimodal(batch):
    """Collate ``(features, label)`` samples.

    Token counts differ between patients, so batching is only supported when
    all samples share the same shapes (in practice: batch size 1).
    """
    features_list, labels = zip(*batch)
    n_mod = len(features_list[0])
    features = []
    for m in range(n_mod):
        tensors = [f[m] for f in features_list]
        if len({t.shape for t in tensors}) != 1:
            raise RuntimeError(
                "Variable token counts within a batch are not supported; use --batch_size 1 "
                "(with --accum_grad_batches for larger effective batches)."
            )
        features.append(torch.stack(tensors, dim=0))
    return features, torch.stack(labels, dim=0)
