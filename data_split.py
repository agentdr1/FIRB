"""Cohort loading, fixed-horizon survival labels and Monte Carlo resampling.

Label definition (paper, Sec. 3.1)
----------------------------------
Survival prediction is cast as fixed-horizon binary classification at ``t``
months (HANCOCK: t = 60, TCGA: t = 36)::

    y = 1  if overall survival >= t
    y = 0  if overall survival <  t (event observed)

Patients censored before ``t`` months are excluded to avoid label ambiguity.

Splitting (paper, Sec. 3.2)
---------------------------
Five repetitions of label-stratified, group-wise Monte Carlo resampling into
train / val / test with ratio ~65:15:20.  Groups are the tissue source site
for TCGA cohorts and the patient for HANCOCK.
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import data_loading.hancock_process_data as hancock
import data_loading.tcga_process_data as tcga

DATASETS = ["hancock", "tcga_ucec", "tcga_kirc", "tcga_kirp"]

# default prediction horizon in months
DEFAULT_HORIZON_MONTHS = {"hancock": 60, "tcga_ucec": 36, "tcga_kirc": 36, "tcga_kirp": 36}

# modality panel per cohort (paper, Tab. 1)
DEFAULT_MODALITIES = {
    "hancock": ["wsi", "tma", "text", "clinical"],
    "tcga_ucec": ["wsi", "text", "clinical", "omics"],
    "tcga_kirc": ["wsi", "text", "clinical", "omics"],
    "tcga_kirp": ["wsi", "text", "clinical", "omics"],
}

PATCH_FORMAT = {
    512: "20x_512px_0px_overlap",
    256: "20x_256px_0px_overlap",
    224: "20x_224px_0px_overlap",
}

DAYS_PER_MONTH = 365.25 / 12


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

def manifest_folder(config) -> str:
    folder = os.path.join(config.manifest_dir, config.dataset)
    os.makedirs(folder, exist_ok=True)
    return folder


def build_manifests(config) -> Tuple[Dict[str, str], str]:
    """Create (or refresh) the manifest CSVs for ``config.dataset``.

    Returns ``(manifests, id_col)`` where ``manifests`` maps modality names
    (plus ``"target"``) to CSV paths.
    """
    folder = manifest_folder(config)
    fmt = PATCH_FORMAT[config.patch_size]
    reuse = getattr(config, "reuse_manifests", True)

    if config.dataset == "hancock":
        manifests = hancock.build_manifests(
            data_base_dir=config.data_base_dir,
            patch_format=fmt,
            feature_encoder=config.feature_encoder,
            text_encoder=config.text_encoder,
            output_folder=folder,
            reuse=reuse,
        )
        return manifests, hancock.ID_COL

    if config.dataset.startswith("tcga_"):
        cohort = config.dataset.split("_", 1)[1]
        manifests = tcga.build_manifests(
            data_base_dir=config.data_base_dir,
            cohort=cohort,
            patch_format=fmt,
            feature_encoder=config.feature_encoder,
            text_encoder=config.text_encoder,
            output_folder=folder,
            reuse=reuse,
        )
        return manifests, tcga.ID_COL

    raise ValueError(f"Unknown dataset '{config.dataset}'. Choose from {DATASETS}.")


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def fixed_horizon_labels(time: pd.Series, event: pd.Series, horizon: float) -> pd.Series:
    """Binary label at a fixed horizon; ``NaN`` for patients censored before it.

    Args:
        time: follow-up time (same unit as ``horizon``).
        event: 1 if the event (death) was observed, 0 if censored.
        horizon: prediction horizon.
    """
    time = pd.to_numeric(time, errors="coerce")
    event = pd.to_numeric(event, errors="coerce")
    label = pd.Series(np.nan, index=time.index, dtype="float64")
    label[time >= horizon] = 1.0
    label[(time < horizon) & (event == 1)] = 0.0
    return label


def load_cohort(config) -> Tuple[pd.DataFrame, Dict[str, str], str]:
    """Load target table, derive labels and groups.

    Returns:
        cohort: ``DataFrame`` indexed by patient id with columns ``label`` (int)
            and ``group`` (str), restricted to patients with a valid label.
        manifests: modality -> manifest CSV.
        id_col: index column name used in the manifests.
    """
    manifests, id_col = build_manifests(config)
    horizon = config.horizon_months or DEFAULT_HORIZON_MONTHS[config.dataset]
    target_df = pd.read_csv(manifests["target"], index_col=id_col)
    target_df = target_df[~target_df.index.duplicated(keep="first")]

    if config.dataset == "hancock":
        if getattr(config, "hancock_exclude_non_tumor_death", False):
            target_df = target_df[target_df["survival_status_with_cause"] != "deceased not tumor specific"]
        event = (target_df["survival_status"].astype(str).str.lower() == "deceased").astype(int)
        time_months = pd.to_numeric(target_df["days_to_last_information"], errors="coerce") / DAYS_PER_MONTH
        group = target_df.index.astype(str)
    else:
        # HealNet tables: censorship == 1 -> censored (alive at last follow-up)
        event = 1 - pd.to_numeric(target_df["censorship"], errors="coerce")
        time_months = pd.to_numeric(target_df["survival_months"], errors="coerce")
        # TCGA barcode TCGA-<TSS>-<participant>: group by tissue source site
        group = pd.Index([str(cid).split("-")[1] if str(cid).count("-") >= 2 else str(cid) for cid in target_df.index])

    label = fixed_horizon_labels(time_months, event, horizon)
    cohort = pd.DataFrame({"label": label, "group": np.asarray(group)}, index=target_df.index)
    n_before = len(cohort)
    cohort = cohort.dropna(subset=["label"])
    cohort["label"] = cohort["label"].astype(int)
    print(
        f"[{config.dataset}] horizon={horizon} months: {len(cohort)} patients "
        f"({int(cohort['label'].sum())} positive / {int((cohort['label'] == 0).sum())} negative), "
        f"{n_before - len(cohort)} excluded (censored before horizon or missing follow-up)"
    )
    return cohort, manifests, id_col


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _stratified_group_holdout(ids: List, labels: List[int], groups: List, frac: float, seed: int):
    """Hold out ~``frac`` of the samples, stratified by label and grouped."""
    n_splits = max(2, int(round(1.0 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    keep_idx, hold_idx = next(sgkf.split(np.zeros(len(ids)), labels, groups))
    return [ids[i] for i in keep_idx], [ids[i] for i in hold_idx]


def monte_carlo_splits(
    cohort: pd.DataFrame,
    n_repeats: int = 5,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    seed: int = 0,
) -> List[Tuple[List, List, List]]:
    """Label-stratified, group-wise Monte Carlo train/val/test resampling.

    Each repetition ``i`` uses ``random_state = seed + i``: the test set is held
    out first, then the validation set is held out from the remainder so that
    the overall ratio is approximately ``(1 - val - test) : val : test``.
    """
    ids = cohort.index.tolist()
    labels = cohort["label"].tolist()
    groups = cohort["group"].tolist()
    splits = []
    for i in range(n_repeats):
        trainval_ids, test_ids = _stratified_group_holdout(ids, labels, groups, test_frac, seed + i)
        tv_labels = cohort.loc[trainval_ids, "label"].tolist()
        tv_groups = cohort.loc[trainval_ids, "group"].tolist()
        train_ids, val_ids = _stratified_group_holdout(
            trainval_ids, tv_labels, tv_groups, val_frac / (1.0 - test_frac), seed + i
        )
        splits.append((train_ids, val_ids, test_ids))
    return splits


def save_splits(splits, path: str) -> None:
    rows = []
    for rep, (tr, va, te) in enumerate(splits):
        rows += [{"repeat": rep, "split": "train", "id": i} for i in tr]
        rows += [{"repeat": rep, "split": "val", "id": i} for i in va]
        rows += [{"repeat": rep, "split": "test", "id": i} for i in te]
    pd.DataFrame(rows).to_csv(path, index=False)


def load_splits(path: str) -> List[Tuple[List, List, List]]:
    df = pd.read_csv(path)
    splits = []
    for rep in sorted(df["repeat"].unique()):
        d = df[df["repeat"] == rep]
        splits.append(tuple(d[d["split"] == s]["id"].tolist() for s in ("train", "val", "test")))
    return splits
