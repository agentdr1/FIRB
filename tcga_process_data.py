"""Manifest builders for TCGA cohorts (UCEC, KIRC, KIRP).

Expected layout below ``<data_base_dir>/TCGA-<COHORT>``::

    features_wsi/<patch_format>/features_<encoder>/TCGA-XX-XXXX-*.h5
    features_text/features_text_<text_encoder>/TCGA-XX-XXXX.pt
    features_omics/tcga_<cohort>_all_clean.csv

The omics/clinical table is the pre-processed release of HealNet
(https://github.com/konst-int-i/healnet/tree/main/data/tcga/omic) with columns
``case_id, slide_id, survival_months, censorship, train, age, is_female,
oncotree_code, <gene>_rnaseq, <gene>_cnv, <gene>_mut``.  Text embeddings are
computed from the machine-readable TCGA pathology reports (Kefeli & Tatonetti,
2024).  All manifests are indexed by ``case_id`` (``TCGA-<TSS>-<participant>``).
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List

import pandas as pd

ID_COL = "case_id"

TARGET_COLS = ["slide_id", "survival_months", "censorship", "train"]
CLINICAL_COLS = ["age", "is_female", "oncotree_code"]
OMICS_GROUPS = {"rnaseq": "_rnaseq", "cnv": "_cnv", "mut": "_mut"}


def _case_id_from_filename(path: str) -> str | None:
    parts = os.path.splitext(os.path.basename(path))[0].split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else None


def _paths_manifest(files: List[str], column: str) -> pd.DataFrame:
    per_case: Dict[str, List[str]] = {}
    for f in sorted(files):
        cid = _case_id_from_filename(f)
        if cid is None:
            continue
        per_case.setdefault(cid, []).append(os.path.abspath(f))
    rows = []
    for cid, paths in per_case.items():
        row = {ID_COL: cid}
        row.update({f"{column}_{i + 1}": p for i, p in enumerate(paths)})
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.set_index(ID_COL).sort_index() if len(df) else pd.DataFrame(columns=[ID_COL]).set_index(ID_COL)


def process_wsi(wsi_folder: str, output_folder: str) -> str:
    df = _paths_manifest(glob.glob(os.path.join(wsi_folder, "*.h5")), "wsi_path")
    out = os.path.join(output_folder, "wsi_paths.csv")
    df.to_csv(out)
    print(f"[tcga] WSI manifest: {out} ({len(df)} cases)")
    return out


def process_text(text_folder: str, output_folder: str) -> str:
    df = _paths_manifest(glob.glob(os.path.join(text_folder, "*.pt")), "text_path")
    out = os.path.join(output_folder, "text_paths.csv")
    df.to_csv(out)
    print(f"[tcga] text manifest: {out} ({len(df)} cases)")
    return out


def process_omics(omics_csv: str, output_folder: str) -> Dict[str, str]:
    """Split the HealNet table into clinical, omics groups and target manifests."""
    df = pd.read_csv(omics_csv, index_col=ID_COL)
    df = df[~df.index.duplicated(keep="first")]

    frames: Dict[str, pd.DataFrame] = {}
    for group, suffix in OMICS_GROUPS.items():
        cols = [c for c in df.columns if c.endswith(suffix)]
        if cols:
            frames[group] = df[cols]
    if frames:
        frames["omics"] = pd.concat(list(frames.values()), axis=1)

    clinical_cols = [c for c in CLINICAL_COLS if c in df.columns]
    clinical = pd.get_dummies(df[clinical_cols], columns=[c for c in ["oncotree_code"] if c in clinical_cols],
                              drop_first=False, dtype=float).fillna(0)
    frames["clinical"] = clinical
    frames["target"] = df[[c for c in TARGET_COLS if c in df.columns]]

    paths = {}
    for name, frame in frames.items():
        out = os.path.join(output_folder, f"{name}.csv")
        frame.sort_index().to_csv(out)
        paths[name] = out
        print(f"[tcga] {name} manifest: {out} ({frame.shape[1]} columns)")
    return paths


def build_manifests(
    data_base_dir: str,
    cohort: str,
    patch_format: str,
    feature_encoder: str,
    text_encoder: str,
    output_folder: str,
    reuse: bool = True,
) -> Dict[str, str]:
    cohort = cohort.lower()
    root = os.path.join(data_base_dir, f"TCGA-{cohort.upper()}")
    required = ["wsi", "text", "clinical", "omics", "target"]
    expected = {
        "wsi": os.path.join(output_folder, "wsi_paths.csv"),
        "text": os.path.join(output_folder, "text_paths.csv"),
        **{k: os.path.join(output_folder, f"{k}.csv") for k in ["clinical", "omics", "rnaseq", "cnv", "mut", "target"]},
    }
    if reuse and all(os.path.exists(expected[k]) for k in required):
        return {k: p for k, p in expected.items() if os.path.exists(p)}

    os.makedirs(output_folder, exist_ok=True)
    manifests = process_omics(os.path.join(root, "features_omics", f"tcga_{cohort}_all_clean.csv"), output_folder)
    manifests["wsi"] = process_wsi(os.path.join(root, "features_wsi", patch_format, f"features_{feature_encoder}"), output_folder)
    manifests["text"] = process_text(os.path.join(root, "features_text", f"features_text_{text_encoder}"), output_folder)
    return manifests
