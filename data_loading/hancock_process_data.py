"""Manifest builders for the HANCOCK cohort (head and neck cancer).

Expected layout below ``<data_base_dir>/HANCOCK``::

    features_wsi/WSI_PrimaryTumor_<TumorType>/<patch_format>/features_<encoder>/*_<patient>.h5
    features_tma/<Stain>/<patch_format>/features_<encoder>/*patient<patient>*.h5
    features_text/features_text_<text_encoder>/<text_type>/*_<patient>.pt
    features_multimodal/{blood.npz, clinical.npz, pathological.npz, icd_codes.csv, targets.csv}

``features_multimodal`` follows the pre-processed tabular release of the HANCOCK
dataset (https://www.hancock.research.uni-erlangen.org).  The resulting manifests
are indexed by the integer ``PatientID``.
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ID_COL = "PatientID"

TUMOR_TYPES = ["CUP", "Hypopharynx", "Larynx", "OralCavity", "Oropharynx_Part1", "Oropharynx_Part2"]
TMA_STAINS = ["CD3", "CD8", "CD56", "CD68", "CD163", "HE", "MHC1", "PDL1"]
TEXT_TYPES = ["histories_english", "reports_english", "surgery_descriptions_english"]
MAX_CORES_PER_STAIN = 2

# tabular variables (HANCOCK data dictionary)
NOMINAL_FEATURES = [
    "smoking_status", "primary_tumor_site", "histologic_type", "hpv_association_p16",
    "grading", "resection_status_carcinoma_in_situ", "resection_status",
]


def _patient_id_from_filename(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    token = stem.split("patient")[-1] if "patient" in stem else stem.split("_")[-1]
    return int(token)


def _rows_to_frame(patient_data: Dict[int, Dict]) -> pd.DataFrame:
    rows = []
    for pid, entries in patient_data.items():
        row = {ID_COL: pid}
        for key, value in entries.items():
            if isinstance(value, list):
                for i, v in enumerate(value):
                    row[f"{key}_{i + 1}"] = v
            else:
                row[key] = value
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.set_index(ID_COL).sort_index() if len(df) else pd.DataFrame(columns=[ID_COL]).set_index(ID_COL)


def npz_to_dataframe(npz_path: str) -> pd.DataFrame:
    data = np.load(npz_path, allow_pickle=True)
    column_names = data["column_names"] if "column_names" in data else None
    records = {}
    for key in data.keys():
        if key == "column_names":
            continue
        value = data[key]
        records[key] = value.toarray().flatten() if isinstance(value, csr_matrix) else value
    df = pd.DataFrame.from_dict(records, orient="index")
    if column_names is not None:
        df.columns = column_names
    df.index = df.index.astype(int)
    df.index.name = ID_COL
    return df


# ---------------------------------------------------------------------------

def process_wsi(wsi_pattern: str, output_folder: str) -> str:
    """``wsi_pattern`` contains ``{tumor_type}``; one row per patient, columns ``wsi_path_<k>``."""
    patient_data: Dict[int, Dict] = {}
    for tumor_type in TUMOR_TYPES:
        folder = wsi_pattern.format(tumor_type=tumor_type)
        for file in sorted(glob.glob(os.path.join(folder, "*.h5"))):
            try:
                pid = _patient_id_from_filename(file)
            except ValueError:
                continue
            entry = patient_data.setdefault(pid, {"wsi_path": []})
            entry["wsi_path"].append(os.path.abspath(file))
    out = os.path.join(output_folder, "wsi_paths.csv")
    _rows_to_frame(patient_data).to_csv(out)
    print(f"[hancock] WSI manifest: {out}")
    return out


def process_tma(tma_pattern: str, output_folder: str) -> str:
    """``tma_pattern`` contains ``{stain}``; up to two cores per stain and patient."""
    patient_data: Dict[int, Dict] = {}
    for stain in TMA_STAINS:
        folder = tma_pattern.format(stain=stain)
        for file in sorted(glob.glob(os.path.join(folder, "*.h5"))):
            try:
                pid = _patient_id_from_filename(file)
            except ValueError:
                continue
            entry = patient_data.setdefault(pid, {})
            n_cores = sum(1 for k in entry if k.startswith(f"tma_{stain}_"))
            if n_cores >= MAX_CORES_PER_STAIN:
                continue
            entry[f"tma_{stain}_core{n_cores + 1}"] = os.path.abspath(file)
    out = os.path.join(output_folder, "tma_paths.csv")
    _rows_to_frame(patient_data).to_csv(out)
    print(f"[hancock] TMA manifest: {out}")
    return out


def process_text(text_folder: str, output_folder: str) -> str:
    patient_data: Dict[int, Dict] = {}
    for text_type in TEXT_TYPES:
        for file in sorted(glob.glob(os.path.join(text_folder, text_type, "*.pt"))):
            try:
                pid = _patient_id_from_filename(file)
            except ValueError:
                continue
            patient_data.setdefault(pid, {})[text_type] = os.path.abspath(file)
    out = os.path.join(output_folder, "text_paths.csv")
    _rows_to_frame(patient_data).to_csv(out)
    print(f"[hancock] text manifest: {out}")
    return out


def process_clinical(multimodal_folder: str, output_folder: str) -> str:
    """Merge blood, clinical, pathological and ICD tables into one one-hot encoded token."""
    blood = npz_to_dataframe(os.path.join(multimodal_folder, "blood.npz"))
    clinical = npz_to_dataframe(os.path.join(multimodal_folder, "clinical.npz"))
    pathological = npz_to_dataframe(os.path.join(multimodal_folder, "pathological.npz"))
    icd = pd.read_csv(os.path.join(multimodal_folder, "icd_codes.csv"), index_col="patient_id")
    icd.index = icd.index.astype(int)

    df = clinical.join([blood, pathological, icd], how="left")
    df.index.name = ID_COL
    nominal = [c for c in NOMINAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=nominal, drop_first=False, dtype=float).fillna(0)
    out = os.path.join(output_folder, "clinical.csv")
    df.sort_index().to_csv(out)
    print(f"[hancock] clinical manifest: {out} ({df.shape[1]} variables)")
    return out


def process_target(multimodal_folder: str, output_folder: str) -> str:
    df = pd.read_csv(os.path.join(multimodal_folder, "targets.csv"))
    df = df.rename(columns={"patient_id": ID_COL})
    df[ID_COL] = df[ID_COL].astype(int)
    out = os.path.join(output_folder, "target.csv")
    df.set_index(ID_COL).sort_index().to_csv(out)
    print(f"[hancock] target manifest: {out}")
    return out


# ---------------------------------------------------------------------------

def build_manifests(
    data_base_dir: str,
    patch_format: str,
    feature_encoder: str,
    text_encoder: str,
    output_folder: str,
    reuse: bool = True,
) -> Dict[str, str]:
    root = os.path.join(data_base_dir, "HANCOCK")
    expected = {
        "wsi": os.path.join(output_folder, "wsi_paths.csv"),
        "tma": os.path.join(output_folder, "tma_paths.csv"),
        "text": os.path.join(output_folder, "text_paths.csv"),
        "clinical": os.path.join(output_folder, "clinical.csv"),
        "target": os.path.join(output_folder, "target.csv"),
    }
    if reuse and all(os.path.exists(p) for p in expected.values()):
        return expected

    os.makedirs(output_folder, exist_ok=True)
    wsi_pattern = os.path.join(root, "features_wsi", "WSI_PrimaryTumor_{tumor_type}", patch_format, f"features_{feature_encoder}")
    tma_pattern = os.path.join(root, "features_tma", "{stain}", patch_format, f"features_{feature_encoder}")
    text_folder = os.path.join(root, "features_text", f"features_text_{text_encoder}")
    multimodal_folder = os.path.join(root, "features_multimodal")

    return {
        "wsi": process_wsi(wsi_pattern, output_folder),
        "tma": process_tma(tma_pattern, output_folder),
        "text": process_text(text_folder, output_folder),
        "clinical": process_clinical(multimodal_folder, output_folder),
        "target": process_target(multimodal_folder, output_folder),
    }
