# FIRB: Fusion, Interaction and Robustness Benchmark for Multimodal Learning in Computational Pathology

**COMPAYL 2026** (Computational Pathology Workshop)

> **Status: this repository is under construction.**

FIRB is an any-subset benchmarking framework for multimodal computational
pathology.

## Installation

```bash
conda create -n firb python=3.11
conda activate firb
pip install -r requirements.txt
```

## Data sources

| Data                     | Source                                                                                                   |
|--------------------------|----------------------------------------------------------------------------------------------------------|
| HANCOCK (WSIs, TMAs, clinical, reports) | [hancock.research.uni-erlangen.org](https://www.hancock.research.uni-erlangen.org)                |
| TCGA WSIs (UCEC, KIRC, KIRP)            | [GDC data portal](https://portal.gdc.cancer.gov/)                                                  |
| TCGA omics + clinical (pre-processed)   | [HealNet release](https://github.com/konst-int-i/healnet/tree/main/data/tcga/omic)                 |
| TCGA pathology reports (machine-readable) | [TCGA-Reports (Tatonetti lab)](http://tatonettilab-resources.s3-website-us-west-1.amazonaws.com/?p=tcga-path-reports/) |

## Preprocessing

WSIs and TMAs are processed with [TRIDENT](https://github.com/mahmoodlab/TRIDENT)
(tissue segmentation / background removal, tessellation into 512 px patches at
20x, feature extraction with the UNI-v2 foundation model). Pathology and surgery
reports are embedded with the text encoder of
[CONCH](https://github.com/mahmoodlab/CONCH). Omics tables are used in the
pre-processed form of the HealNet release. Clinical variables are concatenated
into a single token.

FIRB then works on these *pre-extracted* features. The expected on-disk layout
under `--data_base_dir` is:

```
<data_base_dir>/
  HANCOCK/
    features_wsi/WSI_PrimaryTumor_<TumorType>/<patch_format>/features_<encoder>/*.h5
    features_tma/<Stain>/<patch_format>/features_<encoder>/*.h5
    features_text/features_text_<text_encoder>/<text_type>/*.pt
    features_multimodal/{blood.npz, clinical.npz, pathological.npz, icd_codes.csv, targets.csv}
  TCGA-<COHORT>/
    features_wsi/<patch_format>/features_<encoder>/*.h5
    features_text/features_text_<text_encoder>/*.pt
    features_omics/tcga_<cohort>_all_clean.csv
```

`*.h5` files contain a `features` dataset (`[n_patches, 1536]`) as written by
TRIDENT. `*.pt` files contain the CONCH text embedding of one report
(`[1, 512]`).

Running `main.py` builds the manifest CSVs under `data_csv/<dataset>/` on first
use (see `data_loading/`). Manifests are plain CSVs indexed by patient / case id
with one column per feature file (`wsi_path_1`, `text_path_1`, ...), plus a
`target.csv` with survival time and event columns.

## Training

```bash
python main.py --dataset tcga_kirc --model AttentionMIL \
    --modalities wsi text clinical omics \
    --data_base_dir /path/to/features --log_dir logs
```

## Hyperparameter search

```bash
python hyperparameter_search.py --models AttentionMIL CLAM_SB --datasets tcga_kirc --dry_run
python hyperparameter_search.py --models AttentionMIL --datasets tcga_kirc tcga_kirp
```

Search spaces per model live in `hyperparameter_search.py`
(`get_model_hyperparameter_grids`). Each configuration is executed as a
separate `main.py` process (arguments after `--extra_args` are forwarded, e.g.
`--data_base_dir`). Results are collected in
`<log_dir>/FIRB_hp_search/search_results.json`.

## Citation

```bibtex
@inproceedings{reisenbuechler2026firb,
  title     = {{FIRB}: Fusion, Interaction and Robustness Benchmark for Multimodal Learning in Computational Pathology},
  author    = {Reisenb{\"u}chler, Daniel and Richter, Charlotte and Bozorgpour, Afshin and Kumari, Pratibha and Deng, Ruining and Merhof, Dorit},
  booktitle = {COMPAYL 2026},
  year      = {2026}
}
```

## MIT License

```
MIT License

Copyright (c) 2026 Daniel Reisenbüchler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
