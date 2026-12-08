# DBLSTM–CNN: dual-branch BiLSTM–CNN botnet detection on unseen devices and families

Repository: https://github.com/abdul302/dblstm-cnn-botnet-benchmark

Code, configurations and per-run results for the paper

> **DBLSTM–CNN: Dual-Branch BiLSTM–CNN Botnet Detection on Unseen Devices and Families, with a Leakage-Free Benchmark on N-BaIoT, CTU-13, CICIDS2017 and IoT-23.**
> A. W. Ahmad, J. Uddin, S. Akbar, M. N. Akbar. *Under review*, 2026. `<!-- TODO: add journal / DOI after acceptance -->`

The proposed model, **DBLSTM–CNN** (dual-branch BiLSTM–CNN), has a bidirectional LSTM branch and a 1-D CNN branch that read the same
input; their outputs are concatenated and classified. It is compared with LSTM, CNN, CNN→LSTM, Random Forest,
Decision Tree and XGBoost under **one leakage-free protocol**:

* splits are made **before** any fitting; scaling, encoding, tuning, early stopping and threshold selection use
  training / validation data only (no SMOTE, no fitting on the whole dataset);
* IP addresses, ports and timestamps are **never features** (they are only used to group flows by source host and
  order them in time);
* every model gets the **same tuning budget** on validation data; 3 seeds (CTU-13, CICIDS2017, IoT-23);
* the **same metric set** for every dataset: accuracy, precision, recall, F1, MCC, FPR, ROC-AUC, PR-AUC, training and
  inference time, at threshold 0.5 and at a validation-chosen threshold;
* statistics: Friedman, Wilcoxon signed-rank with Holm correction, Nemenyi critical difference, paired bootstrap.

**No dataset is stored in this repository.** All four datasets are public; the scripts read them from Kaggle inputs
or download them from the original sources (see below).

## Repository layout

```
experiments/          scripts behind the main tables of the paper (one Kaggle notebook each)
  nbaiot_crossdevice.py     N-BaIoT: A leave-one-device-out, B1 Gafgyt->Mirai, B2 Mirai->Gafgyt
  ctu13_v3_final.py         CTU-13: A leave-one-botnet-family-out, B official split (Garcia et al. 2014)
  ctu13_xgboost_only.py     CTU-13: XGBoost under the same protocol (added later, resumes the v3 run)
  cicids2017_leakfree.py    CICIDS2017: A leave-one-attack-family-out, B temporal 60/10/30
  iot23_leakfree.py         IoT-23: A leave-one-malware-family-out, B temporal 60/10/30
  nbaiot_random_split.py    N-BaIoT random 5-fold split (shows the saturation, all models ~100%)
variants/             exploratory architecture variants reported in the "Architecture variants" section
  ctu13_v1_firstrun.py, ctu13_v2_attnfusion.py, ctu13_v4.py, cicids2017_v4.py, hybrid_ensemble.py
  v5/                       v5 engine (one shared core, built per dataset by v5_src/build.py)
analysis/
  make_tables.py            builds the LaTeX tables from results/*.csv  -> results/latex_tables/
  cross_dataset.py          36-block cross-dataset comparison (Friedman, Nemenyi CD, Wilcoxon-Holm)
  extra_tables.py           FPR table, cross-dataset averages, comparison with published results, confusion matrices
  convergence.py            epochs / best epoch / seconds per epoch of the deep models (from CSVs and logs)
  appendix_tables.py        test-set prevalence, per-family MCC with seed s.d., full IoT-23 metric tables (from CSVs and logs)
  branch_ablation.py        RQ3: DBLSTM-CNN vs its BiLSTM-only and CNN-only branches (N-BaIoT, CTU-13, CICIDS2017 reruns)
  context_table.py          RQ2: host-context ablation at tau=0.5, same seed (CTU-13, CICIDS2017, IoT-23)
  summary_figure.py         summary figure: mean MCC per test setting, seen vs unseen families
  rerun_tables.py           CTU-13 / CICIDS2017 reruns: full metric tables, calibration (ECE, Brier, Platt) tables, reliability plots
  paper_figures.py          paper figures: one-row reliability diagram (CTU-13 + CICIDS2017) and vector CD diagram
results/              per-run result CSVs, run logs, LaTeX tables, cross-dataset summary and CD diagrams
tools/inspect_datasets.py   prints the folder / column layout of the Kaggle inputs
```

## Datasets

| Dataset | Original source | Kaggle input used by the scripts |
|---|---|---|
| N-BaIoT (9 IoT devices, Gafgyt / Mirai) | [UCI ML repository](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) | `mkashifn/nbaiot-dataset` |
| CTU-13 (13 botnet scenarios) | [Stratosphere Lab](https://www.stratosphereips.org/datasets-ctu13) | none needed: `.binetflow` files are downloaded from `mcfp.felk.cvut.cz` (Internet ON) |
| CICIDS2017 | [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) | `GeneratedLabelledFlows` (with IP + timestamp) is downloaded automatically from the Hugging Face mirror `bencorn/CICIDS2017`; fallback `chethuhn/network-intrusion-dataset` |
| IoT-23 (20 malware + 3 benign captures) | [Stratosphere Lab](https://www.stratosphereips.org/datasets-iot23) | any copy of the 23 `conn.log.labeled` files (e.g. `surajsooraj26/iot-23`); otherwise blocks are downloaded with HTTP range requests |

Input paths are set at the top of each script (`DATA_DIR`, `RAW_SEARCH_ROOT`, `IOT23_DIR`, ...). Please cite the
original dataset papers when you use them.

## How to run

Each script is a self-contained Kaggle notebook:

1. Create a Kaggle notebook, accelerator **GPU T4 x1** (or P100), **Internet ON** (CTU-13, CICIDS2017, IoT-23).
2. Add the dataset as *Input* (table above).
3. Paste the whole script in one cell, then *Save Version → Save & Run All (Commit)*.
4. Results are written to `/kaggle/working/<name>/` (`results.csv`, per-run predictions, summary tables, logs) and a
   zip of that folder.

Useful switches at the top of each script:

| Variable | Meaning |
|---|---|
| `RUN_PART` | `"all"`, `"deep"` (GPU session) or `"trees"` (CPU session, saves GPU quota). Run both parts and merge. |
| `RESUME_FROM` | Output folder of an earlier version (added as Input). Finished runs are skipped, so a run stopped by the 12 h limit continues. |
| `SEEDS` | `[42, 43, 44]`; tuning on the first seed, the other seeds reuse its configuration. |
| `USE_XGBOOST` | Adds XGBoost to the tree baselines (on in all paper scripts except `ctu13_v3_final.py`; there XGBoost comes from `ctu13_xgboost_only.py`). |
| `CONTEXT_MODELS` | Models that are also run without the 10-flow host history (context ablation). |
| `RUN_GROUPS` (v5 only) | `["main"]` first, then `["ablation", "context"]` with `RESUME_FROM`. |

Run times on a Kaggle T4 for 3 seeds were about 6 h (CTU-13) and 7 h (CICIDS2017); IoT-23 was run as a GPU session
for the deep models plus a CPU session for the trees.

### Rebuilding the tables and the cross-dataset analysis

```bash
pip install -r requirements.txt
cd analysis
python make_tables.py       # -> results/latex_tables/*.tex
python cross_dataset.py     # -> results/cross_dataset/ (summary CSVs, cd_mcc.png, cd_pr_auc.png)
python extra_tables.py      # -> results/latex_tables/{fpr_summary,avg_summary,compare_lit}.tex, results/figures/confusion*.pdf
python convergence.py       # -> results/latex_tables/convergence.tex
python appendix_tables.py   # -> results/latex_tables/{prevalence,perfam_*,iot_full_*}.tex
python branch_ablation.py   # -> results/latex_tables/branch_ablation.tex
python context_table.py    # -> results/latex_tables/context.tex
python summary_figure.py   # -> results/figures/summary_mcc.pdf
python rerun_tables.py      # -> results/latex_tables/{ctu,cic}_{full_A,full_B,calib}.tex
                            #    (reliability plots need the unzipped rerun folders: rerun_tables.py ctu_dirs -- cic_dirs)
python paper_figures.py results/figures results/cross_dataset/summary_mcc.csv CTU_DEEP,CTU_TREES CIC_DEEP,CIC_TREES
                            # -> results/figures/{reliability,cd_mcc}.pdf (needs the unzipped per_run folders)
```

Confusion matrices for CTU-13 and CICIDS2017 are reconstructed from the logged test-set sizes and the
mean recall and FPR (design B) or shown as row-normalised rates (design A). The CTU-13 v3 and CICIDS2017 per-run CSVs of the deep models were not kept; for those two datasets
`cross_dataset.py` reads MCC, PR-AUC and training time from the run logs in `results/logs/`.

### Rebuilding the v5 scripts

`variants/v5/*.py` are generated from the parts in `variants/v5/v5_src/` so that the engine is identical for every
dataset. Edit the parts, then run `python variants/v5/v5_src/build.py`.

## Main results (MCC at threshold 0.5, %)

Across all 36 held-out test settings (CTU-13 8, CICIDS2017 7, N-BaIoT 11, IoT-23 10):

| Model | Mean MCC | Mean rank (1 = best) | Mean PR-AUC |
|---|---|---|---|
| **DBLSTM–CNN (proposed)** | **67.8** | 3.01 | 87.4 |
| XGBoost | 66.0 | **2.47** | **90.7** |
| LSTM | 65.9 | 3.72 | 87.6 |
| CNN | 65.3 | 3.26 | 88.1 |
| Random Forest | 62.2 | 3.64 | 88.5 |
| Decision Tree | 55.7 | 4.89 | 80.2 |

Friedman p = 1.9e-6, Nemenyi CD = 1.26. The proposed model has the highest mean MCC and is significantly better
than the Decision Tree; differences to XGBoost, LSTM, CNN and Random Forest are not significant. XGBoost has the
best PR-AUC. Under unseen-family shift the deep models are more robust at the default threshold (e.g. N-BaIoT
Gafgyt→Mirai: proposed 80.5 vs 35.7 MCC for every tree model), while the trees keep an equal or better ranking
quality. Full per-dataset tables are in `results/latex_tables/` and in the paper.

## Requirements

Python ≥ 3.10, PyTorch ≥ 2.0 (CUDA for the deep models), scikit-learn, XGBoost, pandas, NumPy, SciPy, matplotlib.
See `requirements.txt`. Kaggle notebooks already have all of them.

## Citation

```bibtex
@article{ahmad2026dblstmcnn,
  author  = {Ahmad, Abdul Waheed and Uddin, Jamal and Akbar, Sadia and Akbar, Muhammad Naveed},
  title   = {{DBLSTM--CNN}: Dual-Branch {BiLSTM--CNN} Botnet Detection on Unseen Devices and Families, with a
             Leakage-Free Benchmark on {N-BaIoT}, {CTU-13}, {CICIDS2017} and {IoT-23}},
  journal = {Under review},
  year    = {2026}
}
```

This work extends the first author's MS thesis (Riphah International University, 2025) with a corrected,
leakage-free protocol; results of the thesis are not reused.

## License

MIT, see `LICENSE`. The datasets keep their own licenses and terms of use.
