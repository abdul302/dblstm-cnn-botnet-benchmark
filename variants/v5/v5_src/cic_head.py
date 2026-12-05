# =============================================================================
#  CICIDS2017  |  DBLSTM-CNN v5  |  fair, leak-free benchmark (one Kaggle notebook)
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4 x1 (or P100), Internet ON. Paste this whole file in ONE cell.
#  Save Version -> "Save & Run All (Commit)". Results: /kaggle/working/cicids2017_v5
#  (+ cicids2017_v5.zip). If the 12 h limit stops it: add this notebook's output
#  as Input, put its folder in RESUME_FROM, Save & Run All again (it continues).
#  Tip: reuse the v4 flow cache (no 7 h download): Add Input -> your v4 notebook
#  output; the file cicids_flows_host_seq.pkl is found automatically.
#
#  WHAT IS NEW IN v5 (all decided BEFORE seeing any v5 test number):
#   * Proposed model DBLSTM-CNN-v5 = parallel BiLSTM || multi-scale CNN, periodic
#     numerical embedding, attention pooling, concatenation fusion, target-flow
#     skip. EMA removed: "v4-no-ema" ranked FIRST on VALIDATION in both CICIDS2017
#     and CTU-13 v4 runs, so the simpler model is chosen by validation.
#   * Stability fixes (v4 diverged often): LSTMs run in float32, lower LR grid,
#     2 warm-up epochs, grad clipping, NaN batches skipped, the false "collapse"
#     restarts removed, checkpoints chosen on validation PR-AUC (stable,
#     threshold-free) instead of noisy validation MCC.
#   * FAIR comparison: every deep model (proposed and baselines) gets the SAME
#     quantile input, SAME search space and budget (N_TRIALS), SAME training
#     recipe (incl. context-flow masking augmentation, tuned as aug_p). Trees get
#     the same number of trials. Baselines: DBLSTM-CNN-v1 (thesis model), MLP,
#     LSTM, BiLSTM, CNN, CNN-LSTM, CNN-BiLSTM (serial hybrids), Transformer,
#     Random Forest, Decision Tree, XGBoost.
#   * Ablations (RUN_GROUPS "ablation"): no-numemb, no-attention, no-quantile,
#     BiLSTM-only and CNN-only branches -> shows what the PARALLEL design adds.
#   * SAME metric set and SAME table format for every dataset:
#     Accuracy, Precision, Recall, F1, MCC, FPR, ROC-AUC, PR-AUC, train time,
#     inference time, size -> paper_table_<A|B>_<thr0.5|valthr>.csv / .tex
#   * Statistics: design A Friedman + Wilcoxon (Holm) over families; design B
#     paired bootstrap 95% CI over test flows (all seeds) + McNemar.
#     verdicts.csv says WIN / LOSS / no significant difference per baseline.
#   * Label-conflict diagnostic (label_conflicts_B.csv): % of attack test flows
#     identical to a benign flow -> explains the ~16% Bot recall of EVERY model.
#
#  DATA (unchanged from v4): original CIC GeneratedLabelledFlows CSVs (Source IP
#  + Timestamp) -> host sequences of the last SEQ_LEN flows per source IP per
#  day. IPs/ports only group and order; never features. Destination Port dropped.
#  BENIGN = 0, attack = 1. Families: DoS, DDoS, PortScan, BruteForce, WebAttack, Bot.
#  Designs: A leave-one-attack-family-out (6), B temporal 60/10/30 per day+family.
# =============================================================================
DATASET = "CICIDS2017"
ML_DIR = "/kaggle/input/datasets/chethuhn/network-intrusion-dataset"
CLEAN_CSV = "/kaggle/input/datasets/abdulwaheed307/cicids2017/cicids2017_cleaned.csv"
RAW_SEARCH_ROOT = "/kaggle/input"
RAW_DOWNLOAD_DIR = "/kaggle/working/cicids_raw"
TRY_DOWNLOAD = True
RAW_ZIP_URLS = ["https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip"]
MODE = "auto"                                     # "auto" | "host_seq" | "flow"
OUT_DIR = "/kaggle/working/cicids2017_v5"
CACHE_DIR = "/kaggle/working/cicids_cache"
CACHE_SEARCH_ROOT = "/kaggle/input"
MAX_BENIGN_PER_DAY = 60_000
MAX_PER_ATTACK = 60_000
BENIGN_SPLIT = (0.60, 0.70)
B_SPLIT = (0.60, 0.70)
RUN_A = True
RUN_B = True
