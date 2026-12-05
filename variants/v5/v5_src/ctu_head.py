# =============================================================================
#  CTU-13  |  DBLSTM-CNN v5  |  fair, leak-free benchmark (one Kaggle notebook)
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4 x1 (or P100), Internet ON. Paste this whole file in ONE cell.
#  Save Version -> "Save & Run All (Commit)". Results: /kaggle/working/ctu13_v5
#  (+ ctu13_v5.zip). If the 12 h limit stops it: add this notebook's output as
#  Input, put its folder in RESUME_FROM, Save & Run All again (it continues).
#  Tip: Add Input -> your v4 notebook output; flows_host_seq_drop.pkl is reused
#  (no download).
#
#  WHAT IS NEW IN v5: see the CICIDS2017 v5 header; the engine is identical
#  (same models, training recipe, tuning budget, metrics, tables, statistics).
#  CTU-13 specifics:
#   * Bidirectional .binetflow files from Stratosphere (13 scenarios). Only
#     From-Normal (0) and From-Botnet (1) flows; Background dropped.
#   * Host sequences: last SEQ_LEN flows of the same SrcAddr in time order.
#     IPs and ports are NEVER features.
#   * Design A: leave-one-botnet-family-out (7 families; Sogou never used as a
#     validation family: 63 botnet flows). Design B: official CTU-13 split
#     (train 3,4,5,7,10,11,12,13 / test 1,2,6,8,9; validation = last 20% in time).
#   * recall_at_val_fpr1 in results.csv: detection rate when the threshold is set
#     on VALIDATION for <= 1% false alarms (addresses the ~2.6% FPR of v4).
# =============================================================================
DATASET = "CTU-13"
PARQUET_DIR = "/kaggle/input/datasets/dhoogla/ctu13"
RAW_SEARCH_ROOT = "/kaggle/input"
RAW_DOWNLOAD_DIR = "/kaggle/working/ctu13_raw"
TRY_DOWNLOAD = True
MODE = "auto"                                     # "auto" | "host_seq" | "flow"
OUT_DIR = "/kaggle/working/ctu13_v5"
CACHE_DIR = "/kaggle/working/ctu13_cache"
CACHE_SEARCH_ROOT = "/kaggle/input"
MAX_PER_SCEN_CLASS = 50_000
BACKGROUND = "drop"
VAL_TAIL = 0.20
RUN_A = True
RUN_B = True
B_TRAIN = [3, 4, 5, 7, 10, 11, 12, 13]
B_TEST = [1, 2, 6, 8, 9]
