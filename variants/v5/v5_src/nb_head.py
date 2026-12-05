# =============================================================================
#  N-BaIoT  |  DBLSTM-CNN v5  |  fair, leak-free CROSS-DEVICE benchmark (one Kaggle notebook)
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4 x1 (or P100). Add Input: mkashifn/nbaiot-dataset (89 CSVs,
#  9 devices). Paste this whole file in ONE cell. Save Version -> "Save & Run
#  All (Commit)". Results: /kaggle/working/nbaiot_v5 (+ nbaiot_v5.zip). If the
#  12 h limit stops it: add this notebook's output as Input, put its folder in
#  RESUME_FROM, Save & Run All again (it continues).
#
#  The engine (models, training recipe, tuning budget, metrics, tables,
#  statistics) is IDENTICAL to the CICIDS2017 / CTU-13 v5 scripts.
#  Why cross-device: with a random split every model (incl. trees) scored
#  99.98-100% (saturated), so it cannot separate models; generalisation can.
#
#  INPUT: the 115 features = 23 statistics x 5 time-decay windows (L0.01 ...
#  L5). Each sample is a sequence of 5 steps (longest -> shortest window) x 23
#  statistics, so the BiLSTM / CNN read a real temporal-scale axis. N-BaIoT has
#  no IP / timestamp, so there is no host window and no context ablation.
#  Labels: benign = 0, Gafgyt / Mirai = 1.
#  Designs:
#   A  leave-one-device-out (9): test = unseen device, validation = next
#      device, training = the other 7 devices.
#   B  unseen attack family: B1 train Gafgyt -> test Mirai, B2 train Mirai ->
#      test Gafgyt (validation = a held-out attack type of the training
#      family). Benign of every device split in time (60 / 10 / 30).
# =============================================================================
DATASET = "N-BaIoT"
DATA_DIR = "/kaggle/input/datasets/mkashifn/nbaiot-dataset"
OUT_DIR = "/kaggle/working/nbaiot_v5"
CACHE = "/kaggle/working/nbaiot_v5_cache.npz"
CACHE_SEARCH_ROOT = "/kaggle/input"                # reuses nbaiot_sample_cache.npz from earlier runs
MAX_ROWS_PER_ATTACK_FILE = 4000           # keeps a 9-device x 3-seed run inside the GPU budget
MAX_ROWS_PER_BENIGN_FILE = 25000
SPLIT = (0.60, 0.70)
RUN_A = True
RUN_B = True
