# =============================================================================
#  IoT-23  |  DBLSTM-CNN v5  |  fair, leak-free benchmark (one Kaggle notebook)
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4 x1 (or P100), Internet ON. Paste this whole file in ONE cell.
#  Save Version -> "Save & Run All (Commit)". Results: /kaggle/working/iot23_v5
#  (+ iot23_v5.zip). If the 12 h limit stops it: add this notebook's output as
#  Input, put its folder in RESUME_FROM, Save & Run All again (it continues).
#
#  The engine (models, training recipe, tuning budget, metrics, tables,
#  statistics) is IDENTICAL to the CICIDS2017 / CTU-13 v5 scripts.
#
#  DATA: Stratosphere IoT-23 (20 malware + 3 benign captures), Zeek
#  conn.log.labeled. The script first looks for these files under /kaggle/input
#  (any copy whose path contains e.g. "Malware-Capture-34-1" and "conn.log.labeled";
#  original tab format or the "|"-separated CSV copies). Otherwise it reads them
#  straight from mcfp.felk.cvut.cz with HTTP range requests: N_BLOCKS contiguous
#  time blocks spread over each capture, at most MAX_ROWS_PER_SCEN flows per
#  capture (the big captures have 10-73 million flows; downloading them whole is
#  ~50 GB). Each block is a contiguous stretch of traffic, so host windows are
#  real; windows never cross a block boundary. Report this sampling in the paper.
#  Labels: label Benign = 0, Malicious = 1 (detailed-label kept for analysis).
#  Features: Zeek duration/bytes/packets (+ ratios and rates), proto, service,
#  conn_state, history flags. IPs and ports are NEVER features (only used to
#  group flows by source host and order them in time).
#  Designs: A leave-one-malware-family-out (families with >= A_MIN_ATTACK
#  sampled malicious flows; the rest always stay in training), benign honeypot
#  captures split 60/10/30 in time. B temporal 60/10/30 per capture and class.
# =============================================================================
DATASET = "IoT-23"
IOT23_DIR = "/kaggle/input/datasets/surajsooraj26/iot-23"   # your copy (23 captures in sub-folders)
RAW_SEARCH_ROOT = "/kaggle/input"
BASE_URL = "https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios"
TRY_DOWNLOAD = True
OUT_DIR = "/kaggle/working/iot23_v5"
CACHE_DIR = "/kaggle/working/iot23_cache"
CACHE_SEARCH_ROOT = "/kaggle/input"
MAX_ROWS_PER_SCEN = 600_000          # same sampling as iot23_leakfree.py (v1), so the runs are comparable
N_BLOCKS = 40                        # contiguous time blocks per large capture
MAX_PER_SCEN_CLASS = 20_000          # sampled TARGET flows per capture per class (as v1)
A_MIN_ATTACK = 2_000                 # same 9 test families as v1
SPLIT = (0.60, 0.70)                 # train < 0.60 <= val < 0.70 <= test (time rank)
RUN_A = True
RUN_B = True
