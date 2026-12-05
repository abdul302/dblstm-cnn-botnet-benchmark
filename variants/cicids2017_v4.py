# =============================================================================
#  v4 ADD-ON: runs ONLY the new Parallel-DBLSTM-CNN-v4 and its ablations (RUN_ONLY)
#  and merges the earlier results (RESUME_FROM = list of earlier output folders),
#  so every table and test compares v4 with all earlier models.
#  v4 design (pre-declared; every choice comes from VALIDATION results or the
#  literature, never from test results):
#   1. Quantile-normal input transform fitted on training flows (heavy-tailed
#      flow features hurt neural nets; trees are immune to this).
#   2. Periodic numerical embeddings per feature (Gorishniy et al., NeurIPS 2022).
#   3. BiLSTM || multi-scale CNN with attention pooling and target-flow skip
#      (kept: v2 beat no-attention / no-skip on validation in both datasets).
#   4. Concatenation fusion instead of the gate (concat-fusion ranked above
#      v2 on validation MCC in CTU-13 and CICIDS2017).
#   5. EMA of weights (decay 0.999, with warm-up) for evaluation and checkpoints: targets the
#      seed instability and divergences seen in v2.
#  Ablations: v4-no-quantile, v4-no-numemb, v4-no-ema.
#  CICIDS2017 leak-free benchmark: same models and protocol as CTU-13 v3
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4, Internet ON. Save Version -> Save & Run All.
#  Results are saved after every model; RESUME_FROM continues a stopped run.
#
#  INPUT (chosen automatically):
#   host_seq  ORIGINAL CIC "GeneratedLabelledFlows" / TrafficLabelling CSVs,
#             which have Source IP, Destination IP and Timestamp. The script
#             looks for them under /kaggle/input, else downloads the zip from
#             a Hugging Face mirror (RAW_ZIP_URLS). For each flow: the last
#             SEQ_LEN flows of the same source IP on the same day, time order.
#             IPs/ports are used only to group and order; never as features.
#   flow      Fallback 1: the per-day MachineLearningCVE CSVs in ML_DIR
#             (chethuhn/network-intrusion-dataset). Day comes from the file
#             name, file row order is the time proxy, but there is no IP or
#             timestamp, so no host sequences: each flow is a feature vector
#             read as a 1-channel sequence. Fallback 2: the cleaned CSV (no day
#             at all). Report either as a limitation.
#  Destination Port is DROPPED in both modes (known shortcut feature).
#
#  LABELS: BENIGN = 0, every attack = 1. Attack families: DoS (Hulk,
#  GoldenEye, slowloris, Slowhttptest), DDoS, PortScan, BruteForce (FTP/SSH-
#  Patator), WebAttack (Brute Force, XSS, SQL Injection), Bot (Ares botnet).
#  Infiltration and Heartbleed (36 and 11 flows) are dropped, as in the
#  cleaned CSV.
#
#  EXPERIMENTS (test rows never used for encoding, scaling, tuning, early
#  stopping or thresholds):
#   A  Leave-one-attack-family-out (6 runs). test = one unseen attack family +
#      the last 30% (in time) of benign traffic of every day; validation =
#      the next family + benign 60-70%; training = the other 4 families +
#      benign first 60%. "A_Bot" is the unseen-botnet test.
#   B  Temporal split, all families seen: per day and per family, first 70%
#      (in time) -> training (last 10 points of it = validation), last 30% ->
#      test. Reported per attack family (detection rate) and benign FPR.
#  Seeds, validation threshold, host-context ablation, validation ranking,
#  Friedman/Wilcoxon (over 6 families) and McNemar exactly as CTU-13 v3.
#  XGBoost is ON here so every dataset has the same model list.
# =============================================================================

import os, re, glob, json, time, math, random, shutil, warnings, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score,
                             confusion_matrix)
from scipy.stats import friedmanchisquare, wilcoxon, binomtest

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ML_DIR = "/kaggle/input/datasets/chethuhn/network-intrusion-dataset"   # per-day MachineLearningCVE CSVs
CLEAN_CSV = "/kaggle/input/datasets/abdulwaheed307/cicids2017/cicids2017_cleaned.csv"  # last fallback
RAW_SEARCH_ROOT = "/kaggle/input"                 # any CSV with Source IP + Timestamp is used
RAW_DOWNLOAD_DIR = "/kaggle/working/cicids_raw"
TRY_DOWNLOAD = True
RAW_ZIP_URLS = ["https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/GeneratedLabelledFlows.zip"]
MODE = "auto"                                     # "auto" | "host_seq" | "flow"
OUT_DIR = "/kaggle/working/cicids2017_v4"
RESUME_FROM = []        # list of earlier output folders to merge, e.g. ["/kaggle/input/<v3-output>/cicids2017"]
CACHE_DIR = "/kaggle/working/cicids_cache"
CACHE_SEARCH_ROOT = "/kaggle/input"               # reuse a v1/v2 flow cache attached as input
RUN_PART = "all"                                  # "all" | "deep" | "trees"

SEED = 42
SEQ_LEN = 10                                      # flows per host sequence
MAX_BENIGN_PER_DAY = 60_000                       # sampled benign target flows per day (flow mode: x5 in total)
MAX_PER_ATTACK = 60_000                           # sampled target flows per attack family
BACKGROUND = "drop"                               # (unused here; kept for cache naming)
BENIGN_SPLIT = (0.60, 0.70)                       # design A: benign train < 0.60 <= val < 0.70 <= test
B_SPLIT = (0.60, 0.70)                            # design B: per day+family, train < 0.60 <= val < 0.70 <= test

RUN_A = True                                      # leave-one-attack-family-out
RUN_B = True                                      # temporal split

DEEP_MODELS = ["Parallel-DBLSTM-CNN-v4",          # NEW proposed model (see header)
               "v4-no-quantile", "v4-no-numemb", "v4-no-ema",
               "Parallel-DBLSTM-CNN-v2",          # proposed: attention BiLSTM || multi-scale CNN, gated
               "BiLSTM-only-v2",                  # ablation: CNN branch removed
               "CNN-only-v2",                     # ablation: BiLSTM branch removed
               "v2-concat-fusion",                # ablation: gate replaced by concatenation
               "v2-no-attention",                 # ablation: attention pooling removed
               "v2-no-skip",                      # ablation: target-flow skip path removed
               "Parallel-DBLSTM-CNN-v1",          # thesis model (v1 architecture)
               "LSTM",                            # baseline: unidirectional LSTM
               "CNN",                             # baseline: standard stacked 1D-CNN
               "LSTM-CNN"]                        # baseline: serial CNN -> LSTM
TREE_MODELS = ["Random Forest", "Decision Tree"]
USE_XGBOOST = True                                # same model list on every dataset
PROPOSED = "Parallel-DBLSTM-CNN-v4"
RUN_ONLY = ["Parallel-DBLSTM-CNN-v4", "v4-no-quantile", "v4-no-numemb", "v4-no-ema"]  # [] = run every model
QUANTILE_MODELS = ["Parallel-DBLSTM-CNN-v4", "v4-no-numemb", "v4-no-ema"]
EMA_MODELS = ["Parallel-DBLSTM-CNN-v4", "v4-no-quantile", "v4-no-numemb"]
EMA_DECAY = 0.999
SEEDS = [42, 43, 44]    # first seed = tuning seed; others reuse its configs
CONTEXT_MODELS = ["Parallel-DBLSTM-CNN-v4", "Parallel-DBLSTM-CNN-v2", "Parallel-DBLSTM-CNN-v1", "CNN", "Random Forest", "XGBoost"]
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]   # removed in the no-context ablation

IMBALANCE = "weights"                             # "weights" | "smote" (training rows only)
FEATURE_SELECT_K = None                           # e.g. 20: DT importance on training rows only
DEDUP_TRAIN = True                                # drop duplicate / conflicting TRAINING rows only

N_TRIALS = 5                                      # same for every model
TUNE_ROWS = 150_000                               # deep tuning subsample
TREE_TUNE_ROWS = 60_000                           # tree tuning subsample (RF is CPU-bound)
TUNE_EPOCHS = 8

BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 6                                      # epochs without validation-MCC improvement
WARMUP_EPOCHS = 1
MIN_LR_FRAC = 0.05                                # cosine decays to 5% of the peak LR
CONVERGE_TOL = 0.005                              # converged = first epoch with val MCC >= best - 0.005
MAX_RESTARTS = 2
USE_AMP = True
VERBOSE_EPOCHS = False

FORCE_RERUN = []                                  # model names to delete and run again
SMOKE_TEST = False                                # True = synthetic data, to test the code

if USE_XGBOOST and "XGBoost" not in TREE_MODELS:
    TREE_MODELS = TREE_MODELS + ["XGBoost"]
if RUN_PART == "deep": TREE_MODELS = []
if RUN_PART == "trees": DEEP_MODELS = []
CUR_SEED = SEED

# scenario -> (family, Stratosphere capture number, file date)
# family code -> (name,). Code 0 = benign. "scen" in the flow table holds this code.
SCEN = {0: ("Benign",), 1: ("DoS",), 2: ("DDoS",), 3: ("PortScan",), 4: ("BruteForce",),
        5: ("WebAttack",), 6: ("Bot",)}
FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
VAL_SKIP = []
CODE = {v[0]: k for k, v in SCEN.items()}

# ----------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = USE_AMP and DEVICE.type == "cuda"
print(f"Device: {DEVICE} | AMP: {AMP}", flush=True)
if DEVICE.type != "cuda" and not SMOKE_TEST:
    print("WARNING: no GPU. Turn on a GPU accelerator before reporting times.")

def sync():
    if DEVICE.type == "cuda": torch.cuda.synchronize()

REPORT = []
def report(msg):
    print(msg, flush=True); REPORT.append(str(msg))

# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
FEATS = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Fwd Packet Length Max",
         "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
         "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
         "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
         "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
         "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd Header Length", "Bwd Header Length",
         "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length", "Max Packet Length", "Packet Length Mean",
         "Packet Length Std", "Packet Length Variance", "FIN Flag Count", "PSH Flag Count", "ACK Flag Count",
         "Average Packet Size", "Subflow Fwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
         "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Max", "Active Min", "Idle Mean",
         "Idle Max", "Idle Min"]                       # the cleaned-CSV features minus Destination Port
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

def family_of(label):
    l = str(label).strip()
    if l in ("BENIGN", "Normal Traffic"): return "Benign"
    if l in ("DDoS",): return "DDoS"
    if l.startswith("DoS"): return "DoS"
    if l in ("PortScan", "Port Scanning"): return "PortScan"
    if "Patator" in l or l == "Brute Force": return "BruteForce"
    if l.startswith("Web Attack") or l == "Web Attacks": return "WebAttack"
    if l in ("Bot", "Bots"): return "Bot"
    return None                                     # Infiltration, Heartbleed, unknown -> dropped

def has_ip_ts(path):
    try:
        cols = [c.strip() for c in pd.read_csv(path, nrows=0, encoding="latin1").columns]
    except Exception:
        return False
    return "Source IP" in cols and "Timestamp" in cols and "Label" in cols

def find_raw():
    out = []
    for root in [RAW_SEARCH_ROOT, RAW_DOWNLOAD_DIR]:
        for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
            if f not in out and has_ip_ts(f): out.append(f)
    return sorted(out)

def download_raw():
    import zipfile
    os.makedirs(RAW_DOWNLOAD_DIR, exist_ok=True)
    for url in RAW_ZIP_URLS:
        dst = os.path.join(RAW_DOWNLOAD_DIR, "raw.zip")
        try:
            print(f"  downloading {url}", flush=True); t0 = time.time()
            urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            print(f"     {os.path.getsize(dst) / 1e6:.0f} MB in {time.time() - t0:.0f}s; extracting", flush=True)
            with zipfile.ZipFile(dst) as z: z.extractall(RAW_DOWNLOAD_DIR)
            os.remove(dst)
            return True
        except Exception as e:
            print(f"     FAILED: {e}")
    return False

FILE_ORDER = ["morning", "afternoon-portscan", "afternoon-ddos", "afternoon"]

def file_rank(path):
    b = os.path.basename(path).lower()
    day = next((i for i, d in enumerate(DAYS) if d.lower() in b), 9)
    part = next((i for i, k in enumerate(FILE_ORDER) if k in b), 0 if "morning" not in b else 0)
    if "afternoon" in b and "portscan" not in b and "ddos" not in b: part = 1
    if "portscan" in b: part = 2
    if "ddos" in b: part = 3
    if "morning" in b: part = 0
    return (day, part, b)

def find_ml():
    out = []
    for f in glob.glob(os.path.join(ML_DIR, "**", "*.csv"), recursive=True):
        try:
            cols = [c.strip() for c in pd.read_csv(f, nrows=0, encoding="latin1").columns]
        except Exception:
            continue
        if "Label" in cols and "Flow Duration" in cols: out.append(f)
    return sorted(out, key=file_rank)

def read_ml(path, offset):
    df = pd.read_csv(path, encoding="latin1", low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Label"])
    keep = [c for c in FEATS if c in df.columns]; miss = [c for c in FEATS if c not in df.columns]
    if miss: print(f"  WARNING {os.path.basename(path)} lacks {miss}")
    out = df[keep].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    for c in miss: out[c] = np.float32(0)
    out["fam"] = df["Label"].map(family_of).values
    out["day"] = next((d for d in DAYS if d.lower() in os.path.basename(path).lower()), "all")
    out["file_row"] = offset + np.arange(len(out))
    return out

def fix_time(ts):
    """CIC timestamps mix formats and some files use a 12-hour clock without AM/PM
    (e.g. 3:30 = 15:30). Capture hours were ~08:00-18:00, so hours < 8 get +12 h."""
    t = pd.to_datetime(ts.astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    return t.where(t.dt.hour >= 8, t + pd.Timedelta(hours=12))

def read_raw(path):
    df = pd.read_csv(path, encoding="latin1", low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Label"])
    day = next((d for d in DAYS if d.lower() in os.path.basename(path).lower()), None)
    keep = [c for c in FEATS if c in df.columns]
    miss = [c for c in FEATS if c not in df.columns]
    if miss: print(f"  WARNING {os.path.basename(path)} lacks {miss}")
    out = df[keep].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    for c in miss: out[c] = np.float32(0)
    out["fam"] = df["Label"].map(family_of).values
    out["srcaddr"] = df["Source IP"].astype(str).str.strip().values
    out["dstaddr"] = df["Destination IP"].astype(str).str.strip().values
    out["ts"] = fix_time(df["Timestamp"]).values
    out["day"] = day or os.path.basename(path)
    out["file_row"] = np.arange(len(out))
    return out

def synthetic_data(mode, rng):
    parts = []
    for di, day in enumerate(DAYS):
        fams = {"Monday": [], "Tuesday": ["BruteForce"], "Wednesday": ["DoS"], "Thursday": ["WebAttack"],
                "Friday": ["Bot", "PortScan", "DDoS"]}[day]
        for h in range(8):
            fam = "Benign" if h >= len(fams) else fams[h]
            n = int(rng.integers(300, 700))
            t = pd.Timestamp(f"2017-07-0{3 + di} 09:00") + pd.to_timedelta(
                rng.exponential(0.3 if fam != "Benign" else 3, n).cumsum(), unit="s")
            X = rng.normal(0, 1, (n, len(FEATS))) + (0.0 if fam == "Benign" else 0.7 + 0.1 * CODE[fam])
            d = pd.DataFrame(np.abs(X * 100).astype(np.float32), columns=FEATS)
            d["fam"] = fam; d["srcaddr"] = f"192.168.{di}.{h}"
            d["dstaddr"] = [f"10.0.0.{k}" for k in rng.integers(0, 3 if fam != "Benign" else 40, n)]
            d["ts"] = t; d["day"] = day
            parts.append(d)
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=1)
    df["file_row"] = np.arange(len(df))
    if mode == "flow": df = df.drop(columns=["srcaddr", "dstaddr", "ts"]); df["day"] = "all"
    return df

def load_flows():
    if not SMOKE_TEST:
        for m in (["host_seq", "flow"] if MODE == "auto" else [MODE]):
            hits = [h for root in [CACHE_DIR, CACHE_SEARCH_ROOT] for h in
                    sorted(glob.glob(os.path.join(root, "**", f"cicids_flows_{m}.pkl"), recursive=True))]
            if hits:
                print(f"Reusing flow cache {hits[0]} (no download needed)"); return pd.read_pickle(hits[0]), m
    mode = MODE
    raw = [] if SMOKE_TEST or MODE == "flow" else find_raw()
    if not SMOKE_TEST and mode in ("auto", "host_seq") and not raw:
        print("No original CSVs with Source IP + Timestamp found under /kaggle/input")
        if TRY_DOWNLOAD and download_raw(): raw = find_raw()
    if mode == "auto": mode = "host_seq" if (SMOKE_TEST or raw) else "flow"
    if mode == "host_seq" and not SMOKE_TEST and not raw:
        raise RuntimeError("MODE='host_seq' but no original CSVs were found. Add them or set MODE='flow'.")
    rng = np.random.default_rng(SEED)
    report(f"INPUT MODE: {mode}" + ("" if mode == "host_seq" else
           "  (no IP/timestamp -> no host sequences; features read as a sequence)"))
    if SMOKE_TEST:
        df = synthetic_data(mode, rng)
    elif mode == "host_seq":
        parts = []
        for f in raw:
            d = read_raw(f); parts.append(d)
            report(f"  {os.path.basename(f):60s} rows {len(d):>9,} | day {d['day'].iloc[0]} | "
                   f"bad timestamps {int(d['ts'].isna().sum()):,}")
        df = pd.concat(parts, ignore_index=True); del parts
        df = df.dropna(subset=["ts"])
    else:
        ml = find_ml()
        if ml:
            parts, off = [], 0
            for f in ml:
                d = read_ml(f, off); off += len(d); parts.append(d)
                report(f"  {os.path.basename(f):60s} rows {len(d):>9,} | day {d['day'].iloc[0]}")
            df = pd.concat(parts, ignore_index=True); del parts
            report("  source: per-day MachineLearningCVE CSVs (day known, no IP/timestamp)")
        else:
            df = pd.read_csv(CLEAN_CSV, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            fam = df["Attack Type"].map(family_of).values
            df = df[FEATS].astype(np.float32); df["fam"] = fam
            df["day"] = "all"; df["file_row"] = np.arange(len(df))
            report("  source: cleaned CSV (no day, no IP/timestamp)")
    n0 = len(df)
    dropped = df["fam"].isna().sum(); df = df[df["fam"].notna()].copy()
    X = df[FEATS].to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    df[FEATS] = X
    df["scen"] = df["fam"].map(CODE).astype(int); df["y"] = (df["scen"] > 0).astype(int)
    report(f"rows {n0:,} | dropped (Infiltration/Heartbleed/unknown) {int(dropped):,} | kept {len(df):,}")
    if mode == "host_seq":
        df = df.sort_values(["day", "srcaddr", "ts", "file_row"], kind="mergesort").reset_index(drop=True)
        ts = df["ts"].values.astype("datetime64[us]").astype(np.int64) / 1e6
        key = (df["day"] + "|" + df["srcaddr"]).values
        same = key[1:] == key[:-1]
        dt = np.r_[np.nan, np.diff(ts)]; dt[1:][~same] = np.nan
        df["dt_prev"] = dt
        sd = np.r_[False, df["dstaddr"].values[1:] == df["dstaddr"].values[:-1]]; sd[1:][~same] = False
        df["same_dst_prev"] = sd.astype(np.float32)
        df["host_pos"] = df.groupby(key, sort=False).cumcount().values
        df["pos"] = df.groupby("day")["ts"].rank(method="first", pct=True).values
        df = df.drop(columns=["srcaddr", "dstaddr", "ts"])
    else:
        df = df.reset_index(drop=True)
        df["pos"] = df.groupby("day")["file_row"].rank(method="first", pct=True).values  # row order = time proxy
    # sample target flows (windows still use the full host history)
    tgt = np.zeros(len(df), bool)
    for (day, fam), g in df.groupby(["day", "fam"]):
        cap = MAX_BENIGN_PER_DAY * (5 if day == "all" else 1) if fam == "Benign" else MAX_PER_ATTACK
        if fam != "Benign":                       # attack cap is per family over all days
            cap = int(cap * len(g) / max((df["fam"] == fam).sum(), 1))
        ii = g.index.values
        tgt[rng.choice(ii, size=min(cap, len(ii)), replace=False)] = True
    df["target"] = tgt
    report(str(df.groupby(["day", "fam"])["target"].agg(["size", "sum"]).rename(
        columns={"size": "flows", "sum": "targets"})))
    os.makedirs(CACHE_DIR, exist_ok=True)
    df.to_pickle(os.path.join(CACHE_DIR, f"cicids_flows_{mode}{'_smoke' if SMOKE_TEST else ''}.pkl"))
    return df, mode

# ----------------------------------------------------------------------------
# 2. Per-flow features: fixed signed-log transform (no fitting); the scaler that
#    follows is fitted on training rows only.
# ----------------------------------------------------------------------------
class FlowEncoder:
    def __init__(self, mode): self.mode = mode
    def fit(self, df): return self
    def transform(self, df):
        X = df[FEATS].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.sign(X) * np.log1p(np.abs(X))
        cols = {f: X[:, j] for j, f in enumerate(FEATS)}
        cols["has_nan_or_inf"] = (~np.isfinite(df[FEATS].values)).any(1).astype(float)
        if self.mode == "host_seq":
            dt = df["dt_prev"].values
            cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
            cols["first_of_host"] = np.isnan(dt).astype(float)
            cols["same_dst_prev"] = df["same_dst_prev"].values
        self.names = list(cols)
        return np.column_stack([cols[k] for k in self.names]).astype(np.float32)

def window_index(flows, L):
    """(N, L) indices of the last L flows of the same host (last column = the flow
    itself); -1 = padding. Rows are already sorted by scenario, host, time."""
    i = np.arange(len(flows)); k = flows["host_pos"].values
    W = np.full((len(flows), L), -1, dtype=np.int64)
    for j in range(L):
        off = L - 1 - j
        W[:, j] = np.where(k >= off, i - off, -1)
    return W

# ----------------------------------------------------------------------------
# 3. Experiments
# ----------------------------------------------------------------------------
def experiments(flows):
    fam, tgt = flows["fam"].values, flows["target"].values
    ben = fam == "Benign"
    pb = flows.groupby("day")["pos"].rank(method="first", pct=True).values      # time rank within day
    base = []
    if RUN_A:
        b_tr, b_va = ben & (pb < BENIGN_SPLIT[0]), ben & (pb >= BENIGN_SPLIT[0]) & (pb < BENIGN_SPLIT[1])
        b_te = ben & (pb >= BENIGN_SPLIT[1])
        for i, f in enumerate(FAMILIES):
            v = FAMILIES[(i + 1) % len(FAMILIES)]
            tr_f = [x for x in FAMILIES if x not in (f, v)]
            fit = b_tr | np.isin(fam, tr_f)
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0],
                         "train": np.where(fit & tgt)[0], "val": np.where((b_va | (fam == v)) & tgt)[0],
                         "test": np.where((b_te | (fam == f)) & tgt)[0],
                         "note": f"unseen test family {f}, val family {v}, train {tr_f} + benign"})
    if RUN_B:
        pc = flows.groupby(["day", "fam"])["pos"].rank(method="first", pct=True).values
        fit = pc < B_SPLIT[0]
        base.append({"exp": "B_temporal", "design": "B", "fit_rows": np.where(fit)[0],
                     "train": np.where(fit & tgt)[0],
                     "val": np.where((pc >= B_SPLIT[0]) & (pc < B_SPLIT[1]) & tgt)[0],
                     "test": np.where((pc >= B_SPLIT[1]) & tgt)[0],
                     "note": f"temporal: per day+family first {B_SPLIT[0]:.0%} train, next val, last {1 - B_SPLIT[1]:.0%} test"})
    out = []
    for k, sd in enumerate(SEEDS):                  # all first-seed runs first (they tune)
        for E in base:
            out.append({**E, "base": E["exp"], "exp": E["exp"] if k == 0 else f"{E['exp']}_s{sd}",
                        "seed": sd, "ctx": "seq", "note": E["note"] + f" | seed {sd}"})
    if CONTEXT_MODELS and "dt_prev" in flows.columns:
        for E in base:
            out.append({**E, "base": E["exp"], "exp": E["exp"] + "_noctx", "seed": SEEDS[0], "ctx": "noctx",
                        "models": CONTEXT_MODELS, "note": E["note"] + " | NO host context (target flow only)"})
    for E in out[:len(base)]:
        for k in ("train", "val", "test"):
            if len(np.unique(flows["y"].values[E[k]])) < 2:
                print(f"WARNING: {E['exp']} {k} set has only one class")
    return out

# ----------------------------------------------------------------------------
# 4. Models. Input (B, T, C): host_seq T = SEQ_LEN flows, C = features;
#    flow mode T = features, C = 1.
# ----------------------------------------------------------------------------
class ConvBranch(nn.Module):
    def __init__(self, c_in, filters, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU())
        self.out_dim = 2 * filters
    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return torch.cat([h.amax(-1), h.mean(-1)], 1)

class RNNBranch(nn.Module):
    def __init__(self, c_in, hidden, bi):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, num_layers=1, batch_first=True, bidirectional=bi)
        self.bi, self.out_dim = bi, hidden * (2 if bi else 1)
    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]

class StdCNN(nn.Module):
    """Standard stacked 1D-CNN baseline: conv-conv-pool-conv-global max pool."""
    def __init__(self, c_in, filters, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.MaxPool1d(2, ceil_mode=True),
                                 nn.Conv1d(filters, 2 * filters, k, padding=k // 2), nn.BatchNorm1d(2 * filters),
                                 nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.out_dim = 2 * filters
    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(-1)

class SerialCNNLSTM(nn.Module):
    """Serial hybrid baseline: conv layers extract local features, an LSTM reads them."""
    def __init__(self, c_in, filters, k, hidden):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                  nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU())
        self.rnn = nn.LSTM(filters, hidden, batch_first=True)
        self.out_dim = hidden
    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, (hn, _) = self.rnn(h)
        return hn[-1]

# ---------------- v2 components ----------------
HAS_PAD = True          # host_seq: last input channel is the padding flag (set in main)

class AttnPool(nn.Module):
    """Additive attention pooling over time steps; padded steps get zero weight."""
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
    def forward(self, h, mask):                    # h (B, T, d), mask (B, T) True = padding
        a = self.score(h).squeeze(-1).float()
        if mask is not None: a = a.masked_fill(mask, -1e4)
        w = torch.softmax(a, 1).to(h.dtype)
        return (w.unsqueeze(-1) * h).sum(1)

def masked_mean_last(h, mask):
    """Non-attention pooling: [last step ; mean over real steps]."""
    if mask is None: m = torch.ones(h.shape[:2], device=h.device, dtype=h.dtype)
    else: m = (~mask).to(h.dtype)
    mean = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
    return torch.cat([h[:, -1], mean], 1)

class MultiScaleConv(nn.Module):
    def __init__(self, d, filters):
        super().__init__()
        k = max(filters // 3, 8)
        self.convs = nn.ModuleList([nn.Conv1d(d, k, w, padding=w // 2) for w in (1, 3, 5)])
        self.proj = nn.Conv1d(3 * k, filters, 1)
        self.res = nn.Conv1d(d, filters, 1)
        self.conv2 = nn.Conv1d(filters, filters, 3, padding=1)
        self.n1, self.n2 = nn.LayerNorm(filters), nn.LayerNorm(filters)
        self.act = nn.GELU()
    def forward(self, e):                          # e (B, T, d) -> (B, T, filters)
        x = e.transpose(1, 2)
        h = self.proj(torch.cat([c(x) for c in self.convs], 1)) + self.res(x)
        h = self.act(self.n1(h.transpose(1, 2)))
        h2 = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return self.act(self.n2(h + h2))

class ParallelV2(nn.Module):
    def __init__(self, c_in, T, cfg, use_rnn=True, use_cnn=True, attn=True, gate=True, skip=True):
        super().__init__()
        d, fu, dr = 64, 128, cfg["dropout"]
        self.use_rnn, self.use_cnn, self.attn, self.gate, self.skip = use_rnn, use_cnn, attn, gate, skip
        self.embed = nn.Sequential(nn.Linear(c_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dr / 2))
        mult = 1 if attn else 2
        if use_rnn:
            self.rnn = nn.LSTM(d, cfg["hidden"], batch_first=True, bidirectional=True)
            self.pool_r = AttnPool(2 * cfg["hidden"]) if attn else None
            self.proj_r = nn.Sequential(nn.Linear(mult * 2 * cfg["hidden"], fu), nn.LayerNorm(fu), nn.GELU())
        if use_cnn:
            self.cnn = MultiScaleConv(d, cfg["filters"])
            self.pool_c = AttnPool(cfg["filters"]) if attn else None
            self.proj_c = nn.Sequential(nn.Linear(mult * cfg["filters"], fu), nn.LayerNorm(fu), nn.GELU())
        if use_rnn and use_cnn:
            self.fuse = (nn.Sequential(nn.Linear(2 * fu, fu), nn.Sigmoid()) if gate
                         else nn.Sequential(nn.Linear(2 * fu, fu), nn.GELU()))
        sk = 0
        if skip:
            sk = d
            self.skip_in = (nn.Sequential(nn.Linear(c_in, d), nn.LayerNorm(d), nn.GELU()) if HAS_PAD
                            else nn.Sequential(nn.Linear(c_in * T, d), nn.LayerNorm(d), nn.GELU()))
        self.head = nn.Sequential(nn.LayerNorm(fu + sk), nn.Dropout(dr), nn.Linear(fu + sk, 128), nn.GELU(),
                                  nn.Dropout(dr), nn.Linear(128, 1))
    def pool(self, h, mask, p):
        return p(h, mask) if self.attn else masked_mean_last(h, mask)
    def forward(self, x):                          # x (B, T, C)
        mask = (x[..., -1] > 0.5) if HAS_PAD else None
        e = self.embed(x); outs = []
        if self.use_rnn:
            hr, _ = self.rnn(e); outs.append(self.proj_r(self.pool(hr, mask, self.pool_r)))
        if self.use_cnn:
            hc = self.cnn(e)
            if mask is not None: hc = hc.masked_fill(mask.unsqueeze(-1), 0)
            outs.append(self.proj_c(self.pool(hc, mask, self.pool_c)))
        if len(outs) == 2:
            if self.gate:
                g = self.fuse(torch.cat(outs, 1)); z = g * outs[0] + (1 - g) * outs[1]
            else:
                z = self.fuse(torch.cat(outs, 1))
        else:
            z = outs[0]
        if self.skip:
            z = torch.cat([z, self.skip_in(x[:, -1] if HAS_PAD else x.flatten(1))], 1)
        return self.head(z).squeeze(1)

# ---------------- v4 ----------------
class PeriodicEmbed(nn.Module):
    """Per-feature periodic embedding: x_j -> [sin(2*pi*c_jk*x_j), cos(...)]_k, then Linear."""
    def __init__(self, c_in, d, k=8, sigma=0.5):
        super().__init__()
        self.c = nn.Parameter(torch.randn(c_in, k) * sigma)
        self.out = nn.Sequential(nn.Linear(c_in * 2 * k, d), nn.LayerNorm(d), nn.GELU())
    def forward(self, x):                          # (B, T, C) -> (B, T, d)
        v = 2 * math.pi * x.float().unsqueeze(-1) * self.c
        e = torch.cat([torch.sin(v), torch.cos(v)], -1).flatten(-2)
        return self.out(e.to(x.dtype) if x.dtype != torch.float32 else e)

class ParallelV4(ParallelV2):
    def __init__(self, c_in, T, cfg, numemb=True):
        super().__init__(c_in, T, cfg, gate=False)
        if numemb:
            self.embed = nn.Sequential(PeriodicEmbed(c_in, 64), nn.Dropout(cfg["dropout"] / 2))

class WarmupEMA:
    """EMA of weights with the usual warm-up: decay = min(EMA_DECAY, (1+n)/(10+n)),
    so the average follows the model early in training (few steps) and becomes
    a slow average later. Buffers (BatchNorm statistics) are copied."""
    def __init__(self, model, decay):
        import copy
        self.module = copy.deepcopy(model); self.decay, self.n = decay, 0
        for p in self.module.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update_parameters(self, model):
        self.n += 1; d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, pm in zip(self.module.parameters(), model.parameters()): pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        for be, bm in zip(self.module.buffers(), model.buffers()): be.copy_(bm)

class Net(nn.Module):
    def __init__(self, branches, dropout):
        super().__init__()
        self.branches = nn.ModuleList(branches)
        d = sum(b.out_dim for b in branches)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    def forward(self, x):
        return self.head(torch.cat([b(x) for b in self.branches], 1)).squeeze(1)

def build(name, cfg, c_in, T):
    cnn = lambda: ConvBranch(c_in, cfg["filters"], cfg["kernel"])
    rnn = lambda bi: RNNBranch(c_in, cfg["hidden"], bi)
    v2 = lambda **kw: ParallelV2(c_in, T, cfg, **kw)
    if name in ("Parallel-DBLSTM-CNN-v4", "v4-no-quantile", "v4-no-ema"): return ParallelV4(c_in, T, cfg)
    if name == "v4-no-numemb":        return ParallelV4(c_in, T, cfg, numemb=False)
    if name == "Parallel-DBLSTM-CNN-v2": return v2()
    if name == "BiLSTM-only-v2":      return v2(use_cnn=False)
    if name == "CNN-only-v2":         return v2(use_rnn=False)
    if name == "v2-concat-fusion":    return v2(gate=False)
    if name == "v2-no-attention":     return v2(attn=False)
    if name == "v2-no-skip":          return v2(skip=False)
    if name == "Parallel-DBLSTM-CNN-v1": return Net([cnn(), rnn(True)], cfg["dropout"])
    if name == "LSTM":                return Net([rnn(False)], cfg["dropout"])
    if name == "CNN":                 return Net([StdCNN(c_in, cfg["filters"], cfg["kernel"])], cfg["dropout"])
    if name == "LSTM-CNN":            return Net([SerialCNNLSTM(c_in, cfg["filters"], cfg["kernel"], cfg["hidden"])],
                                                 cfg["dropout"])
    raise ValueError(name)

DEEP_DEFAULT = {"lr": 1e-3, "hidden": 64, "filters": 64, "kernel": 3, "dropout": 0.3, "wd": 1e-4}
DEEP_SPACE = {"lr": [5e-4, 1e-3, 2e-3], "hidden": [32, 64, 96], "filters": [32, 64, 96],
              "kernel": [2, 3], "dropout": [0.2, 0.3, 0.4], "wd": [1e-5, 1e-4]}
TREE_DEFAULT = {"Random Forest": {"n_estimators": 150, "max_depth": 24, "min_samples_leaf": 1, "max_features": "sqrt",
                                  "max_samples": 0.5},
                "Decision Tree": {"max_depth": 12, "min_samples_leaf": 1, "criterion": "gini"},
                "XGBoost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.8}}
TREE_SPACE = {"Random Forest": {"n_estimators": [100, 150, 200], "max_depth": [12, 16, 24, None],
                                "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt"],
                                "max_samples": [0.3, 0.5]},     # bootstrap fraction: cheaper trees
              "Decision Tree": {"max_depth": [8, 12, 16, 24, None], "min_samples_leaf": [1, 5, 20],
                                "criterion": ["gini", "entropy"]},
              "XGBoost": {"n_estimators": [200, 400], "max_depth": [4, 6, 8, 10], "learning_rate": [0.05, 0.1, 0.2],
                          "subsample": [0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]}}

def configs(default, space, seed):
    rng = random.Random(seed)
    out = [dict(default)]
    while len(out) < N_TRIALS + 1:
        c = {k: rng.choice(v) for k, v in space.items()}
        if c not in out: out.append(c)
    return out

# ----------------------------------------------------------------------------
# 5. Training
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_deep(model, X):
    model.eval(); out = []
    for i in range(0, len(X), 8192):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out.append(torch.sigmoid(model(X[i:i + 8192]).float()))
    return torch.cat(out).cpu().numpy()

def train_deep(name, cfg, Xtr, ytr, Xva, yva, max_epochs, patience, weighted, log=True):
    """Identical loop for every deep model: warm-up + cosine LR, checkpoint and early
    stopping on validation MCC (ties -> lower validation loss), divergence guard."""
    set_seed(CUR_SEED)
    model = build(name, cfg, Xtr.shape[2], Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    spe = math.ceil(len(Xtr) / BATCH_SIZE); total = max_epochs * spe; warm = max(1, WARMUP_EPOCHS * spe)
    lr_mult = [1.0]
    def lam(t):
        if t < warm: f = (t + 1) / warm
        else: f = MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, total - warm))))
        return f * lr_mult[0]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    npos = float(ytr.sum()); nneg = float(len(ytr) - npos)
    pw = nneg / max(npos, 1) if weighted else 1.0
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=DEVICE))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    yva_np = yva.detach().cpu().numpy().astype(int)
    ema = None
    if name in EMA_MODELS:
        ema = WarmupEMA(model, EMA_DECAY)
    evm = lambda: ema.module if ema is not None else model
    hist = {"train_loss": [], "val_loss": [], "val_mcc": [], "lr": [], "epoch_time_s": []}
    best_mcc, best_vl, best_state, best_ep, wait, iters, restarts = -2.0, math.inf, None, 0, 0, 0, 0
    g = torch.Generator(device=DEVICE); g.manual_seed(CUR_SEED)
    sync(); t_start = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        sync(); t0 = time.perf_counter(); model.train(); tl, n = 0.0, 0
        perm = torch.randperm(len(Xtr), device=DEVICE, generator=g)
        for i in range(0, len(Xtr), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]; xb, yb = Xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                loss = lossf(model(xb).float(), yb)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            if ema is not None: ema.update_parameters(model)
            tl += loss.item() * len(idx); n += len(idx); iters += 1
        model.eval(); evm().eval(); vl, logits = 0.0, []
        with torch.no_grad():
            for i in range(0, len(Xva), 8192):
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    lo = evm()(Xva[i:i + 8192]).float()
                vl += lossf(lo, yva[i:i + 8192]).item() * len(lo); logits.append(lo)
        vl /= len(Xva); tl /= n
        lo = torch.cat(logits)
        ok = bool(torch.isfinite(lo).all()) and np.isfinite(vl) and np.isfinite(tl)
        vm = matthews_corrcoef(yva_np, (lo >= 0).int().cpu().numpy()) if ok else -1.0
        sync(); et = time.perf_counter() - t0
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_mcc"].append(vm)
        hist["lr"].append(opt.param_groups[0]["lr"]); hist["epoch_time_s"].append(et)
        if log and VERBOSE_EPOCHS:
            print(f"     {name:24s} ep {ep:02d} | train {tl:.4f} | val {vl:.4f} | val MCC {vm:.4f} | {et:5.1f}s", flush=True)
        collapsed = best_mcc > 0.5 and vm < 0.05          # predicts one class only
        if (not ok or collapsed) and best_state is not None and restarts < MAX_RESTARTS:
            restarts += 1; model.load_state_dict(best_state); lr_mult[0] *= 0.5
            if ema is not None: ema.module.load_state_dict(best_state)
            print(f"     {name}: diverged at epoch {ep}, restored best weights, lr halved", flush=True)
            wait = 0; continue
        if vm > best_mcc + 1e-6 or (abs(vm - best_mcc) <= 1e-6 and vl < best_vl):
            best_mcc, best_vl, best_ep, wait = vm, vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in evm().state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    sync(); train_time = time.perf_counter() - t_start
    if best_state is not None: model.load_state_dict(best_state)
    vm = np.array(hist["val_mcc"])
    conv = int(np.argmax(vm >= best_mcc - CONVERGE_TOL)) + 1
    info = {"n_params": sum(p.numel() for p in model.parameters()), "epochs_run": len(vm),
            "best_epoch": best_ep, "epochs_to_converge": conv,
            "time_to_converge_s": float(np.sum(hist["epoch_time_s"][:conv])),
            "train_time_s": train_time, "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
            "iterations": iters, "best_val_mcc": best_mcc, "best_val_loss": best_vl, "restarts": restarts}
    return model, info, hist

def make_tree(name, cfg, ytr, weighted):
    cw = "balanced" if weighted else None
    if name == "Random Forest":
        return RandomForestClassifier(**cfg, class_weight=cw, n_jobs=-1, random_state=CUR_SEED)
    if name == "Decision Tree":
        return DecisionTreeClassifier(**cfg, class_weight=cw, random_state=CUR_SEED)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1) if weighted else 1.0
        return XGBClassifier(**cfg, scale_pos_weight=spw, tree_method="hist",
                             device="cuda" if DEVICE.type == "cuda" else "cpu",
                             random_state=CUR_SEED, eval_metric="logloss")
    raise ValueError(name)

# ----------------------------------------------------------------------------
# 6. Metrics and statistics
# ----------------------------------------------------------------------------
def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return {"accuracy": accuracy_score(y, yh) * 100, "precision": precision_score(y, yh, zero_division=0) * 100,
            "recall": recall_score(y, yh, zero_division=0) * 100, "f1": f1_score(y, yh, zero_division=0) * 100,
            "fpr": fp / max(fp + tn, 1) * 100, "fnr": fn / max(fn + tp, 1) * 100,
            "mcc": matthews_corrcoef(y, yh) * 100,
            "roc_auc": roc_auc_score(y, p) * 100 if two else np.nan,
            "pr_auc": average_precision_score(y, p) * 100 if two else np.nan,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def score_for_tuning(y, p):
    return matthews_corrcoef(y, (p >= 0.5).astype(int))

def dedup_conflicts(X2, y):
    h = pd.util.hash_pandas_object(pd.DataFrame(X2), index=False).values
    d = pd.DataFrame({"h": h, "y": y})
    conflict = d.groupby("h")["y"].transform("nunique").values > 1
    dup = d.duplicated(subset=["h"], keep="first").values
    return ~conflict & ~dup, int(conflict.sum()), int(dup.sum())

# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def safe(s): return s.replace(" ", "_")

def prepare(E, flows, mode, W):
    """Fit encoder / scaler / feature selection on training rows; build model inputs."""
    enc = FlowEncoder(mode).fit(flows.iloc[E["fit_rows"]])
    F = enc.transform(flows); names = enc.names
    Fq = None
    if any(m in QUANTILE_MODELS for m in E.get("todo", [])):
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                                 random_state=SEED).fit(F[E["fit_rows"]])          # training rows only
        Fq = np.clip(qt.transform(F), -5, 5).astype(np.float32)
    sc = StandardScaler().fit(F[E["fit_rows"]])
    F = np.clip(sc.transform(F), -10, 10).astype(np.float32)
    if Fq is not None:
        E2 = dict(E); E2["todo"] = []
        Fsave = F; F = Fq
        Xq, _ = _build(E2, flows, mode, W, F, names)
        F = Fsave
    else:
        Xq = None
    X, names = _build(E, flows, mode, W, F, names)
    if Xq is not None:
        for k in ("train", "val", "test"): X["q_" + k] = Xq[k]
    return X, names

def _build(E, flows, mode, W, F, names):
    y = flows["y"].values
    if FEATURE_SELECT_K:
        dt = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=SEED)
        dt.fit(F[E["train"]], y[E["train"]])
        keep = np.sort(np.argsort(-dt.feature_importances_)[:FEATURE_SELECT_K])
        F = F[:, keep]; names = [names[k] for k in keep]
    if E.get("ctx") == "noctx" and mode == "host_seq":
        keep = [k for k, n in enumerate(names) if n not in CONTEXT_COLS]
        F = F[:, keep]; names = [names[k] for k in keep]
        Fp = np.vstack([F, np.zeros((1, F.shape[1]), np.float32)])
        def X_of(idx):                                                         # (N, 1, D+1)
            x = F[W[idx][:, -1]][:, None, :]
            return np.concatenate([x, np.zeros(x.shape[:2] + (1,), np.float32)], 2)
        return {k: X_of(E[k]) for k in ("train", "val", "test")}, names
    if mode == "host_seq":
        Fp = np.vstack([F, np.zeros((1, F.shape[1]), np.float32)])
        def X_of(idx):
            w = W[idx]; pad = (w < 0)
            x = Fp[np.where(pad, len(F), w)]
            return np.concatenate([x, pad[..., None].astype(np.float32)], 2)   # (N, L, D+1)
    else:
        def X_of(idx):
            return F[idx][:, :, None]                                          # (N, D, 1)
    return {k: X_of(E[k]) for k in ("train", "val", "test")}, names

def main():
    global CUR_SEED, HAS_PAD
    os.makedirs(os.path.join(OUT_DIR, "per_run"), exist_ok=True)
    for d in ([RESUME_FROM] if isinstance(RESUME_FROM, str) and RESUME_FROM else RESUME_FROM or []):
        if not os.path.isdir(d): print(f"RESUME_FROM folder not found: {d}"); continue
        if os.path.isdir(os.path.join(d, "per_run")):
            shutil.copytree(os.path.join(d, "per_run"), os.path.join(OUT_DIR, "per_run"), dirs_exist_ok=True)
        for fn in ("results.csv", "tuning.csv"):
            if not os.path.exists(os.path.join(d, fn)): continue
            new = pd.read_csv(os.path.join(d, fn)); cur = os.path.join(OUT_DIR, fn)
            if os.path.exists(cur): new = pd.concat([pd.read_csv(cur), new], ignore_index=True)
            keys = ["exp", "model"] + (["trial"] if fn == "tuning.csv" else [])
            new.drop_duplicates(keys, keep="first").to_csv(cur, index=False)
        print(f"Merged earlier results from {d}")
    res_path, tune_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "tuning.csv")
    set_seed(SEED)
    flows, mode = load_flows()
    report(f"INPUT MODE: {mode} | labelled flows {len(flows):,} | targets {int(flows.target.sum()):,}")
    report(str(flows[flows.target].groupby(["scen", "fam"])["y"].value_counts().unstack(fill_value=0)))
    W = window_index(flows, SEQ_LEN) if mode == "host_seq" else None
    HAS_PAD = mode == "host_seq"
    y_all = flows["y"].values
    weighted = IMBALANCE == "weights"

    all_models = DEEP_MODELS + TREE_MODELS
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    trials = pd.read_csv(tune_path).to_dict("records") if os.path.exists(tune_path) else []
    if FORCE_RERUN:
        rows = [r for r in rows if r["model"] not in FORCE_RERUN]
        trials = [t for t in trials if t["model"] not in FORCE_RERUN]
    rows = [r for r in rows if os.path.exists(os.path.join(OUT_DIR, "per_run", f"{r['exp']}_{safe(r['model'])}.npz"))]
    done = {(r["exp"], r["model"]) for r in rows}
    t_all = time.perf_counter()
    EXPS = experiments(flows)

    for E in EXPS:
        todo = [m for m in all_models if (E["exp"], m) not in done and m in E.get("models", all_models)
                and (not RUN_ONLY or m in RUN_ONLY)]
        if not todo: print(f"{E['exp']}: done, skipping"); continue
        CUR_SEED = E.get("seed", SEED)
        print("=" * 76)
        t_prep = time.perf_counter()
        E["todo"] = todo
        X, names = prepare(E, flows, mode, W)
        ytr, yva, yte = y_all[E["train"]], y_all[E["val"]], y_all[E["test"]]
        Xtr, Xva, Xte = X["train"], X["val"], X["test"]
        report(f"{E['exp']} ({E['note']})")
        report(f"   input {Xtr.shape[1:]} | features/flow {len(names)} | train {len(ytr):,} "
               f"{np.bincount(ytr, minlength=2).tolist()} | val {len(yva):,} {np.bincount(yva, minlength=2).tolist()} "
               f"| test {len(yte):,} {np.bincount(yte, minlength=2).tolist()}")
        if DEDUP_TRAIN:
            keep, nc, nd = dedup_conflicts(Xtr.reshape(len(Xtr), -1), ytr)
            Xtr, ytr = Xtr[keep], ytr[keep]
            if "q_train" in X: X["q_train"] = X["q_train"][keep]
            report(f"   training rows: conflicting {nc:,} | duplicates {nd:,} removed -> {len(ytr):,} "
                   f"{np.bincount(ytr, minlength=2).tolist()} (validation/test untouched)")
        if IMBALANCE == "smote" and "q_train" in X:
            raise RuntimeError("SMOTE is not supported together with the v4 quantile input")
        if IMBALANCE == "smote":
            from imblearn.over_sampling import SMOTE
            shp = Xtr.shape[1:]
            Xs, ytr = SMOTE(random_state=SEED).fit_resample(Xtr.reshape(len(Xtr), -1), ytr)
            Xtr = Xs.reshape((-1,) + shp).astype(np.float32)
            report(f"   SMOTE on training rows only -> {len(ytr):,} {np.bincount(ytr).tolist()}")
        prep_time = time.perf_counter() - t_prep
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(ytr), size=min(TUNE_ROWS, len(ytr)), replace=False)
        sub_t = sub[:min(TREE_TUNE_ROWS, len(sub))]                 # tree tuning subsample
        flat = lambda a: a.reshape(len(a), -1)

        for name in todo:
            if name in QUANTILE_MODELS and "q_train" in X:
                Xtr_m, Xva_m, Xte_m = X["q_train"], X["q_val"], X["q_test"]
            else:
                Xtr_m, Xva_m, Xte_m = Xtr, Xva, Xte
            t_tune = time.perf_counter()
            is_deep = name in DEEP_MODELS
            cands = (configs(DEEP_DEFAULT, DEEP_SPACE, SEED) if is_deep
                     else configs(TREE_DEFAULT[name], TREE_SPACE[name], SEED))
            # tuning happens once per (experiment, context) on the first seed; other seeds reuse it
            tune_exp = E["exp"] if E["seed"] == SEEDS[0] else (E["base"] if E["ctx"] == "seq" else E["exp"])
            prev = [t for t in trials if t["exp"] == tune_exp and t["model"] == name]
            if len(prev) >= len(cands):
                best_cfg = json.loads(max(prev, key=lambda t: t["val_mcc"])["config"])
            else:
                scores = []
                if is_deep:
                    Xs = torch.from_numpy(Xtr_m[sub]).to(DEVICE)
                    ys = torch.from_numpy(ytr[sub].astype(np.float32)).to(DEVICE)
                    Xv = torch.from_numpy(Xva_m).to(DEVICE)
                    yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                for k, cfg in enumerate(cands):
                    if is_deep:
                        m, _, _ = train_deep(name, cfg, Xs, ys, Xv, yv, TUNE_EPOCHS, 3, weighted, log=False)
                        s_ = score_for_tuning(yva, predict_deep(m, Xv)); del m
                    else:
                        m = make_tree(name, cfg, ytr[sub_t], weighted).fit(flat(Xtr_m[sub_t]), ytr[sub_t])
                        s_ = score_for_tuning(yva, m.predict_proba(flat(Xva_m))[:, 1]); del m
                    scores.append(s_)
                    trials.append({"exp": tune_exp, "model": name, "trial": k,
                                   "config": json.dumps(cfg), "val_mcc": s_})
                    pd.DataFrame(trials).to_csv(tune_path, index=False)
                best_cfg = cands[int(np.argmax(scores))]
                if is_deep: del Xs, ys, Xv, yv
            tune_time = time.perf_counter() - t_tune

            hist = None
            if is_deep:
                Xt = torch.from_numpy(Xtr_m).to(DEVICE); yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
                Xv = torch.from_numpy(Xva_m).to(DEVICE); yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                model, info, hist = train_deep(name, best_cfg, Xt, yt, Xv, yv, MAX_EPOCHS, PATIENCE, weighted)
                del Xt, yt
                pv = predict_deep(model, Xv); del Xv, yv
                Xe = torch.from_numpy(Xte_m).to(DEVICE)
                predict_deep(model, Xe[:2048])
                sync(); t0 = time.perf_counter(); p = predict_deep(model, Xe); sync()
                infer = time.perf_counter() - t0
                del model, Xe
                if DEVICE.type == "cuda": torch.cuda.empty_cache()
            else:
                model = make_tree(name, best_cfg, ytr, weighted)
                t0 = time.perf_counter(); model.fit(flat(Xtr_m), ytr); tt = time.perf_counter() - t0
                info = {"train_time_s": tt, "iterations": None}
                if name == "Decision Tree": info["tree_depth"] = model.get_depth()
                pv = model.predict_proba(flat(Xva_m))[:, 1]
                t0 = time.perf_counter(); p = model.predict_proba(flat(Xte_m))[:, 1]; infer = time.perf_counter() - t0
                del model
            thr = val_threshold(yva, pv)
            info["infer_ms_per_1k_flows"] = infer / len(yte) * 1e6
            info["tuning_time_s"] = tune_time
            info["prep_time_s"] = prep_time
            r = {"exp": E["exp"], "base": E["base"], "design": E["design"], "seed": CUR_SEED, "ctx": E["ctx"],
                 "mode": mode, "model": name, **metrics(yte, p),
                 **{f"vt_{k}": v for k, v in metrics(yte, p, thr).items() if k not in ("roc_auc", "pr_auc")},
                 "val_threshold": thr, "val_mcc_05": matthews_corrcoef(yva, (pv >= 0.5).astype(int)) * 100,
                 "val_mcc_vt": matthews_corrcoef(yva, (pv >= thr).astype(int)) * 100,
                 "val_pr_auc": average_precision_score(yva, pv) * 100,
                 **info, "config": json.dumps(best_cfg)}
            np.savez_compressed(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}.npz"),
                                idx=E["test"], p=p, y=yte, scen=flows["scen"].values[E["test"]],
                                pv=pv, yv=yva, thr=thr)
            if hist is not None:
                with open(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}_history.json"), "w") as f:
                    json.dump(hist, f)
            rows.append(r); pd.DataFrame(rows).to_csv(res_path, index=False)
            extra = (f" | epochs {r['epochs_run']} (best {r['best_epoch']}, conv {r['epochs_to_converge']})"
                     f" | {r['mean_epoch_time_s']:.1f}s/ep" if is_deep else "")
            print(f"   >> {name:24s} MCC {r['mcc']:6.2f} | MCC@val-thr {r['vt_mcc']:6.2f} (thr {thr:.3f}) | "
                  f"PR-AUC {r['pr_auc']:6.2f} | val MCC {r['val_mcc_vt']:6.2f} | train {r['train_time_s']:7.1f}s"
                  f"{extra} | saved", flush=True)
        del X, Xtr, Xva, Xte

    summarise(rows, all_models)
    with open(os.path.join(OUT_DIR, "data_report.txt"), "a") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"\nWall time this session: {time.perf_counter() - t_all:.1f}s | results in {OUT_DIR}")

def val_threshold(yv, pv):
    """Threshold that maximises MCC on the VALIDATION set (never the test set)."""
    grid = np.unique(np.r_[np.linspace(0.01, 0.99, 99), np.quantile(pv, np.linspace(0.005, 0.995, 199))])
    best_t, best_m = 0.5, -2
    for t in grid:
        m = matthews_corrcoef(yv, (pv >= t).astype(int))
        if m > best_m + 1e-9: best_t, best_m = float(t), m
    return best_t

def summarise(rows, all_models):
    df = pd.DataFrame(rows)
    if df.empty: return
    for c in ("ctx", "base"):
        if c not in df: df[c] = None
    df["ctx"] = df["ctx"].fillna("seq"); df["base"] = df["base"].fillna(df["exp"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    keys = ["mcc", "vt_mcc", "f1", "vt_f1", "recall", "vt_recall", "fpr", "vt_fpr", "precision", "accuracy",
            "roc_auc", "pr_auc", "train_time_s", "mean_epoch_time_s", "epochs_run", "best_epoch",
            "epochs_to_converge", "time_to_converge_s", "iterations", "tuning_time_s",
            "infer_ms_per_1k_flows", "n_params"]
    seq = df[df["ctx"] == "seq"]
    for des in ["A", "B"]:
        d = seq[seq["design"] == des]
        if d.empty: continue
        # average over seeds within each experiment, then mean/std over experiments (A) or seeds (B)
        if des == "A":
            per = d.groupby(["base", "model"])[[k for k in keys if k in d]].mean().reset_index()
            s = per.groupby("model", sort=False)[[k for k in keys if k in per]].agg(["mean", "std"])
        else:
            s = d.groupby("model", sort=False)[[k for k in keys if k in d]].agg(["mean", "std"])
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s.to_csv(os.path.join(OUT_DIR, f"summary_{des}.csv"))
        print("=" * 76)
        print(f"DESIGN {des} summary ({'mean over the families of the seed-averaged score' if des == 'A' else 'mean / std over seeds'})")
        show = ["mcc_mean", "vt_mcc_mean", "vt_f1_mean", "vt_recall_mean", "vt_fpr_mean", "pr_auc_mean",
                "roc_auc_mean", "train_time_s_mean", "mean_epoch_time_s_mean", "epochs_to_converge_mean"]
        if des == "B": show += ["mcc_std", "vt_mcc_std"]
        print(s[[c for c in show if c in s]].round(3))
        if des == "A":
            print("\nMCC at validation threshold, per family (seed-averaged):")
            print(per.pivot_table(index="base", columns="model", values="vt_mcc").round(2))

    # validation ranking: choose the proposed model from THIS table
    vr = seq.groupby("model")[["val_mcc_vt", "val_mcc_05", "val_pr_auc"]].mean().sort_values("val_mcc_vt", ascending=False)
    vr.to_csv(os.path.join(OUT_DIR, "val_ranking.csv"))
    print("\nRanking by VALIDATION MCC (pick the proposed model from this, not from test):"); print(vr.round(2))

    # no-host-context ablation
    nc = df[df["ctx"] == "noctx"]
    if not nc.empty:
        s0 = seq[seq["seed"] == SEEDS[0]]
        comp = []
        for (b, m), g in nc.groupby(["base", "model"]):
            w = s0[(s0["base"] == b) & (s0["model"] == m)]
            if w.empty: continue
            comp.append({"exp": b, "model": m, "mcc_seq": w["vt_mcc"].iloc[0], "mcc_noctx": g["vt_mcc"].iloc[0],
                         "pr_auc_seq": w["pr_auc"].iloc[0], "pr_auc_noctx": g["pr_auc"].iloc[0]})
        comp = pd.DataFrame(comp)
        if not comp.empty:
            comp["gain_mcc"] = comp["mcc_seq"] - comp["mcc_noctx"]
            comp.to_csv(os.path.join(OUT_DIR, "context_ablation.csv"), index=False)
            print("\nHost-context ablation (MCC at validation threshold, first seed):")
            print(comp.pivot_table(index="exp", columns="model", values="gain_mcc").round(2))
            print("mean gain per model:"); print(comp.groupby("model")["gain_mcc"].mean().round(2))
            ca = comp[comp["exp"].str.startswith("A_")].pivot_table(index="exp", columns="model", values="gain_mcc")
            tests = []
            for m in ca:
                g = ca[m].dropna()
                if len(g) >= 5 and np.any(g != 0):
                    w = wilcoxon(g); tests.append({"model": m, "mean_gain_mcc": g.mean(), "p_value": w.pvalue})
            if tests: print(pd.DataFrame(tests).round(4))

    # per test scenario + McNemar (design B, first seed, validation threshold)
    pf = lambda e, m: os.path.join(OUT_DIR, "per_run", f"{e}_{safe(m)}.npz")
    if RUN_B and os.path.exists(pf("B_temporal", PROPOSED)):
        per, mcn = [], []
        zp = np.load(pf("B_temporal", PROPOSED))
        for m in list(dict.fromkeys(list(all_models) + list(df["model"]))):
            if not os.path.exists(pf("B_temporal", m)): continue
            z = np.load(pf("B_temporal", m)); t = float(z["thr"])
            for sc in np.unique(z["scen"]):
                k = z["scen"] == sc
                per.append({"model": m, "family_code": int(sc), "family": SCEN[int(sc)][0],
                            **{f"vt_{a}": b for a, b in metrics(z["y"][k], z["p"][k], t).items()}})
            if m != PROPOSED:
                a = (zp["p"] >= float(zp["thr"])) == zp["y"]; b = (z["p"] >= t) == z["y"]
                n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
                pv_ = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                mcn.append({"comparison": f"{PROPOSED} vs {m}", "proposed_right_other_wrong": n01,
                            "proposed_wrong_other_right": n10, "p_value_exact": pv_})
        pd.DataFrame(per).to_csv(os.path.join(OUT_DIR, "per_scenario_B.csv"), index=False)
        pd.DataFrame(mcn).to_csv(os.path.join(OUT_DIR, "mcnemar_B.csv"), index=False)
        print("\nDesign B (first seed): detection rate (recall %, threshold 0.5) per attack family, FPR on benign:")
        pr = []
        for m in all_models:
            if not os.path.exists(pf("B_temporal", m)): continue
            z = np.load(pf("B_temporal", m)); row = {"model": m}
            for sc in np.unique(z["scen"]):
                k = z["scen"] == sc; yh = z["p"][k] >= 0.5
                row[SCEN[int(sc)][0] + (" FPR" if sc == 0 else " recall")] = yh.mean() * 100
            pr.append(row)
        pr = pd.DataFrame(pr); pr.to_csv(os.path.join(OUT_DIR, "per_family_B.csv"), index=False)
        print(pr.round(2).to_string(index=False))

    # Friedman + Wilcoxon on seed-averaged MCC over the 7 families
    A = seq[seq["design"] == "A"]
    st = []
    for metric in ["vt_mcc", "mcc", "pr_auc"]:
        T = A.groupby(["base", "model"])[metric].mean().unstack()
        if len(T) != len(FAMILIES) or PROPOSED not in T or T.shape[1] < 3: continue
        T = T.dropna(axis=1)
        fr = friedmanchisquare(*[T[c] for c in T])
        st.append({"metric": metric, "test": "Friedman (all models)", "statistic": fr.statistic, "p_value": fr.pvalue})
        rk = T.rank(axis=1, ascending=False).mean().sort_values()
        print(f"\nMean rank on {metric} over {len(FAMILIES)} families (1 = best):"); print(rk.round(2))
        for c in T:
            if c == PROPOSED: continue
            diff = T[PROPOSED] - T[c]
            w = wilcoxon(T[PROPOSED], T[c]) if np.any(diff != 0) else None
            st.append({"metric": metric, "test": f"Wilcoxon: {PROPOSED} vs {c}",
                       "statistic": w.statistic if w else np.nan, "p_value": w.pvalue if w else 1.0,
                       "mean_diff": diff.mean(), "mean_rank_other": rk[c],
                       "mean_rank_proposed": rk[PROPOSED]})
    if st:
        st = pd.DataFrame(st); st.to_csv(os.path.join(OUT_DIR, "stats_A.csv"), index=False)
        print(st[["metric", "test", "p_value", "mean_diff"]].round(4).to_string())

if __name__ == "__main__":
    main()
