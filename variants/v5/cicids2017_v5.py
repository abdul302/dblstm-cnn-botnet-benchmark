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


import os, re, io, glob, json, time, math, random, shutil, warnings, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix)
from scipy.stats import friedmanchisquare, wilcoxon, binomtest

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# SHARED SETTINGS (same in every dataset script; change only if you change all three)
# ----------------------------------------------------------------------------
RUN_GROUPS = ["main"]          # "main" = proposed + all baselines | "ablation" = 5 ablations of the
                               # proposed model | "context" = no-host-context ablation. Run "main" first,
                               # then e.g. ["ablation", "context"] with RESUME_FROM = the main output.
RUN_PART = "all"               # "all" | "deep" (GPU session) | "trees" (CPU session: no GPU quota used)
RUN_ONLY = []                  # e.g. ["DBLSTM-CNN-v5"] to run a subset; [] = everything in RUN_GROUPS
USE_XGBOOST = True             # reviewers expect a boosted-tree baseline; keep it for a fair paper
RESUME_FROM = []               # earlier output folders to merge, e.g. ["/kaggle/input/<notebook-output>/<dataset>_v5"]
FORCE_RERUN = []               # model names to delete and run again
SMOKE_TEST = False             # True = tiny synthetic data, checks the code end to end in minutes

PROPOSED = "DBLSTM-CNN-v5"
CONTEXT_MODELS = [PROPOSED, "BiLSTM", "XGBoost"]
SEED = 42
SEEDS = [42, 43, 44]           # first seed tunes; the others reuse its configs (only the training seed changes)
SEQ_LEN = 10                   # flows per host window
IMBALANCE = "weights"          # class-weighted loss for every model (no SMOTE)
DEDUP_TRAIN = True             # drop duplicate / conflicting TRAINING rows only
N_TRIALS = 6                   # random-search trials (+ the default config) - SAME for every model
TUNE_ROWS = 150_000
TREE_TUNE_ROWS = 60_000
TUNE_EPOCHS = 8
BATCH_SIZE = 1024
MAX_EPOCHS = 40
PATIENCE = 8                   # epochs without validation PR-AUC improvement
WARMUP_EPOCHS = 2              # linear warm-up, then cosine decay
MIN_LR_FRAC = 0.05
GRAD_CLIP = 1.0
CONVERGE_TOL = 0.002
MAX_RESTARTS = 2               # only for real divergence (NaN / inf)
USE_AMP = True
VERBOSE_EPOCHS = False
BOOTSTRAP = 500                # paired bootstrap resamples for design-B confidence intervals


SCEN = {0: ("Benign",), 1: ("DoS",), 2: ("DDoS",), 3: ("PortScan",), 4: ("BruteForce",), 5: ("WebAttack",), 6: ("Bot",)}
FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
CODE = {v[0]: k for k, v in SCEN.items()}
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]
DESIGN_NAMES = {"A": "unseen attack family", "B": "temporal split, all families seen"}
def GROUP_NAME(code): return SCEN[code][0]

def base_experiments(flows):
    fam, tgt = flows["fam"].values, flows["target"].values
    ben = fam == "Benign"
    pb = flows.groupby("day")["pos"].rank(method="first", pct=True).values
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
    return base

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

# =============================================================================
#  >>>>>>>>>>>>>>>>>>>>>  SHARED v5 ENGINE (identical in every dataset script)
# =============================================================================
MAIN_DEEP = [PROPOSED, "DBLSTM-CNN-v1", "MLP", "LSTM", "BiLSTM", "CNN", "CNN-LSTM", "CNN-BiLSTM", "Transformer"]
ABLATION_DEEP = ["v5-no-numemb", "v5-no-attention", "v5-no-quantile", "v5-BiLSTM-only", "v5-CNN-only"]
TREES = ["Random Forest", "Decision Tree"] + (["XGBoost"] if USE_XGBOOST else [])
NO_QUANTILE = ["v5-no-quantile"]                  # every other deep model gets the same quantile input

DEEP_MODELS = (MAIN_DEEP if "main" in RUN_GROUPS else []) + (ABLATION_DEEP if "ablation" in RUN_GROUPS else [])
TREE_MODELS = TREES if "main" in RUN_GROUPS else []
CONTEXT_MODELS = CONTEXT_MODELS if "context" in RUN_GROUPS else []
if RUN_PART == "deep": TREE_MODELS = []; CONTEXT_MODELS = [m for m in CONTEXT_MODELS if m not in TREES]
if RUN_PART == "trees": DEEP_MODELS = []; CONTEXT_MODELS = [m for m in CONTEXT_MODELS if m in TREES]
ALL_DEEP = MAIN_DEEP + ABLATION_DEEP
if SMOKE_TEST:                                    # tiny settings: checks the code only, numbers mean nothing
    N_TRIALS, TUNE_EPOCHS, MAX_EPOCHS, PATIENCE, BOOTSTRAP, SEEDS = 1, 1, 2, 1, 20, SEEDS[:2]
    OUT_DIR = OUT_DIR + "_smoke"
CUR_SEED = SEED
HAS_PAD = True          # host_seq input: last channel = padding flag (set in main)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = USE_AMP and DEVICE.type == "cuda"
print(f"Device: {DEVICE} | AMP: {AMP} | groups {RUN_GROUPS} | part {RUN_PART}", flush=True)
if DEVICE.type != "cuda" and DEEP_MODELS and not SMOKE_TEST:
    print("WARNING: no GPU. Turn on the GPU accelerator (or set RUN_PART='trees' for a CPU session).")

def sync():
    if DEVICE.type == "cuda": torch.cuda.synchronize()

REPORT = []
def report(msg):
    print(msg, flush=True); REPORT.append(str(msg))

def window_index(flows, L):
    """(N, L) indices of the last L flows of the same host (last column = the flow
    itself); -1 = padding. Rows are sorted by group, host, time; host_pos = rank."""
    i = np.arange(len(flows)); k = flows["host_pos"].values
    W = np.full((len(flows), L), -1, dtype=np.int64)
    for j in range(L):
        off = L - 1 - j
        W[:, j] = np.where(k >= off, i - off, -1)
    return W

def expand_experiments(base, flows):
    out = []
    for k, sd in enumerate(SEEDS):                 # all first-seed runs first (they tune)
        for E in base:
            out.append({**E, "base": E["exp"], "exp": E["exp"] if k == 0 else f"{E['exp']}_s{sd}",
                        "seed": sd, "ctx": "seq", "note": E["note"] + f" | seed {sd}"})
    if CONTEXT_MODELS and "host_pos" in flows.columns:
        for E in base:
            out.append({**E, "base": E["exp"], "exp": E["exp"] + "_noctx", "seed": SEEDS[0], "ctx": "noctx",
                        "models": CONTEXT_MODELS, "note": E["note"] + " | NO host context (target flow only)"})
    for E in out[:len(base)]:
        for k in ("train", "val", "test"):
            if len(np.unique(flows["y"].values[E[k]])) < 2:
                print(f"WARNING: {E['exp']} {k} set has only one class")
    return out

# ----------------------------------------------------------------------------
# Models. Input (B, T, C): host_seq T = SEQ_LEN flows, C = features (+ pad flag);
# flow mode T = features, C = 1. LSTMs always run in float32 (fp16 LSTMs were a
# source of the v4 divergences); this applies to EVERY model that has an LSTM.
# ----------------------------------------------------------------------------
class LSTM32(nn.Module):
    def __init__(self, c_in, hidden, bi):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, batch_first=True, bidirectional=bi)
    def forward(self, x):
        with torch.autocast(device_type=DEVICE.type, enabled=False):
            return self.rnn(x.float())

def pad_mask(x):
    return (x[..., -1] > 0.5) if HAS_PAD else None

class AttnPool(nn.Module):
    """Additive attention pooling over time steps; padded steps get zero weight."""
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
    def forward(self, h, mask):
        a = self.score(h).squeeze(-1).float()
        if mask is not None: a = a.masked_fill(mask, -1e4)
        w = torch.softmax(a, 1).to(h.dtype)
        return (w.unsqueeze(-1) * h).sum(1)

def mean_last(h, mask):
    m = torch.ones(h.shape[:2], device=h.device, dtype=h.dtype) if mask is None else (~mask).to(h.dtype)
    mean = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
    return torch.cat([h[:, -1], mean], 1)

class MultiScaleConv(nn.Module):
    def __init__(self, d, filters):
        super().__init__()
        k = max(filters // 3, 8)
        self.convs = nn.ModuleList([nn.Conv1d(d, k, w, padding=w // 2) for w in (1, 3, 5)])
        self.proj = nn.Conv1d(3 * k, filters, 1); self.res = nn.Conv1d(d, filters, 1)
        self.conv2 = nn.Conv1d(filters, filters, 3, padding=1)
        self.n1, self.n2, self.act = nn.LayerNorm(filters), nn.LayerNorm(filters), nn.GELU()
    def forward(self, e):                           # (B, T, d) -> (B, T, filters)
        x = e.transpose(1, 2)
        h = self.proj(torch.cat([c(x) for c in self.convs], 1)) + self.res(x)
        h = self.act(self.n1(h.transpose(1, 2)))
        return self.act(self.n2(h + self.conv2(h.transpose(1, 2)).transpose(1, 2)))

class PeriodicEmbed(nn.Module):
    """Per-feature periodic embedding (Gorishniy et al., NeurIPS 2022)."""
    def __init__(self, c_in, d, k=8, sigma=0.5):
        super().__init__()
        self.c = nn.Parameter(torch.randn(c_in, k) * sigma)
        self.out = nn.Sequential(nn.Linear(c_in * 2 * k, d), nn.LayerNorm(d), nn.GELU())
    def forward(self, x):
        with torch.autocast(device_type=DEVICE.type, enabled=False):
            v = 2 * math.pi * x.float().unsqueeze(-1) * self.c
            e = torch.cat([torch.sin(v), torch.cos(v)], -1).flatten(-2)
        return self.out(e)

class DBLSTMCNNv5(nn.Module):
    """PROPOSED: parallel BiLSTM || multi-scale CNN over the host flow sequence.
    periodic numerical embedding -> (BiLSTM + attention pool) || (multi-scale CNN +
    attention pool) -> concatenation fusion -> + target-flow skip -> MLP head."""
    def __init__(self, c_in, T, cfg, use_rnn=True, use_cnn=True, attn=True, numemb=True, skip=True):
        super().__init__()
        d, fu, dr = 64, 128, cfg["dropout"]
        self.use_rnn, self.use_cnn, self.attn, self.skip = use_rnn, use_cnn, attn, skip
        self.embed = (nn.Sequential(PeriodicEmbed(c_in, d), nn.Dropout(dr / 2)) if numemb else
                      nn.Sequential(nn.Linear(c_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dr / 2)))
        mult = 1 if attn else 2
        if use_rnn:
            self.rnn = LSTM32(d, cfg["hidden"], True)
            self.pool_r = AttnPool(2 * cfg["hidden"]) if attn else None
            self.proj_r = nn.Sequential(nn.Linear(mult * 2 * cfg["hidden"], fu), nn.LayerNorm(fu), nn.GELU())
        if use_cnn:
            self.cnn = MultiScaleConv(d, cfg["filters"])
            self.pool_c = AttnPool(cfg["filters"]) if attn else None
            self.proj_c = nn.Sequential(nn.Linear(mult * cfg["filters"], fu), nn.LayerNorm(fu), nn.GELU())
        if use_rnn and use_cnn:
            self.fuse = nn.Sequential(nn.Linear(2 * fu, fu), nn.GELU())
        sk = d if skip else 0
        if skip:
            self.skip_in = nn.Sequential(nn.Linear(c_in if HAS_PAD else c_in * T, d), nn.LayerNorm(d), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(fu + sk), nn.Dropout(dr), nn.Linear(fu + sk, 128), nn.GELU(),
                                  nn.Dropout(dr), nn.Linear(128, 1))
    def pool(self, h, mask, p):
        return p(h, mask) if self.attn else mean_last(h, mask)
    def forward(self, x):
        mask = pad_mask(x); e = self.embed(x); outs = []
        if self.use_rnn:
            hr, _ = self.rnn(e); outs.append(self.proj_r(self.pool(hr.to(e.dtype), mask, self.pool_r)))
        if self.use_cnn:
            hc = self.cnn(e)
            if mask is not None: hc = hc.masked_fill(mask.unsqueeze(-1), 0)
            outs.append(self.proj_c(self.pool(hc, mask, self.pool_c)))
        z = self.fuse(torch.cat(outs, 1)) if len(outs) == 2 else outs[0]
        if self.skip:
            z = torch.cat([z, self.skip_in(x[:, -1] if HAS_PAD else x.flatten(1))], 1)
        return self.head(z).squeeze(1)

# ---------------- baselines (standard designs from the botnet-detection literature)
class ConvBranch(nn.Module):
    def __init__(self, c_in, filters, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU())
        self.out_dim = 2 * filters
    def forward(self, x):
        h = self.net(x.transpose(1, 2)); return torch.cat([h.amax(-1), h.mean(-1)], 1)

class RNNBranch(nn.Module):
    def __init__(self, c_in, hidden, bi):
        super().__init__()
        self.rnn = LSTM32(c_in, hidden, bi); self.bi, self.out_dim = bi, hidden * (2 if bi else 1)
    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]

class StdCNN(nn.Module):
    def __init__(self, c_in, filters, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.MaxPool1d(2, ceil_mode=True),
                                 nn.Conv1d(filters, 2 * filters, k, padding=k // 2), nn.BatchNorm1d(2 * filters),
                                 nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.out_dim = 2 * filters
    def forward(self, x): return self.net(x.transpose(1, 2)).squeeze(-1)

class SerialCNNRNN(nn.Module):
    """Serial hybrid: conv layers, then an (Bi)LSTM reads the conv feature maps."""
    def __init__(self, c_in, filters, k, hidden, bi):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                  nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU())
        self.rnn = RNNBranch(filters, hidden, bi); self.out_dim = self.rnn.out_dim
    def forward(self, x):
        h = self.conv(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        return self.rnn(h)

class FlatMLP(nn.Module):
    def __init__(self, c_in, T, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(c_in * T, 4 * hidden), nn.BatchNorm1d(4 * hidden), nn.ReLU(),
                                 nn.Linear(4 * hidden, 2 * hidden), nn.ReLU())
        self.out_dim = 2 * hidden
    def forward(self, x): return self.net(x.flatten(1))

class TransformerBranch(nn.Module):
    def __init__(self, c_in, T, d=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(c_in, d); self.pos = nn.Parameter(torch.zeros(1, T, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_dim = 2 * d
    def forward(self, x):
        mask = pad_mask(x)
        h = self.enc(self.inp(x) + self.pos[:, :x.shape[1]], src_key_padding_mask=mask)
        return mean_last(h, mask)

class Net(nn.Module):
    def __init__(self, branches, dropout):
        super().__init__()
        self.branches = nn.ModuleList(branches); d = sum(b.out_dim for b in branches)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    def forward(self, x): return self.head(torch.cat([b(x) for b in self.branches], 1)).squeeze(1)

def build(name, cfg, c_in, T):
    v5 = lambda **kw: DBLSTMCNNv5(c_in, T, cfg, **kw)
    if name in (PROPOSED, "v5-no-quantile"): return v5()
    if name == "v5-no-numemb":    return v5(numemb=False)
    if name == "v5-no-attention": return v5(attn=False)
    if name == "v5-BiLSTM-only":  return v5(use_cnn=False)
    if name == "v5-CNN-only":     return v5(use_rnn=False)
    k, h, f, dr = cfg["kernel"], cfg["hidden"], cfg["filters"], cfg["dropout"]
    if name == "DBLSTM-CNN-v1":   return Net([ConvBranch(c_in, f, k), RNNBranch(c_in, h, True)], dr)
    if name == "MLP":             return Net([FlatMLP(c_in, T, h)], dr)
    if name == "LSTM":            return Net([RNNBranch(c_in, h, False)], dr)
    if name == "BiLSTM":          return Net([RNNBranch(c_in, h, True)], dr)
    if name == "CNN":             return Net([StdCNN(c_in, f, k)], dr)
    if name == "CNN-LSTM":        return Net([SerialCNNRNN(c_in, f, k, h, False)], dr)
    if name == "CNN-BiLSTM":      return Net([SerialCNNRNN(c_in, f, k, h, True)], dr)
    if name == "Transformer":     return Net([TransformerBranch(c_in, T, dropout=min(dr, 0.2))], dr)
    raise ValueError(name)

# Same search space, same budget and same training recipe for EVERY deep model.
DEEP_DEFAULT = {"lr": 5e-4, "hidden": 64, "filters": 64, "kernel": 3, "dropout": 0.3, "wd": 1e-4, "aug_p": 0.1}
DEEP_SPACE = {"lr": [3e-4, 5e-4, 1e-3], "hidden": [32, 64, 96], "filters": [32, 64, 96], "kernel": [3, 5],
              "dropout": [0.2, 0.3, 0.4], "wd": [1e-5, 1e-4, 1e-3], "aug_p": [0.0, 0.1, 0.2]}
TREE_DEFAULT = {"Random Forest": {"n_estimators": 200, "max_depth": 24, "min_samples_leaf": 1, "max_features": "sqrt",
                                  "max_samples": 0.5},
                "Decision Tree": {"max_depth": 12, "min_samples_leaf": 1, "criterion": "gini"},
                "XGBoost": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.9,
                            "colsample_bytree": 0.8, "min_child_weight": 1}}
TREE_SPACE = {"Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [12, 16, 24, None],
                                "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.3], "max_samples": [0.3, 0.5]},
              "Decision Tree": {"max_depth": [8, 12, 16, 24, None], "min_samples_leaf": [1, 5, 20],
                                "criterion": ["gini", "entropy"]},
              "XGBoost": {"n_estimators": [200, 400, 800], "max_depth": [4, 6, 8, 10], "learning_rate": [0.03, 0.1, 0.2],
                          "subsample": [0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5]}}

def configs(default, space, seed):
    rng = random.Random(seed); out = [dict(default)]
    while len(out) < N_TRIALS + 1:
        c = {k: rng.choice(v) for k, v in space.items()}
        if c not in out: out.append(c)
    return out

# ----------------------------------------------------------------------------
# Training (identical loop for every deep model)
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model, X):
    model.eval(); out = []
    for i in range(0, len(X), 8192):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            out.append(model(X[i:i + 8192]).float())
    return torch.cat(out)

def predict_deep(model, X):
    return torch.sigmoid(predict_logits(model, X)).cpu().numpy()

def augment(xb, p):
    """Context-flow masking: each EARLIER flow of the host window is replaced by
    padding with probability p (target flow never touched). Same for all models."""
    if p <= 0 or not HAS_PAD or xb.shape[1] < 2: return xb
    m = torch.rand(xb.shape[0], xb.shape[1] - 1, device=xb.device) < p
    xb = xb.clone(); ctx = xb[:, :-1]
    ctx[m] = 0.0; ctx[..., -1][m] = 1.0
    return xb

def val_score(y, p):
    """Model-selection score (tuning + checkpoints): validation PR-AUC, threshold-free."""
    return average_precision_score(y, p) if len(np.unique(y)) == 2 else 0.0

def train_deep(name, cfg, Xtr, ytr, Xva, yva, max_epochs, patience, weighted):
    set_seed(CUR_SEED)
    model = build(name, cfg, Xtr.shape[2], Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    spe = math.ceil(len(Xtr) / BATCH_SIZE); total = max_epochs * spe; warm = max(1, WARMUP_EPOCHS * spe)
    lr_mult = [1.0]
    def lam(t):
        f = (t + 1) / warm if t < warm else MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, total - warm))))
        return f * lr_mult[0]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    npos = float(ytr.sum()); nneg = float(len(ytr) - npos)
    pw = nneg / max(npos, 1) if weighted else 1.0
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=DEVICE))
    try: scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError): scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    yva_np = yva.detach().cpu().numpy().astype(int)
    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": [], "epoch_time_s": []}
    best, best_vl, best_state, best_ep, wait, iters, restarts = -1.0, math.inf, None, 0, 0, 0, 0
    g = torch.Generator(device=DEVICE); g.manual_seed(CUR_SEED)
    sync(); t_start = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        sync(); t0 = time.perf_counter(); model.train(); tl, n = 0.0, 0
        perm = torch.randperm(len(Xtr), device=DEVICE, generator=g)
        for i in range(0, len(Xtr), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            if len(idx) < 2: continue
            xb, yb = augment(Xtr[idx], cfg.get("aug_p", 0.0)), ytr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
                loss = lossf(model(xb).float(), yb)
            if not torch.isfinite(loss): continue             # skip a bad batch, never step on NaN
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(idx); n += len(idx); iters += 1
        lo = predict_logits(model, Xva)
        ok = bool(torch.isfinite(lo).all()) and n > 0
        vl = float(lossf(lo, yva).item()) if ok else math.inf; tl /= max(n, 1)
        vs = val_score(yva_np, torch.sigmoid(lo).cpu().numpy()) if ok else -1.0
        sync(); et = time.perf_counter() - t0
        for k_, v_ in zip(hist, [tl, vl, vs, opt.param_groups[0]["lr"], et]): hist[k_].append(v_)
        if VERBOSE_EPOCHS:
            print(f"     {name:18s} ep {ep:02d} | train {tl:.4f} | val {vl:.4f} | val PR-AUC {vs:.4f} | {et:5.1f}s")
        if not ok and restarts < MAX_RESTARTS:               # true divergence only (NaN/inf)
            restarts += 1; lr_mult[0] *= 0.5
            if best_state is not None: model.load_state_dict(best_state)
            print(f"     {name}: non-finite output at epoch {ep}; restored best weights, lr halved", flush=True)
            wait = 0; continue
        if vs > best + 1e-5 or (abs(vs - best) <= 1e-5 and vl < best_vl):
            best, best_vl, best_ep, wait = vs, vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    sync(); train_time = time.perf_counter() - t_start
    if best_state is not None: model.load_state_dict(best_state)
    vsa = np.array(hist["val_pr_auc"])
    conv = int(np.argmax(vsa >= best - CONVERGE_TOL)) + 1
    info = {"n_params": sum(p.numel() for p in model.parameters()), "epochs_run": len(vsa), "best_epoch": best_ep,
            "epochs_to_converge": conv, "time_to_converge_s": float(np.sum(hist["epoch_time_s"][:conv])),
            "train_time_s": train_time, "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
            "iterations": iters, "restarts": restarts}
    return model, info, hist

def make_tree(name, cfg, ytr, weighted):
    cw = "balanced" if weighted else None
    if name == "Random Forest": return RandomForestClassifier(**cfg, class_weight=cw, n_jobs=-1, random_state=CUR_SEED)
    if name == "Decision Tree": return DecisionTreeClassifier(**cfg, class_weight=cw, random_state=CUR_SEED)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1) if weighted else 1.0
        return XGBClassifier(**cfg, scale_pos_weight=spw, tree_method="hist",
                             device="cuda" if DEVICE.type == "cuda" else "cpu", n_jobs=-1,
                             random_state=CUR_SEED, eval_metric="logloss")
    raise ValueError(name)

def tree_params(m):
    try:
        if hasattr(m, "get_booster"):
            return int(sum(len(t) for t in m.get_booster().get_dump()))     # leaves+splits, rough size
        if hasattr(m, "estimators_"): return int(sum(e.tree_.node_count for e in m.estimators_))
        return int(m.tree_.node_count)
    except Exception:
        return None

# ----------------------------------------------------------------------------
# Metrics: the SAME set for every dataset, design and model
# ----------------------------------------------------------------------------
METRICS = ["accuracy", "precision", "recall", "f1", "mcc", "fpr", "roc_auc", "pr_auc"]
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "mcc": "MCC",
          "fpr": "FPR", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "train_time_s": "Train time (s)",
          "infer_ms_per_1k_flows": "Inference (ms/1k flows)", "n_params": "Params / nodes"}

def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return {"accuracy": accuracy_score(y, yh) * 100, "precision": precision_score(y, yh, zero_division=0) * 100,
            "recall": recall_score(y, yh, zero_division=0) * 100, "f1": f1_score(y, yh, zero_division=0) * 100,
            "mcc": matthews_corrcoef(y, yh) * 100, "fpr": fp / max(fp + tn, 1) * 100,
            "fnr": fn / max(fn + tp, 1) * 100, "balanced_acc": balanced_accuracy_score(y, yh) * 100,
            "roc_auc": roc_auc_score(y, p) * 100 if two else np.nan,
            "pr_auc": average_precision_score(y, p) * 100 if two else np.nan,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def val_threshold(yv, pv):
    """Threshold that maximises MCC on the VALIDATION set (never the test set)."""
    grid = np.unique(np.r_[np.linspace(0.01, 0.99, 99), np.quantile(pv, np.linspace(0.005, 0.995, 199))])
    best_t, best_m = 0.5, -2
    for t in grid:
        m = matthews_corrcoef(yv, (pv >= t).astype(int))
        if m > best_m + 1e-9: best_t, best_m = float(t), m
    return best_t

def fpr_threshold(yv, pv, target=0.01):
    """Lowest threshold whose VALIDATION false-positive rate is <= target (operating point)."""
    neg = np.sort(pv[yv == 0])
    if len(neg) == 0: return 0.5
    return float(neg[min(len(neg) - 1, int(math.ceil((1 - target) * len(neg))))]) + 1e-12

def dedup_conflicts(X2, y):
    h = pd.util.hash_pandas_object(pd.DataFrame(X2), index=False).values
    d = pd.DataFrame({"h": h, "y": y})
    conflict = d.groupby("h")["y"].transform("nunique").values > 1
    dup = d.duplicated(subset=["h"], keep="first").values
    return ~conflict & ~dup, int(conflict.sum()), int(dup.sum())

def safe(s): return s.replace(" ", "_")

# ----------------------------------------------------------------------------
# Inputs: encoder / scalers fitted on TRAINING rows only
# ----------------------------------------------------------------------------
def prepare(E, flows, mode, W, need_q, need_std):
    enc = FlowEncoder(mode).fit(flows.iloc[E["fit_rows"]])
    F = enc.transform(flows); names = list(enc.names)
    keep = list(range(len(names)))
    if E.get("ctx") == "noctx": keep = [k for k, n in enumerate(names) if n not in CONTEXT_COLS]
    F = F[:, keep]; names = [names[k] for k in keep]
    fit = E["fit_rows"]; out = {}
    if need_std:
        sc = StandardScaler().fit(F[fit]); out["std"] = np.clip(sc.transform(F), -10, 10).astype(np.float32)
    if need_q:
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                                 random_state=SEED).fit(F[fit])
        out["q"] = np.clip(qt.transform(F), -5, 5).astype(np.float32)
    X = {}
    for kind, G in out.items():
        for part in ("train", "val", "test"):
            X[f"{kind}_{part}"] = build_input(G, E[part], E.get("ctx"), mode, W)
    return X, names

def build_input(G, idx, ctx, mode, W):
    if mode == "host_seq" and ctx == "noctx":                          # (N, 1, D+1)
        x = G[W[idx][:, -1]][:, None, :]
        return np.concatenate([x, np.zeros(x.shape[:2] + (1,), np.float32)], 2)
    if mode == "host_seq":                                             # (N, L, D+1)
        Gp = np.vstack([G, np.zeros((1, G.shape[1]), np.float32)])
        w = W[idx]; pad = w < 0
        return np.concatenate([Gp[np.where(pad, len(G), w)], pad[..., None].astype(np.float32)], 2)
    if mode == "decay":                                                # N-BaIoT: (N, 5 windows, 23 stats)
        return G[idx].reshape(len(idx), 5, -1)
    return G[idx][:, :, None]                                          # (N, D, 1)

# ----------------------------------------------------------------------------
# Diagnostics: label conflicts (identical flow features, different label)
# ----------------------------------------------------------------------------
def label_conflict_report(flows, mode, E):
    """For each attack group in the first design-B test set: % of attack flows whose
    per-flow features (no host context) are IDENTICAL to at least one benign flow.
    Such flows cannot be separated by ANY model; this explains e.g. low Bot recall."""
    enc = FlowEncoder(mode).fit(flows.iloc[E["fit_rows"]]); F = enc.transform(flows)
    keep = [k for k, n in enumerate(enc.names) if n not in CONTEXT_COLS]
    h = pd.util.hash_pandas_object(pd.DataFrame(np.round(F[:, keep], 5)), index=False).values
    y = flows["y"].values; ben = np.unique(h[y == 0])
    te = E["test"]; rows = []
    for s in np.unique(flows["scen"].values[te]):
        k = te[(flows["scen"].values[te] == s) & (y[te] == 1)]
        if len(k) == 0: continue
        rows.append({"group": GROUP_NAME(int(s)), "attack_test_flows": len(k),
                     "identical_to_a_benign_flow_%": 100 * np.isin(h[k], ben).mean()})
    if rows:
        d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT_DIR, "label_conflicts_B.csv"), index=False)
        report("\nLabel-conflict check (design B test, attack flows with features identical to a benign flow):")
        report(d.round(2).to_string(index=False))

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def merge_resume():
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

def main():
    global CUR_SEED, HAS_PAD
    os.makedirs(os.path.join(OUT_DIR, "per_run"), exist_ok=True)
    merge_resume()
    res_path, tune_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "tuning.csv")
    set_seed(SEED)
    flows, mode = load_flows()
    report(f"[{DATASET}] INPUT MODE: {mode} | labelled flows {len(flows):,} | targets {int(flows.target.sum()):,}")
    report(str(pd.crosstab([flows["scen"].values[flows.target.values], flows["fam"].astype(str).values[flows.target.values]],
                            flows["y"].values[flows.target.values], rownames=["scen", "fam"], colnames=["y"])))
    W = window_index(flows, SEQ_LEN) if mode == "host_seq" else None
    HAS_PAD = mode == "host_seq"
    y_all = flows["y"].values; weighted = IMBALANCE == "weights"
    all_models = DEEP_MODELS + TREE_MODELS
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    trials = pd.read_csv(tune_path).to_dict("records") if os.path.exists(tune_path) else []
    if FORCE_RERUN:
        rows = [r for r in rows if r["model"] not in FORCE_RERUN]
        trials = [t for t in trials if t["model"] not in FORCE_RERUN]
    rows = [r for r in rows if os.path.exists(os.path.join(OUT_DIR, "per_run", f"{r['exp']}_{safe(r['model'])}.npz"))]
    done = {(r["exp"], r["model"]) for r in rows}
    t_all = time.perf_counter()
    EXPS = expand_experiments(base_experiments(flows), flows)
    EB = [E for E in EXPS if E["design"] == "B" and E["ctx"] == "seq"]
    if EB:
        try: label_conflict_report(flows, mode, EB[0])
        except Exception as e: print("label-conflict check skipped:", e)

    for E in EXPS:
        pool = all_models if E["ctx"] == "seq" else CONTEXT_MODELS
        todo = [m for m in pool if (E["exp"], m) not in done and (not RUN_ONLY or m in RUN_ONLY)]
        if not todo: print(f"{E['exp']}: done, skipping"); continue
        CUR_SEED = E["seed"]
        print("=" * 76)
        t_prep = time.perf_counter()
        need_q = any(m in ALL_DEEP and m not in NO_QUANTILE for m in todo)
        need_std = any(m not in ALL_DEEP or m in NO_QUANTILE for m in todo)
        X, names = prepare(E, flows, mode, W, need_q, need_std)
        ytr, yva, yte = y_all[E["train"]], y_all[E["val"]], y_all[E["test"]]
        report(f"{E['exp']} ({E['note']})")
        k0 = next(iter(X)).split("_")[0]
        report(f"   input {X[k0 + '_train'].shape[1:]} | features/flow {len(names)} | train {len(ytr):,} "
               f"{np.bincount(ytr, minlength=2).tolist()} | val {len(yva):,} {np.bincount(yva, minlength=2).tolist()} "
               f"| test {len(yte):,} {np.bincount(yte, minlength=2).tolist()}")
        if DEDUP_TRAIN:
            keep, nc, nd = dedup_conflicts(X[k0 + "_train"].reshape(len(ytr), -1), ytr)
            for k in [k for k in X if k.endswith("_train")]: X[k] = X[k][keep]
            ytr = ytr[keep]
            report(f"   training rows: conflicting {nc:,} | duplicates {nd:,} removed -> {len(ytr):,} "
                   f"{np.bincount(ytr, minlength=2).tolist()} (validation/test untouched)")
        prep_time = time.perf_counter() - t_prep
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(ytr), size=min(TUNE_ROWS, len(ytr)), replace=False)
        sub_t = sub[:min(TREE_TUNE_ROWS, len(sub))]
        flat = lambda a: a.reshape(len(a), -1)

        for name in todo:
            is_deep = name in ALL_DEEP
            kind = "q" if (is_deep and name not in NO_QUANTILE) else "std"
            Xtr_m, Xva_m, Xte_m = X[f"{kind}_train"], X[f"{kind}_val"], X[f"{kind}_test"]
            t_tune = time.perf_counter()
            cands = configs(DEEP_DEFAULT, DEEP_SPACE, SEED) if is_deep else configs(TREE_DEFAULT[name], TREE_SPACE[name], SEED)
            # tuned once per (experiment, context) on the first seed; other seeds reuse the config
            tune_exp = E["exp"] if E["seed"] == SEEDS[0] else E["base"]
            prev = [t for t in trials if t["exp"] == tune_exp and t["model"] == name]
            if len(prev) >= len(cands):
                best_cfg = json.loads(max(prev, key=lambda t: t["val_score"])["config"])
            else:
                scores = []
                if is_deep:
                    Xs = torch.from_numpy(Xtr_m[sub]).to(DEVICE); ys = torch.from_numpy(ytr[sub].astype(np.float32)).to(DEVICE)
                    Xv = torch.from_numpy(Xva_m).to(DEVICE); yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                for k, cfg in enumerate(cands):
                    if is_deep:
                        m, _, _ = train_deep(name, cfg, Xs, ys, Xv, yv, TUNE_EPOCHS, 3, weighted)
                        s_ = val_score(yva, predict_deep(m, Xv)); del m
                    else:
                        m = make_tree(name, cfg, ytr[sub_t], weighted).fit(flat(Xtr_m[sub_t]), ytr[sub_t])
                        s_ = val_score(yva, m.predict_proba(flat(Xva_m))[:, 1]); del m
                    scores.append(s_)
                    trials.append({"exp": tune_exp, "model": name, "trial": k, "config": json.dumps(cfg), "val_score": s_})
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
                Xe = torch.from_numpy(Xte_m).to(DEVICE); predict_deep(model, Xe[:2048])
                sync(); t0 = time.perf_counter(); p = predict_deep(model, Xe); sync(); infer = time.perf_counter() - t0
                del model, Xe
                if DEVICE.type == "cuda": torch.cuda.empty_cache()
            else:
                model = make_tree(name, best_cfg, ytr, weighted)
                t0 = time.perf_counter(); model.fit(flat(Xtr_m), ytr); tt = time.perf_counter() - t0
                info = {"train_time_s": tt, "n_params": tree_params(model)}
                pv = model.predict_proba(flat(Xva_m))[:, 1]
                t0 = time.perf_counter(); p = model.predict_proba(flat(Xte_m))[:, 1]; infer = time.perf_counter() - t0
                del model
            thr = val_threshold(yva, pv); thr1 = fpr_threshold(yva, pv, 0.01)
            info.update({"infer_ms_per_1k_flows": infer / len(yte) * 1e6, "tuning_time_s": tune_time, "prep_time_s": prep_time})
            r = {"dataset": DATASET, "exp": E["exp"], "base": E["base"], "design": E["design"], "seed": CUR_SEED,
                 "ctx": E["ctx"], "mode": mode, "model": name, **metrics(yte, p),
                 **{f"vt_{k}": v for k, v in metrics(yte, p, thr).items() if k not in ("roc_auc", "pr_auc")},
                 "recall_at_val_fpr1": metrics(yte, p, thr1)["recall"], "fpr_at_val_fpr1": metrics(yte, p, thr1)["fpr"],
                 "val_threshold": thr, "val_mcc_05": matthews_corrcoef(yva, (pv >= 0.5).astype(int)) * 100,
                 "val_mcc_vt": matthews_corrcoef(yva, (pv >= thr).astype(int)) * 100,
                 "val_pr_auc": average_precision_score(yva, pv) * 100, **info, "config": json.dumps(best_cfg)}
            np.savez_compressed(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}.npz"), idx=E["test"], p=p, y=yte,
                                scen=flows["scen"].values[E["test"]], pv=pv, yv=yva, thr=thr)
            if hist is not None:
                with open(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}_history.json"), "w") as f: json.dump(hist, f)
            rows.append(r); pd.DataFrame(rows).to_csv(res_path, index=False)
            extra = (f" | ep {r['epochs_run']} (best {r['best_epoch']}) | {r['mean_epoch_time_s']:.1f}s/ep"
                     f"{' | restarts ' + str(r['restarts']) if r.get('restarts') else ''}" if is_deep else "")
            print(f"   >> {name:18s} MCC {r['mcc']:6.2f} | F1 {r['f1']:6.2f} | FPR {r['fpr']:5.2f} | PR-AUC {r['pr_auc']:6.2f}"
                  f" | MCC@val-thr {r['vt_mcc']:6.2f} | val PR-AUC {r['val_pr_auc']:6.2f} | train {r['train_time_s']:6.1f}s{extra}",
                  flush=True)
        del X

    summarise(pd.DataFrame(rows))
    with open(os.path.join(OUT_DIR, "data_report.txt"), "a") as f: f.write("\n".join(REPORT) + "\n")
    print(f"\nWall time this session: {time.perf_counter() - t_all:.1f}s | results in {OUT_DIR}")
    if os.path.isdir("/kaggle/working"):
        shutil.make_archive(OUT_DIR, "zip", OUT_DIR); print(f"zipped -> {OUT_DIR}.zip (download this)")

# ----------------------------------------------------------------------------
# Summaries, paper tables and statistics
# ----------------------------------------------------------------------------
def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj

def model_order(df):
    pref = [PROPOSED] + [m for m in ALL_DEEP if m != PROPOSED] + TREES
    have = list(dict.fromkeys(df["model"]))
    return [m for m in pref if m in have] + [m for m in have if m not in pref]

def per_unit(d, des):
    """Design A: one value per (family, model) = mean over seeds. Design B: one per (seed, model)."""
    cols = [c for c in d.columns if d[c].dtype.kind in "fi" and c not in ("seed",)]
    return d.groupby(["base" if des == "A" else "seed", "model"])[cols].mean().reset_index()

def paper_table(d, des, prefix=""):
    u = per_unit(d, des); order = model_order(d); out = []
    for m in order:
        g = u[u["model"] == m]
        if g.empty: continue
        row = {"Model": m + (" (proposed)" if m == PROPOSED else "")}
        for k in METRICS:
            col = (prefix + k) if (prefix + k) in g else k
            row[LABELS[k]] = f"{g[col].mean():.2f} ± {g[col].std(ddof=1) if len(g) > 1 else 0:.2f}"
            row["_" + k] = g[col].mean()
        for k in ("train_time_s", "infer_ms_per_1k_flows", "n_params"):
            row[LABELS[k]] = f"{g[k].mean():.1f}" if k in g and g[k].notna().any() else "-"
            row["_" + k] = g[k].mean() if k in g else np.nan
        out.append(row)
    return pd.DataFrame(out)

def to_latex(t, caption, path):
    show = [c for c in t.columns if not c.startswith("_")]
    lower = {"FPR", "Train time (s)", "Inference (ms/1k flows)"}
    best = {}
    for c in show[1:]:
        key = "_" + next((k for k, v in LABELS.items() if v == c), "")
        if key in t and t[key].notna().any() and c != "Params / nodes":
            best[c] = t[key].idxmin() if c in lower else t[key].idxmax()
    lines = ["\\begin{table*}[t]\\centering\\scriptsize", f"\\caption{{{caption}}}",
             "\\begin{tabular}{l" + "c" * (len(show) - 1) + "}", "\\toprule",
             " & ".join(show) + " \\\\", "\\midrule"]
    for i, r in t.iterrows():
        cells = [str(r[c]).replace("±", "$\\pm$") for c in show]
        cells = [f"\\textbf{{{v}}}" if j > 0 and best.get(show[j]) == i else v for j, v in enumerate(cells)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    with open(path, "w") as f: f.write("\n".join(lines) + "\n")

def fast_mcc(y, a):
    tp = float(np.sum(y & a)); tn = float(np.sum(~y & ~a)); fp = float(np.sum(~y & a)); fn = float(np.sum(y & ~a))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0

def bootstrap_diff(zp_list, zb_list, n=BOOTSTRAP, use_thr=False):
    """Paired bootstrap over test flows of MCC(proposed) - MCC(baseline), averaged over seeds."""
    rng = np.random.default_rng(0); N = len(zp_list[0]["y"]); diffs = np.zeros(n)
    pairs = []
    for zp, zb in zip(zp_list, zb_list):
        tp_ = float(zp["thr"]) if use_thr else 0.5; tb_ = float(zb["thr"]) if use_thr else 0.5
        pairs.append((zp["y"].astype(bool), zp["p"] >= tp_, zb["p"] >= tb_))
    point = np.mean([fast_mcc(y, a) - fast_mcc(y, b) for y, a, b in pairs]) * 100
    for i in range(n):
        k = rng.integers(0, N, N)
        diffs[i] = np.mean([fast_mcc(y[k], a[k]) - fast_mcc(y[k], b[k]) for y, a, b in pairs]) * 100
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)

def summarise(df):
    if df.empty: return
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    seq = df[df["ctx"] == "seq"]; verdicts = []
    groups = [("A", seq[seq["design"] == "A"], "A")]
    bb = sorted(seq.loc[seq["design"] == "B", "base"].unique())
    groups += [("B", seq[(seq["design"] == "B") & (seq["base"] == b)], "B" if len(bb) == 1 else b) for b in bb]
    for des, d, tag_d in groups:
        if d.empty: continue
        what = ("mean ± std over the held-out groups (each group = mean of seeds)" if des == "A"
                else "mean ± std over seeds")
        for prefix, tag in [("", "thr0.5"), ("vt_", "valthr")]:
            t = paper_table(d, des, prefix)
            t[[c for c in t.columns if not c.startswith("_")]].to_csv(
                os.path.join(OUT_DIR, f"paper_table_{tag_d}_{tag}.csv"), index=False)
            to_latex(t, f"{DATASET}, design {tag_d} ({DESIGN_NAMES.get(tag_d, DESIGN_NAMES[des])}), threshold "
                        f"{'0.5' if tag == 'thr0.5' else 'chosen on validation'}; {what}.",
                     os.path.join(OUT_DIR, f"paper_table_{tag_d}_{tag}.tex"))
            if tag == "thr0.5":
                print("=" * 76); print(f"{DATASET} | DESIGN {tag_d}: {DESIGN_NAMES.get(tag_d, DESIGN_NAMES[des])} | threshold 0.5 | {what}")
                print(t[[c for c in t.columns if not c.startswith("_")]].to_string(index=False))
        if des == "A":
            per = per_unit(d, "A")
            print("\nMCC (threshold 0.5) per unseen family:")
            print(per.pivot_table(index="base", columns="model", values="mcc")[model_order(d)].round(2).to_string())
            for metric in ["mcc", "pr_auc", "f1"]:
                T = per.pivot_table(index="base", columns="model", values=metric).dropna(axis=1)
                if PROPOSED not in T or T.shape[1] < 2 or len(T) < 3: continue
                if T.shape[1] >= 3:
                    fr = friedmanchisquare(*[T[c] for c in T])
                    print(f"\n[{metric}] Friedman over {len(T)} families: p = {fr.pvalue:.4g}")
                rk = T.rank(axis=1, ascending=False).mean().sort_values()
                print(f"[{metric}] mean rank (1 = best):"); print(rk.round(2).to_string())
                # paired runs = (family, seed); with only 6-7 families an exact Wilcoxon can never
                # pass a Holm correction, so the test uses all runs and also reports the family-level p.
                R = d.pivot_table(index=["base", "seed"], columns="model", values=metric)
                others = [c for c in T if c != PROPOSED]; ps, pf_, md = [], [], []
                for c in others:
                    rr = R[[PROPOSED, c]].dropna(); diff = rr[PROPOSED] - rr[c]
                    ps.append(wilcoxon(rr[PROPOSED], rr[c]).pvalue if len(rr) >= 5 and np.any(diff != 0) else 1.0)
                    dfam = T[PROPOSED] - T[c]
                    pf_.append(wilcoxon(T[PROPOSED], T[c]).pvalue if np.any(dfam != 0) else 1.0); md.append(dfam.mean())
                for c, p_, a_, q_, m_ in zip(others, ps, holm(ps), pf_, md):
                    v = "WIN" if (a_ < 0.05 and m_ > 0) else "LOSS" if (a_ < 0.05 and m_ < 0) else "no significant difference"
                    verdicts.append({"design": "A", "metric": metric, "baseline": c, "mean_diff": m_,
                                     "p_wilcoxon_runs": p_, "p_holm": a_, "p_wilcoxon_families": q_, "verdict": v,
                                     "families_better": int((T[PROPOSED] > T[c]).sum()), "families": len(T)})
        else:
            pf = lambda e, m: os.path.join(OUT_DIR, "per_run", f"{e}_{safe(m)}.npz")
            exps = sorted(d["exp"].unique(), key=lambda e: (len(e), e))
            if all(os.path.exists(pf(e, PROPOSED)) for e in exps):
                zp = [np.load(pf(e, PROPOSED)) for e in exps]
                for m in model_order(d):
                    if m == PROPOSED or not all(os.path.exists(pf(e, m)) for e in exps): continue
                    zb = [np.load(pf(e, m)) for e in exps]
                    for use_thr in (False, True):
                        pt, lo, hi = bootstrap_diff(zp, zb, use_thr=use_thr)
                        v = "WIN" if lo > 0 else "LOSS" if hi < 0 else "no significant difference"
                        verdicts.append({"design": tag_d, "metric": "mcc" + ("@valthr" if use_thr else "@0.5"),
                                         "baseline": m, "mean_diff": pt, "ci95_low": lo, "ci95_high": hi, "verdict": v})
                    a = (zp[0]["p"] >= 0.5) == zp[0]["y"]; b = (zb[0]["p"] >= 0.5) == zb[0]["y"]
                    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
                    verdicts[-1]["mcnemar_p_seed0"] = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                # detection rate per attack group / FPR on benign, threshold 0.5, all seeds averaged
                pr = []
                for m in model_order(d):
                    if not all(os.path.exists(pf(e, m)) for e in exps): continue
                    acc = {}
                    for e in exps:
                        z = np.load(pf(e, m))
                        for sc in np.unique(z["scen"]):
                            k = z["scen"] == sc
                            for cls in (0, 1):
                                kk = k & (z["y"] == cls)
                                if kk.sum() == 0: continue
                                key = GROUP_NAME(int(sc)) + (" FPR" if cls == 0 else " recall")
                                acc.setdefault(key, []).append((z["p"][kk] >= 0.5).mean() * 100)
                    pr.append({"model": m, **{k: np.mean(v) for k, v in acc.items()}})
                pr = pd.DataFrame(pr); pr.to_csv(os.path.join(OUT_DIR, f"per_group_{tag_d}.csv"), index=False)
                print(f"\nDesign {tag_d}: detection rate (recall %) per attack group and FPR % on benign per group, threshold 0.5:")
                print(pr.round(2).to_string(index=False))
    # validation ranking (what a practitioner would pick without seeing the test set)
    vr = seq.groupby("model")[["val_pr_auc", "val_mcc_05", "val_mcc_vt"]].mean().sort_values("val_pr_auc", ascending=False)
    vr.to_csv(os.path.join(OUT_DIR, "val_ranking.csv")); print("\nRanking by VALIDATION PR-AUC:"); print(vr.round(2).to_string())
    nc = df[df["ctx"] == "noctx"]
    if not nc.empty:
        s0 = seq[seq["seed"] == SEEDS[0]]; comp = []
        for (b, m), g in nc.groupby(["base", "model"]):
            w = s0[(s0["base"] == b) & (s0["model"] == m)]
            if not w.empty:
                comp.append({"exp": b, "model": m, **{f"{k}_seq": w[k].iloc[0] for k in ("mcc", "pr_auc")},
                             **{f"{k}_noctx": g[k].iloc[0] for k in ("mcc", "pr_auc")}})
        comp = pd.DataFrame(comp)
        if not comp.empty:
            comp["gain_mcc"] = comp["mcc_seq"] - comp["mcc_noctx"]; comp["gain_pr_auc"] = comp["pr_auc_seq"] - comp["pr_auc_noctx"]
            comp.to_csv(os.path.join(OUT_DIR, "context_ablation.csv"), index=False)
            print("\nHost-context ablation (gain in MCC@0.5 from the 10-flow host window, first seed):")
            print(comp.pivot_table(index="exp", columns="model", values="gain_mcc").round(2).to_string())
    if verdicts:
        v = pd.DataFrame(verdicts); v.to_csv(os.path.join(OUT_DIR, "verdicts.csv"), index=False)
        print("\n" + "=" * 76)
        print(f"HONEST VERDICT: {PROPOSED} vs each baseline (claim a win ONLY where it says WIN)")
        print("  design A: Wilcoxon over (family, seed) runs, Holm-corrected | design B: paired bootstrap 95% CI over test flows")
        print(v.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
