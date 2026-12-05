# =============================================================================
#  CTU-13 generalisation benchmark: Parallel DBLSTM-CNN vs. baselines
#  -----------------------------------------------------------------------------
#  Kaggle: Accelerator = GPU T4. Settings -> Internet ON (needed only for the
#  raw files, see INPUT below). Then "Save Version -> Save & Run All".
#  No pip install needed. Results are saved after every model; if the run
#  stops, run again (see RESUME_FROM) and it continues where it stopped.
#
#  LABELS: From-Botnet = 1, From-Normal = 0. All Background / To-Background /
#  From-Background flows are DROPPED (default). The CTU-13 authors could not
#  verify Background traffic (it is a mix of normal and unknown traffic), so
#  calling it "normal" would add label noise. BACKGROUND = "normal" is kept
#  only as a robustness check.
#
#  INPUT (two modes, chosen automatically):
#   host_seq  The ORIGINAL Stratosphere .binetflow files (they have StartTime,
#             SrcAddr, DstAddr). For each flow we build the sequence of the last
#             SEQ_LEN flows of the SAME source host, in time order (causal: only
#             past flows). IPs/ports are used only to group and order flows;
#             they are never model features. Extra per-flow features: log time
#             since the host's previous flow, "same destination as previous
#             flow" flag, padding flag.
#   flow      Fallback: the dhoogla/ctu13 parquet. It has no IP and no time, so
#             host sequences cannot be built. Each flow is a feature vector and
#             the deep models read the features as a 1-channel sequence. This
#             is the "feature vector as sequence" set-up; report it honestly as
#             a limitation if you have to use it.
#
#  EXPERIMENTS (test scenarios are NEVER used for encoding, scaling, feature
#  selection, SMOTE, tuning or early stopping):
#   A  Leave-one-family-out (7 runs: Neris, Rbot, Virut, Menti, Sogou, Murlo,
#      NsisAy). test = all scenarios of one family, validation = scenarios of
#      the next family, training = all other scenarios.
#   B  Official CTU-13 split (Garcia et al., Computers & Security 2014):
#      train scenarios 3,4,5,7,10,11,12,13 ; test scenarios 1,2,6,8,9
#      (Neris, Menti, Murlo are unseen). Validation = last 20% (in time) of
#      each training scenario. Also reported per test scenario.
#
#  Fair comparison: same tuning budget (N_TRIALS random configs + default)
#  chosen on validation only; same optimiser, batch, epochs, early stopping,
#  AMP and divergence guard for every deep model; class weights for every
#  model (IMBALANCE = "smote" applies SMOTE to training rows only).
#
#  Outputs (OUT_DIR): results.csv, tuning.csv, summary_A.csv, summary_B.csv,
#  per_scenario_B.csv, stats_A.csv (Friedman + Wilcoxon over 7 families),
#  mcnemar_B.csv, data_report.txt, per_run/ (predictions + loss histories).
# =============================================================================

import os, re, glob, json, time, math, random, shutil, warnings, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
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
PARQUET_DIR = "/kaggle/input/datasets/dhoogla/ctu13"
RAW_SEARCH_ROOT = "/kaggle/input"                 # any *.binetflow here is used
RAW_DOWNLOAD_DIR = "/kaggle/working/ctu13_raw"
TRY_DOWNLOAD = True                               # download raw files if not found
MODE = "auto"                                     # "auto" | "host_seq" | "flow"
OUT_DIR = "/kaggle/working/ctu13_leakfree"
RESUME_FROM = ""        # e.g. "/kaggle/input/<your-previous-version-output>/ctu13_leakfree"
CACHE_DIR = "/kaggle/working/ctu13_cache"

SEED = 42
SEQ_LEN = 10                                      # flows per host sequence
MAX_PER_SCEN_CLASS = 50_000                       # sampled target flows per scenario per class
BACKGROUND = "drop"                               # "drop" (default) | "normal" (robustness check)
VAL_TAIL = 0.20                                   # design B validation = last 20% of each train scenario

RUN_A = True                                      # leave-one-family-out
RUN_B = True                                      # official CTU-13 split
B_TRAIN = [3, 4, 5, 7, 10, 11, 12, 13]
B_TEST = [1, 2, 6, 8, 9]

DEEP_MODELS = ["Parallel-DBLSTM-CNN",             # proposed: BiLSTM || CNN, fused
               "BiLSTM-only",                     # ablation: CNN branch removed
               "CNN-only",                        # ablation: BiLSTM branch removed
               "LSTM",                            # baseline: unidirectional LSTM
               "CNN",                             # baseline: standard stacked 1D-CNN
               "LSTM-CNN"]                        # baseline: stacked CNN -> LSTM (serial hybrid)
TREE_MODELS = ["Random Forest", "Decision Tree"]
USE_XGBOOST = False                               # off by default
PROPOSED = "Parallel-DBLSTM-CNN"

IMBALANCE = "weights"                             # "weights" | "smote" (training rows only)
FEATURE_SELECT_K = None                           # e.g. 20: DT importance on training rows only
DEDUP_TRAIN = True                                # drop duplicate / conflicting TRAINING rows only

N_TRIALS = 5
TUNE_ROWS = 150_000
TUNE_EPOCHS = 8

BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 5
CONVERGE_TOL = 0.05
MAX_RESTARTS = 2
USE_AMP = True
VERBOSE_EPOCHS = False

FORCE_RERUN = []                                  # model names to delete and run again
SMOKE_TEST = False                                # True = synthetic data, to test the code

if USE_XGBOOST and "XGBoost" not in TREE_MODELS:
    TREE_MODELS = TREE_MODELS + ["XGBoost"]

# scenario -> (family, Stratosphere capture number, file date)
SCEN = {1: ("Neris", 42, "20110810"), 2: ("Neris", 43, "20110811"), 3: ("Rbot", 44, "20110812"),
        4: ("Rbot", 45, "20110815"), 5: ("Virut", 46, "20110815-2"), 6: ("Menti", 47, "20110816"),
        7: ("Sogou", 48, "20110816-2"), 8: ("Murlo", 49, "20110816-3"), 9: ("Neris", 50, "20110817"),
        10: ("Rbot", 51, "20110818"), 11: ("Rbot", 52, "20110818-2"), 12: ("NsisAy", 53, "20110819"),
        13: ("Virut", 54, "20110815-3")}
FAMILIES = ["Neris", "Rbot", "Virut", "Menti", "Sogou", "Murlo", "NsisAy"]
VAL_SKIP = ["Sogou"]          # too few botnet flows to choose models on; still used as a test family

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
NUM_RAW = ["dur", "stos", "dtos", "tot_pkts", "tot_bytes", "src_bytes"]
RAW_RENAME = {"StartTime": "starttime", "Dur": "dur", "Proto": "proto", "SrcAddr": "srcaddr",
              "Dir": "dir", "DstAddr": "dstaddr", "State": "state", "sTos": "stos", "dTos": "dtos",
              "TotPkts": "tot_pkts", "TotBytes": "tot_bytes", "SrcBytes": "src_bytes", "Label": "label"}

def map_label(lab):
    lab = lab.astype(str)
    bot = lab.str.contains("From-Botnet", regex=False)
    nor = lab.str.contains("From-Normal", regex=False)
    y = pd.Series(-1, index=lab.index)
    y[nor] = 0; y[bot] = 1
    if BACKGROUND == "normal":
        y[(y == -1) & lab.str.contains("Background", regex=False)] = 0
    other = (y == -1) & (lab.str.contains("Botnet", regex=False) | lab.str.contains("Normal", regex=False))
    return y.values, lab[other].value_counts()

def scen_of_raw(path):
    b = os.path.basename(path)
    for s, (_, _, date) in SCEN.items():
        if re.search(rf"capture{re.escape(date)}\.binetflow", b): return s
    parent = os.path.basename(os.path.dirname(path))
    return int(parent) if parent.isdigit() and 1 <= int(parent) <= 13 else None

def find_raw():
    found = {}
    for root in [RAW_SEARCH_ROOT, RAW_DOWNLOAD_DIR]:
        for f in glob.glob(os.path.join(root, "**", "*binetflow*"), recursive=True):
            if f.endswith(".parquet") or os.path.isdir(f): continue
            s = scen_of_raw(f)
            if s and s not in found: found[s] = f
    return found

def download_raw(missing):
    os.makedirs(RAW_DOWNLOAD_DIR, exist_ok=True)
    for s in missing:
        fam, cap, date = SCEN[s]
        url = (f"https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-{cap}/"
               f"detailed-bidirectional-flow-labels/capture{date}.binetflow")
        dst = os.path.join(RAW_DOWNLOAD_DIR, f"capture{date}.binetflow")
        try:
            print(f"  downloading scenario {s}: {url}", flush=True)
            t0 = time.time(); urllib.request.urlretrieve(url, dst + ".part"); os.replace(dst + ".part", dst)
            print(f"     {os.path.getsize(dst) / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print(f"     FAILED: {e}"); return False
    return True

def read_raw(path):
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={c: RAW_RENAME.get(c.strip(), c.strip()) for c in df.columns})
    return df[[c for c in RAW_RENAME.values() if c in df.columns]]

def read_parquet(s):
    f = [p for p in glob.glob(os.path.join(PARQUET_DIR, "*.parquet"))
         if re.match(rf"^{s}-", os.path.basename(p))]
    assert f, f"no parquet for scenario {s} in {PARQUET_DIR}"
    df = pd.read_parquet(f[0])
    return df[[c for c in ["dur", "proto", "dir", "state", "stos", "dtos", "tot_pkts",
                           "tot_bytes", "src_bytes", "label"] if c in df.columns]]

def synthetic_scenario(s, rng, mode):
    n_h = 6; rows = []
    t = 0.0
    for h in range(n_h):
        bot = h < 2
        n = rng.integers(300, 600)
        gap = rng.exponential(0.5 if bot else 3.0, n).cumsum()
        dst = rng.integers(0, 3 if bot else 30, n)
        pk = rng.poisson(3 if bot else 12, n) + 1
        rows.append(pd.DataFrame({
            "starttime": pd.Timestamp("2011-08-10") + pd.to_timedelta(t + gap, unit="s"),
            "srcaddr": f"10.0.{s}.{h}", "dstaddr": [f"8.8.{d}.1" for d in dst],
            "dur": rng.exponential(1 if bot else 4, n), "proto": rng.choice(["tcp", "udp", "icmp"], n),
            "dir": rng.choice(["->", "<->", "?>"], n),
            "state": rng.choice(["S_RA", "SR_SA", "CON", "INT", "SRPA_FSPA"], n),
            "stos": 0.0, "dtos": rng.choice([0.0, np.nan], n), "tot_pkts": pk,
            "tot_bytes": pk * rng.integers(60, 900 if bot else 1400, n),
            "label": f"flow=From-Botnet-V{s}-x" if bot else f"flow=From-Normal-V{s}-y"}))
        rows[-1]["src_bytes"] = (rows[-1]["tot_bytes"] * rng.uniform(0.2, 0.9 if bot else 0.6, n)).astype(int)
    bg = rows[-1].sample(200, random_state=s).copy(); bg["label"] = "flow=Background-UDP-Established"
    df = pd.concat(rows + [bg], ignore_index=True).sample(frac=1, random_state=s)
    if mode == "flow": df = df.drop(columns=["starttime", "srcaddr", "dstaddr"])
    return df

def load_flows():
    """One table of labelled flows (Background dropped). In host_seq mode rows are
    sorted by scenario, source host, start time."""
    raw = {} if SMOKE_TEST else find_raw()
    mode = MODE
    if not SMOKE_TEST and mode in ("auto", "host_seq") and len(raw) < 13:
        missing = [s for s in SCEN if s not in raw]
        print(f"Raw .binetflow found for {len(raw)}/13 scenarios; missing {missing}")
        if TRY_DOWNLOAD and download_raw(missing): raw = find_raw()
    if mode == "auto":
        mode = "host_seq" if (SMOKE_TEST or len(raw) == 13) else "flow"
    if mode == "host_seq" and not SMOKE_TEST and len(raw) < 13:
        raise RuntimeError("MODE='host_seq' but raw files are missing. Add them or set MODE='flow'.")
    cache = os.path.join(CACHE_DIR, f"flows_{mode}_{BACKGROUND}{'_smoke' if SMOKE_TEST else ''}.pkl")
    if os.path.exists(cache):
        print(f"Loaded cached flows from {cache}"); return pd.read_pickle(cache), mode
    report(f"INPUT MODE: {mode}" + ("" if mode == "host_seq" else
           "  (no IP/time in the parquet -> no host sequences; features read as a sequence)"))
    rng = np.random.default_rng(SEED); parts = []
    for s in sorted(SCEN):
        t0 = time.time()
        df = (synthetic_scenario(s, rng, mode) if SMOKE_TEST else
              read_raw(raw[s]) if mode == "host_seq" else read_parquet(s))
        n_all = len(df)
        y, other = map_label(df["label"])
        df = df[y >= 0].copy(); df["y"] = y[y >= 0]
        if len(other): report(f"  scenario {s}: dropped non-From labels mentioning Botnet/Normal: "
                              f"{dict(other.head(8))}")
        df["scen"] = s; df["fam"] = SCEN[s][0]
        for c in NUM_RAW: df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ["proto", "dir", "state"]: df[c] = df[c].astype(str).str.strip()
        if mode == "host_seq":
            df["starttime"] = pd.to_datetime(df["starttime"], format="mixed", errors="coerce")
            df = df.dropna(subset=["starttime"])
            df["pos"] = df["starttime"].rank(method="first", pct=True).values
            df = df.sort_values(["srcaddr", "starttime"], kind="mergesort")
            ts = df["starttime"].values.astype("datetime64[us]").astype(np.int64) / 1e6
            same_host = (df["srcaddr"].values[1:] == df["srcaddr"].values[:-1])
            dt = np.r_[np.nan, np.diff(ts)]; dt[1:][~same_host] = np.nan
            df["dt_prev"] = dt
            sd = np.r_[False, df["dstaddr"].values[1:] == df["dstaddr"].values[:-1]]
            sd[1:][~same_host] = False
            df["same_dst_prev"] = sd.astype(np.float32)
            df["host_pos"] = df.groupby("srcaddr", sort=False).cumcount().values
            n_hosts = df["srcaddr"].nunique()
            df = df.drop(columns=["starttime", "dstaddr", "label"])
        else:
            df["pos"] = np.arange(len(df)) / max(len(df), 1)       # file order
            df = df.drop(columns=["label"]); n_hosts = None
        # sample target flows (windows still use the full host history)
        tgt = np.zeros(len(df), bool)
        for c in (0, 1):
            ii = np.where(df["y"].values == c)[0]
            tgt[rng.choice(ii, size=min(MAX_PER_SCEN_CLASS, len(ii)), replace=False)] = True
        df["target"] = tgt
        parts.append(df.reset_index(drop=True))
        report(f"  scenario {s:2d} {SCEN[s][0]:7s}: rows {n_all:>9,} -> labelled {len(df):>8,} "
               f"(normal {int((df.y == 0).sum()):,}, botnet {int((df.y == 1).sum()):,})"
               + (f", source hosts {n_hosts}" if n_hosts else "")
               + f" | targets {int(tgt.sum()):,} | {time.time() - t0:.0f}s")
    flows = pd.concat(parts, ignore_index=True)
    if mode == "host_seq":
        flows["srcaddr"] = flows["srcaddr"].astype("category")
    os.makedirs(CACHE_DIR, exist_ok=True); flows.to_pickle(cache)
    return flows, mode

# ----------------------------------------------------------------------------
# 2. Per-flow features. Categorical vocabularies are fitted on TRAINING rows only.
# ----------------------------------------------------------------------------
FLAGS = "SAFRPUEC"

class FlowEncoder:
    def __init__(self, mode, top_state=40, min_count=20):
        self.mode, self.top_state, self.min_count = mode, top_state, min_count

    def fit(self, df):
        vc = lambda c: df[c].value_counts()
        self.proto = [k for k, v in vc("proto").items() if v >= self.min_count]
        self.dir = [k for k, v in vc("dir").items() if v >= self.min_count]
        self.state = [k for k, v in vc("state").head(self.top_state).items() if v >= self.min_count]
        return self

    def transform(self, df):
        tp, tb, sb = (df[c].fillna(0).clip(lower=0).values.astype(np.float64)
                      for c in ["tot_pkts", "tot_bytes", "src_bytes"])
        dur = df["dur"].fillna(0).clip(lower=0).values
        db = np.clip(tb - sb, 0, None)
        cols = {"log_dur": np.log1p(dur), "log_tot_pkts": np.log1p(tp), "log_tot_bytes": np.log1p(tb),
                "log_src_bytes": np.log1p(sb), "log_dst_bytes": np.log1p(db),
                "log_bytes_per_pkt": np.log1p(tb / np.maximum(tp, 1)),
                "src_byte_ratio": sb / np.maximum(tb, 1),
                "log_pkt_rate": np.log1p(tp / (dur + 1e-3)), "log_byte_rate": np.log1p(tb / (dur + 1e-3)),
                "stos": df["stos"].fillna(-1).values, "dtos": df["dtos"].fillna(-1).values,
                "dtos_missing": df["dtos"].isna().values.astype(float)}
        if self.mode == "host_seq":
            dt = df["dt_prev"].values
            cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
            cols["first_of_host"] = np.isnan(dt).astype(float)
            cols["same_dst_prev"] = df["same_dst_prev"].values
        is_tcp = (df["proto"].values == "tcp")
        st = df["state"].values.astype(str)
        parts = {"s": np.array([x.split("_", 1)[0] for x in st], dtype="U"),
                 "d": np.array([x.split("_", 1)[1] if "_" in x else "" for x in st], dtype="U")}
        for side, part in parts.items():
            for f in FLAGS:
                cols[f"tcp_{side}_{f}"] = (is_tcp & (np.char.find(part, f) >= 0)).astype(float)
        for name, vocab in [("proto", self.proto), ("dir", self.dir), ("state", self.state)]:
            v = df[name].values
            for k in vocab: cols[f"{name}={k}"] = (v == k).astype(float)
            cols[f"{name}=other"] = (~np.isin(v, vocab)).astype(float)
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
    scen, pos, tgt = flows["scen"].values, flows["pos"].values, flows["target"].values
    out = []
    if RUN_A:
        cand = [f for f in FAMILIES if f not in VAL_SKIP]
        for f in FAMILIES:
            i = FAMILIES.index(f)
            v = next(FAMILIES[(i + d) % len(FAMILIES)] for d in range(1, len(FAMILIES))
                     if FAMILIES[(i + d) % len(FAMILIES)] in cand)
            te_s = [s for s in SCEN if SCEN[s][0] == f]; va_s = [s for s in SCEN if SCEN[s][0] == v]
            tr_s = [s for s in SCEN if s not in te_s + va_s]
            fit = np.isin(scen, tr_s)
            out.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0],
                        "train": np.where(fit & tgt)[0], "val": np.where(np.isin(scen, va_s) & tgt)[0],
                        "test": np.where(np.isin(scen, te_s) & tgt)[0],
                        "note": f"test {f} {te_s}, val {v} {va_s}, train {tr_s}"})
    if RUN_B:
        # time tail taken per scenario AND per class, so validation always has both classes
        pc = flows.groupby(["scen", "y"])["pos"].rank(method="first", pct=True).values
        intr = np.isin(scen, B_TRAIN); cut = 1 - VAL_TAIL
        fit = intr & (pc <= cut)
        out.append({"exp": "B_official", "design": "B", "fit_rows": np.where(fit)[0],
                    "train": np.where(fit & tgt)[0], "val": np.where(intr & (pc > cut) & tgt)[0],
                    "test": np.where(np.isin(scen, B_TEST) & tgt)[0],
                    "note": f"train {B_TRAIN} (first {cut:.0%}), val last {VAL_TAIL:.0%} per class, test {B_TEST}"})
    for E in out:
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

class Net(nn.Module):
    def __init__(self, branches, dropout):
        super().__init__()
        self.branches = nn.ModuleList(branches)
        d = sum(b.out_dim for b in branches)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
    def forward(self, x):
        return self.head(torch.cat([b(x) for b in self.branches], 1)).squeeze(1)

def build(name, cfg, c_in):
    cnn = lambda: ConvBranch(c_in, cfg["filters"], cfg["kernel"])
    rnn = lambda bi: RNNBranch(c_in, cfg["hidden"], bi)
    if name == "Parallel-DBLSTM-CNN": return Net([cnn(), rnn(True)], cfg["dropout"])
    if name == "BiLSTM-only":         return Net([rnn(True)], cfg["dropout"])
    if name == "CNN-only":            return Net([cnn()], cfg["dropout"])
    if name == "LSTM":                return Net([rnn(False)], cfg["dropout"])
    if name == "CNN":                 return Net([StdCNN(c_in, cfg["filters"], cfg["kernel"])], cfg["dropout"])
    if name == "LSTM-CNN":            return Net([SerialCNNLSTM(c_in, cfg["filters"], cfg["kernel"], cfg["hidden"])],
                                                 cfg["dropout"])
    raise ValueError(name)

DEEP_DEFAULT = {"lr": 1e-3, "hidden": 64, "filters": 64, "kernel": 3, "dropout": 0.3, "wd": 1e-4}
DEEP_SPACE = {"lr": [5e-4, 1e-3, 2e-3], "hidden": [32, 64, 96], "filters": [32, 64, 96],
              "kernel": [2, 3], "dropout": [0.2, 0.3, 0.4], "wd": [1e-5, 1e-4]}
TREE_DEFAULT = {"Random Forest": {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 1, "max_features": "sqrt"},
                "Decision Tree": {"max_depth": 12, "min_samples_leaf": 1, "criterion": "gini"},
                "XGBoost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.8}}
TREE_SPACE = {"Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [12, 16, 24, None],
                                "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.3]},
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
    set_seed(SEED)
    model = build(name, cfg, Xtr.shape[2]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    npos = float(ytr.sum()); nneg = float(len(ytr) - npos)
    pw = nneg / max(npos, 1) if weighted else 1.0
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=DEVICE))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    hist = {"train_loss": [], "val_loss": [], "epoch_time_s": []}
    best, best_state, best_ep, wait, iters, restarts = math.inf, None, 0, 0, 0, 0
    g = torch.Generator(device=DEVICE); g.manual_seed(SEED)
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
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(idx); n += len(idx); iters += 1
        model.eval(); vl = 0.0
        with torch.no_grad():
            for i in range(0, len(Xva), 8192):
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    vl += lossf(model(Xva[i:i + 8192]).float(), yva[i:i + 8192]).item() * len(Xva[i:i + 8192])
        vl /= len(Xva); tl /= n
        sync(); et = time.perf_counter() - t0
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["epoch_time_s"].append(et)
        sched.step(vl)
        if log and VERBOSE_EPOCHS:
            print(f"     {name:20s} ep {ep:02d} | train {tl:.4f} | val {vl:.4f} | {et:5.1f}s", flush=True)
        if not np.isfinite(vl) or (best < 0.25 and vl > 0.5 and best_state is not None):
            if best_state is not None and restarts < MAX_RESTARTS:
                restarts += 1; model.load_state_dict(best_state)
                for pg in opt.param_groups: pg["lr"] *= 0.5
                print(f"     {name}: diverged at epoch {ep}, restored best weights, lr halved", flush=True)
                wait = 0; continue
        if vl < best - 1e-7:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    sync(); train_time = time.perf_counter() - t_start
    if best_state is not None: model.load_state_dict(best_state)
    vls = np.array(hist["val_loss"])
    conv = int(np.argmax(vls <= (1 + CONVERGE_TOL) * best)) + 1 if np.isfinite(best) else len(vls)
    info = {"n_params": sum(p.numel() for p in model.parameters()), "epochs_run": len(vls),
            "best_epoch": best_ep, "epochs_to_converge": conv,
            "time_to_converge_s": float(np.sum(hist["epoch_time_s"][:conv])),
            "train_time_s": train_time, "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
            "iterations": iters, "best_val_loss": best, "restarts": restarts}
    return model, info, hist

def make_tree(name, cfg, ytr, weighted):
    cw = "balanced" if weighted else None
    if name == "Random Forest":
        return RandomForestClassifier(**cfg, class_weight=cw, n_jobs=-1, random_state=SEED)
    if name == "Decision Tree":
        return DecisionTreeClassifier(**cfg, class_weight=cw, random_state=SEED)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1) if weighted else 1.0
        return XGBClassifier(**cfg, scale_pos_weight=spw, tree_method="hist",
                             device="cuda" if DEVICE.type == "cuda" else "cpu",
                             random_state=SEED, eval_metric="logloss")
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
    sc = StandardScaler().fit(F[E["fit_rows"]])
    F = np.clip(sc.transform(F), -10, 10).astype(np.float32)
    y = flows["y"].values
    if FEATURE_SELECT_K:
        dt = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=SEED)
        dt.fit(F[E["train"]], y[E["train"]])
        keep = np.sort(np.argsort(-dt.feature_importances_)[:FEATURE_SELECT_K])
        F = F[:, keep]; names = [names[k] for k in keep]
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
    os.makedirs(os.path.join(OUT_DIR, "per_run"), exist_ok=True)
    if RESUME_FROM and os.path.isdir(RESUME_FROM):
        shutil.copytree(RESUME_FROM, OUT_DIR, dirs_exist_ok=True)
        print(f"Resumed files from {RESUME_FROM}")
    res_path, tune_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "tuning.csv")
    set_seed(SEED)
    flows, mode = load_flows()
    report(f"INPUT MODE: {mode} | labelled flows {len(flows):,} | targets {int(flows.target.sum()):,}")
    report(str(flows[flows.target].groupby(["scen", "fam"])["y"].value_counts().unstack(fill_value=0)))
    W = window_index(flows, SEQ_LEN) if mode == "host_seq" else None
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
        todo = [m for m in all_models if (E["exp"], m) not in done]
        if not todo: print(f"{E['exp']}: done, skipping"); continue
        print("=" * 76)
        t_prep = time.perf_counter()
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
            report(f"   training rows: conflicting {nc:,} | duplicates {nd:,} removed -> {len(ytr):,} "
                   f"{np.bincount(ytr, minlength=2).tolist()} (validation/test untouched)")
        if IMBALANCE == "smote":
            from imblearn.over_sampling import SMOTE
            shp = Xtr.shape[1:]
            Xs, ytr = SMOTE(random_state=SEED).fit_resample(Xtr.reshape(len(Xtr), -1), ytr)
            Xtr = Xs.reshape((-1,) + shp).astype(np.float32)
            report(f"   SMOTE on training rows only -> {len(ytr):,} {np.bincount(ytr).tolist()}")
        prep_time = time.perf_counter() - t_prep
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(ytr), size=min(TUNE_ROWS, len(ytr)), replace=False)
        flat = lambda a: a.reshape(len(a), -1)

        for name in todo:
            t_tune = time.perf_counter()
            is_deep = name in DEEP_MODELS
            cands = (configs(DEEP_DEFAULT, DEEP_SPACE, SEED) if is_deep
                     else configs(TREE_DEFAULT[name], TREE_SPACE[name], SEED))
            prev = [t for t in trials if t["exp"] == E["exp"] and t["model"] == name]
            if len(prev) >= len(cands):
                best_cfg = json.loads(max(prev, key=lambda t: t["val_mcc"])["config"])
            else:
                scores = []
                if is_deep:
                    Xs = torch.from_numpy(Xtr[sub]).to(DEVICE)
                    ys = torch.from_numpy(ytr[sub].astype(np.float32)).to(DEVICE)
                    Xv = torch.from_numpy(Xva).to(DEVICE)
                    yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                for k, cfg in enumerate(cands):
                    if is_deep:
                        m, _, _ = train_deep(name, cfg, Xs, ys, Xv, yv, TUNE_EPOCHS, 3, weighted, log=False)
                        s = score_for_tuning(yva, predict_deep(m, Xv)); del m
                    else:
                        m = make_tree(name, cfg, ytr[sub], weighted).fit(flat(Xtr[sub]), ytr[sub])
                        s = score_for_tuning(yva, m.predict_proba(flat(Xva))[:, 1]); del m
                    scores.append(s)
                    trials.append({"exp": E["exp"], "model": name, "trial": k,
                                   "config": json.dumps(cfg), "val_mcc": s})
                    pd.DataFrame(trials).to_csv(tune_path, index=False)
                best_cfg = cands[int(np.argmax(scores))]
                if is_deep: del Xs, ys, Xv, yv
            tune_time = time.perf_counter() - t_tune

            hist = None
            if is_deep:
                Xt = torch.from_numpy(Xtr).to(DEVICE); yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
                Xv = torch.from_numpy(Xva).to(DEVICE); yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                model, info, hist = train_deep(name, best_cfg, Xt, yt, Xv, yv, MAX_EPOCHS, PATIENCE, weighted)
                del Xt, yt, Xv, yv
                Xe = torch.from_numpy(Xte).to(DEVICE)
                predict_deep(model, Xe[:2048])
                sync(); t0 = time.perf_counter(); p = predict_deep(model, Xe); sync()
                infer = time.perf_counter() - t0
                del model, Xe
                if DEVICE.type == "cuda": torch.cuda.empty_cache()
            else:
                model = make_tree(name, best_cfg, ytr, weighted)
                t0 = time.perf_counter(); model.fit(flat(Xtr), ytr); tt = time.perf_counter() - t0
                info = {"train_time_s": tt, "iterations": None}
                if name == "Decision Tree": info["tree_depth"] = model.get_depth()
                t0 = time.perf_counter(); p = model.predict_proba(flat(Xte))[:, 1]; infer = time.perf_counter() - t0
                del model
            info["infer_ms_per_1k_flows"] = infer / len(yte) * 1e6
            info["tuning_time_s"] = tune_time
            info["prep_time_s"] = prep_time
            r = {"exp": E["exp"], "design": E["design"], "mode": mode, "model": name, **metrics(yte, p), **info,
                 "config": json.dumps(best_cfg)}
            np.savez_compressed(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}.npz"),
                                idx=E["test"], p=p, y=yte, scen=flows["scen"].values[E["test"]])
            if hist is not None:
                with open(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}_history.json"), "w") as f:
                    json.dump(hist, f)
            rows.append(r); pd.DataFrame(rows).to_csv(res_path, index=False)
            extra = (f" | epochs {r['epochs_run']} (best {r['best_epoch']}, conv {r['epochs_to_converge']})"
                     f" | {r['mean_epoch_time_s']:.1f}s/ep" if is_deep else "")
            print(f"   >> {name:20s} F1 {r['f1']:6.2f} | rec {r['recall']:6.2f} | FPR {r['fpr']:6.3f} | "
                  f"MCC {r['mcc']:6.2f} | train {r['train_time_s']:7.1f}s{extra} | saved", flush=True)
        del X, Xtr, Xva, Xte

    # ---------------- summaries and statistics ----------------
    df = pd.DataFrame(rows)
    keys = ["accuracy", "precision", "recall", "f1", "fpr", "mcc", "roc_auc", "pr_auc", "train_time_s",
            "mean_epoch_time_s", "epochs_run", "epochs_to_converge", "time_to_converge_s", "iterations",
            "tuning_time_s", "infer_ms_per_1k_flows", "n_params"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for des in ["A", "B"]:
        d = df[df["design"] == des]
        if d.empty: continue
        s = d.groupby("model", sort=False)[[k for k in keys if k in d]].agg(["mean", "std"])
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s.to_csv(os.path.join(OUT_DIR, f"summary_{des}.csv"))
        print("=" * 76); print(f"DESIGN {des} summary (mean / std over experiments)")
        print(s[[c for c in s.columns if c.endswith("_mean")]].round(3))
        if des == "A":
            print(d.pivot_table(index="exp", columns="model", values="mcc").round(2))

    # per test scenario (design B) + McNemar (proposed vs each model, design B)
    per, mcn = [], []
    pf = lambda e, m: os.path.join(OUT_DIR, "per_run", f"{e}_{safe(m)}.npz")
    if RUN_B and os.path.exists(pf("B_official", PROPOSED)):
        zp = np.load(pf("B_official", PROPOSED))
        for m in all_models:
            if not os.path.exists(pf("B_official", m)): continue
            z = np.load(pf("B_official", m))
            for s in np.unique(z["scen"]):
                k = z["scen"] == s
                per.append({"model": m, "scenario": int(s), "family": SCEN[int(s)][0], **metrics(z["y"][k], z["p"][k])})
            if m != PROPOSED:
                a = (zp["p"] >= 0.5) == zp["y"]; b = (z["p"] >= 0.5) == z["y"]
                n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
                pv = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                mcn.append({"comparison": f"{PROPOSED} vs {m}", "proposed_right_other_wrong": n01,
                            "proposed_wrong_other_right": n10, "p_value_exact": pv})
        pd.DataFrame(per).to_csv(os.path.join(OUT_DIR, "per_scenario_B.csv"), index=False)
        pd.DataFrame(mcn).to_csv(os.path.join(OUT_DIR, "mcnemar_B.csv"), index=False)
        print("\nDesign B, MCC per test scenario:")
        print(pd.DataFrame(per).pivot_table(index="model", columns="scenario", values="mcc").round(2))
        print(pd.DataFrame(mcn).round(5))

    A = df[df["design"] == "A"].pivot_table(index="exp", columns="model", values="mcc")
    if RUN_A and len(A) == len(FAMILIES) and A.shape[1] >= 3 and PROPOSED in A:
        A = A.dropna(axis=1)
        fr = friedmanchisquare(*[A[c] for c in A])
        stats = [{"test": "Friedman (MCC, all models)", "statistic": fr.statistic, "p_value": fr.pvalue}]
        ranks = A.rank(axis=1, ascending=False).mean()
        for c in A:
            if c == PROPOSED: continue
            diff = A[PROPOSED] - A[c]
            w = wilcoxon(A[PROPOSED], A[c]) if np.any(diff != 0) else None
            stats.append({"test": f"Wilcoxon MCC: {PROPOSED} vs {c}",
                          "statistic": w.statistic if w else np.nan, "p_value": w.pvalue if w else 1.0,
                          "mean_diff_mcc": diff.mean()})
        st = pd.DataFrame(stats); st.to_csv(os.path.join(OUT_DIR, "stats_A.csv"), index=False)
        print("\nMean rank on MCC over the 7 families (1 = best):"); print(ranks.sort_values().round(2))
        print(st.round(5))
    with open(os.path.join(OUT_DIR, "data_report.txt"), "a") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"\nWall time this session: {time.perf_counter() - t_all:.1f}s | results in {OUT_DIR}")

if __name__ == "__main__":
    main()
