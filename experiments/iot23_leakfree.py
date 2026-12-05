# =============================================================================
#  IoT-23 leak-free benchmark: SAME protocol, models and metrics as CTU-13 v3
#  and CICIDS2017 (the three datasets already in the paper).
#  -----------------------------------------------------------------------------
#  Kaggle: GPU T4/P100, Internet ON. Paste the whole file in ONE cell.
#  Save Version -> "Save & Run All (Commit)". Output: /kaggle/working/iot23
#  If the 12 h limit stops it: "Add Input" -> this notebook's output, set
#  RESUME_FROM to its iot23 folder, Save & Run All again (it continues).
#  To save GPU hours: run RUN_PART = "deep" on GPU first, then a second commit
#  with RUN_PART = "trees", Accelerator = None (CPU) and RESUME_FROM = the deep
#  output. The flow cache from the first run is reused (no second download).
#
#  Models (identical to CTU-13 / CICIDS2017 tables): Parallel-DBLSTM-CNN-v1
#  (proposed: CNN branch || BiLSTM branch, concatenation), LSTM, CNN (3-layer),
#  LSTM-CNN (serial CNN -> LSTM), Random Forest, Decision Tree, XGBoost.
#  Training loop, tuning budget (default + 5 random configs, chosen on
#  validation MCC), class-weighted loss, 3 seeds, validation threshold,
#  host-context ablation and statistics are copied unchanged from ctu13_v3.
#
#  DATA: Stratosphere IoT-23 Zeek conn.log.labeled (20 malware + 3 benign
#  captures). Looked for under /kaggle/input first; otherwise read from
#  mcfp.felk.cvut.cz with HTTP range requests (N_BLOCKS contiguous time
#  blocks per large capture, at most MAX_ROWS_PER_SCEN flows per capture).
#  Labels: Benign = 0, Malicious = 1. IPs/ports only group and order flows by
#  source host; they are NEVER features.
#  Designs: A leave-one-malware-family-out (families with >= A_MIN_ATTACK
#  malicious target flows; benign honeypot captures split 60/10/30 in time).
#  B temporal: per capture and class first 60% train, next 10% validation,
#  last 30% test.
#
#  Outputs: results.csv, tuning.csv, summary_A.csv, summary_B.csv,
#  context_ablation.csv, val_ranking.csv, stats_A.csv, per_scenario_B.csv,
#  mcnemar_B.csv, data_report.txt, per_run/.  Send results.csv back.
# =============================================================================
import os, re, io, glob, json, time, math, random, shutil, warnings, urllib.request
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
RAW_SEARCH_ROOT = "/kaggle/input"                # folder with your 23 IoT-23 files (searched recursively)
BASE_URL = "https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios"
TRY_DOWNLOAD = True                               # used ONLY if no local IoT-23 file is found at all
MODE = "host_seq"
OUT_DIR = "/kaggle/working/iot23"                # results folder (one per RUN_PART, see below)
RESUME_FROM = ""        # e.g. "/kaggle/input/<your-previous-version-output>/iot23"
CACHE_DIR = "/kaggle/working/iot23_cache"
CACHE_SEARCH_ROOT = "/kaggle/input"              # reuse a flow cache attached as input
RUN_PART = "all"                                  # "all" | "deep" (GPU) | "trees" (CPU)

MAX_ROWS_PER_SCEN = 600_000          # flows read per capture (all of it if smaller)
N_BLOCKS = 40                        # contiguous time blocks per large capture
MAX_PER_SCEN_CLASS = 20_000          # sampled TARGET flows per capture per class (speed)
A_MIN_ATTACK = 2_000                 # a family needs this many malicious targets to be a test family
SPLIT = (0.60, 0.70)                 # train < 0.60 <= val < 0.70 <= test (time rank)

SEED = 42
SEQ_LEN = 10                                      # flows per host sequence
RUN_A = True                                      # leave-one-malware-family-out
RUN_B = True                                      # temporal split

DEEP_MODELS = ["Parallel-DBLSTM-CNN-v1",          # proposed (thesis architecture)
               "LSTM",                            # baseline: unidirectional LSTM
               "CNN",                             # baseline: standard stacked 1D-CNN
               "LSTM-CNN"]                        # baseline: serial CNN -> LSTM
TREE_MODELS = ["Random Forest", "Decision Tree"]
USE_XGBOOST = True                                # same model list as CTU-13 / CICIDS2017
PROPOSED = "Parallel-DBLSTM-CNN-v1"
SEEDS = [42, 43, 44]    # first seed = tuning seed; others reuse its configs
CONTEXT_MODELS = ["Parallel-DBLSTM-CNN-v1", "CNN", "Random Forest", "XGBoost"]
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]   # removed in the no-context ablation

IMBALANCE = "weights"                             # "weights" | "smote" (training rows only)
FEATURE_SELECT_K = None
DEDUP_TRAIN = True                                # drop duplicate / conflicting TRAINING rows only

N_TRIALS = 5                                      # same for every model
TUNE_ROWS = 150_000
TREE_TUNE_ROWS = 60_000
TUNE_EPOCHS = 8

BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 6
WARMUP_EPOCHS = 1
MIN_LR_FRAC = 0.05
CONVERGE_TOL = 0.005
MAX_RESTARTS = 2
USE_AMP = True
VERBOSE_EPOCHS = False

FORCE_RERUN = []                                  # model names to delete and run again
SMOKE_TEST = False                                # True = synthetic data, to test the code

if USE_XGBOOST and "XGBoost" not in TREE_MODELS:
    TREE_MODELS = TREE_MODELS + ["XGBoost"]
if RUN_PART == "deep": TREE_MODELS = []; CONTEXT_MODELS = [m for m in CONTEXT_MODELS if m in DEEP_MODELS]
if RUN_PART == "trees": DEEP_MODELS = []; CONTEXT_MODELS = [m for m in CONTEXT_MODELS if m in TREE_MODELS]
if SMOKE_TEST:
    N_TRIALS, TUNE_EPOCHS, MAX_EPOCHS, PATIENCE, SEEDS = 1, 1, 2, 1, [42, 43]
    OUT_DIR = OUT_DIR + "_smoke"
CUR_SEED = SEED
if RUN_PART != "all": OUT_DIR = f"{OUT_DIR}_{RUN_PART}"

# code -> (family, capture folder, total flows from the IoT-23 index)
SCEN = {1: ("Mirai", "CTU-IoT-Malware-Capture-34-1", 23_146), 2: ("Mirai", "CTU-IoT-Malware-Capture-43-1", 67_321_810),
        3: ("Mirai", "CTU-IoT-Malware-Capture-44-1", 238), 4: ("Mirai", "CTU-IoT-Malware-Capture-49-1", 5_410_562),
        5: ("Mirai", "CTU-IoT-Malware-Capture-52-1", 19_781_379), 6: ("Torii", "CTU-IoT-Malware-Capture-20-1", 3_210),
        7: ("Torii", "CTU-IoT-Malware-Capture-21-1", 3_287), 8: ("Trojan", "CTU-IoT-Malware-Capture-42-1", 4_427),
        9: ("Gagfyt", "CTU-IoT-Malware-Capture-60-1", 3_581_029), 10: ("Kenjiro", "CTU-IoT-Malware-Capture-17-1", 54_659_864),
        11: ("Okiru", "CTU-IoT-Malware-Capture-36-1", 13_645_107), 12: ("Kenjiro", "CTU-IoT-Malware-Capture-33-1", 54_454_592),
        13: ("Hakai", "CTU-IoT-Malware-Capture-8-1", 10_404), 14: ("Mirai", "CTU-IoT-Malware-Capture-35-1", 10_447_796),
        15: ("Mirai", "CTU-IoT-Malware-Capture-48-1", 3_394_347), 16: ("IRCBot", "CTU-IoT-Malware-Capture-39-1", 73_568_982),
        17: ("Mirai", "CTU-IoT-Malware-Capture-7-1", 11_454_723), 18: ("Hajime", "CTU-IoT-Malware-Capture-9-1", 6_378_294),
        19: ("Muhstik", "CTU-IoT-Malware-Capture-3-1", 156_104), 20: ("HideAndSeek", "CTU-IoT-Malware-Capture-1-1", 1_008_749),
        21: ("Benign", "CTU-Honeypot-Capture-7-1", 139), 22: ("Benign", "CTU-Honeypot-Capture-4-1", 461),
        23: ("Benign", "CTU-Honeypot-Capture-5-1", 1_383)}
ZEEK_COLS = ["ts", "uid", "orig_h", "orig_p", "resp_h", "resp_p", "proto", "service", "duration", "orig_bytes",
             "resp_bytes", "conn_state", "local_orig", "local_resp", "missed_bytes", "history", "orig_pkts",
             "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "tunnel_parents", "label", "detail"]
NUMS = ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
# ----------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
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
# 1. Loading (IoT-23 Zeek conn.log.labeled) and 2. per-flow features
# ----------------------------------------------------------------------------
FAMILIES = []                        # filled after loading (families with enough malicious flows)

FILE_MAP = {}            # optional manual map, e.g. {34: "/kaggle/input/iot23/CTU-IoT-Malware-Capture-34-1.csv"}
                        # keys = capture number in the IoT-23 name (Malware-Capture-34-1 -> 34); honeypots: "H4", "H5", "H7"

def find_local():
    """Find one file per capture under RAW_SEARCH_ROOT (conn.log.labeled or any CSV copy).
    The capture is recognised from the path, e.g. '...Malware-Capture-34-1...' or 'Honeypot-Capture-4-1'."""
    out = {}
    files = [f for f in glob.glob(os.path.join(RAW_SEARCH_ROOT, "**", "*"), recursive=True)
             if not os.path.isdir(f) and (f.lower().endswith((".csv", ".labeled", ".log", ".txt"))
                                          or "conn.log" in f.lower())]
    for f in sorted(files, key=lambda p: ("conn.log.labeled" not in p, len(p))):
        m = re.search(r"(Malware|Honeypot)[-_ ]?Capture[-_ ]?(\d+)[-_](\d+)", f, re.I)
        if not m: continue
        key = f"{m.group(1).capitalize()}-Capture-{m.group(2)}-{m.group(3)}"
        for s, (_, folder, _) in SCEN.items():
            if folder.endswith(key) and s not in out: out[s] = f
    unmatched = [f for f in files if f.lower().endswith(".csv") and f not in out.values()]
    if len(out) < len(SCEN) and unmatched:
        out.update(identify_by_rows(unmatched, [s for s in SCEN if s not in out]))
    for k, f in FILE_MAP.items():
        key = f"Honeypot-Capture-{str(k)[1:]}-1" if str(k).upper().startswith("H") else f"Malware-Capture-{k}-1"
        for s, (_, folder, _) in SCEN.items():
            if folder.endswith(key): out[s] = f
    return out

def count_lines(path, chunk=1 << 26):
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            n += b.count(b"\n")
    return n

def identify_by_rows(files, todo):
    """Files whose names do not show the capture (e.g. dataset1.csv): match them to the
    IoT-23 captures by their exact number of rows (every capture has a different size).
    Counting all files once takes a few minutes; the result is cached in CACHE_DIR."""
    from scipy.optimize import linear_sum_assignment
    os.makedirs(CACHE_DIR, exist_ok=True)
    cpath = os.path.join(CACHE_DIR, "row_counts.json")
    counts = json.load(open(cpath)) if os.path.exists(cpath) else {}
    for f in files:
        if f not in counts:
            t0 = time.time(); counts[f] = count_lines(f)
            print(f"   counted {os.path.basename(f):16s} {counts[f]:>12,} lines | {os.path.getsize(f) / 1e9:6.2f} GB"
                  f" | {time.time() - t0:.0f}s", flush=True)
            json.dump(counts, open(cpath, "w"))
    n = np.array([counts[f] for f in files], float); tot = np.array([SCEN[s][2] for s in todo], float)
    cost = np.abs(np.log1p(n)[:, None] - np.log1p(tot)[None, :])
    r, c = linear_sum_assignment(cost)
    out = {}
    report("   matched by row count (file rows vs IoT-23 index rows):")
    for i, j in zip(r, c):
        s = todo[j]; out[s] = files[i]
        flag = "" if abs(n[i] - tot[j]) <= 10 else "   <-- CHECK (sizes differ)"   # Zeek copies differ by <= 8 header lines
        report(f"     {os.path.basename(files[i]):16s} {int(n[i]):>12,} -> {SCEN[s][1]:30s} {int(tot[j]):>12,} {SCEN[s][0]}{flag}")
    return out

class Source:
    """Byte-range reader over a local file or an HTTP URL (Range requests)."""
    def __init__(self, path):
        self.path, self.url = path, path.startswith("http")
        if self.url:
            req = urllib.request.Request(path, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r: self.size = int(r.headers.get("Content-Length", 0))
        else:
            self.size = os.path.getsize(path)
    def read(self, off, n):
        if not self.url:
            with open(self.path, "rb") as f: f.seek(off); return f.read(n)
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.path, headers={"Range": f"bytes={off}-{off + n - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                    if r.status == 200 and off > 0: data = data[off:off + n]      # server ignored Range
                    return data
            except Exception as e:
                print(f"     retry {attempt + 1}: {e}"); time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"could not read {self.path}")

NAME_FIX = {"id.orig_h": "orig_h", "id.orig_p": "orig_p", "id.resp_h": "resp_h", "id.resp_p": "resp_p",
            "detailed-label": "detail", "detailed_label": "detail", "detailedlabel": "detail"}

def header_names(first, sep):
    """Column names from a header line (CSV copies); None if the line is data."""
    low = first.lower()
    if first.startswith("#fields"):
        cols = first.split("\t")[1:]
    elif ("label" in low and ("orig" in low or "proto" in low)):
        cols = first.split(sep)
    else:
        return None
    out = []
    for c in cols:
        c = c.strip().strip('"').lower()
        if "tunnel_parents" in c and "label" in c:
            out.append("__merged__")                     # 'tunnel_parents   label   detailed-label' in one column
        else:
            out.append(NAME_FIX.get(c, c.replace("id.", "")))
    return out

def parse_block(text, sep, names, header=None):
    if sep == "\t": text = text.replace("   ", "\t")                 # last 3 Zeek fields use 3 spaces
    lines = [l for l in text.split("\n") if l and not l.startswith("#") and "orig_h" not in l[:200]
             and not (header and "label" in l.lower()[:400] and "proto" in l.lower()[:400])]
    if not lines: return None
    if header is None:
        return pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, names=names,
                           usecols=range(len(names)), na_values=["-", "(empty)"], keep_default_na=False,
                           on_bad_lines="skip", dtype=str, engine="c")
    hn = [h if h else f"col{k}" for k, h in enumerate(header)]
    hn = [h if hn.count(h) == 1 else f"{h}_{k}" for k, h in enumerate(hn)]
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=None, names=hn, usecols=range(len(hn)),
                     na_values=["-", "(empty)"], keep_default_na=False, on_bad_lines="skip", dtype=str, engine="c")
    if "__merged__" in df.columns:
        parts = df["__merged__"].fillna("").str.split(r"\s+", n=2, expand=True).reindex(columns=[0, 1, 2])
        df["tunnel_parents"], df["label"], df["detail"] = parts[0], parts[1], parts[2]
    for c in names:
        if c not in df.columns: df[c] = np.nan
    return df[names]

def read_capture(s, path):
    src = Source(path)
    head = src.read(0, min(src.size, 1 << 20)).decode("latin1", "replace")
    first = next((l for l in head.split("\n") if l and (not l.startswith("#") or l.startswith("#fields"))), "")
    sep = "|" if "|" in first else ("," if first.count(",") > 10 else "\t")
    header = header_names(first, sep) if not first.startswith("#fields") else None
    body = [l for l in head.split("\n")[1:] if l and not l.startswith("#")][:-1]
    avg = max(60, int(np.mean([len(l) + 1 for l in body[:2000]]))) if body else 150
    est_rows = src.size / avg
    if est_rows <= MAX_ROWS_PER_SCEN * 1.05:
        offsets, blen = [0], src.size
    else:
        blen = int(MAX_ROWS_PER_SCEN * avg / N_BLOCKS)
        offsets = [int(k * (src.size - blen) / (N_BLOCKS - 1)) for k in range(N_BLOCKS)]
    parts = []
    for b, off in enumerate(offsets):
        raw = src.read(off, blen).decode("latin1", "replace")
        if off > 0: raw = raw[raw.find("\n") + 1:]                      # drop the cut first line
        if off + blen < src.size: raw = raw[:raw.rfind("\n")]          # drop the cut last line
        d = parse_block(raw, sep, ZEEK_COLS, header)
        if d is None or d.empty: continue
        d["seg"] = b; parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df, len(offsets) > 1, src.size

def synthetic_capture(s, rng):
    fam = SCEN[s][0]; rows = []; t0 = 1.5e9 + s * 1e5
    for h in range(4):
        mal = fam != "Benign" and h < 2; n = int(rng.integers(200, 500))
        ts = t0 + rng.exponential(0.2 if mal else 4, n).cumsum()
        pk = rng.poisson(2 if mal else 9, n) + 1
        rows.append(pd.DataFrame({"ts": ts.astype(str), "orig_h": f"192.168.{s}.{h}",
                                  "resp_h": [f"8.8.{k}.1" for k in rng.integers(0, 200 if mal else 15, n)],
                                  "proto": rng.choice(["tcp", "udp"], n), "service": rng.choice([None, "dns", "http"], n),
                                  "duration": rng.exponential(0.5 if mal else 3, n).astype(str),
                                  "orig_bytes": (pk * 40).astype(str), "resp_bytes": (pk * rng.integers(0, 300 if mal else 900, n)).astype(str),
                                  "conn_state": rng.choice(["S0", "SF", "REJ", "OTH"] if mal else ["SF", "S1", "OTH"], n),
                                  "missed_bytes": "0", "history": rng.choice(["S", "ShAdDaf", "Dd", "ShR"], n),
                                  "orig_pkts": pk.astype(str), "orig_ip_bytes": (pk * 60).astype(str),
                                  "resp_pkts": (pk // 2).astype(str), "resp_ip_bytes": (pk * 50).astype(str),
                                  "label": "Malicious" if mal else "Benign",
                                  "detail": "PartOfAHorizontalPortScan" if mal else None, "seg": 0}))
    return pd.concat(rows, ignore_index=True)

def load_flows():
    if not SMOKE_TEST:
        hits = [h for root in [CACHE_DIR, CACHE_SEARCH_ROOT] for h in
                sorted(glob.glob(os.path.join(root, "**", "iot23_flows_host_seq.pkl"), recursive=True))]
        if hits:
            print(f"Reusing flow cache {hits[0]} (no download needed)"); flows = pd.read_pickle(hits[0])
            set_families(flows); return flows, "host_seq"
    local = {} if SMOKE_TEST else find_local()
    report(f"IoT-23: local files found for {len(local)}/23 captures")
    for s_, f_ in sorted(local.items()): report(f"   {SCEN[s_][1]:30s} <- {f_}")
    if not SMOKE_TEST and len(local) < len(SCEN):
        used = set(local.values())
        other = [f for f in glob.glob(os.path.join(RAW_SEARCH_ROOT, "**", "*.csv"), recursive=True) if f not in used]
        report(f"   captures not found locally: {[SCEN[s_][1] for s_ in SCEN if s_ not in local]}")
        if other:
            report("   CSV files whose name does not show the capture (add them to FILE_MAP):\n      "
                   + "\n      ".join(other[:40]))
    rng = np.random.default_rng(SEED); parts = []
    for s in sorted(SCEN):
        fam, folder, total = SCEN[s]; t0 = time.time()
        if SMOKE_TEST:
            df, sampled, size = synthetic_capture(s, rng), False, 0
        else:
            path = local.get(s) or (f"{BASE_URL}/{folder}/bro/conn.log.labeled" if TRY_DOWNLOAD and not local else None)
            if path is None: report(f"  {folder}: not found, skipped"); continue
            try:
                df, sampled, size = read_capture(s, path)
            except Exception as e:
                report(f"  {folder}: FAILED ({e}), skipped"); continue
        n_read = len(df)
        lab = df["label"].astype(str).str.strip().str.lower()
        y = np.where(lab.str.startswith("malicious"), 1, np.where(lab.str.startswith("benign"), 0, -1))
        df = df[y >= 0].copy(); df["y"] = y[y >= 0]
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce"); df = df.dropna(subset=["ts"])
        for c in NUMS: df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        for c in ["proto", "service", "conn_state", "history"]: df[c] = df[c].fillna("-").astype(str)
        df["scen"] = s; df["fam"] = fam
        df["pos"] = df["ts"].rank(method="first", pct=True).values
        df["hkey"] = df["seg"].astype(str) + "|" + df["orig_h"].astype(str)
        df = df.sort_values(["hkey", "ts"], kind="mergesort")
        same = df["hkey"].values[1:] == df["hkey"].values[:-1]
        dt = np.r_[np.nan, np.diff(df["ts"].values)]; dt[1:][~same] = np.nan
        df["dt_prev"] = dt.astype(np.float32)
        sd = np.r_[False, df["resp_h"].values[1:] == df["resp_h"].values[:-1]]; sd[1:][~same] = False
        df["same_dst_prev"] = sd.astype(np.float32)
        df["host_pos"] = df.groupby("hkey", sort=False).cumcount().values
        tgt = np.zeros(len(df), bool)
        for c in (0, 1):
            ii = np.where(df["y"].values == c)[0]
            tgt[rng.choice(ii, size=min(MAX_PER_SCEN_CLASS, len(ii)), replace=False)] = True
        df["target"] = tgt
        keep = ["scen", "fam", "y", "pos", "host_pos", "dt_prev", "same_dst_prev", "target", "detail",
                "proto", "service", "conn_state", "history"] + NUMS
        df = df[keep].reset_index(drop=True)
        for c in ["fam", "detail", "proto", "service", "conn_state", "history"]: df[c] = df[c].astype("category")
        parts.append(df)
        report(f"  {s:2d} {folder:30s} {fam:11s}: read {n_read:>8,} flows"
               + (f" ({N_BLOCKS} blocks of {total:,})" if sampled else "")
               + f" | benign {int((df.y == 0).sum()):>7,} malicious {int((df.y == 1).sum()):>7,} | targets {int(tgt.sum()):,}"
               + f" | {time.time() - t0:.0f}s")
    flows = pd.concat(parts, ignore_index=True)
    for c in ["fam", "detail", "proto", "service", "conn_state", "history"]: flows[c] = flows[c].astype(str).astype("category")
    os.makedirs(CACHE_DIR, exist_ok=True)
    flows.to_pickle(os.path.join(CACHE_DIR, f"iot23_flows_host_seq{'_smoke' if SMOKE_TEST else ''}.pkl"))
    mal = flows[flows.y == 1]
    lines = [f"  {f:11s} {dict(g['detail'].astype(str).value_counts().head(3))}"
             for f, g in mal.groupby(mal["fam"].astype(str))]
    report("Top detailed labels of malicious flows per family:\n" + "\n".join(lines))
    set_families(flows)
    return flows, "host_seq"

def set_families(flows):
    global FAMILIES
    t = flows[flows.target & (flows.y == 1)].groupby("fam", observed=True).size()
    FAMILIES = [f for f in dict.fromkeys(v[0] for v in SCEN.values())
                if f != "Benign" and t.get(f, 0) >= (A_MIN_ATTACK if not SMOKE_TEST else 50)]
    report(f"Design A test families (>= {A_MIN_ATTACK} malicious targets): {FAMILIES}")

HIST = "ShADadFfRrTtWw^"
class FlowEncoder:
    def __init__(self, mode, min_count=20): self.mode, self.min_count = mode, min_count
    def fit(self, df):
        vc = lambda c: df[c].astype(str).value_counts()
        self.proto = [k for k, v in vc("proto").items() if v >= self.min_count]
        self.service = [k for k, v in vc("service").items() if v >= self.min_count][:15]
        self.state = [k for k, v in vc("conn_state").items() if v >= self.min_count]
        return self
    def transform(self, df):
        g = lambda c: np.nan_to_num(df[c].values.astype(np.float64), nan=0.0).clip(0, None)
        dur, ob, rb, mb = g("duration"), g("orig_bytes"), g("resp_bytes"), g("missed_bytes")
        op, oib, rp, rib = g("orig_pkts"), g("orig_ip_bytes"), g("resp_pkts"), g("resp_ip_bytes")
        cols = {"log_dur": np.log1p(dur), "log_orig_bytes": np.log1p(ob), "log_resp_bytes": np.log1p(rb),
                "log_missed": np.log1p(mb), "log_orig_pkts": np.log1p(op), "log_resp_pkts": np.log1p(rp),
                "log_orig_ip_bytes": np.log1p(oib), "log_resp_ip_bytes": np.log1p(rib),
                "orig_bpp": np.log1p(oib / np.maximum(op, 1)), "resp_bpp": np.log1p(rib / np.maximum(rp, 1)),
                "byte_ratio": oib / np.maximum(oib + rib, 1), "pkt_ratio": op / np.maximum(op + rp, 1),
                "log_pkt_rate": np.log1p((op + rp) / (dur + 1e-3)),
                "dur_missing": df["duration"].isna().values.astype(float),
                "bytes_missing": df["orig_bytes"].isna().values.astype(float)}
        dt = df["dt_prev"].values.astype(np.float64)
        cols["log_dt_prev"] = np.where(np.isnan(dt), -1.0, np.log1p(np.clip(dt, 0, None)))
        cols["first_of_host"] = np.isnan(dt).astype(float)
        cols["same_dst_prev"] = df["same_dst_prev"].values
        h = df["history"].astype(str).replace("-", "")
        cols["hist_len"] = np.log1p(h.str.len().values.astype(float))
        for ch in HIST: cols[f"hist_{ch}"] = h.str.contains(ch, regex=False).values.astype(float)
        for name, col, vocab in [("proto", "proto", self.proto), ("service", "service", self.service),
                                 ("state", "conn_state", self.state)]:
            v = df[col].astype(str).values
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
    fam, tgt = flows["fam"].astype(str).values, flows["target"].values
    honey = fam == "Benign"
    pr = flows.groupby(["scen", "y"])["pos"].rank(method="first", pct=True).values
    base = []
    if RUN_A and len(FAMILIES) >= 3:
        h_tr, h_va, h_te = honey & (pr < SPLIT[0]), honey & (pr >= SPLIT[0]) & (pr < SPLIT[1]), honey & (pr >= SPLIT[1])
        for i, f in enumerate(FAMILIES):
            v = FAMILIES[(i + 1) % len(FAMILIES)]
            fit = (~honey & ~np.isin(fam, [f, v])) | h_tr
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                         "val": np.where(((fam == v) | h_va) & tgt)[0], "test": np.where(((fam == f) | h_te) & tgt)[0],
                         "note": f"unseen test family {f}, val family {v}, train other captures + benign honeypots"})
    if RUN_B:
        fit = pr < SPLIT[0]
        base.append({"exp": "B_temporal", "design": "B", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                     "val": np.where((pr >= SPLIT[0]) & (pr < SPLIT[1]) & tgt)[0],
                     "test": np.where((pr >= SPLIT[1]) & tgt)[0],
                     "note": f"temporal: per capture+class first {SPLIT[0]:.0%} train, next val, last {1 - SPLIT[1]:.0%} test"})
    out = []
    for k, sd in enumerate(SEEDS):                  # all first-seed runs first (they tune)
        for E in base:
            out.append({**E, "base": E["exp"], "exp": E["exp"] if k == 0 else f"{E['exp']}_s{sd}",
                        "seed": sd, "ctx": "seq", "note": E["note"] + f" | seed {sd}"})
    if CONTEXT_MODELS:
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
            tl += loss.item() * len(idx); n += len(idx); iters += 1
        model.eval(); vl, logits = 0.0, []
        with torch.no_grad():
            for i in range(0, len(Xva), 8192):
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    lo = model(Xva[i:i + 8192]).float()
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
            print(f"     {name}: diverged at epoch {ep}, restored best weights, lr halved", flush=True)
            wait = 0; continue
        if vm > best_mcc + 1e-6 or (abs(vm - best_mcc) <= 1e-6 and vl < best_vl):
            best_mcc, best_vl, best_ep, wait = vm, vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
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
    sc = StandardScaler().fit(F[E["fit_rows"]])
    F = np.clip(sc.transform(F), -10, 10).astype(np.float32)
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
    if RESUME_FROM and os.path.isdir(RESUME_FROM):
        shutil.copytree(RESUME_FROM, OUT_DIR, dirs_exist_ok=True)
        print(f"Resumed files from {RESUME_FROM}")
    res_path, tune_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "tuning.csv")
    set_seed(SEED)
    flows, mode = load_flows()
    report(f"INPUT MODE: {mode} | labelled flows {len(flows):,} | targets {int(flows.target.sum()):,}")
    t_ = flows.target.values
    report(pd.crosstab([flows["scen"].values[t_], flows["fam"].astype(str).values[t_]], flows["y"].values[t_],
                       rownames=["scen", "fam"], colnames=["y"]).to_string())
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
        todo = [m for m in all_models if (E["exp"], m) not in done and m in E.get("models", all_models)]
        if not todo: print(f"{E['exp']}: done, skipping"); continue
        CUR_SEED = E.get("seed", SEED)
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
        sub_t = sub[:min(TREE_TUNE_ROWS, len(sub))]                 # tree tuning subsample
        flat = lambda a: a.reshape(len(a), -1)

        for name in todo:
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
                    Xs = torch.from_numpy(Xtr[sub]).to(DEVICE)
                    ys = torch.from_numpy(ytr[sub].astype(np.float32)).to(DEVICE)
                    Xv = torch.from_numpy(Xva).to(DEVICE)
                    yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                for k, cfg in enumerate(cands):
                    if is_deep:
                        m, _, _ = train_deep(name, cfg, Xs, ys, Xv, yv, TUNE_EPOCHS, 3, weighted, log=False)
                        s_ = score_for_tuning(yva, predict_deep(m, Xv)); del m
                    else:
                        m = make_tree(name, cfg, ytr[sub_t], weighted).fit(flat(Xtr[sub_t]), ytr[sub_t])
                        s_ = score_for_tuning(yva, m.predict_proba(flat(Xva))[:, 1]); del m
                    scores.append(s_)
                    trials.append({"exp": tune_exp, "model": name, "trial": k,
                                   "config": json.dumps(cfg), "val_mcc": s_})
                    pd.DataFrame(trials).to_csv(tune_path, index=False)
                best_cfg = cands[int(np.argmax(scores))]
                if is_deep: del Xs, ys, Xv, yv
            tune_time = time.perf_counter() - t_tune

            hist = None
            if is_deep:
                Xt = torch.from_numpy(Xtr).to(DEVICE); yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
                Xv = torch.from_numpy(Xva).to(DEVICE); yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                model, info, hist = train_deep(name, best_cfg, Xt, yt, Xv, yv, MAX_EPOCHS, PATIENCE, weighted)
                del Xt, yt
                pv = predict_deep(model, Xv); del Xv, yv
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
                pv = model.predict_proba(flat(Xva))[:, 1]
                t0 = time.perf_counter(); p = model.predict_proba(flat(Xte))[:, 1]; infer = time.perf_counter() - t0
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
                per.append({"model": m, "scenario": int(sc), "family": SCEN[int(sc)][0],
                            **{f"vt_{a}": b for a, b in metrics(z["y"][k], z["p"][k], t).items()}})
            if m != PROPOSED:
                a = (zp["p"] >= float(zp["thr"])) == zp["y"]; b = (z["p"] >= t) == z["y"]
                n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
                pv_ = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                mcn.append({"comparison": f"{PROPOSED} vs {m}", "proposed_right_other_wrong": n01,
                            "proposed_wrong_other_right": n10, "p_value_exact": pv_})
        pd.DataFrame(per).to_csv(os.path.join(OUT_DIR, "per_scenario_B.csv"), index=False)
        pd.DataFrame(mcn).to_csv(os.path.join(OUT_DIR, "mcnemar_B.csv"), index=False)
        print("\nDesign B (first seed), MCC at validation threshold per test scenario:")
        print(pd.DataFrame(per).pivot_table(index="model", columns="scenario", values="vt_mcc").round(2))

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
        print(f"\nMean rank on {metric} over the families (1 = best):"); print(rk.round(2))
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

