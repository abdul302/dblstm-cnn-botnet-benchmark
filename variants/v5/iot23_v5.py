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
CONTEXT_COLS = ["log_dt_prev", "first_of_host", "same_dst_prev"]
DESIGN_NAMES = {"A": "unseen malware family", "B": "temporal split, all captures seen"}
def GROUP_NAME(code): return f"{SCEN[code][1].replace('CTU-IoT-Malware-Capture-', 'M').replace('CTU-Honeypot-Capture-', 'H')}-{SCEN[code][0]}"
FAMILIES = []                        # filled after loading (families with enough malicious flows)

SKIP_EXT = (".pcap", ".pcapng", ".zip", ".gz", ".tgz", ".tar", ".7z", ".md", ".html", ".json", ".png", ".jpg", ".pdf")

def capture_of(path):
    """Capture code from a file path, e.g. .../CTU-IoT-Malware-Capture-34-1/bro/conn.log.labeled -> 1."""
    m = re.search(r"(?i)(malware|honeypot)?[-_ ]?capture[-_ ](\d+)[-_ ](\d+)", path)
    if not m: return None
    kind = "Honeypot" if (m.group(1) or "").lower() == "honeypot" or (
        m.group(1) is None and "honeypot" in path.lower()) else "Malware"
    for s, (_, folder, _) in SCEN.items():
        if folder.endswith(f"{kind}-Capture-{m.group(2)}-{m.group(3)}"): return s
    return None

def count_lines(path, chunk=1 << 26):
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            n += b.count(b"\n")
    return n

def identify_by_rows(files, todo):
    """Files whose names do not show the capture (e.g. dataset1.csv) are matched to the
    IoT-23 captures by row count (every capture has a different size; copies differ by
    at most the 8 Zeek header lines). Counts are cached in CACHE_DIR."""
    from scipy.optimize import linear_sum_assignment
    os.makedirs(CACHE_DIR, exist_ok=True); cpath = os.path.join(CACHE_DIR, "row_counts.json")
    counts = json.load(open(cpath)) if os.path.exists(cpath) else {}
    for f in files:
        if f not in counts:
            t0 = time.time(); counts[f] = count_lines(f); json.dump(counts, open(cpath, "w"))
            print(f"   counted {os.path.basename(f):16s} {counts[f]:>12,} lines | {time.time() - t0:.0f}s", flush=True)
    n = np.array([counts[f] for f in files], float); tot = np.array([SCEN[s][2] for s in todo], float)
    r, c = linear_sum_assignment(np.abs(np.log1p(n)[:, None] - np.log1p(tot)[None, :]))
    out = {}; report("   matched by row count (file rows vs IoT-23 index rows):")
    for i, j in zip(r, c):
        s = todo[j]; out[s] = files[i]
        flag = "" if abs(n[i] - tot[j]) <= 10 else "   <-- CHECK (sizes differ)"
        report(f"     {os.path.basename(files[i]):16s} {int(n[i]):>12,} -> {SCEN[s][1]:30s} {int(tot[j]):>12,} {SCEN[s][0]}{flag}")
    return out

def find_local():
    """Search IOT23_DIR (all sub-folders) first, then RAW_SEARCH_ROOT, for one Zeek
    conn.log.labeled file per capture. A file named *conn.log.labeled* wins; otherwise
    the largest plain-text file of that capture folder is used."""
    cands = {}
    roots = [r for r in [IOT23_DIR, RAW_SEARCH_ROOT] if r and os.path.isdir(r)]
    for root in roots:
        pats = ["*"] if root == IOT23_DIR else ["*conn.log.labeled*"]
        for pat in pats:
            for f in glob.glob(os.path.join(root, "**", pat), recursive=True):
                if os.path.isdir(f) or f.lower().endswith(SKIP_EXT): continue
                s = capture_of(f)
                if s is None: continue
                score = (root == IOT23_DIR, "conn.log.labeled" in os.path.basename(f).lower(), os.path.getsize(f))
                if s not in cands or score > cands[s][0]: cands[s] = (score, f)
        if root == IOT23_DIR and cands: break
    out = {s: f for s, (_, f) in cands.items()}
    if len(out) < len(SCEN) and os.path.isdir(IOT23_DIR):          # e.g. dataset1.csv ... dataset23.csv
        rest = [f for f in sorted(glob.glob(os.path.join(IOT23_DIR, "**", "*"), recursive=True))
                if os.path.isfile(f) and f.lower().endswith((".csv", ".labeled", ".log", ".txt"))
                and f not in out.values()]
        if rest: out.update(identify_by_rows(rest, [s for s in SCEN if s not in out]))
    for s in sorted(out): print(f"  found capture {SCEN[s][1]:30s} -> {out[s]} ({os.path.getsize(out[s]) / 1e6:,.0f} MB)")
    miss = [SCEN[s][1] for s in SCEN if s not in out]
    if miss: print(f"  NOT found locally: {miss}" + (" (will try download)" if TRY_DOWNLOAD else ""))
    gz = glob.glob(os.path.join(IOT23_DIR, "**", "*.gz"), recursive=True) if os.path.isdir(IOT23_DIR) else []
    if gz and miss: print(f"  NOTE: {len(gz)} compressed .gz files were skipped; Kaggle datasets are normally unpacked.")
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
    report(f"IoT-23: local conn.log.labeled copies found for {len(local)}/23 captures")
    rng = np.random.default_rng(SEED); parts = []
    for s in sorted(SCEN):
        fam, folder, total = SCEN[s]; t0 = time.time()
        if SMOKE_TEST:
            df, sampled, size = synthetic_capture(s, rng), False, 0
        else:
            path = local.get(s) or (f"{BASE_URL}/{folder}/bro/conn.log.labeled" if TRY_DOWNLOAD else None)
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

def base_experiments(flows):
    fam, tgt, scen = flows["fam"].astype(str).values, flows["target"].values, flows["scen"].values
    honey = fam == "Benign"
    pr = flows.groupby(["scen", "y"])["pos"].rank(method="first", pct=True).values
    base = []
    if RUN_A and len(FAMILIES) >= 3:
        h_tr, h_va, h_te = honey & (pr < SPLIT[0]), honey & (pr >= SPLIT[0]) & (pr < SPLIT[1]), honey & (pr >= SPLIT[1])
        for i, f in enumerate(FAMILIES):
            v = FAMILIES[(i + 1) % len(FAMILIES)]
            fit = ~honey & ~np.isin(fam, [f, v]) | h_tr
            base.append({"exp": f"A_{f}", "design": "A", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                         "val": np.where(((fam == v) | h_va) & tgt)[0], "test": np.where(((fam == f) | h_te) & tgt)[0],
                         "note": f"unseen test family {f}, val family {v}, train other captures + benign honeypots"})
    if RUN_B:
        fit = pr < SPLIT[0]
        base.append({"exp": "B_temporal", "design": "B", "fit_rows": np.where(fit)[0], "train": np.where(fit & tgt)[0],
                     "val": np.where((pr >= SPLIT[0]) & (pr < SPLIT[1]) & tgt)[0], "test": np.where((pr >= SPLIT[1]) & tgt)[0],
                     "note": f"temporal: per capture+class first {SPLIT[0]:.0%} train, next val, last {1 - SPLIT[1]:.0%} test"})
    return base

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
