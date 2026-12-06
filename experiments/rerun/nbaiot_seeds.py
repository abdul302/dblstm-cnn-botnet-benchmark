# =============================================================================
#  N-BaIoT design B (Gafgyt->Mirai, Mirai->Gafgyt) with 3 SEEDS  (RERUN, Dec 2026)
#  -----------------------------------------------------------------------------
#  Same data sample, splits, models and training loop as the paper run
#  (nbaiot_crossdevice.py). Changes: design A is skipped (already 9 devices),
#  XGBoost on, design B is repeated with training seeds 42, 43, 44 (the data
#  sample and the test set stay the same; hyper-parameters are tuned on seed 42
#  and reused), and every run saves test AND validation probabilities
#  (per_run/*.npz: p, y, pv, yv) for calibration analysis.
#
#  HOW TO RUN: Kaggle, GPU T4, add the N-BaIoT dataset (mkashifn/nbaiot-dataset),
#  paste into one cell, "Save Version" -> "Save & Run All (Commit)".
#  Then Output tab -> download nbaiot_seeds.zip and upload it here.
#  Expected time: about 1-1.5 h (Random Forest is most of it).
# =============================================================================
import shutil
import os, re, glob, json, time, math, random, warnings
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
from scipy.stats import friedmanchisquare, wilcoxon

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_DIR = "/kaggle/input/datasets/mkashifn/nbaiot-dataset"
OUT_DIR = "/kaggle/working/nbaiot_seeds"
CACHE = "/kaggle/working/nbaiot_sample_cache.npz"   # sampled data, reused on resume

SEED = 42
SEEDS = [42, 43, 44]               # training seeds for design B (tuning on the first)
CUR_SEED = SEED
MAX_ROWS_PER_ATTACK_FILE = 8000    # random rows per attack file (keeps time order)
MAX_ROWS_PER_BENIGN_FILE = 50000   # benign is the minority class; keep up to this
BENIGN_TEST_FRACTION = 0.30        # design B: last 30% of benign (in time) -> test

RUN_A = False                      # leave-one-device-out
RUN_B = True                       # unseen attack family (both directions)
A_DEVICES = list(range(1, 10))     # test devices for design A

DEEP_MODELS = ["Parallel-DBLSTM-CNN",   # proposed
               "LSTM-CNN",              # same parallel model, unidirectional LSTM
               "CNN", "LSTM",
               "BiLSTM-only"]           # ablation: no CNN branch (remove to save time)
TREE_MODELS = ["Random Forest", "Decision Tree"]
USE_XGBOOST = True                 # set True to add XGBoost to TREE_MODELS
PROPOSED = "Parallel-DBLSTM-CNN"

# Tuning budget: identical for every model
N_TRIALS = 5                       # random configs per model, plus the default one
TUNE_ROWS = 200_000                # training rows used during tuning (subsample)
TUNE_EPOCHS = 8

# Final training (identical for every deep model)
BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 5
CONVERGE_TOL = 0.05                # converged = first epoch with val loss <= 1.05 * best
MAX_RESTARTS = 2
USE_AMP = True
VERBOSE_EPOCHS = False

FORCE_RERUN = []                   # model names to delete and run again
SMOKE_TEST = False                 # True = synthetic data, to test the code

if USE_XGBOOST and "XGBoost" not in TREE_MODELS:
    TREE_MODELS = TREE_MODELS + ["XGBoost"]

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

# ----------------------------------------------------------------------------
# 1. Load (sample each file, keep time order) and build the 5 x 23 layout
# ----------------------------------------------------------------------------
LAMBDAS = ["L0.01", "L0.1", "L1", "L3", "L5"]       # longest -> shortest window

def window_layout(cols):
    """Return an index array (5, 23) mapping columns to (window, statistic)."""
    stat_names, table = [], {}
    for j, c in enumerate(cols):
        m = re.search(r"_(L0\.01|L0\.1|L1|L3|L5)_", c)
        if not m:
            return fallback_layout(len(cols), c)
        lam = m.group(1)
        stat = c.replace(f"_{lam}_", "_")
        if stat not in stat_names: stat_names.append(stat)
        table[(lam, stat)] = j
    assert len(stat_names) == 23, f"expected 23 statistics, found {len(stat_names)}"
    return np.array([[table[(lam, s)] for s in stat_names] for lam in LAMBDAS]), stat_names

def fallback_layout(n, bad):
    """Original UCI column order: MI_dir(3 stats), H(3), HH(7), HH_jit(3), HpHp(7),
    each block listed for windows L5, L3, L1, L0.1, L0.01."""
    assert n == 115, f"expected 115 features, got {n}"
    print(f"NOTE: column '{bad}' has no window tag; using the original N-BaIoT column order.")
    idx, start, stats = np.zeros((5, 23), dtype=int), 0, 0
    for k in [3, 3, 7, 3, 7]:
        for w in range(5):                       # file order L5..L0.01 -> rows 4..0
            for j in range(k):
                idx[4 - w, stats + j] = start + w * k + j
        start += 5 * k; stats += k
    return idx, [f"stat{j}" for j in range(23)]

def synthetic_data():
    rng = np.random.default_rng(SEED)
    s3, s7 = ["weight", "mean", "variance"], ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]
    cols = [f"{g}_{l}_{s}" for g, st in [("MI_dir", s3), ("H", s3), ("HH", s7), ("HH_jit", s3), ("HpHp", s7)]
            for l in ["L5", "L3", "L1", "L0.1", "L0.01"] for s in st]       # original UCI order
    rows = []
    for d in range(1, 10):
        shift = rng.normal(0, 0.3, 115)
        for fam, atks in [("benign", ["benign"]), ("gafgyt", ["combo", "udp"]),
                          ("mirai", ["ack", "udpplain"] if d not in (3, 7) else [])]:
            for a in atks:
                n = 400
                base = rng.normal(0, 1, (n, 115)) + shift
                if fam != "benign": base += (1.0 if fam == "gafgyt" else 0.8)
                for i in range(n):
                    rows.append((base[i], d, fam, a, i / n))
    X = np.stack([r[0] for r in rows]).astype(np.float32) * 50
    meta = pd.DataFrame({"dev": [r[1] for r in rows], "fam": [r[2] for r in rows],
                         "atk": [r[3] for r in rows], "pos": [r[4] for r in rows]})
    return X, meta, cols

def load_data():
    if SMOKE_TEST:
        return synthetic_data()
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        print(f"Loaded cached sample from {CACHE}")
        return z["X"], pd.DataFrame(z["meta"].item()), list(z["cols"])
    rng = np.random.default_rng(SEED)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    pat = re.compile(r"^(\d)\.(benign|gafgyt|mirai)\.?(\w*)\.csv$")
    Xs, metas, cols = [], [], None
    for f in files:
        m = pat.match(os.path.basename(f))
        if not m: continue                       # skips README/features/device_info
        dev, fam, atk = int(m.group(1)), m.group(2), (m.group(3) or "benign")
        df = pd.read_csv(f, dtype=np.float32)
        if cols is None: cols = list(df.columns)
        df = df[cols]
        cap = MAX_ROWS_PER_BENIGN_FILE if fam == "benign" else MAX_ROWS_PER_ATTACK_FILE
        n = len(df)
        keep = np.sort(rng.choice(n, size=min(cap, n), replace=False))   # time order kept
        Xs.append(df.values[keep]); del df
        metas.append(pd.DataFrame({"dev": dev, "fam": fam, "atk": atk, "pos": keep / n}))
        print(f"  {os.path.basename(f):28s} rows {n:>9,} -> kept {len(keep):>7,}", flush=True)
    X = np.vstack(Xs).astype(np.float32); meta = pd.concat(metas, ignore_index=True)
    ok = np.isfinite(X).all(1); X, meta = X[ok], meta[ok].reset_index(drop=True)
    np.savez_compressed(CACHE, X=X, meta=np.array(meta.to_dict("list"), dtype=object),
                        cols=np.array(cols))
    return X, meta, cols

def clean(X, meta):
    df = pd.DataFrame(X); df["__y"] = (meta["fam"] != "benign").astype(int).values
    feat = list(range(X.shape[1]))
    conflict = df.groupby(feat, sort=False)["__y"].transform("nunique") > 1
    dup = df.duplicated(subset=feat, keep="first")
    keep = (~conflict & ~dup).values
    print(f"Rows: {len(X):,} | conflicting {conflict.sum():,} | duplicates {dup.sum():,} "
          f"| kept {keep.sum():,}")
    return X[keep], meta[keep].reset_index(drop=True)

# ----------------------------------------------------------------------------
# 2. Experiments: index sets for train / validation / test
# ----------------------------------------------------------------------------
def experiments(meta):
    dev, fam, atk, pos = meta["dev"].values, meta["fam"].values, meta["atk"].values, meta["pos"].values
    ben = fam == "benign"
    out = []
    if RUN_A:
        devs = sorted(set(dev))
        for d in A_DEVICES:
            if d not in devs: continue
            v = devs[(devs.index(d) + 1) % len(devs)]          # validation device
            out.append({"exp": f"A_dev{d}", "design": "A",
                        "train": np.where((dev != d) & (dev != v))[0],
                        "val": np.where(dev == v)[0], "test": np.where(dev == d)[0],
                        "note": f"test device {d}, validation device {v}"})
    if RUN_B:
        split = 1 - BENIGN_TEST_FRACTION
        ben_tr = ben & (pos < split - 0.10); ben_va = ben & (pos >= split - 0.10) & (pos < split)
        ben_te = ben & (pos >= split)
        mirai_devs = np.isin(dev, sorted(set(dev[fam == "mirai"])))
        for name, tr_f, te_f, val_atk, te_devs in [
                ("B1_gafgyt_to_mirai", "gafgyt", "mirai", "udp", mirai_devs),
                ("B2_mirai_to_gafgyt", "mirai", "gafgyt", "udpplain", np.ones_like(ben))]:
            tr_att = fam == tr_f
            out.append({"exp": name, "design": "B",
                        "train": np.where(ben_tr | (tr_att & (atk != val_atk)))[0],
                        "val": np.where(ben_va | (tr_att & (atk == val_atk)))[0],
                        "test": np.where((ben_te & te_devs) | (fam == te_f))[0],
                        "note": f"train {tr_f}, validate on {tr_f}.{val_atk}, test {te_f}"})
    return out

# ----------------------------------------------------------------------------
# 3. Models. Input (B, 5, 23).
# ----------------------------------------------------------------------------
class ConvBranch(nn.Module):
    def __init__(self, c_in, filters, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(c_in, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU(),
                                 nn.Conv1d(filters, filters, k, padding=k // 2), nn.BatchNorm1d(filters), nn.ReLU())
        self.out_dim = 2 * filters
    def forward(self, x):                        # (B, T, F) -> conv over time steps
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
    if name == "LSTM-CNN":            return Net([cnn(), rnn(False)], cfg["dropout"])
    if name == "BiLSTM-only":         return Net([rnn(True)], cfg["dropout"])
    if name == "LSTM":                return Net([rnn(False)], cfg["dropout"])
    if name == "CNN":                 return Net([cnn()], cfg["dropout"])
    raise ValueError(name)

# Search spaces (same size for every model; first entry = default config)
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
# 4. Training
# ----------------------------------------------------------------------------
def to_seq(X2d, layout):
    return X2d[:, layout]                         # (N, 5, 23)

@torch.no_grad()
def predict_deep(model, X):
    model.eval(); out = []
    for i in range(0, len(X), 8192):
        xb = X[i:i + 8192]
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out.append(torch.sigmoid(model(xb).float()))
    return torch.cat(out).cpu().numpy()

def train_deep(name, cfg, Xtr, ytr, Xva, yva, max_epochs, patience, log=True):
    """Xtr/Xva: torch tensors on DEVICE, shape (N, 5, 23)."""
    set_seed(CUR_SEED)
    model = build(name, cfg, Xtr.shape[2]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    npos = float(ytr.sum()); nneg = float(len(ytr) - npos)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([nneg / max(npos, 1)], device=DEVICE))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    hist = {"train_loss": [], "val_loss": [], "epoch_time_s": []}
    best, best_state, best_ep, wait, iters, restarts = math.inf, None, 0, 0, 0, 0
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
        if best < 0.25 and vl > 0.5 and best_state is not None and restarts < MAX_RESTARTS:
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
    model.load_state_dict(best_state)
    vls = np.array(hist["val_loss"])
    conv = int(np.argmax(vls <= (1 + CONVERGE_TOL) * best)) + 1
    info = {"n_params": sum(p.numel() for p in model.parameters()), "epochs_run": len(vls),
            "best_epoch": best_ep, "epochs_to_converge": conv,
            "time_to_converge_s": float(np.sum(hist["epoch_time_s"][:conv])),
            "train_time_s": train_time, "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
            "iterations": iters, "best_val_loss": best, "restarts": restarts}
    return model, info, hist

def make_tree(name, cfg, ytr):
    if name == "Random Forest":
        return RandomForestClassifier(**cfg, class_weight="balanced", n_jobs=-1, random_state=CUR_SEED)
    if name == "Decision Tree":
        return DecisionTreeClassifier(**cfg, class_weight="balanced", random_state=CUR_SEED)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        spw = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1)
        return XGBClassifier(**cfg, scale_pos_weight=spw, tree_method="hist",
                             device="cuda" if DEVICE.type == "cuda" else "cpu",
                             random_state=CUR_SEED, eval_metric="logloss")
    raise ValueError(name)

# ----------------------------------------------------------------------------
# 5. Metrics and statistics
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

# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
def zip_outputs():
    try:
        shutil.make_archive("/kaggle/working/nbaiot_seeds", "zip", OUT_DIR)
    except Exception as e:
        print("zip failed:", e)

def safe(s): return s.replace(" ", "_")

def main():
    os.makedirs(os.path.join(OUT_DIR, "per_run"), exist_ok=True)
    res_path, tune_path = os.path.join(OUT_DIR, "results.csv"), os.path.join(OUT_DIR, "tuning.csv")
    set_seed(SEED)
    X, meta, cols = load_data()
    X, meta = clean(X, meta)
    layout, stat_names = window_layout(cols)
    # fixed (not learned) signed log transform: tames the huge N-BaIoT ranges
    X = (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)
    y = (meta["fam"] != "benign").astype(int).values
    print(f"Data: {len(y):,} flows | benign {np.sum(y == 0):,} | attack {np.sum(y == 1):,}")
    print(meta.groupby(["dev", "fam"]).size().unstack(fill_value=0))

    all_models = DEEP_MODELS + TREE_MODELS
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    trials = pd.read_csv(tune_path).to_dict("records") if os.path.exists(tune_path) else []
    if FORCE_RERUN:
        rows = [r for r in rows if r["model"] not in FORCE_RERUN]
        trials = [t for t in trials if t["model"] not in FORCE_RERUN]
    rows = [r for r in rows if os.path.exists(os.path.join(OUT_DIR, "per_run", f"{r['exp']}_{safe(r['model'])}.npz"))]
    done = {(r["exp"], r["model"]) for r in rows}
    t_all = time.perf_counter()

    global CUR_SEED
    runs = []
    for sd in SEEDS:
        for E0 in experiments(meta):
            E = dict(E0); E["base"] = E0["exp"]; E["seed"] = sd
            if sd != SEEDS[0]: E["exp"] = f"{E0['exp']}_s{sd}"
            runs.append(E)
    for E in runs:
        CUR_SEED = E["seed"]
        todo = [m for m in all_models if (E["exp"], m) not in done]
        if not todo: print(f"{E['exp']}: done, skipping"); continue
        tr, va, te = E["train"], E["val"], E["test"]
        print("=" * 76)
        print(f"{E['exp']} ({E['note']}): train {len(tr):,} | val {len(va):,} | test {len(te):,}")
        print(f"   class counts  train {np.bincount(y[tr], minlength=2).tolist()} | "
              f"val {np.bincount(y[va], minlength=2).tolist()} | test {np.bincount(y[te], minlength=2).tolist()}")
        sc = StandardScaler().fit(X[tr])                       # training rows only
        Xtr2, Xva2, Xte2 = [np.clip(sc.transform(X[i]), -10, 10).astype(np.float32) for i in (tr, va, te)]
        ytr, yva, yte = y[tr], y[va], y[te]
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(tr), size=min(TUNE_ROWS, len(tr)), replace=False)  # tuning subsample

        for name in todo:
            t_tune = time.perf_counter()
            is_deep = name in DEEP_MODELS
            cands = (configs(DEEP_DEFAULT, DEEP_SPACE, SEED) if is_deep
                     else configs(TREE_DEFAULT[name], TREE_SPACE[name], SEED))
            prev = [t for t in trials if t["exp"] == E["base"] and t["model"] == name]   # tuning of the first seed is reused
            if len(prev) >= len(cands):
                best_cfg = json.loads(max(prev, key=lambda t: t["val_mcc"])["config"])
            else:
                scores = []
                if is_deep:
                    Xs = torch.from_numpy(to_seq(Xtr2[sub], layout)).to(DEVICE)
                    ys = torch.from_numpy(ytr[sub].astype(np.float32)).to(DEVICE)
                    Xv = torch.from_numpy(to_seq(Xva2, layout)).to(DEVICE)
                    yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                for k, cfg in enumerate(cands):
                    if is_deep:
                        m, _, _ = train_deep(name, cfg, Xs, ys, Xv, yv, TUNE_EPOCHS, 3, log=False)
                        s = score_for_tuning(yva, predict_deep(m, Xv)); del m
                    else:
                        m = make_tree(name, cfg, ytr[sub]).fit(Xtr2[sub], ytr[sub])
                        s = score_for_tuning(yva, m.predict_proba(Xva2)[:, 1]); del m
                    scores.append(s)
                    trials.append({"exp": E["base"], "model": name, "trial": k,
                                   "config": json.dumps(cfg), "val_mcc": s})
                    pd.DataFrame(trials).to_csv(tune_path, index=False)
                best_cfg = cands[int(np.argmax(scores))]
                if is_deep:
                    del Xs, ys, Xv, yv
            tune_time = time.perf_counter() - t_tune

            # final training on all training rows with the chosen config
            hist = None
            if is_deep:
                Xt = torch.from_numpy(to_seq(Xtr2, layout)).to(DEVICE)
                yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
                Xv = torch.from_numpy(to_seq(Xva2, layout)).to(DEVICE)
                yv = torch.from_numpy(yva.astype(np.float32)).to(DEVICE)
                model, info, hist = train_deep(name, best_cfg, Xt, yt, Xv, yv, MAX_EPOCHS, PATIENCE)
                pv = predict_deep(model, Xv)
                del Xt, yt, Xv, yv
                Xe = torch.from_numpy(to_seq(Xte2, layout)).to(DEVICE)
                predict_deep(model, Xe[:2048])                   # warm-up
                sync(); t0 = time.perf_counter(); p = predict_deep(model, Xe); sync()
                infer = time.perf_counter() - t0
                del model, Xe
                if DEVICE.type == "cuda": torch.cuda.empty_cache()
            else:
                model = make_tree(name, best_cfg, ytr)
                t0 = time.perf_counter(); model.fit(Xtr2, ytr); tt = time.perf_counter() - t0
                info = {"train_time_s": tt, "iterations": None}
                t0 = time.perf_counter(); p = model.predict_proba(Xte2)[:, 1]; infer = time.perf_counter() - t0
                pv = model.predict_proba(Xva2)[:, 1]
                del model
            info["infer_ms_per_1k_flows"] = infer / len(te) * 1e6
            info["tuning_time_s"] = tune_time
            r = {"exp": E["exp"], "base": E["base"], "seed": E["seed"], "design": E["design"], "model": name,
                 **metrics(yte, p), **info,
                 "config": json.dumps(best_cfg)}
            np.savez_compressed(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}.npz"), idx=te, p=p, y=yte,
                                pv=pv, yv=yva)
            if hist is not None:
                with open(os.path.join(OUT_DIR, "per_run", f"{E['exp']}_{safe(name)}_history.json"), "w") as f:
                    json.dump(hist, f)
            rows.append(r); pd.DataFrame(rows).to_csv(res_path, index=False)
            zip_outputs()
            extra = (f" | epochs {r['epochs_run']} (best {r['best_epoch']}, conv {r['epochs_to_converge']})"
                     f" | {r['mean_epoch_time_s']:.1f}s/ep | iters {r['iterations']}" if is_deep else "")
            print(f"   >> {name:20s} F1 {r['f1']:6.2f} | rec {r['recall']:6.2f} | FPR {r['fpr']:6.3f} | "
                  f"MCC {r['mcc']:6.2f} | train {r['train_time_s']:7.1f}s{extra} | saved", flush=True)

    # ---------------- summaries and statistics ----------------
    df = pd.DataFrame(rows)
    keys = ["accuracy", "precision", "recall", "f1", "fpr", "mcc", "pr_auc", "train_time_s",
            "mean_epoch_time_s", "epochs_to_converge", "time_to_converge_s", "iterations",
            "infer_ms_per_1k_flows"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for des in ["A", "B"]:
        d = df[df["design"] == des]
        if d.empty: continue
        s = d.groupby("model", sort=False)[[k for k in keys if k in d]].agg(["mean", "std"])
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s.to_csv(os.path.join(OUT_DIR, f"summary_{des}.csv"))
        print("=" * 76); print(f"DESIGN {des} summary (mean / std over experiments)")
        print(s[[c for c in s.columns if c.endswith("_mean")]].round(3))
        if des == "B":
            print(d[["exp", "model", "f1", "recall", "fpr", "mcc"]].round(2))
            if "base" in d:
                sb = d.groupby(["base", "model"])[["mcc", "recall", "fpr", "pr_auc"]].agg(["mean", "std"]).round(2)
                sb.to_csv(os.path.join(OUT_DIR, "summary_B_seeds.csv")); print(sb)

    A = df[df["design"] == "A"].pivot_table(index="exp", columns="model", values="f1")
    expected_A = len([d for d in A_DEVICES if d in set(meta["dev"])])
    if RUN_A and len(A) == expected_A and A.shape[1] >= 3 and PROPOSED in A:
        A = A.dropna(axis=1)
        stats = [{"test": "Friedman (F1, all models)",
                  "statistic": friedmanchisquare(*[A[c] for c in A]).statistic,
                  "p_value": friedmanchisquare(*[A[c] for c in A]).pvalue}]
        ranks = A.rank(axis=1, ascending=False).mean()
        for c in A:
            if c == PROPOSED: continue
            diff = A[PROPOSED] - A[c]
            w = wilcoxon(A[PROPOSED], A[c]) if np.any(diff != 0) else None
            stats.append({"test": f"Wilcoxon F1: {PROPOSED} vs {c}",
                          "statistic": w.statistic if w else np.nan, "p_value": w.pvalue if w else 1.0,
                          "mean_diff_f1": diff.mean()})
        st = pd.DataFrame(stats); st.to_csv(os.path.join(OUT_DIR, "stats_A.csv"), index=False)
        print("\nMean rank on F1 over devices (1 = best):"); print(ranks.sort_values().round(2))
        print(st.round(5))
    print(f"\nWall time this session: {time.perf_counter() - t_all:.1f}s | results in {OUT_DIR}")

if __name__ == "__main__":
    main()
    zip_outputs()
    print("DONE. Download nbaiot_seeds.zip from the Output tab.")
