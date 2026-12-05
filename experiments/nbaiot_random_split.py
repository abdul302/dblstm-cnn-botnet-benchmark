# =============================================================================
#  Leak-free benchmark: Parallel DBLSTM-CNN vs. baselines on N-BaIoT
#  -----------------------------------------------------------------------------
#  Run on Kaggle with GPU (Settings -> Accelerator -> GPU T4 x1 or P100).
#
#  What makes this leak-free (the order matters):
#    1. Load, clean, drop duplicate / conflicting rows    (no statistics learned)
#    2. StratifiedKFold(5) on REAL rows                   -> test fold untouched
#    3. Inside each fold, using the TRAINING part only:
#         - hold out a validation set (early stopping / LR schedule only)
#         - fit the scaler
#         - (optional) fit feature selection
#         - apply SMOTE
#    4. Evaluate every model on the same real, unseen test fold.
#
#  All deep models share the same optimiser, batch size, epoch budget,
#  early-stopping rule and device, so training time and convergence are
#  directly comparable. Tree models receive the same SMOTE-balanced rows.
#
#  Outputs (in OUT_DIR):
#    fold_results.csv       one row per (model, fold): metrics + timing
#    summary.csv            mean and std over folds per model
#    histories.json         per-epoch train/val loss and epoch time
#    oof_predictions.npz    out-of-fold predictions (for McNemar tests)
#    significance.csv       McNemar test: proposed vs. each baseline
#    confusion_matrices.json  pooled confusion matrix per model
#    per_run/               predictions + loss history of every (model, fold)
#
#  If the notebook stops or hangs: run the script again with the same OUT_DIR.
#  It is saved after every model and continues where it stopped.
#  No pip install needed (a built-in SMOTE is used if imbalanced-learn fails).
# =============================================================================

import os, glob, json, time, random, math, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score, confusion_matrix)
from scipy.stats import chi2

# imbalanced-learn often breaks on Kaggle because its version does not match
# the installed scikit-learn ("No module named sklearn.utils._metadata_requests").
# We try it, and if it fails we use an equivalent built-in SMOTE (Chawla et al.,
# 2002: k=5 neighbours, x_new = x_i + lambda * (x_j - x_i)). No install needed.
try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_SRC = "imbalanced-learn"
except Exception as _e:
    from sklearn.neighbors import NearestNeighbors

    class SMOTE:
        def __init__(self, k_neighbors=5, random_state=None):
            self.k, self.rs = k_neighbors, random_state
        def fit_resample(self, X, y):
            rng = np.random.default_rng(self.rs)
            counts = np.bincount(y)
            minority, n_new = int(np.argmin(counts)), int(counts.max() - counts.min())
            Xm = X[y == minority]
            if n_new == 0 or len(Xm) < 2:
                return X, y
            k = min(self.k, len(Xm) - 1)
            nn_idx = NearestNeighbors(n_neighbors=k + 1).fit(Xm).kneighbors(
                Xm, return_distance=False)[:, 1:]
            base = rng.integers(0, len(Xm), n_new)
            nbr = nn_idx[base, rng.integers(0, k, n_new)]
            lam = rng.random((n_new, 1)).astype(X.dtype)
            Xs = Xm[base] + lam * (Xm[nbr] - Xm[base])
            return (np.vstack([X, Xs]),
                    np.concatenate([y, np.full(n_new, minority, dtype=y.dtype)]))
    _SMOTE_SRC = f"built-in (imbalanced-learn unavailable: {type(_e).__name__})"
print(f"SMOTE implementation: {_SMOTE_SRC}")

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_ROOT = "/kaggle/input"            # searched recursively for FILES below
OUT_DIR = "/kaggle/working/nbaiot_results"

# Same eight capture files as in the paper (Section 3.2). Label from filename.
FILES = {
    "1.benign.csv": 0, "3.benign.csv": 0, "4.benign.csv": 0, "5.benign.csv": 0,
    "1.gafgyt.combo.csv": 1, "3.gafgyt.combo.csv": 1,
    "4.mirai.ack.csv": 1, "5.mirai.ack.csv": 1,
}

SEED = 42
N_FOLDS = 5
VAL_FRACTION = 0.10          # of the training part, for early stopping only
USE_SMOTE = True             # SMOTE on the training part of each fold only
FEATURE_SELECTION_K = None   # e.g. 40 to keep top-40 RF features (fit per fold)

# Deep-model training budget (identical for every deep model)
BATCH_SIZE = 512
MAX_EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5                 # early stopping on validation loss
CONVERGE_TOL = 0.05          # "converged" = first epoch with val loss <= (1+tol)*best

# Models to run. Remove names to shorten the run.
DEEP_MODELS = ["Parallel-DBLSTM-CNN",   # proposed
               "Stacked-DBLSTM-CNN",    # version in the current paper
               "Parallel-LSTM-CNN",     # ablation: no backward direction
               "BiLSTM-only",           # ablation: no CNN branch
               "CNN", "LSTM"]
TREE_MODELS = ["Random Forest", "Decision Tree"]          # add "XGBoost" if wanted
PROPOSED = "Parallel-DBLSTM-CNN"

MAX_RESTARTS = 2             # divergence guard (see train_deep)
VERBOSE_EPOCHS = True        # False = print one line per model instead of per epoch

# Resume: results are saved after EVERY model. If the notebook stops, just run
# the script again with the same OUT_DIR and it skips what is already done.
# Put model names here to delete their saved results and run them again.
FORCE_RERUN = []             # e.g. ["LSTM"]

SMOKE_TEST = False           # True = run on small synthetic data to test the code

# ----------------------------------------------------------------------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if DEVICE.type != "cuda" and not SMOKE_TEST:
    print("WARNING: no GPU found. Enable a GPU accelerator before reporting times.")

def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

# ----------------------------------------------------------------------------
# 1. Load and clean (no statistics are learned here)
# ----------------------------------------------------------------------------
def find_file(name):
    hits = glob.glob(os.path.join(DATA_ROOT, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {DATA_ROOT}")
    return hits[0]

def load_data():
    if SMOKE_TEST:
        rng = np.random.default_rng(SEED)
        n, d = 6000, 115
        y = (rng.random(n) < 0.45).astype(int)
        X = rng.normal(size=(n, d)) + y[:, None] * rng.normal(0.4, 0.2, size=d)
        return X.astype(np.float32), y, [f"f{i}" for i in range(d)]

    parts = []
    for name, label in FILES.items():
        df = pd.read_csv(find_file(name))
        df["__label"] = label
        print(f"Loaded {name}: {df.shape[0]:,} rows, label={label}")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    feat_cols = [c for c in df.columns if c != "__label"]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    n0 = len(df)
    # rows whose features appear with BOTH labels are ambiguous -> drop all copies
    g = df.groupby(feat_cols, sort=False)["__label"].transform("nunique")
    df = df[g == 1]
    n1 = len(df)
    # exact duplicates would let the same flow sit in train and test -> keep one
    df = df.drop_duplicates()
    n2 = len(df)
    print(f"Rows after NaN/inf removal: {n0:,}; after dropping conflicting rows: "
          f"{n1:,}; after dropping duplicates: {n2:,}")
    X = df[feat_cols].values.astype(np.float32)
    y = df["__label"].values.astype(int)
    print(f"Class counts (real rows): benign={np.sum(y==0):,}, attack={np.sum(y==1):,}")
    return X, y, feat_cols

# ----------------------------------------------------------------------------
# 2. Models. Input: (batch, n_features) -> treated as a sequence of n_features
#    steps with one channel. NOTE: the "sequence" is the feature vector, not a
#    sequence of flows; the paper must state this.
# ----------------------------------------------------------------------------
class ConvBranch(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU())
        self.out_dim = 2 * ch
    def forward(self, x):                     # x: (B, L, 1)
        h = self.net(x.transpose(1, 2))       # (B, ch, L)
        return torch.cat([h.amax(-1), h.mean(-1)], dim=1)

class RNNBranch(nn.Module):
    def __init__(self, hidden=64, layers=2, bidirectional=True, in_dim=1):
        super().__init__()
        self.rnn = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True,
                           bidirectional=bidirectional, dropout=0.2)
        self.out_dim = hidden * (2 if bidirectional else 1)
        self.bi = bidirectional
    def forward(self, x):                     # x: (B, L, in_dim)
        _, (h, _) = self.rnn(x)
        return torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]

class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, 1))
    def forward(self, z):
        return self.net(z).squeeze(1)

class ParallelNet(nn.Module):
    """CNN branch and (Bi)LSTM branch read the same input side by side;
    their outputs are concatenated (late fusion)."""
    def __init__(self, bidirectional=True):
        super().__init__()
        self.cnn = ConvBranch()
        self.rnn = RNNBranch(bidirectional=bidirectional)
        self.head = Head(self.cnn.out_dim + self.rnn.out_dim)
    def forward(self, x):
        return self.head(torch.cat([self.cnn(x), self.rnn(x)], 1))

class StackedNet(nn.Module):
    """CNN -> MaxPool -> BiLSTM (the stacked version described in the paper)."""
    def __init__(self, ch=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, ch, 3, padding=1),
                                  nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(2))
        self.rnn = RNNBranch(in_dim=ch, bidirectional=True)
        self.head = Head(self.rnn.out_dim)
    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)   # (B, L/2, ch)
        return self.head(self.rnn(h))

class SingleBranch(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.b = branch
        self.head = Head(branch.out_dim)
    def forward(self, x):
        return self.head(self.b(x))

def build(name):
    if name == "Parallel-DBLSTM-CNN": return ParallelNet(bidirectional=True)
    if name == "Parallel-LSTM-CNN":   return ParallelNet(bidirectional=False)
    if name == "Stacked-DBLSTM-CNN":  return StackedNet()
    if name == "BiLSTM-only":         return SingleBranch(RNNBranch(bidirectional=True))
    if name == "LSTM":                return SingleBranch(RNNBranch(bidirectional=False))
    if name == "CNN":                 return SingleBranch(ConvBranch())
    raise ValueError(name)

# ----------------------------------------------------------------------------
# 3. Training with identical budget for every deep model
# ----------------------------------------------------------------------------
def loader(X, y, shuffle):
    ds = TensorDataset(torch.from_numpy(X[:, :, None]), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False,
                      num_workers=0, pin_memory=(DEVICE.type == "cuda"))
    # num_workers=0: data is already in memory; worker processes can deadlock on Kaggle

@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    out = []
    for xb, _ in loader(X, np.zeros(len(X)), False):
        out.append(torch.sigmoid(model(xb.to(DEVICE, non_blocking=True))).float().cpu())
    return torch.cat(out).numpy()

def train_deep(name, Xtr, ytr, Xva, yva):
    set_seed(SEED)
    model = build(name).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    # balanced training set after SMOTE -> pos_weight = neg/pos (1.0 if balanced)
    pw = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], device=DEVICE)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    tr_loader, va_loader = loader(Xtr, ytr, True), loader(Xva, yva, False)

    hist = {"train_loss": [], "val_loss": [], "epoch_time_s": []}
    best, best_state, best_ep, wait, iters, restarts = math.inf, None, 0, 0, 0, 0
    sync(); t_start = time.perf_counter()
    for ep in range(1, MAX_EPOCHS + 1):
        sync(); t0 = time.perf_counter()
        model.train(); tl, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(xb); n += len(xb); iters += 1
        model.eval(); vl, m = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += lossf(model(xb), yb).item() * len(xb); m += len(xb)
        sync(); et = time.perf_counter() - t0
        tl, vl = tl / n, vl / m
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["epoch_time_s"].append(et)
        sched.step(vl)
        if VERBOSE_EPOCHS:
            print(f"   {name:20s} ep {ep:02d} | train {tl:.4f} | val {vl:.4f} | {et:6.1f}s", flush=True)
        # Divergence guard (same rule for every model): if the loss jumps back to
        # chance level (~0.693) after the model had learned, restore the best
        # weights, halve the learning rate and continue. Counted in "restarts".
        if (best < 0.25 and vl > 0.5 and best_state is not None
                and restarts < MAX_RESTARTS):
            restarts += 1
            model.load_state_dict(best_state)
            for g in opt.param_groups:
                g["lr"] *= 0.5
            print(f"   {name:20s} ep {ep:02d} diverged (val {vl:.4f}); restored best "
                  f"weights, lr -> {opt.param_groups[0]['lr']:.2e}", flush=True)
            wait = 0
            continue
        if vl < best - 1e-6:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    sync(); train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)

    vls = np.array(hist["val_loss"])
    conv_ep = int(np.argmax(vls <= (1 + CONVERGE_TOL) * best)) + 1
    info = {"n_params": n_params, "epochs_run": len(vls), "best_epoch": best_ep,
            "epochs_to_converge": conv_ep,
            "time_to_converge_s": float(np.sum(hist["epoch_time_s"][:conv_ep])),
            "train_time_s": train_time,
            "mean_epoch_time_s": float(np.mean(hist["epoch_time_s"])),
            "iterations": iters, "best_val_loss": best, "restarts": restarts}
    return model, info, hist

def train_tree(name, Xtr, ytr):
    if name == "Random Forest":
        m = RandomForestClassifier(n_estimators=150, max_depth=16, n_jobs=-1, random_state=SEED)
    elif name == "Decision Tree":
        m = DecisionTreeClassifier(max_depth=12, random_state=SEED)
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                          subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                          device="cuda" if DEVICE.type == "cuda" else "cpu",
                          random_state=SEED, eval_metric="logloss")
    t0 = time.perf_counter(); m.fit(Xtr, ytr); t = time.perf_counter() - t0
    return m, {"train_time_s": t}

# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, yhat) * 100,
            "precision": precision_score(y, yhat, zero_division=0) * 100,
            "recall": recall_score(y, yhat, zero_division=0) * 100,
            "f1": f1_score(y, yhat, zero_division=0) * 100,
            "fpr": fp / max(fp + tn, 1) * 100, "fnr": fn / max(fn + tp, 1) * 100,
            "mcc": matthews_corrcoef(y, yhat) * 100,
            "roc_auc": roc_auc_score(y, p) * 100,
            "pr_auc": average_precision_score(y, p) * 100,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def mcnemar(y, a, b):
    """Exact-continuity McNemar on correct/incorrect of two classifiers."""
    ca, cb = (a == y), (b == y)
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if n01 + n10 == 0:
        return n01, n10, 0.0, 1.0
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return n01, n10, stat, float(chi2.sf(stat, 1))

# ----------------------------------------------------------------------------
# 5. Main loop
# ----------------------------------------------------------------------------
def safe(name):
    return name.replace(" ", "_")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pred_dir = os.path.join(OUT_DIR, "per_run")      # one file per (model, fold)
    os.makedirs(pred_dir, exist_ok=True)
    res_path = os.path.join(OUT_DIR, "fold_results.csv")
    set_seed(SEED)
    X, y, feat_cols = load_data()
    all_models = DEEP_MODELS + TREE_MODELS

    # ---- resume: load what is already done ----
    rows = pd.read_csv(res_path).to_dict("records") if os.path.exists(res_path) else []
    if FORCE_RERUN:
        rows = [r for r in rows if r["model"] not in FORCE_RERUN]
        pd.DataFrame(rows).to_csv(res_path, index=False)
    # a run counts as done only if its prediction file exists (needed for McNemar)
    rows = [r for r in rows if os.path.exists(
        os.path.join(pred_dir, f"{safe(r['model'])}_fold{int(r['fold'])}.npz"))]
    done = {(r["model"], int(r["fold"])) for r in rows}
    if done:
        print(f"Resuming: {len(done)} (model, fold) runs already saved in {res_path}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X, y))                     # deterministic (fixed seed)
    t_all = time.perf_counter()

    for fold, (tr_idx, te_idx) in enumerate(folds, 1):
        todo = [m for m in all_models if (m, fold) not in done]
        if not todo:
            print(f"Fold {fold}: all models already done, skipping"); continue
        print("=" * 72); print(f"Fold {fold}/{N_FOLDS}: train {len(tr_idx):,} | test {len(te_idx):,} (real rows)")
        print(f"   to run: {todo}", flush=True)
        Xtr, ytr, Xte, yte = X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]
        Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=VAL_FRACTION,
                                              stratify=ytr, random_state=SEED)
        scaler = MinMaxScaler().fit(Xtr)                       # training part only
        Xtr, Xva, Xte = [np.clip(scaler.transform(a), -5, 5).astype(np.float32)
                         for a in (Xtr, Xva, Xte)]

        if FEATURE_SELECTION_K:                                # training part only
            sel = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1,
                                         random_state=SEED).fit(Xtr, ytr)
            keep = np.argsort(sel.feature_importances_)[::-1][:FEATURE_SELECTION_K]
            Xtr, Xva, Xte = Xtr[:, keep], Xva[:, keep], Xte[:, keep]
            print("   selected:", [feat_cols[i] for i in keep[:10]], "...")

        if USE_SMOTE:                                          # training part only
            before = np.bincount(ytr)
            Xtr, ytr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
            Xtr = Xtr.astype(np.float32)
            print(f"   SMOTE on training part: {before.tolist()} -> {np.bincount(ytr).tolist()}")
        print(f"   test fold (real, untouched): {np.bincount(yte).tolist()}", flush=True)

        for name in todo:
            hist = None
            if name in DEEP_MODELS:
                model, info, hist = train_deep(name, Xtr, ytr, Xva, yva)
                sync(); t0 = time.perf_counter(); p = predict_proba(model, Xte); sync()
                del model
                if DEVICE.type == "cuda": torch.cuda.empty_cache()
            else:
                model, info = train_tree(name, Xtr, ytr)
                t0 = time.perf_counter(); p = model.predict_proba(Xte)[:, 1]
                info["iterations"] = None
            info["infer_ms_per_1k_flows"] = (time.perf_counter() - t0) / len(Xte) * 1e6
            r = {"model": name, "fold": fold, **metrics(yte, p), **info}
            # save immediately: predictions, history, and the results row
            np.savez_compressed(os.path.join(pred_dir, f"{safe(name)}_fold{fold}.npz"),
                                idx=te_idx, p=p)
            if hist is not None:
                with open(os.path.join(pred_dir, f"{safe(name)}_fold{fold}_history.json"), "w") as f:
                    json.dump(hist, f)
            rows.append(r)
            pd.DataFrame(rows).to_csv(res_path, index=False)
            it = f" | iters {r['iterations']}" if r.get("iterations") else ""
            ep = (f" | epochs {r['epochs_run']} (best {r['best_epoch']}, converged {r['epochs_to_converge']})"
                  if name in DEEP_MODELS else "")
            print(f"   >> {name:20s} acc {r['accuracy']:.2f} | f1 {r['f1']:.2f} | "
                  f"fpr {r['fpr']:.3f} | train {r['train_time_s']:.1f}s{ep}{it} | saved", flush=True)

    # ---- summary (built from the saved files, so it also works after a resume) ----
    df = pd.DataFrame(rows)
    df = df[df["model"].isin(all_models)]
    missing = [(m, k) for m in all_models for k in range(1, N_FOLDS + 1)
               if not ((df["model"] == m) & (df["fold"] == k)).any()]
    if missing:
        print(f"Not finished yet, missing runs: {missing}"); return
    order = {m: i for i, m in enumerate(all_models)}
    df = df.sort_values(["model", "fold"], key=lambda c: c.map(order) if c.name == "model" else c)
    num = [c for c in df.columns if c not in ("model", "fold") and pd.api.types.is_numeric_dtype(df[c])]
    summ = df.groupby("model", sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(os.path.join(OUT_DIR, "summary.csv"))

    oof, histories = {}, {}
    for m in all_models:
        oof[m] = np.full(len(y), np.nan)
        for k in range(1, N_FOLDS + 1):
            d = np.load(os.path.join(pred_dir, f"{safe(m)}_fold{k}.npz"))
            oof[m][d["idx"]] = d["p"]
            hp = os.path.join(pred_dir, f"{safe(m)}_fold{k}_history.json")
            if os.path.exists(hp):
                histories[f"{m}|fold{k}"] = json.load(open(hp))
    with open(os.path.join(OUT_DIR, "histories.json"), "w") as f:
        json.dump(histories, f)
    np.savez_compressed(os.path.join(OUT_DIR, "oof_predictions.npz"), y=y,
                        **{safe(k): v for k, v in oof.items()})

    # ---- pooled confusion matrices and McNemar tests (each real row tested once) ----
    cms, sig = {}, []
    yhat = {m: (oof[m] >= 0.5).astype(int) for m in all_models}
    for m in all_models:
        cms[m] = confusion_matrix(y, yhat[m], labels=[0, 1]).tolist()
    for m in all_models:
        if m == PROPOSED: continue
        n01, n10, stat, pval = mcnemar(y, yhat[PROPOSED], yhat[m])
        sig.append({"baseline": m, "proposed_right_baseline_wrong": n01,
                    "proposed_wrong_baseline_right": n10, "chi2": stat, "p_value": pval})
    pd.DataFrame(sig).to_csv(os.path.join(OUT_DIR, "significance.csv"), index=False)
    with open(os.path.join(OUT_DIR, "confusion_matrices.json"), "w") as f:
        json.dump(cms, f, indent=1)

    cols = ["accuracy_mean", "accuracy_std", "precision_mean", "recall_mean", "f1_mean",
            "fpr_mean", "mcc_mean", "pr_auc_mean", "train_time_s_mean", "mean_epoch_time_s_mean",
            "epochs_to_converge_mean", "time_to_converge_s_mean", "iterations_mean",
            "infer_ms_per_1k_flows_mean"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("=" * 72); print("SUMMARY (mean over folds)")
    print(summ[[c for c in cols if c in summ.columns]].round(4))
    print("\nMcNemar: proposed vs. baselines"); print(pd.DataFrame(sig).round(5))
    print(f"\nTotal wall time this session: {time.perf_counter() - t_all:.1f}s | results in {OUT_DIR}")

if __name__ == "__main__":
    main()
