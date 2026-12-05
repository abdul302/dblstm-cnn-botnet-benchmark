# =============================================================================
#  Hybrid DBLSTM-CNN + XGBoost (late fusion), built from SAVED predictions.
#  -----------------------------------------------------------------------------
#  No retraining, CPU only, a few minutes. Works for any dataset run with the
#  v3-style scripts (ctu13_v3_final.py, cicids2017_leakfree.py), because each
#  saved run (per_run/<exp>_<model>.npz) holds the validation predictions (pv,
#  yv) and the test predictions (p, y) of the same rows.
#
#  For every experiment and seed:
#    p_hybrid = w * p_deep + (1 - w) * p_xgb
#  w in {0, 0.1, ..., 1} is chosen on the VALIDATION set only (lowest log-loss),
#  then the validation-MCC threshold is chosen, exactly like the other models.
#  Test labels are used only for the final metrics. w is reported per run.
#  The hybrid is pre-declared for the proposed v2 model and the thesis v1
#  model; apply the same script to every dataset so the comparison is fair.
#
#  Kaggle: "Add Input" -> the output of the dataset run(s). Set RUN_DIRS (or
#  leave [] to search /kaggle/input for folders that contain per_run/). Run.
#  Outputs (OUT_DIR): hybrid_results.csv, summary_A.csv, summary_B.csv,
#  stats_A.csv (Wilcoxon over families), mcnemar_B.csv, weights.csv.
# =============================================================================
import os, glob, re
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef,
                             roc_auc_score, average_precision_score, confusion_matrix, log_loss)
from scipy.stats import wilcoxon, binomtest

RUN_DIRS = []            # e.g. ["/kaggle/input/<cicids-output>/cicids2017"]; [] = auto-search
SEARCH_ROOT = "/kaggle/input"
OUT_DIR = "/kaggle/working/hybrid"
DEEP = ["Parallel-DBLSTM-CNN-v2", "Parallel-DBLSTM-CNN-v1"]
TREE = "XGBoost"
WEIGHTS = np.round(np.linspace(0, 1, 11), 2)

def safe(s): return s.replace(" ", "_")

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

def val_threshold(yv, pv):
    grid = np.unique(np.r_[np.linspace(0.01, 0.99, 99), np.quantile(pv, np.linspace(0.005, 0.995, 199))])
    best_t, best_m = 0.5, -2
    for t in grid:
        m = matthews_corrcoef(yv, (pv >= t).astype(int))
        if m > best_m + 1e-9: best_t, best_m = float(t), m
    return best_t

def find_dirs():
    if RUN_DIRS: return RUN_DIRS
    return sorted({os.path.dirname(d) for d in glob.glob(os.path.join(SEARCH_ROOT, "**", "per_run"), recursive=True)})

def npz_index(dirs):
    idx = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "per_run", "*.npz")):
            idx.setdefault(os.path.basename(f), f)            # first directory wins
    return idx

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dirs = find_dirs(); print("result folders:", dirs)
    idx = npz_index(dirs)
    base_rows = []
    for d in dirs:
        rp = os.path.join(d, "results.csv")
        if os.path.exists(rp): base_rows.append(pd.read_csv(rp))
    base = pd.concat(base_rows, ignore_index=True).drop_duplicates(["exp", "model"]) if base_rows else pd.DataFrame()
    exps = sorted({re.sub(rf"_{re.escape(safe(TREE))}\.npz$", "", k) for k in idx if k.endswith(f"_{safe(TREE)}.npz")})
    exps = [e for e in exps if not e.endswith("_noctx")]
    rows, wts = [], []
    for e in exps:
        zt = np.load(idx[f"{e}_{safe(TREE)}.npz"])
        if "pv" not in zt: print(f"{e}: no validation predictions saved (old script) -> skipped"); continue
        for dm in DEEP:
            k = f"{e}_{safe(dm)}.npz"
            if k not in idx: continue
            zd = np.load(idx[k])
            if not (np.array_equal(zd["y"], zt["y"]) and np.array_equal(zd["yv"], zt["yv"])):
                print(f"{e}: {dm} and {TREE} rows differ -> skipped"); continue
            yv = zd["yv"]; losses = []
            for w in WEIGHTS:
                pv = np.clip(w * zd["pv"] + (1 - w) * zt["pv"], 1e-6, 1 - 1e-6)
                losses.append(log_loss(yv, pv, labels=[0, 1]))
            w = float(WEIGHTS[int(np.argmin(losses))])
            pv = w * zd["pv"] + (1 - w) * zt["pv"]; p = w * zd["p"] + (1 - w) * zt["p"]
            thr = val_threshold(yv, pv)
            name = f"Hybrid({dm.replace('Parallel-DBLSTM-CNN-', 'DBLSTM-CNN-')}+XGB)"
            b = base[(base["exp"] == e) & (base["model"] == TREE)] if len(base) else pd.DataFrame()
            r = {"exp": e, "base": b["base"].iloc[0] if len(b) and "base" in b else re.sub(r"_s\d+$", "", e),
                 "design": b["design"].iloc[0] if len(b) else e[0], "model": name, "deep_weight": w,
                 **metrics(zd["y"], p), **{f"vt_{a}": v for a, v in metrics(zd["y"], p, thr).items()
                                         if a not in ("roc_auc", "pr_auc")},
                 "val_threshold": thr, "val_mcc_05": matthews_corrcoef(yv, (pv >= 0.5).astype(int)) * 100,
                 "val_mcc_vt": matthews_corrcoef(yv, (pv >= thr).astype(int)) * 100}
            rows.append(r); wts.append({"exp": e, "model": name, "deep_weight": w})
            np.savez_compressed(os.path.join(OUT_DIR, f"{e}_{safe(name)}.npz"), p=p, y=zd["y"], pv=pv, yv=yv, thr=thr,
                                scen=zd["scen"] if "scen" in zd else np.zeros(len(p)))
            print(f"{e:22s} {name:28s} w_deep {w:.1f} | MCC {r['mcc']:6.2f} | MCC@val-thr {r['vt_mcc']:6.2f} | "
                  f"PR-AUC {r['pr_auc']:6.2f}")
    H = pd.DataFrame(rows); H.to_csv(os.path.join(OUT_DIR, "hybrid_results.csv"), index=False)
    pd.DataFrame(wts).to_csv(os.path.join(OUT_DIR, "weights.csv"), index=False)
    if H.empty: print("No hybrid rows: check RUN_DIRS"); return
    allr = pd.concat([base[[c for c in base.columns if c in H.columns or c in ("ctx",)]], H], ignore_index=True)
    if "ctx" in allr: allr = allr[allr["ctx"].fillna("seq") == "seq"]
    allr["base"] = allr["base"].fillna(allr["exp"].str.replace(r"_s\d+$", "", regex=True))
    keys = ["mcc", "vt_mcc", "accuracy", "precision", "recall", "f1", "fpr", "fnr", "roc_auc", "pr_auc"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for des in ["A", "B"]:
        d = allr[allr["design"] == des]
        if d.empty: continue
        per = d.groupby(["base", "model"])[keys].mean().reset_index()
        s = (per if des == "A" else d).groupby("model")[keys].agg(["mean", "std"])
        s.columns = [f"{a}_{b}" for a, b in s.columns]
        s = s.sort_values("mcc_mean", ascending=False); s.to_csv(os.path.join(OUT_DIR, f"summary_{des}.csv"))
        print("=" * 76); print(f"DESIGN {des} (MCC at 0.5 first)"); print(s[[c for c in s if c.endswith("_mean")]].round(2))
        if des == "A":
            T = per.pivot_table(index="base", columns="model", values="mcc")
            st = []
            for h in [c for c in T if c.startswith("Hybrid")]:
                for c in T:
                    if c == h or T[[h, c]].isna().any().any(): continue
                    diff = T[h] - T[c]
                    w = wilcoxon(T[h], T[c]) if np.any(diff != 0) and len(diff) >= 5 else None
                    st.append({"test": f"Wilcoxon MCC: {h} vs {c}", "mean_diff": diff.mean(),
                               "wins": int((diff > 0).sum()), "n": len(diff), "p_value": w.pvalue if w else np.nan})
            st = pd.DataFrame(st); st.to_csv(os.path.join(OUT_DIR, "stats_A.csv"), index=False)
            print(st.round(4).to_string(index=False))
    # McNemar on design B, first seed (the experiment name without _sNN)
    mc = []
    bexp = sorted({e for e in H["exp"] if e.startswith("B_") and not re.search(r"_s\d+$", e)})
    for e in bexp:
        for h in H[H["exp"] == e]["model"]:
            zh = np.load(os.path.join(OUT_DIR, f"{e}_{safe(h)}.npz"))
            for m in [TREE] + DEEP:
                k = f"{e}_{safe(m)}.npz"
                if k not in idx: continue
                z = np.load(idx[k]); a = (zh["p"] >= 0.5) == zh["y"]; b = (z["p"] >= 0.5) == z["y"]
                n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
                mc.append({"exp": e, "comparison": f"{h} vs {m}", "hybrid_right_other_wrong": n01,
                           "hybrid_wrong_other_right": n10,
                           "p_value": binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0})
    if mc:
        mc = pd.DataFrame(mc); mc.to_csv(os.path.join(OUT_DIR, "mcnemar_B.csv"), index=False)
        print(mc.round(5).to_string(index=False))

if __name__ == "__main__":
    main()
