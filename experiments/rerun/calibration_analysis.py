# =============================================================================
#  Calibration analysis for the reruns (CPU only, runs in a few minutes).
#  Input: the unzipped output folders of nbaiot_seeds.py, ctu13_rerun.py and
#  cicids2017_rerun.py (each has per_run/*.npz with test p,y and validation pv,yv).
#  For every run it computes, on the TEST set:
#    ECE (15 equal-width bins), Brier score, MCC at 0.5
#  for the raw model and after recalibration fitted on the VALIDATION set only:
#    Platt scaling (logistic regression on the logit) and isotonic regression.
#  Outputs (OUT): calibration_runs.csv, calibration_summary.csv,
#  reliability_<dataset>_<design>.pdf (raw probabilities, proposed vs RF vs XGBoost).
#  Usage: python calibration_analysis.py <out_dir> <run_dir> [<run_dir> ...]
# =============================================================================
import os, sys, glob, re, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import matthews_corrcoef, brier_score_loss
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def ece(y, p, bins=15):
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1); out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out * 100

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def recal(pv, yv, p):
    out = {"raw": p}
    if len(np.unique(yv)) == 2:
        lr = LogisticRegression(C=1e6).fit(logit(pv)[:, None], yv); out["platt"] = lr.predict_proba(logit(p)[:, None])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, yv); out["isotonic"] = iso.predict(p)
    return out

def dataset_of(path):
    s = path.lower()
    return "N-BaIoT" if "nbaiot" in s else "CTU-13" if "ctu" in s else "CICIDS2017" if "cic" in s else "IoT-23" if "iot" in s else "?"

def main(out, dirs):
    os.makedirs(out, exist_ok=True); rows = []; rel = {}
    for d in dirs:
        ds = dataset_of(d)
        for f in sorted(glob.glob(os.path.join(d, "**", "per_run", "*.npz"), recursive=True)):
            z = np.load(f, allow_pickle=True)
            if "pv" not in z: continue
            stem = os.path.basename(f)[:-4]
            m = re.match(r"^((?:A|B1|B2|B)_[A-Za-z0-9]+(?:_to_[a-z]+)?)(?:_s(\d+))?(?:_noctx)?_(.+)$", stem)
            if not m or "_noctx" in stem: continue
            block, seed, model = m.group(1), int(m.group(2) or 42), m.group(3).replace("_", " ")
            y, p, yv, pv = z["y"].astype(int), z["p"].astype(float), z["yv"].astype(int), z["pv"].astype(float)
            for kind, q in recal(pv, yv, p).items():
                rows.append({"dataset": ds, "block": block, "design": block.split("_")[0][0], "seed": seed, "model": model,
                             "calibration": kind, "ece": ece(y, q), "brier": brier_score_loss(y, q) * 100,
                             "mcc_05": matthews_corrcoef(y, (q >= 0.5).astype(int)) * 100, "prevalence": y.mean() * 100})
            rel.setdefault((ds, block.split("_")[0][0], model), []).append((y, p))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "calibration_runs.csv"), index=False)
    # mean over seeds per block, then over blocks
    s = (df.groupby(["dataset", "design", "model", "calibration", "block"])[["ece", "brier", "mcc_05"]].mean()
           .groupby(["dataset", "design", "model", "calibration"]).mean().round(2))
    s.to_csv(os.path.join(out, "calibration_summary.csv")); print(s.to_string())
    # reliability diagrams (raw probabilities, pooled over blocks and seeds)
    for (ds, des) in sorted({(k[0], k[1]) for k in rel}):
        fig, ax = plt.subplots(figsize=(4, 4)); ax.plot([0, 1], [0, 1], "k:", lw=1)
        for mdl, st in [("Parallel-DBLSTM-CNN-v1", "-o"), ("Parallel-DBLSTM-CNN", "-o"), ("Random Forest", "-s"), ("XGBoost", "-^")]:
            if (ds, des, mdl) not in rel: continue
            y = np.concatenate([a for a, _ in rel[(ds, des, mdl)]]); p = np.concatenate([b for _, b in rel[(ds, des, mdl)]])
            e = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, e[1:-1]), 0, 9)
            xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() > 50]
            ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 50]
            ax.plot(xs, ys, st, ms=3, label="DBLSTM-CNN" if "DBLSTM" in mdl else mdl)
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed botnet share"); ax.set_title(f"{ds}, design {des}")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(out, f"reliability_{ds}_{des}.pdf")); plt.close(fig)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
