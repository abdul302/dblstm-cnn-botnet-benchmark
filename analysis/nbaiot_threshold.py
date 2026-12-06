# N-BaIoT design B (3 seeds): threshold sensitivity and calibration from the saved probabilities.
# Input: per_run/*.npz of nbaiot_seeds.py (test p,y; validation pv,yv). Run once on the unzipped output:
#   python nbaiot_threshold.py <unzipped nbaiot_seeds folder>
# Writes results/nbaiot_threshold_runs.csv and tables/nbaiot_thr.tex. Without an argument it only rebuilds the
# table from results/nbaiot_threshold_runs.csv.
import os, sys, glob, re, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
CSV = os.path.join(R, "nbaiot_threshold_runs.csv")
def ece(y, p, bins=15):
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()) * 100
if len(sys.argv) > 1:
    from sklearn.metrics import matthews_corrcoef as mcc, brier_score_loss
    from sklearn.linear_model import LogisticRegression
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    rows = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "**", "per_run", "*.npz"), recursive=True)):
        m = re.match(r"^(B[12])_[a-z]+_to_[a-z]+(?:_s(\d+))?_(.+)\.npz$", os.path.basename(f))
        if not m: continue
        z = np.load(f); y, p, yv, pv = z["y"], z["p"], z["yv"], z["pv"]
        ts = np.unique(np.quantile(pv, np.linspace(0, 1, 201)))
        thr = max(ts, key=lambda t: mcc(yv, (pv >= t).astype(int)))
        pl = LogisticRegression(C=1e6).fit(lg(pv)[:, None], yv).predict_proba(lg(p)[:, None])[:, 1]
        rows.append({"block": m.group(1), "seed": int(m.group(2) or 42), "model": m.group(3).replace("_", " "),
                     "mcc_05": mcc(y, (p >= .5).astype(int)) * 100, "val_thr": thr, "mcc_vt": mcc(y, (p >= thr).astype(int)) * 100,
                     "mcc_platt": mcc(y, (pl >= .5).astype(int)) * 100, "ece_raw": ece(y, p), "ece_platt": ece(y, pl),
                     "brier_raw": brier_score_loss(y, p) * 100, "brier_platt": brier_score_loss(y, pl) * 100})
    pd.DataFrame(rows).to_csv(CSV, index=False)
D = pd.read_csv(CSV)
G = D.groupby(["block", "model"]).mean(numeric_only=True)
ORDER = ["Parallel-DBLSTM-CNN", "LSTM", "CNN", "BiLSTM-only", "LSTM-CNN", "Random Forest", "Decision Tree", "XGBoost"]
NAMES = {"Parallel-DBLSTM-CNN": r"\textbf{DBLSTM--CNN (proposed)}", "CNN": "CNN branch only", "BiLSTM-only": "BiLSTM branch only",
         "LSTM-CNN": "Parallel LSTM--CNN"}
cols = [("mcc_05", "MCC $\\tau{=}0.5$", 1), ("mcc_vt", "MCC val.\\ $\\tau$", 1), ("mcc_platt", "MCC Platt", 1),
        ("ece_raw", "ECE", -1), ("ece_platt", "ECE Platt", -1)]
L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
     r"\caption{N-BaIoT design B, mean over three seeds: MCC at the default threshold, at the threshold that maximises "
     r"validation MCC, and after Platt scaling fitted on the validation data; expected calibration error (ECE, 15 bins) "
     r"before and after Platt scaling. All in \%. Validation data are a held-out attack type of the training family "
     r"(B1: Gafgyt UDP; B2: Mirai UDP-plain), never the test family. Bold = best in the column.}", r"\label{tab:nbaiot_thr}",
     r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{l" + "r" * 10 + "}", r"\toprule",
     r" & \multicolumn{5}{c}{B1: Gafgyt$\rightarrow$Mirai} & \multicolumn{5}{c}{B2: Mirai$\rightarrow$Gafgyt} \\",
     r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}", "Model & " + " & ".join(h for _, h, _ in cols) * 1 + " & " + " & ".join(h for _, h, _ in cols) + r" \\", r"\midrule"]
for m in ORDER:
    cells = []
    for b in ["B1", "B2"]:
        for c, _, sgn in cols:
            v = G.loc[(b, m), c]; col = G.loc[b][c]
            best = col.max() if sgn > 0 else col.min()
            s = f"{v:.1f}"; cells.append(r"\textbf{" + s + "}" if round(v, 1) == round(best, 1) else s)
    L.append(NAMES.get(m, m) + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
open(os.path.join(T, "nbaiot_thr.tex"), "w").write("\n".join(L))
print(G.round(2).to_string())
