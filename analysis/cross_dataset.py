# Cross-dataset comparison (same protocol for every model; no selection of datasets or families).
# Blocks = every held-out test setting: CTU-13 (7 families + official split), CICIDS2017 (6 + temporal),
# N-BaIoT (9 devices + 2 cross-family), IoT-23 (9 families + temporal). Score per block = mean over seeds
# (N-BaIoT: 1 seed). Metrics at threshold 0.5: MCC; threshold-free: PR-AUC.
# Models common to all four datasets: proposed Parallel DBLSTM-CNN (v1), LSTM, CNN, RF, DT, XGBoost.
# (N-BaIoT "CNN" is the CNN-branch model of that script; noted in the paper.)
import re, os, sys, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results") + os.sep
H = R + "logs" + os.sep; OUT = os.path.join(HERE, "..", "results", "cross_dataset"); os.makedirs(OUT, exist_ok=True)
LOGS = {"CTU-13": H + "ctu13_v3_run.log", "CICIDS2017": H + "cicids2017_leakfree_run.log",
        }
NAME = {"Parallel-DBLSTM-CNN-v1": "DBLSTM-CNN", "Parallel-DBLSTM-CNN": "DBLSTM-CNN", "LSTM": "LSTM", "CNN": "CNN",
        "Random Forest": "RF", "Decision Tree": "DT", "XGBoost": "XGBoost"}
rows = []
for ds, p in LOGS.items():
    exp = None
    for line in open(p, encoding="latin1"):
        m = re.match(r"^((?:A|B)_[A-Za-z0-9_]+) \(", line)
        if m: exp = m.group(1); continue
        m = re.match(r"^\s+>> (.+?)\s+MCC\s+(-?[\d.]+) \|.*PR-AUC\s+([\d.]+) \|.*train\s+([\d.]+)s", line)
        if m and exp and not exp.endswith("_noctx"):
            name = m.group(1).strip()
            if name not in NAME: continue
            base = re.sub(r"_s\d+$", "", exp)
            rows.append({"dataset": ds, "block": base, "seed": exp, "model": NAME[name], "mcc": float(m.group(2)),
                         "pr_auc": float(m.group(3)), "train_s": float(m.group(4))})
x = pd.read_csv(R + "ctu13_xgboost_results.csv"); x = x[x.ctx == "seq"]
for _, r in x.iterrows():
    rows.append({"dataset": "CTU-13", "block": r["base"], "seed": r["exp"], "model": "XGBoost", "mcc": r["mcc"],
                 "pr_auc": r["pr_auc"], "train_s": r["train_time_s"]})
io = pd.read_csv(R + "iot23_results.csv"); io = io[io.ctx == "seq"]
for _, r in io.iterrows():
    if r["model"] in NAME:
        rows.append({"dataset": "IoT-23", "block": r["base"], "seed": r["exp"], "model": NAME[r["model"]], "mcc": r["mcc"],
                     "pr_auc": r["pr_auc"], "train_s": r["train_time_s"]})
nb = pd.read_csv(R + "nbaiot_crossdevice_results_with_xgb.csv")
for _, r in nb.iterrows():
    if r["model"] in NAME:
        rows.append({"dataset": "N-BaIoT", "block": r["exp"], "seed": r["exp"], "model": NAME[r["model"]], "mcc": r["mcc"],
                     "pr_auc": r["pr_auc"], "train_s": r["train_time_s"]})
d = pd.DataFrame(rows).drop_duplicates(["dataset", "seed", "model"], keep="first")
B = d.groupby(["dataset", "block", "model"])[["mcc", "pr_auc", "train_s"]].mean().reset_index()
B.to_csv(os.path.join(OUT, "blocks.csv"), index=False)
MODELS = ["DBLSTM-CNN", "LSTM", "CNN", "XGBoost", "RF", "DT"]
cnt = B.groupby(["dataset", "model"]).size().unstack()
print("blocks per dataset/model:\n", cnt[MODELS])
out = []
for met in ["mcc", "pr_auc"]:
    T = B.pivot_table(index=["dataset", "block"], columns="model", values=met)[MODELS].dropna()
    N, k = T.shape
    ranks = T.apply(lambda r: pd.Series(rankdata(-r.values), index=T.columns), axis=1)
    mr = ranks.mean().sort_values()
    fr = friedmanchisquare(*[T[c] for c in T])
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    perds = T.groupby(level=0).mean()
    print(f"\n=== {met.upper()} | {N} blocks | Friedman p = {fr.pvalue:.3g} | Nemenyi CD (0.05) = {cd:.2f}")
    print("mean over all blocks:\n", T.mean().round(2).sort_values(ascending=False).to_string())
    print("mean per dataset:\n", perds.round(2).to_string())
    print("equal-weight dataset average:\n", perds.mean().round(2).sort_values(ascending=False).to_string())
    print("mean rank (1 = best):\n", mr.round(2).to_string())
    ps, oth = [], [m for m in MODELS if m != "DBLSTM-CNN"]
    for m in oth:
        ps.append(wilcoxon(T["DBLSTM-CNN"], T[m]).pvalue)
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
    for m, p_, a_ in zip(oth, ps, adj):
        w = int((T["DBLSTM-CNN"] > T[m]).sum()); l = int((T["DBLSTM-CNN"] < T[m]).sum())
        out.append({"metric": met, "baseline": m, "proposed_mean": T["DBLSTM-CNN"].mean(), "baseline_mean": T[m].mean(),
                    "diff": T["DBLSTM-CNN"].mean() - T[m].mean(), "wins": w, "losses": l, "ties": N - w - l,
                    "p_wilcoxon": p_, "p_holm": a_, "rank_proposed": mr["DBLSTM-CNN"], "rank_baseline": mr[m],
                    "nemenyi_significant": abs(mr["DBLSTM-CNN"] - mr[m]) > cd, "CD": cd, "friedman_p": fr.pvalue, "N": N})
    pd.DataFrame({"mean": T.mean(), "dataset_avg": perds.mean(), "mean_rank": mr}).to_csv(os.path.join(OUT, f"summary_{met}.csv"))
    # CD diagram
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 2.6)); lo, hi = 1, k
    ax.set_xlim(lo - 1.4, hi + 1.4); ax.set_ylim(0, 1); ax.invert_xaxis(); ax.axis("off")
    ax.hlines(0.8, lo, hi, color="k", lw=1)
    for t in range(lo, hi + 1): ax.vlines(t, 0.78, 0.82, color="k"); ax.text(t, 0.86, str(t), ha="center", fontsize=8)
    ax.hlines(0.95, hi - cd, hi, color="tab:red", lw=2); ax.text(hi - cd / 2, 0.97, f"CD = {cd:.2f}", ha="center", fontsize=8, color="tab:red")
    srt = list(mr.items())
    for i, (m, r) in enumerate(srt):
        y = 0.65 - 0.1 * (i % 6); left = i < (k + 1) // 2
        xt = lo - 0.15 if left else hi + 0.15
        ax.plot([r, r, xt], [0.8, y, y], color="k", lw=0.8)
        ax.text(xt + (-0.05 if left else 0.05), y, f"{m} ({r:.2f})", ha="left" if left else "right", va="center", fontsize=8,
                fontweight="bold" if m == "DBLSTM-CNN" else "normal")
    # cliques: groups whose rank range < CD
    vals = sorted(mr.values); yb = 0.12
    for i in range(k):
        j = max(jj for jj in range(i, k) if vals[jj] - vals[i] <= cd)
        if j > i and not any(a <= i and j <= b for a, b in getattr(ax, "_cl", [])):
            ax._cl = getattr(ax, "_cl", []) + [(i, j)]
            ax.hlines(yb, vals[i] - 0.03, vals[j] + 0.03, color="k", lw=3); yb -= 0.05
    ax.set_title(f"{met.upper()}: mean rank over {N} test settings (4 datasets), Friedman p = {fr.pvalue:.2g}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"cd_{met}.png"), dpi=200); plt.close(fig)
v = pd.DataFrame(out); v.to_csv(os.path.join(OUT, "proposed_vs_baselines.csv"), index=False)
print("\n", v.round(3).to_string(index=False))
t = B.groupby(["dataset", "model"])["train_s"].mean().unstack()[MODELS]
print("\ntrain time (s) per run:\n", t.round(1).to_string()); t.to_csv(os.path.join(OUT, "train_time.csv"))
