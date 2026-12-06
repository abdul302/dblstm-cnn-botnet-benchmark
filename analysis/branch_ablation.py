# RQ3: branch ablation of the pre-specified v1 model (dual-branch vs its own BiLSTM and CNN branches).
# Sources: results/nbaiot_results.csv (design B, 3 seeds), results/ctu13_rerun_*results.csv (3 seeds),
# results/cicids_rerun_*results.csv if present. -> tables/branch_ablation.tex
import os, glob, pandas as pd, numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
cols, notes = [], []
nb = pd.read_csv(os.path.join(R, "nbaiot_results.csv"))
NBM = {"Parallel-DBLSTM-CNN": "v1", "BiLSTM-only": "bi", "CNN": "cnn"}
for b, h in [("B1_gafgyt_to_mirai", r"N-BaIoT B1"), ("B2_mirai_to_gafgyt", r"N-BaIoT B2")]:
    d = nb[(nb.base == b) & nb.model.isin(NBM)]
    g = d.groupby("model").mcc.agg(["mean", "std"]); cols.append((h, {NBM[m]: (g.loc[m, "mean"], g.loc[m, "std"]) for m in NBM}))
def rerun(ds, label):
    fs = sorted(glob.glob(os.path.join(R, f"{ds}_rerun_*results.csv")))
    if not fs: return
    r = pd.concat([pd.read_csv(f) for f in fs]); r = r[r.get("ctx", "seq") == "seq"] if "ctx" in r else r
    M = {"Parallel-DBLSTM-CNN-v1": "v1", "BiLSTM-only-v1": "bi", "CNN-only-v1": "cnn"}
    r = r[r.model.isin(M)]
    for des, met, h in [("A", "mcc", f"{label} A MCC"), ("A", "pr_auc", f"{label} A PR-AUC"), ("B", "mcc", f"{label} B MCC")]:
        d = r[r.design == des]
        if des == "A":
            w = d.groupby(["base", "model"])[met].mean().unstack()
            cols.append((h, {M[m]: (w[m].mean(), np.nan) for m in M}))
            for m in ["BiLSTM-only-v1", "CNN-only-v1"]:
                notes.append(f"{label} A {met}: v1 vs {M[m]} p={wilcoxon(w['Parallel-DBLSTM-CNN-v1'], w[m]).pvalue:.3f}")
        else:
            g = d.groupby("model")[met].agg(["mean", "std"]); cols.append((h, {M[m]: (g.loc[m, "mean"], g.loc[m, "std"]) for m in M}))
rerun("ctu13", "CTU-13"); rerun("cicids", "CICIDS2017")
rows = [("v1", r"\textbf{DBLSTM--CNN (dual-branch)}"), ("bi", "BiLSTM branch only"), ("cnn", "CNN branch only")]
L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
     r"\caption{Branch ablation of the pre-specified DBLSTM--CNN (RQ3): the dual-branch model against its own BiLSTM and "
     r"CNN branches trained alone with the same protocol, tuning budget and three seeds (MCC at $\tau=0.5$ and PR-AUC, \%). "
     r"Design B: mean$\pm$s.d.\ over seeds; design A: mean over held-out families of the seed means. Bold = best in the column.}",
     r"\label{tab:branch}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
     ]
# two-level header: dataset group, then column
grp = [h.split(" ", 1) for h, _ in cols]
groups = []
for g, _ in grp:
    if groups and groups[-1][0] == g: groups[-1][1] += 1
    else: groups.append([g, 1])
L.append(" & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{g}}}" for g, n in groups) + r" \\")
pos, cm = 2, []
for g, n in groups: cm.append(rf"\cmidrule(lr){{{pos}-{pos + n - 1}}}"); pos += n
L += ["".join(cm), "Model & " + " & ".join(sub for _, sub in grp) + r" \\", r"\midrule"]
for k, name in rows:
    cells = []
    for _, c in cols:
        mu, sd = c[k]; best = max(v[0] for v in c.values())
        s = f"{mu:.1f}" + (f"$\\pm${sd:.1f}" if not np.isnan(sd) else "")
        cells.append(r"\textbf{" + s + "}" if abs(mu - best) < 1e-9 else s)
    L.append(name + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
open(os.path.join(T, "branch_ablation.tex"), "w").write("\n".join(L))
print("\n".join(notes))
