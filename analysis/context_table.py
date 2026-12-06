# RQ2: host-context ablation on one threshold and one seed.
# With context (10-flow host sequence) vs. without (target flow only), same models, same seed (42), same splits,
# MCC at tau = 0.5 and PR-AUC. The no-context runs exist for one seed only, so the with-context runs are also
# taken from seed 42 (not the 3-seed mean).
# Sources: no-context = run logs (CTU-13: results/logs/ctu13_v3_run.log, CICIDS2017: results/logs/cicids2017_leakfree_run.log)
#          and results/iot23_results.csv (ctx == "noctx"); with context = results/{ctu13,cicids}_rerun_*_results.csv and
#          results/iot23_results.csv (seed 42). CTU-13 XGBoost no-context runs were not kept per family -> "--".
# Output: tables/context.tex, results/context_runs.csv
import os, re, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
MODELS = [("Parallel-DBLSTM-CNN-v1", r"DBLSTM--CNN"), ("CNN", "CNN"), ("Random Forest", "Random Forest"), ("XGBoost", "XGBoost")]

def parse_noctx(path):
    rows, cur = [], None
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"^([AB]_[A-Za-z0-9]+)_noctx\s*\(", line)
        if m: cur = m.group(1); continue
        if re.match(r"^[AB]_\S+\s*\(", line): cur = None; continue
        m = re.match(r"\s*>> (\S+(?: \S+)?)\s+MCC\s+(-?[\d.]+) \|.*?PR-AUC\s+(-?[\d.]+)", line)
        if m and cur: rows.append(dict(base=cur, model=m.group(1), mcc=float(m.group(2)), pr_auc=float(m.group(3))))
    return pd.DataFrame(rows).drop_duplicates(["base", "model"], keep="last")

def seq42(pre):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, f"{pre}_rerun_*results.csv"))])
    return d[(d.ctx == "seq") & (d.seed == 42)][["base", "model", "mcc", "pr_auc"]]

io = pd.read_csv(os.path.join(R, "iot23_results.csv"))
DS = {"CTU-13": (seq42("ctu13"), parse_noctx(os.path.join(R, "logs", "ctu13_v3_run.log"))),
      "CICIDS2017": (seq42("cicids"), parse_noctx(os.path.join(R, "logs", "cicids2017_leakfree_run.log"))),
      "IoT-23": (io[(io.ctx == "seq") & (io.seed == 42)][["base", "model", "mcc", "pr_auc"]],
                 io[io.ctx == "noctx"][["base", "model", "mcc", "pr_auc"]])}
runs = []
for ds, (s, n) in DS.items():
    m = s.merge(n, on=["base", "model"], suffixes=("_ctx", "_noctx"))
    runs.append(m.assign(dataset=ds, design=m.base.str[0]))
runs = pd.concat(runs, ignore_index=True)
runs.to_csv(os.path.join(R, "context_runs.csv"), index=False)

cols = [(ds, des) for ds in DS for des in "AB"]
def cell(ds, des, model, met):
    d = runs[(runs.dataset == ds) & (runs.design == des) & (runs.model == model)]
    if d.empty: return "--"
    diff = d[f"{met}_ctx"] - d[f"{met}_noctx"]
    s = f"{diff.mean():+.1f}"
    if des == "A":
        p = wilcoxon(d[f"{met}_ctx"], d[f"{met}_noctx"]).pvalue if (diff != 0).any() and len(d) > 1 else 1.0
        s += f" ({int((diff > 0).sum())}/{len(d)})" + ("$^{*}$" if p < 0.05 else "")
    return s

L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
     r"\caption{Host-history ablation (RQ2): change when the ten-flow host history is added to the target-flow "
     r"features (with minus without history, percentage points), at one threshold ($\tau=0.5$) and for "
     r"seed 42 in both arms, because the runs without history exist for one seed only. Design A: mean over held-out "
     r"families, with the number of families that improve; $^{*}$ = Wilcoxon $p<0.05$ over families. "
     r"Design B: one test set. -- = per-family runs without history not kept (CTU-13 XGBoost).}",
     r"\label{tab:context}", r"\begin{adjustbox}{max width=\textwidth}",
     r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
     " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{ds}}}" for ds in DS) + r" \\",
     "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DS))),
     "Model & " + " & ".join(f"{des}: {'unseen' if des == 'A' else 'seen'}" for _, des in cols) + r" \\", r"\midrule"]
for met, title in [("mcc", r"$\Delta$ MCC at $\tau=0.5$"), ("pr_auc", r"$\Delta$ PR-AUC")]:
    L.append(rf"\multicolumn{{{1 + len(cols)}}}{{l}}{{\emph{{{title}}}}} \\")
    for m, name in MODELS:
        L.append(name + " & " + " & ".join(cell(ds, des, m, met) for ds, des in cols) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
open(os.path.join(T, "context.tex"), "w").write("\n".join(L))
print(runs.groupby(["dataset", "design", "model"])[["mcc_ctx", "mcc_noctx", "pr_auc_ctx", "pr_auc_noctx"]].mean().round(1).to_string())
print(open(os.path.join(T, "context.tex")).read())
