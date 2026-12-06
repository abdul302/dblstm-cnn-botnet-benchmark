# Appendix tables added after the external reviews (Dec 2026):
#   tables/prevalence.tex   size and botnet share of every test set
#   tables/perfam_ctu.tex   CTU-13 per-family MCC (tau=0.5), seed mean +- s.d.
#   tables/perfam_cic.tex   CICIDS2017 per-family MCC (tau=0.5), seed mean +- s.d.
#   tables/perfam_iot.tex   IoT-23 per-family MCC (tau=0.5), seed mean +- s.d.
#   tables/iot_full_A.tex, iot_full_B.tex   IoT-23 full metric set at tau=0.5
# Sources: results/logs/*.log (per-run lines), results/*.csv.
import os, re, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
L = os.path.join(R, "logs")
NAME = {"Parallel-DBLSTM-CNN-v1": r"\textbf{DBLSTM--CNN}", "LSTM": "LSTM", "CNN": "CNN",
        "LSTM-CNN": r"CNN$\rightarrow$LSTM", "Random Forest": "RF", "Decision Tree": "DT", "XGBoost": "XGBoost"}
ORDER = list(NAME)

def parse_log(path):
    runs, sizes, cur = [], {}, None
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.match(r"^([AB]_[A-Za-z0-9]+)(_s(\d+))?(_noctx)?\s*\(", line)
        if m:
            cur = None if m.group(4) else (m.group(1), int(m.group(3) or 42)); continue
        if cur is None: continue
        m = re.search(r"test ([\d,]+) \[(\d+), (\d+)\]", line)
        if m: sizes[cur[0]] = (int(m.group(2)), int(m.group(3))); continue
        m = re.match(r"\s*>> (\S+(?: \S+)?)\s+MCC\s+(-?[\d.]+) \| MCC@val-thr\s+(-?[\d.]+).*?PR-AUC\s+(-?[\d.]+)", line)
        if m: runs.append(dict(block=cur[0], seed=cur[1], model=m.group(1), mcc=float(m.group(2)),
                               vt_mcc=float(m.group(3)), pr_auc=float(m.group(4))))
    return pd.DataFrame(runs).drop_duplicates(["block", "seed", "model"], keep="last"), sizes

_, ctu_sz = parse_log(os.path.join(L, "ctu13_v3_run.log"))          # test-set sizes only
_, cic_sz = parse_log(os.path.join(L, "cicids2017_leakfree_run.log"))
def rerun(pre):                                                         # three-seed reruns with saved files
    d = pd.concat([pd.read_csv(os.path.join(R, f"{pre}_rerun_{p}_results.csv")) for p in ("deep", "trees")])
    d = d[d.ctx == "seq"]; return d.assign(block=d.base)[["block", "seed", "model", "mcc", "vt_mcc", "pr_auc"]]
ctu, cic = rerun("ctu13"), rerun("cicids")
io = pd.read_csv(os.path.join(R, "iot23_results.csv")); io = io[io.ctx == "seq"].copy()
io["block"] = io.base

def perfam(df, caption, label, fname):
    df = df[df.model.isin(ORDER)]
    g = df.groupby(["block", "model"]).mcc.agg(["mean", "std", "count"]).reset_index()
    blocks = [b for b in sorted(g.block.unique(), key=lambda b: (b[0], b))]
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{" + caption + "}", r"\label{" + label + "}", r"\begin{adjustbox}{max width=\textwidth}",
             r"\begin{tabular}{l" + "r" * len(ORDER) + "}", r"\toprule",
             "Test block & " + " & ".join(NAME[m] for m in ORDER) + r" \\", r"\midrule"]
    for b in blocks:
        sub = g[g.block == b].set_index("model"); best = sub["mean"].max(); cells = []
        for m in ORDER:
            if m not in sub.index: cells.append("--"); continue
            mu, sd, n = sub.loc[m, ["mean", "std", "count"]]
            s = f"{mu:.1f}" + (f"$\\pm${sd:.1f}" if n > 1 else "")
            cells.append(r"\textbf{" + s + "}" if abs(mu - best) < 1e-9 else s)
        nm = b.replace("_", " ").replace("A ", "A: ").replace("B ", "B: ").replace("Gagfyt", "Gafgyt")
        lines.append(nm + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize MCC (\%) at $\tau=0.5$, mean$\pm$s.d.\ over the three seeds. "
              r"Bold = best value in the row. A = unseen family left out of training; B = seen-family split.}",
              r"\end{table}", ""]
    open(os.path.join(T, fname), "w").write("\n".join(lines))

perfam(ctu, "CTU-13: MCC per held-out botnet family and on the official split.", "tab:perfam_ctu", "perfam_ctu.tex")
perfam(cic, "CICIDS2017: MCC per held-out attack family and on the temporal split.", "tab:perfam_cic", "perfam_cic.tex")
perfam(io, "IoT-23: MCC per held-out malware family and on the temporal split.", "tab:perfam_iot", "perfam_iot.tex")

# ---------- full IoT-23 metric set
COLS = [("accuracy", "Acc"), ("precision", "Prec"), ("recall", "Rec"), ("f1", "F1"), ("mcc", "MCC"), ("fpr", "FPR"),
        ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("infer_ms_per_1k_flows", "Inf. (ms/1k)")]
for des, cap in [("A", "IoT-23, design A (unseen malware family): mean over the nine families of the 3-seed mean, "
                        "$\\tau=0.5$; s.d.\\ of the family-averaged MCC over seeds in brackets."),
                 ("B", "IoT-23, design B (temporal split): mean over three seeds, $\\tau=0.5$; s.d.\\ of MCC over seeds in brackets.")]:
    d = io[io.design == des]
    fam = d.groupby(["model", "block"])[[c for c, _ in COLS]].mean().groupby("model").mean()
    sd = d.groupby(["model", "seed"]).mcc.mean().groupby("model").std()
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{" + cap + " Bold = best value in the column.}", r"\label{tab:iot_full_" + des + "}",
             r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{l" + "r" * len(COLS) + "}", r"\toprule",
             "Model & " + " & ".join(h for _, h in COLS) + r" \\", r"\midrule"]
    for m in ORDER:
        cells = []
        for c, _ in COLS:
            v = fam.loc[m, c]; col = fam[c].dropna()
            best = col.min() if c in ("fpr", "infer_ms_per_1k_flows") else col.max()
            s = f"{v:.2f}" if np.isfinite(v) else "--"
            if c == "mcc": s += f" ({sd[m]:.1f})"
            cells.append(r"\textbf{" + s + "}" if np.isfinite(v) and abs(v - best) < 1e-9 else s)
        lines.append(NAME[m].replace(r"\textbf{DBLSTM--CNN}", r"DBLSTM--CNN (proposed)") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize All values in \% except inference time (ms per 1{,}000 flows; GPU for deep models, CPU for trees).}",
              r"\end{table}", ""]
    open(os.path.join(T, f"iot_full_{des}.tex"), "w").write("\n".join(lines))

# ---------- test-set prevalence
nb = pd.read_csv(os.path.join(R, "nbaiot_crossdevice_results_with_xgb.csv"))
nb = nb[nb.model == "Parallel-DBLSTM-CNN"]
def nbrow(e):
    r = nb[nb.exp == e].iloc[0]; neg, pos = r.tn + r.fp, r.fn + r.tp; return int(neg), int(pos)
rows = []
nA = [nbrow(f"A_dev{d}") for d in range(1, 10)]
pA = [p / (n + p) * 100 for n, p in nA]
rows.append(("N-BaIoT", "A: 9 unseen devices", f"{min(n+p for n,p in nA):,}--{max(n+p for n,p in nA):,}", f"{min(pA):.1f}--{max(pA):.1f}"))
for e, lab in [("B1_gafgyt_to_mirai", r"B1: Gafgyt$\rightarrow$Mirai"), ("B2_mirai_to_gafgyt", r"B2: Mirai$\rightarrow$Gafgyt")]:
    n, p = nbrow(e); rows.append(("", lab, f"{n+p:,}", f"{p/(n+p)*100:.1f}"))
def logrows(ds, sz):
    out = []
    A = {k: v for k, v in sz.items() if k.startswith("A_")}; pa = [p / (n + p) * 100 for n, p in A.values()]
    out.append((ds, f"A: {len(A)} unseen families", f"{min(n+p for n,p in A.values()):,}--{max(n+p for n,p in A.values()):,}",
                f"{min(pa):.1f}--{max(pa):.1f}"))
    for k, (n, p) in sz.items():
        if k.startswith("B_"): out.append(("", "B: " + k[2:].replace("official", "official split").replace("temporal", "temporal split"), f"{n+p:,}", f"{p/(n+p)*100:.1f}"))
    return out
rows += logrows("CTU-13", ctu_sz) + logrows("CICIDS2017", cic_sz)
iv = io[(io.model == "Parallel-DBLSTM-CNN-v1") & (io.seed == 42)]
iv = iv.assign(neg=iv.tn + iv.fp, pos=iv.fn + iv.tp)
ia = iv[iv.design == "A"]; pa = ia.pos / (ia.neg + ia.pos) * 100
rows.append(("IoT-23", f"A: {len(ia)} unseen families", f"{int((ia.neg+ia.pos).min()):,}--{int((ia.neg+ia.pos).max()):,}", f"{pa.min():.1f}--{pa.max():.1f}"))
ib = iv[iv.design == "B"].iloc[0]; rows.append(("", "B: temporal split", f"{int(ib.neg+ib.pos):,}", f"{ib.pos/(ib.neg+ib.pos)*100:.1f}"))
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize",
         r"\caption{Size of the test sets and share of botnet or attack flows (prevalence). For design A the range over the "
         r"held-out devices or families is given. PR-AUC and precision depend on this share.}", r"\label{tab:prev}",
         r"\begin{tabular}{llrr}", r"\toprule", r"Dataset & Test setting & Test flows & Botnet share (\%) \\", r"\midrule"]
for k, r in enumerate(rows):
    if r[0] and k: lines.append(r"\midrule")
    lines.append(" & ".join(r) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(os.path.join(T, "prevalence.tex"), "w").write("\n".join(lines))

# sanity check against the summary tables
for nm, df in [("ctu", ctu), ("cic", cic)]:
    a = df[df.block.str.startswith("A_")].groupby(["model", "block"]).mcc.mean().groupby("model").mean()
    print(nm, a.round(2).to_dict())
print("IoT-23 A test-set prevalence per family:", dict(zip(ia.base, pa.round(1))))
