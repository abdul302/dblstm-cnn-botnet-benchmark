# Extra tables and the confusion-matrix figure:
#   tables/fpr_summary.tex   false positive rate of every model on every dataset
#   tables/avg_summary.tex   cross-dataset average results (36 test blocks)
#   tables/compare_lit.tex   this work vs. results reported by earlier studies
#   figures/confusion.pdf    pooled confusion matrices, DBLSTM-CNN vs. XGBoost
import os, glob, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
F = os.path.join(R, "figures"); CD = os.path.join(R, "cross_dataset"); os.makedirs(F, exist_ok=True)
MODELS = ["DBLSTM-CNN", "LSTM", "CNN", "CNN-LSTM", "RF", "DT", "XGBoost"]
LATEX = {"DBLSTM-CNN": r"\textbf{DBLSTM--CNN (proposed)}", "LSTM": "LSTM", "CNN": "CNN",
         "CNN-LSTM": r"CNN--LSTM$^{a}$", "RF": "Random Forest", "DT": "Decision Tree", "XGBoost": "XGBoost"}
NB = {"Parallel-DBLSTM-CNN": "DBLSTM-CNN", "LSTM": "LSTM", "CNN": "CNN", "LSTM-CNN": "CNN-LSTM",
      "Random Forest": "RF", "Decision Tree": "DT", "XGBoost": "XGBoost"}
IO = {"Parallel-DBLSTM-CNN-v1": "DBLSTM-CNN", "LSTM": "LSTM", "CNN": "CNN", "LSTM-CNN": "CNN-LSTM",
      "Random Forest": "RF", "Decision Tree": "DT", "XGBoost": "XGBoost"}
VT = {"DBLSTM--CNN (proposed)": "DBLSTM-CNN", "LSTM": "LSTM", "CNN (3-layer)": "CNN",
      r"CNN$\rightarrow$LSTM (serial)": "CNN-LSTM", "Random Forest": "RF", "Decision Tree": "DT", "XGBoost": "XGBoost"}

nb = pd.read_csv(os.path.join(R, "nbaiot_results.csv")); nb["m"] = nb.model.map(NB)
nb["d"] = nb.exp.str.split("_").str[0]; nb = nb.dropna(subset=["m"])
io = pd.read_csv(os.path.join(R, "iot23_results.csv")); io = io[io.ctx == "seq"].copy(); io["m"] = io.model.map(IO)

def vt_rows(path):          # FPR / F1 at the validation threshold, parsed from the generated table
    out = {}
    for line in open(path):
        if "&" not in line or line.startswith("Model") or "multicolumn" in line: continue
        c = [re.sub(r"\\textbf\{(.*)\}", r"\1", x.strip().rstrip("\\").strip()) for x in line.split("&")]
        name = c[0]
        if name in VT: out[VT[name]] = [float(x) for x in c[1:9]]
    return out
ctu, cic = vt_rows(os.path.join(T, "vt_ctu.tex")), vt_rows(os.path.join(T, "vt_cic.tex"))

def fmt(v, best):
    s = f"{v:.2f}"
    return r"\textbf{" + s + "}" if best else s

# ---------- FPR summary: rows = dataset/design, columns = models; two panels (tau = 0.5, validation threshold)
def rr_load(pre):
    d = pd.concat([pd.read_csv(os.path.join(R, f"{pre}_rerun_{p}_results.csv")) for p in ("deep", "trees")])
    d = d[d.ctx == "seq"].copy(); d["m"] = d.model.map(IO); return d.dropna(subset=["m"])
ctr, cir = rr_load("ctu13"), rr_load("cicids")
def famavg(df, design, col):   # mean over held-out families (or seeds) of the seed mean
    return df[df.design == design].groupby(["m", "base"])[col].mean().groupby("m").mean()
P05 = [("N-BaIoT A", nb[nb.d == "A"].groupby("m").fpr.mean()), ("N-BaIoT B1", nb[nb.d == "B1"].groupby("m").fpr.mean()),
       ("N-BaIoT B2", nb[nb.d == "B2"].groupby("m").fpr.mean()),
       ("CTU-13 A", famavg(ctr, "A", "fpr")), ("CTU-13 B", famavg(ctr, "B", "fpr")),
       ("CICIDS2017 A", famavg(cir, "A", "fpr")), ("CICIDS2017 B", famavg(cir, "B", "fpr")),
       ("IoT-23 A", famavg(io, "A", "fpr")), ("IoT-23 B", famavg(io, "B", "fpr"))]
PVT = [("CTU-13 A", famavg(ctr, "A", "vt_fpr")), ("CTU-13 B", famavg(ctr, "B", "vt_fpr")),
       ("CICIDS2017 A", famavg(cir, "A", "vt_fpr")), ("CICIDS2017 B", famavg(cir, "B", "vt_fpr")),
       ("IoT-23 A", famavg(io, "A", "vt_fpr")), ("IoT-23 B", famavg(io, "B", "vt_fpr"))]
HDR = {"DBLSTM-CNN": r"\textbf{DBLSTM--CNN}", "LSTM": "LSTM", "CNN": "CNN", "CNN-LSTM": r"CNN--LSTM$^{a}$",
       "RF": "RF", "DT": "DT", "XGBoost": "XGBoost"}
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{False positive rate (\%, benign test flows flagged as botnet) of every model. Top: default threshold "
         r"$\tau=0.5$; bottom: threshold that maximises validation MCC (not run for N-BaIoT design A). Design A: mean over "
         r"held-out devices or families; design B: mean over seeds. Bold = lowest value in the row.}", r"\label{tab:fpr}",
         r"\begin{tabular}{l" + "r" * len(MODELS) + "}", r"\toprule",
         "Test setting & " + " & ".join(HDR[m] for m in MODELS) + r" \\"]
for title, rows in [(r"Default threshold $\tau=0.5$", P05), ("Validation-chosen threshold", PVT)]:
    lines += [r"\midrule", rf"\multicolumn{{{1 + len(MODELS)}}}{{l}}{{\emph{{{title}}}}} \\"]
    for name, ser in rows:
        ser = ser.reindex(MODELS); b = ser.min()
        lines.append(name + " & " + " & ".join("--" if pd.isna(v) else fmt(v, abs(v - b) < 1e-9) for v in ser) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\scriptsize $^{a}$On N-BaIoT the CNN--LSTM baseline is the parallel "
          r"CNN $\Vert$ unidirectional LSTM and the CNN is the convolutional branch of the proposed model "
          r"(Section~\ref{sec:baselines}); elsewhere they are the serial CNN$\rightarrow$LSTM and the three-layer CNN.}",
          r"\end{table}", ""]
open(os.path.join(T, "fpr_summary.tex"), "w").write("\n".join(lines))

# ---------- cross-dataset average table
B = pd.read_csv(os.path.join(CD, "blocks.csv"))
ren = {"Proposed": "DBLSTM-CNN"}; B["model"] = B.model.replace(ren)
six = ["DBLSTM-CNN", "XGBoost", "LSTM", "CNN", "RF", "DT"]
per = B.pivot_table(index="model", columns="dataset", values="mcc", aggfunc="mean").reindex(six)
w = B.pivot_table(index=["dataset", "block"], columns="model", values="mcc")
rk = w.rank(axis=1, ascending=False).mean().reindex(six)
wp = B.pivot_table(index=["dataset", "block"], columns="model", values="pr_auc")
rkp = wp.rank(axis=1, ascending=False).mean().reindex(six)
tt = B.pivot_table(index="model", columns="dataset", values="train_s", aggfunc="mean").mean(axis=1).reindex(six)
S = pd.DataFrame({"N-BaIoT": per["N-BaIoT"], "CTU-13": per["CTU-13"], "CICIDS2017": per["CICIDS2017"],
                  "IoT-23": per["IoT-23"], "mean": w.mean().reindex(six), "eq": per.mean(axis=1), "rank": rk,
                  "pr": wp.mean().reindex(six), "prr": rkp, "t": tt})
best_hi = ["N-BaIoT", "CTU-13", "CICIDS2017", "IoT-23", "mean", "eq", "pr"]; best_lo = ["rank", "prr", "t"]
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Average results over all 36 held-out test settings of the four datasets (MCC at $\tau=0.5$ and "
         r"PR-AUC in \%; rank 1 = best). Equal-weight = mean of the four dataset means. Bold = best value in the column. "
         r"The nine N-BaIoT device blocks are single-seed runs (B1 and B2: three seeds), and on N-BaIoT the CNN column is the convolutional branch of the proposed "
         r"model trained alone (Section~\ref{sec:baselines}); the 36 blocks are not independent (Section~\ref{sec:crossdataset}).}",
         r"\label{tab:avg}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Mean MCC per dataset} & \multicolumn{3}{c}{MCC over 36 tests} & "
         r"\multicolumn{2}{c}{PR-AUC} & \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"Model & N-BaIoT & CTU-13 & CICIDS & IoT-23 & Mean & Equal-wt. & Rank & Mean & Rank & Train (s) \\", r"\midrule"]
for m in six:
    r = S.loc[m]; cells = [LATEX[m] if m != "CNN-LSTM" else m]
    for c in S.columns:
        b = (r[c] == S[c].max()) if c in best_hi else (r[c] == S[c].min())
        cells.append((r"\textbf{%s}" if b else "%s") % (f"{r[c]:.1f}" if c != "rank" and c != "prr" else f"{r[c]:.2f}"))
    lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
open(os.path.join(T, "avg_summary.tex"), "w").write("\n".join(lines))

# ---------- comparison with earlier studies
p = lambda m, d, c: nb[(nb.m == m) & (nb.d == d)][c].mean()
q = lambda m, d, c: io[(io.m == m) & (io.design == d)].groupby("base")[c].mean().mean()
rows = [
 ("N-BaIoT", r"Soe et al.\ \cite{soe2020}", "J48 / NB sub-engines", r"random ($\approx$2/3 train)", r"Acc $\approx$99"),
 ("", r"Saied et al.\ \cite{saied2023}", "Random Forest", "random 80/20", "Acc 99.999"),
 ("", r"Naeem et al.\ \cite{naeem2025}", "attention CNN--BiLSTM", "not stated", r"Acc $\approx$99"),
 ("", r"\textbf{This work}", "DBLSTM--CNN", "unseen device (A)",
      f"Acc {p('DBLSTM-CNN','A','accuracy'):.2f}, MCC {p('DBLSTM-CNN','A','mcc'):.2f}"),
 ("", "", "", r"unseen family (Gafgyt$\rightarrow$Mirai)",
      f"Acc {p('DBLSTM-CNN','B1','accuracy'):.2f}, MCC {p('DBLSTM-CNN','B1','mcc'):.2f}"),
 ("", "", "Random Forest (ours)", r"unseen family (Gafgyt$\rightarrow$Mirai)",
      f"Acc {p('RF','B1','accuracy'):.2f}, MCC {p('RF','B1','mcc'):.2f}"),
 ("CTU-13", r"Garc{\'\i}a et al.\ \cite{garcia2014}", "several detectors", "official scenario split", "--"),
 ("", r"Velasco-Mata et al.\ \cite{velasco2021}", "Decision Tree", "10-fold CV", "F1 85"),
 ("", r"Djenna et al.\ \cite{djenna2023}", r"CNN$\rightarrow$LSTM + SMOTE", "80/20 stratified", "Acc 98.74"),
 ("", r"\textbf{This work}", "DBLSTM--CNN", "unseen family (A)", f"MCC 77.57, F1 {ctu['DBLSTM-CNN'][1]:.2f}$^{{b}}$"),
 ("", "", "", "official split (B)", f"MCC 92.59, F1 {ctu['DBLSTM-CNN'][5]:.2f}$^{{b}}$"),
 ("IoT-23", r"Djenna et al.\ \cite{djenna2023}", r"CNN$\rightarrow$LSTM + SMOTE", "80/20 stratified", "Acc 98.29"),
 ("", r"\textbf{This work}", "DBLSTM--CNN", "unseen family (A)",
      f"Acc {q('DBLSTM-CNN','A','accuracy'):.2f}, MCC {q('DBLSTM-CNN','A','mcc'):.2f}"),
 ("", "", "", "temporal (B)", f"Acc {q('DBLSTM-CNN','B','accuracy'):.2f}, MCC {q('DBLSTM-CNN','B','mcc'):.2f}"),
 ("CICIDS2017", r"Ahmad et al.\ \cite{ahmad2026icr}", r"LSTM$\rightarrow$CNN", "pre-set partitions", "Acc 97.5 (with CICIDS2018, NSL-KDD)"),
 ("", r"Zhang et al.\ \cite{zhang2025}", r"CNN$\rightarrow$BiLSTM$\rightarrow$Transformer", "by capture date", "Acc 99.80"),
 ("", r"\textbf{This work}", "DBLSTM--CNN", "temporal (B)", f"MCC 94.75, F1 {cic['DBLSTM-CNN'][5]:.2f}$^{{b}}$"),
 ("", "", "", "unseen attack family (A)", f"MCC 16.67, F1 {cic['DBLSTM-CNN'][1]:.2f}$^{{b}}$"),
]
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Results of this work next to those reported by earlier studies on the same datasets (\%). Earlier "
         r"numbers come from random or stratified splits of seen devices and families, sometimes after oversampling, "
         r"and are copied from the papers; they are not directly comparable with the unseen-device and unseen-family "
         r"settings of this work.}", r"\label{tab:lit}", r"\begin{adjustbox}{max width=\textwidth}",
         r"\begin{tabular}{lllll}", r"\toprule", r"Dataset & Study & Model & Split & Reported result \\", r"\midrule"]
for k, r in enumerate(rows):
    if r[0] and k: lines.append(r"\midrule")
    lines.append(" & ".join(r) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
          r"\par\smallskip\parbox{\linewidth}{\scriptsize MCC at $\tau=0.5$. $^{b}$F1 at the validation-chosen "
          r"threshold; accuracy at $\tau=0.5$ was not kept for these runs.}", r"\end{table}", ""]
open(os.path.join(T, "compare_lit.tex"), "w").write("\n".join(lines))

# ---------- pooled confusion matrices (counts summed over devices/families and seeds), tau = 0.5
panels = [("N-BaIoT A\nunseen device", nb[nb.d == "A"]), ("N-BaIoT B1\nGafgyt" + r"$\rightarrow$" + "Mirai", nb[nb.d == "B1"]),
          ("IoT-23 A\nunseen family", io[io.design == "A"]), ("IoT-23 B\ntemporal split", io[io.design == "B"])]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, ax = plt.subplots(2, 4, figsize=(9.2, 4.6))
for i, (m, lab) in enumerate([("DBLSTM-CNN", "DBLSTM-CNN"), ("XGBoost", "XGBoost")]):
    for j, (title, d) in enumerate(panels):
        s = d[d.m == m][["tn", "fp", "fn", "tp"]].sum()
        cm = np.array([[s.tn, s.fp], [s.fn, s.tp]], float); pct = cm / cm.sum(axis=1, keepdims=True) * 100
        a = ax[i, j]; a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(2):
            for c in range(2):
                a.text(c, r, f"{pct[r, c]:.1f}%\n({int(cm[r, c]):,})", ha="center", va="center", fontsize=7,
                       color="white" if pct[r, c] > 55 else "black")
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels(["benign", "botnet"]); a.set_yticklabels(["benign", "botnet"])
        if i == 0: a.set_title(title, fontsize=8)
        if i == 1: a.set_xlabel("predicted")
        if j == 0: a.set_ylabel(f"{lab}\ntrue", fontsize=8, fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(F, "confusion.pdf")); fig.savefig(os.path.join(F, "confusion.png"), dpi=200)
print(S.round(2).to_string())

# ---------- CTU-13 B and CICIDS2017 B confusion matrices at the validation threshold (mean over 3 seeds).
# The per-run counts of these runs were not kept, but both test sets are fixed (logged class counts), so the
# seed-mean counts follow exactly from the seed-mean recall and FPR: TP = recall*P, FP = FPR*N.
N_CTU, P_CTU = 126704, 122659        # logged: test 249,363 [126704 benign, 122659 botnet]
N_CIC, P_CIC = 90167, 59567          # logged: test 149,734 [90167 benign, 59567 attack]
xg = pd.read_csv(os.path.join(R, "ctu13_xgboost_results.csv")); xg = xg[(xg.ctx == "seq") & (xg.design == "B")]
T_CTU_B, T_CIC_B, T_CTU_A, T_CIC_A = ("CTU-13 B\nofficial split", "CICIDS2017 B\ntemporal split",
                                      "CTU-13 A\nunseen family", "CICIDS2017 A\nunseen family")
# design A: only family-averaged recall and FPR were kept -> row-normalised rates, no counts
cases = {}
for m, src_c, src_i in [("DBLSTM-CNN", ctu["DBLSTM-CNN"], cic["DBLSTM-CNN"]), ("XGBoost", ctu["XGBoost"], cic["XGBoost"])]:
    cases[(m, T_CTU_A)] = (src_c[2], src_c[3], None, None)
    cases[(m, T_CIC_A)] = (src_i[2], src_i[3], None, None)
cases[("DBLSTM-CNN", T_CTU_B)] = (ctu["DBLSTM-CNN"][6], ctu["DBLSTM-CNN"][7], N_CTU, P_CTU)
cases[("DBLSTM-CNN", T_CIC_B)] = (cic["DBLSTM-CNN"][6], cic["DBLSTM-CNN"][7], N_CIC, P_CIC)
cases[("XGBoost", T_CTU_B)] = (xg.vt_recall.mean(), xg.vt_fpr.mean(), N_CTU, P_CTU)
cases[("XGBoost", T_CIC_B)] = (cic["XGBoost"][6], cic["XGBoost"][7], N_CIC, P_CIC)
# CTU-13 / CICIDS2017: if the rerun with saved per-run files is present, use its real confusion counts instead
for _pre, _TA, _TB in [("ctu13", T_CTU_A, T_CTU_B), ("cicids", T_CIC_A, T_CIC_B)]:
    _rr = sorted(glob.glob(os.path.join(R, f"{_pre}_rerun_*results.csv")))
    if len(_rr) < 2: continue                      # need both the deep and the trees file
    rr = pd.concat([pd.read_csv(f) for f in _rr]); rr = rr[rr.ctx == "seq"]
    for m, mm in [("DBLSTM-CNN", "Parallel-DBLSTM-CNN-v1"), ("XGBoost", "XGBoost")]:
        a = rr[(rr.model == mm) & (rr.design == "A")].groupby("base")[["vt_recall", "vt_fpr"]].mean().mean()
        cases[(m, _TA)] = (a.vt_recall, a.vt_fpr, None, None)
        b = rr[(rr.model == mm) & (rr.design == "B")][["vt_tn", "vt_fp", "vt_fn", "vt_tp"]].mean()
        cases[(m, _TB)] = (100 * b.vt_tp / (b.vt_tp + b.vt_fn), 100 * b.vt_fp / (b.vt_fp + b.vt_tn),
                           b.vt_tn + b.vt_fp, b.vt_tp + b.vt_fn)
print("confusion_vt cases:", {(k[0], k[1].split(chr(10))[0]): tuple(round(float(x), 2) if x is not None else None for x in v)
                              for k, v in cases.items()})
fig, ax = plt.subplots(2, 4, figsize=(9.2, 4.6))
for i, m in enumerate(["DBLSTM-CNN", "XGBoost"]):
    for j, t in enumerate([T_CTU_A, T_CTU_B, T_CIC_A, T_CIC_B]):
        rec, fpr, N, P = cases[(m, t)]
        pct = np.array([[100 - fpr, fpr], [100 - rec, rec]]); a = ax[i, j]
        a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(2):
            for c in range(2):
                txt = f"{pct[r, c]:.1f}%"
                if N is not None:
                    cnt = (N if r == 0 else P) * pct[r, c] / 100; txt += f"\n({cnt:,.0f})"
                a.text(c, r, txt, ha="center", va="center", fontsize=7, color="white" if pct[r, c] > 55 else "black")
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_xticklabels(["benign", "botnet"]); a.set_yticklabels(["benign", "botnet"])
        if i == 0: a.set_title(t, fontsize=8)
        if i == 1: a.set_xlabel("predicted")
        if j == 0: a.set_ylabel(f"{m}\ntrue", fontsize=8, fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(F, "confusion_vt.pdf")); fig.savefig(os.path.join(F, "confusion_vt.png"), dpi=200)
