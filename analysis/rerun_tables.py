# CTU-13 and CICIDS2017 reruns (3 seeds, saved per-run files): full metric tables, calibration table, reliability figure.
# Inputs : results/{ctu13,cicids}_rerun_{deep,trees}_results.csv,
#          results/{ctu13,cicids}_calibration_runs.csv (from code/rerun/calibration_analysis.py)
#          optional argv[1:] = unzipped rerun folders with per_run/*.npz (only for the reliability figure)
# Outputs: tables/{ctu,cic}_full_{A,B}.tex, tables/{ctu,cic}_calib.tex, figures/reliability_{ctu,cic}.pdf
# Usage  : python rerun_tables.py [ctu_dirs...] [-- cic_dirs...]
import os, sys, glob, re, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results")
T = os.path.join(R, "latex_tables"); F = os.path.join(R, "figures")
ORDER = [("Parallel-DBLSTM-CNN-v1", r"\textbf{DBLSTM--CNN (proposed)}"), ("BiLSTM-only-v1", "BiLSTM branch only"),
         ("CNN-only-v1", "CNN branch only"), ("LSTM", "LSTM"), ("CNN", "CNN (3-layer)"),
         ("LSTM-CNN", r"CNN$\rightarrow$LSTM (serial)"), ("Random Forest", "Random Forest"),
         ("Decision Tree", "Decision Tree"), ("XGBoost", "XGBoost")]
LOWER = {"fpr", "ece", "ece_platt", "brier", "infer", "train"}

def load(prefix):
    fs = sorted(glob.glob(os.path.join(R, f"{prefix}_rerun_*results.csv")))
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return r[r.ctx == "seq"]

def fmt_table(df, cols, heads, cap, lab, std=None):
    best = {c: (df[c].min() if c in LOWER else df[c].max()) for c in cols}
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", rf"\caption{{{cap}}}",
         rf"\label{{{lab}}}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{l" + "r" * len(cols) + "}",
         r"\toprule", "Model & " + " & ".join(heads) + r" \\", r"\midrule"]
    for m, name in ORDER:
        if m not in df.index: continue
        cells = []
        for c in cols:
            v = df.loc[m, c]; s = f"{v:.2f}" if c not in ("train", "infer") else f"{v:.1f}"
            if std is not None and c == "mcc": s += f"$\\pm${std.loc[m]:.1f}"
            if np.isclose(v, best[c]): s = rf"\textbf{{{s}}}"
            cells.append(s)
        L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    return "\n".join(L)

def run(PREFIX, TAG, NAME, NF, DA, DB, dirs):
    r = load(PREFIX)
    cols = ["accuracy", "precision", "recall", "f1", "fpr", "mcc", "roc_auc", "pr_auc"]
    heads = ["Acc", "Prec", "Rec", "F1", "FPR", "MCC", "ROC-AUC", "PR-AUC"]
    # times are not listed: in this rerun the trees ran on a CPU-only notebook (main table keeps the original timings)
    for des, cap in [("A", f"{NAME} design A ({DA}), complete metric set at $\\tau=0.5$ from the rerun with saved "
                          "per-run files: mean over the " + NF + " held-out families of the three-seed mean (\\%). "
                          "Bold = best in the column (lowest for FPR)."),
                     ("B", f"{NAME} design B ({DB}), complete metric set at $\\tau=0.5$ from the rerun with saved "
                          "per-run files: mean over three seeds (MCC with s.d.). Bold = best in the column (lowest for FPR). "
                          "")]:
        d = r[r.design == des]
        g = d.groupby(["model", "base"])[cols].mean().groupby("model").mean()
        g = g.rename(columns={"train_time_s": "train", "infer_ms_per_1k_flows": "infer"})
        c2 = [c if c not in ("train_time_s", "infer_ms_per_1k_flows") else {"train_time_s": "train",
              "infer_ms_per_1k_flows": "infer"}[c] for c in cols]
        std = d.groupby("model").mcc.std() if des == "B" else None
        open(os.path.join(T, f"{TAG}_full_{des}.tex"), "w").write(fmt_table(g, c2, heads, cap, f"tab:{TAG}_full_{des}", std))

    # calibration: ECE / Brier raw and after Platt (fitted on validation), MCC at 0.5 raw / val threshold / Platt
    cal = pd.read_csv(os.path.join(R, f"{PREFIX}_calibration_runs.csv"))
    cal = cal.groupby(["design", "model", "calibration", "block"])[["ece", "brier", "mcc_05"]].mean() \
             .groupby(["design", "model", "calibration"]).mean()
    vt = r.groupby(["design", "model", "base"]).vt_mcc.mean().groupby(["design", "model"]).mean()
    L = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         rf"\caption{{{NAME}, recalibration on validation data (three seeds; design A: mean over the {NF} held-out families). "
         r"MCC at the default threshold, at the threshold that maximises validation MCC, and after Platt scaling fitted on "
         r"the validation data; expected calibration error (ECE, 15 bins) and Brier score of the raw probabilities and ECE "
         r"after Platt scaling. All in \%. In design A the validation data are another " + ("botnet" if TAG == "ctu" else "attack") + " family. Bold = best in the "
         r"column (lowest for ECE and Brier).}",
         rf"\label{{tab:{TAG}_calib}}", r"\begin{tabular}{l" + "r" * 6 + "}", r"\toprule",
         r"Model & " + " & ".join([r"MCC $\tau{=}0.5$", r"MCC val.\ $\tau$", "MCC Platt", "ECE", "Brier", "ECE Platt"]) + r" \\"]
    vals = {}
    for m, _ in ORDER:
        row = []
        for des in "AB":
            row += [cal.loc[(des, m, "raw"), "mcc_05"], vt.loc[(des, m)], cal.loc[(des, m, "platt"), "mcc_05"],
                    cal.loc[(des, m, "raw"), "ece"], cal.loc[(des, m, "raw"), "brier"], cal.loc[(des, m, "platt"), "ece"]]
        vals[m] = row
    V = pd.DataFrame(vals).T
    low = [3, 4, 5, 9, 10, 11]
    for k, (des, title) in enumerate([("A", DA), ("B", DB)]):
        L += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{Design {des}: {title}}}}} \\"]
        for m, name in ORDER:
            cells = []
            for j in range(6 * k, 6 * k + 6):
                v = V.loc[m, j]; b = V[j].min() if j in low else V[j].max(); s_ = f"{v:.1f}"
                cells.append(rf"\textbf{{{s_}}}" if np.isclose(round(v, 1), round(b, 1)) else s_)
            L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(os.path.join(T, f"{TAG}_calib.tex"), "w").write("\n".join(L))
    print(V.round(2).to_string())

    # reliability diagram (raw probabilities pooled over families and seeds) -- needs the per_run npz files
    if dirs:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
        NB = 15                                                     # same 15 equal-width bins as the ECE
        fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), gridspec_kw={"height_ratios": [3, 1.1]}, sharex=True)
        for k, des in enumerate("AB"):
            a, h = ax[0, k], ax[1, k]; a.plot([0, 1], [0, 1], "k:", lw=1)
            for mdl, st, lab, col in [("Parallel-DBLSTM-CNN-v1", "-o", "DBLSTM-CNN", "C0"), ("LSTM", "-d", "LSTM", "C1"),
                                      ("Random_Forest", "-s", "Random Forest", "C2"), ("XGBoost", "-^", "XGBoost", "C3")]:
                ys, ps = [], []
                for d in dirs:
                    for f in glob.glob(os.path.join(d, "**", "per_run", f"{des}_*_{mdl}.npz"), recursive=True):
                        stem = os.path.basename(f)[:-4]
                        if "_noctx" in stem or not re.match(rf"^{des}_[A-Za-z]+(_s\d+)?_{mdl}$", stem): continue
                        z = np.load(f); ys.append(z["y"]); ps.append(z["p"])
                if not ys: continue
                y, p = np.concatenate(ys), np.concatenate(ps); e = np.linspace(0, 1, NB + 1)
                idx = np.clip(np.digitize(p, e[1:-1]), 0, NB - 1); ok = [b for b in range(NB) if (idx == b).sum() > 50]
                a.plot([p[idx == b].mean() for b in ok], [y[idx == b].mean() for b in ok], st, ms=3, lw=1, label=lab, color=col)
                share = np.bincount(idx, minlength=NB) / len(p) * 100
                h.step((e[:-1] + e[1:]) / 2, share, where="mid", color=col, lw=1)
            a.set_title({"A": f"{NAME} A: {DA}", "B": f"{NAME} B: {DB}"}[des]); a.set_xlim(0, 1); a.set_ylim(-0.02, 1.02)
            h.set_yscale("log"); h.set_ylim(0.01, 100); h.set_xlabel("predicted probability")
            if k == 0: a.set_ylabel("observed botnet share"); h.set_ylabel("% of flows")
        h0 = ax[0, 0].get_legend_handles_labels()
        fig.legend(*h0, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(F, f"reliability_{TAG}.pdf")); fig.savefig(os.path.join(F, f"reliability_{TAG}.png"), dpi=200)

a = sys.argv[1:]; k = a.index("--") if "--" in a else len(a)
for args in [("ctu13", "ctu", "CTU-13", "seven", "unseen family", "official split", a[:k]),
             ("cicids", "cic", "CICIDS2017", "six", "unseen attack family", "temporal split", a[k + 1:])]:
    if glob.glob(os.path.join(R, f"{args[0]}_rerun_*trees_results.csv")): run(*args)
