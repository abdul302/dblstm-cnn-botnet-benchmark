# Convergence statistics of the deep models from the saved results (no re-run needed):
# epochs run (incl. early-stopping patience), best epoch, epochs to converge and seconds per epoch.
# N-BaIoT, IoT-23: per-run CSVs.  CTU-13, CICIDS2017: the ">>" lines of the run logs.  -> tables/convergence.tex
import os, re, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results"); T = os.path.join(R, "latex_tables")
LOGS = {"CTU-13": os.path.join(R, "logs", "ctu13_v3_run.log"), "CICIDS2017": os.path.join(R, "logs", "cicids2017_leakfree_run.log")}
MAP = {"Parallel-DBLSTM-CNN": "DBLSTM-CNN", "Parallel-DBLSTM-CNN-v1": "DBLSTM-CNN", "LSTM": "LSTM", "CNN": "CNN",
       "LSTM-CNN": "CNN-LSTM"}
rows = []
for ds, f in [("N-BaIoT", "nbaiot_crossdevice_results_with_xgb.csv"), ("IoT-23", "iot23_results.csv")]:
    d = pd.read_csv(os.path.join(R, f))
    if "ctx" in d: d = d[d.ctx == "seq"]
    d = d[d.model.isin(MAP)]
    for _, r in d.iterrows():
        rows.append({"dataset": ds, "model": MAP[r.model], "epochs": r.epochs_run, "best": r.best_epoch,
                     "conv": r.epochs_to_converge, "sep": r.mean_epoch_time_s})
for ds, p in LOGS.items():
    exp = None
    for line in open(p, encoding="latin1"):
        m = re.match(r"^((?:A|B)_[A-Za-z0-9_]+) \(", line)
        if m: exp = m.group(1); continue
        m = re.match(r"^\s+>> (\S+)\s+MCC.*epochs\s+(\d+) \(best (\d+), conv (\d+)\) \|\s+([\d.]+)s/ep", line)
        if m and exp and "noctx" not in exp and m.group(1) in MAP:
            rows.append({"dataset": ds, "model": MAP[m.group(1)], "epochs": int(m.group(2)), "best": int(m.group(3)),
                         "conv": int(m.group(4)), "sep": float(m.group(5))})
D = pd.DataFrame(rows); D.to_csv(os.path.join(R, "cross_dataset", "convergence_runs.csv"), index=False)
G = D.groupby(["dataset", "model"]).agg(n=("epochs", "size"), epochs=("epochs", "mean"), best=("best", "mean"),
                                       conv=("conv", "mean"), sep=("sep", "mean"))
print(G.round(2).to_string())
order = ["DBLSTM-CNN", "LSTM", "CNN", "CNN-LSTM"]; dss = ["N-BaIoT", "CTU-13", "CICIDS2017", "IoT-23"]
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Convergence of the deep models: mean number of epochs run (including the early-stopping patience), "
         r"mean epoch with the best validation score, and mean training time per epoch (s, one GPU), over all runs of "
         r"each dataset.}", r"\label{tab:conv}", r"\begin{adjustbox}{max width=\textwidth}",
         r"\begin{tabular}{l" + "rrr" * 4 + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % d for d in dss) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * k, 4 + 3 * k) for k in range(4)),
         "Model" + " & Epochs & Best & s/ep" * 4 + r" \\", r"\midrule"]
for m in order:
    cells = [r"\textbf{DBLSTM--CNN (proposed)}" if m == "DBLSTM-CNN" else m.replace("CNN-LSTM", r"CNN--LSTM$^{a}$")]
    for d in dss:
        if (d, m) in G.index:
            g = G.loc[(d, m)]; cells += [f"{g.epochs:.1f}", f"{g.best:.1f}", f"{g.sep:.2f}"]
        else: cells += ["--"] * 3
    lines.append(" & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
          r"\par\smallskip\parbox{\linewidth}{\scriptsize $^{a}$Parallel CNN $\Vert$ LSTM on N-BaIoT, serial "
          r"CNN$\rightarrow$LSTM elsewhere. N-BaIoT used early stopping on validation loss (patience 5), the other "
          r"datasets on validation MCC (patience 6).}", r"\end{table}", ""]
open(os.path.join(T, "convergence.tex"), "w").write("\n".join(lines))
