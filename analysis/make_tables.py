# Builds every results table of the paper (LaTeX) from the results CSVs.
# Run:  python make_tables.py      (writes tables/*.tex, which main.tex \input's)
#
# Missing CSVs: if results/ctu13_v3_results.csv or results/cicids2017_results.csv
# are not present, the values printed in the Kaggle logs are used instead, and the
# cells the logs do not contain are printed as "--" (with a table note).
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
T = os.path.join(HERE, "..", "results", "latex_tables")
os.makedirs(T, exist_ok=True)

COLS = ["accuracy", "precision", "recall", "f1", "mcc", "fpr", "roc_auc", "pr_auc",
        "train_time_s", "infer_ms_per_1k_flows"]
HEAD = (r"Model & Acc & Prec & Rec & F1 & MCC & FPR & ROC-AUC & PR-AUC & Train (s) & Inf. (ms/1k) \\")

NB_NAMES = {"Parallel-DBLSTM-CNN": r"\textbf{DBLSTM--CNN (proposed)}",
            "LSTM-CNN": "Parallel LSTM--CNN", "CNN": "CNN branch only",
            "BiLSTM-only": "BiLSTM branch only", "LSTM": "LSTM",
            "Random Forest": "Random Forest", "Decision Tree": "Decision Tree", "XGBoost": "XGBoost"}
NET_NAMES = {"Parallel-DBLSTM-CNN-v1": r"\textbf{DBLSTM--CNN (proposed)}",
             "LSTM": "LSTM", "CNN": "CNN (3-layer)", "LSTM-CNN": r"CNN$\rightarrow$LSTM (serial)",
             "Random Forest": "Random Forest", "Decision Tree": "Decision Tree", "XGBoost": "XGBoost"}
NET_ORDER = list(NET_NAMES)

# ---------------------------------------------------------------------------
# Values printed in the Kaggle logs (used only when a results CSV is missing).
# Keys: mcc, roc_auc, pr_auc, train_time_s at threshold 0.5 (design A = mean over
# families of the seed mean; design B = mean over 3 seeds), plus mcc_std for B.
# ---------------------------------------------------------------------------
LOG = {
 "ctu13": {
  "A": {"Parallel-DBLSTM-CNN-v1": (77.569, 89.568, 88.598, 30.551), "LSTM": (76.698, 95.613, 92.370, 18.726),
        "CNN": (75.985, 91.064, 85.586, 22.066), "LSTM-CNN": (74.730, 94.526, 90.980, 22.716),
        "Random Forest": (71.416, 98.685, 96.997, 81.996), "Decision Tree": (62.121, 83.219, 73.192, 103.131),
        "Parallel-DBLSTM-CNN-v2": (77.831, 97.451, 94.445, 67.290), "BiLSTM-only-v2": (77.827, 97.722, 95.010, 36.726),
        "CNN-only-v2": (78.666, 96.807, 92.549, 44.451), "v2-concat-fusion": (78.755, 95.662, 93.926, 61.758),
        "v2-no-attention": (78.872, 96.478, 93.750, 56.029), "v2-no-skip": (77.431, 96.565, 92.487, 62.483)},
  "B": {"Parallel-DBLSTM-CNN-v1": (92.589, 99.297, 99.161, 20.545, 1.822), "LSTM": (92.100, 99.397, 99.329, 7.066, 0.311),
        "CNN": (92.175, 99.257, 99.082, 11.428, 1.950), "LSTM-CNN": (91.472, 99.327, 99.266, 15.681, 1.106),
        "Random Forest": (85.135, 99.383, 99.348, 44.451, 0.259), "Decision Tree": (83.984, 93.933, 93.336, 71.031, 0.047),
        "Parallel-DBLSTM-CNN-v2": (87.745, 99.336, 99.292, 25.823, 4.067), "BiLSTM-only-v2": (90.163, 99.371, 99.331, 15.770, 1.257),
        "CNN-only-v2": (89.195, 99.351, 99.309, 21.594, 3.600), "v2-concat-fusion": (86.166, 99.339, 99.288, 20.806, 3.526),
        "v2-no-attention": (90.418, 99.321, 99.242, 22.863, 1.552), "v2-no-skip": (90.011, 99.472, 99.433, 43.642, 2.768)}},
 "cicids2017": {
  "A": {"Parallel-DBLSTM-CNN-v1": (16.670, 73.335, 44.925, 30.040), "LSTM": (14.368, 76.061, 43.466, 25.532),
        "CNN": (24.546, 75.696, 52.432, 18.975), "LSTM-CNN": (18.657, 72.059, 42.782, 21.245),
        "Random Forest": (6.846, 79.091, 42.402, 157.747), "Decision Tree": (6.305, 54.733, 33.448, 131.583),
        "XGBoost": (19.656, 83.426, 60.707, 18.839),
        "Parallel-DBLSTM-CNN-v2": (14.392, 80.798, 46.857, 55.750), "BiLSTM-only-v2": (16.385, 82.212, 46.272, 34.192),
        "CNN-only-v2": (15.139, 81.273, 46.033, 35.907), "v2-concat-fusion": (23.713, 82.765, 51.493, 54.166),
        "v2-no-attention": (20.137, 80.929, 49.695, 49.447), "v2-no-skip": (17.446, 83.709, 48.608, 70.627)},
  "B": {"Parallel-DBLSTM-CNN-v1": (94.751, 99.650, 99.583, 29.167, 1.121), "LSTM": (94.116, 99.598, 99.457, 19.004, 1.179),
        "CNN": (94.597, 99.579, 99.543, 34.449, 0.351), "LSTM-CNN": (93.827, 99.540, 99.446, 26.073, 1.162),
        "Random Forest": (94.311, 99.494, 99.296, 226.141, 0.018), "Decision Tree": (89.893, 95.777, 91.298, 242.651, 0.080),
        "XGBoost": (97.643, 99.728, 99.700, 17.321, 0.188),
        "Parallel-DBLSTM-CNN-v2": (95.087, 99.781, 99.740, 65.449, 0.289), "BiLSTM-only-v2": (96.798, 99.791, 99.741, 37.393, 1.561),
        "CNN-only-v2": (95.578, 99.638, 99.567, 55.110, 2.505), "v2-concat-fusion": (96.205, 99.764, 99.723, 88.815, 1.196),
        "v2-no-attention": (97.598, 99.723, 99.676, 85.402, 0.598), "v2-no-skip": (96.197, 99.586, 99.545, 94.539, 3.026)}}}

def f(x, d=2):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"

def agg_multiseed(df, design):
    """Seed-mean per experiment, then mean over families (A) or seeds (B)."""
    d = df[(df["design"] == design) & (df.get("ctx", "seq") == "seq")] if "ctx" in df else df[df["design"] == design]
    base = d["base"] if "base" in d else d["exp"]
    g = d.assign(base=base).groupby(["model", "base"])[COLS].mean()
    out = g.groupby("model").mean()
    if design == "B":
        out["mcc_std"] = d.groupby("model")["mcc"].std()
    return out

def load_net(ds):
    """Main-table rows for CTU-13 / CICIDS2017: DataFrame indexed by model, plus a flag."""
    main_csv = {"ctu13": "ctu13_v3_results.csv", "cicids2017": "cicids2017_results.csv"}[ds]
    extra = {"ctu13": ["ctu13_xgboost_results.csv"], "cicids2017": []}[ds]
    frames, complete = [], os.path.exists(os.path.join(R, main_csv))
    if complete:
        frames.append(pd.read_csv(os.path.join(R, main_csv)))
    for e in extra:
        if os.path.exists(os.path.join(R, e)):
            frames.append(pd.read_csv(os.path.join(R, e)))
    v4 = os.path.join(R, f"{ds}_v4_results.csv")
    if os.path.exists(v4):
        frames.append(pd.read_csv(v4))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    res = {}
    for des in ("A", "B"):
        tab = agg_multiseed(df, des) if len(df) else pd.DataFrame(columns=COLS)
        for m, v in LOG[ds][des].items():
            if m in tab.index: continue
            row = {c: np.nan for c in COLS}
            row.update(mcc=v[0], roc_auc=v[1], pr_auc=v[2], train_time_s=v[3])
            if des == "B": row["mcc_std"] = v[4]
            tab.loc[m] = pd.Series(row)
        res[des] = tab
    return res, complete

def table(tab, order, names, caption, label, note="", std=False):
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule", HEAD, r"\midrule"]
    best = {c: (tab.loc[[m for m in order if m in tab.index], c].min() if c in ("fpr",)
                else tab.loc[[m for m in order if m in tab.index], c].max())
            for c in ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "pr_auc"] + ["fpr"]}
    for m in order:
        if m not in tab.index: continue
        r = tab.loc[m]; cells = []
        for c in COLS:
            v = r.get(c, np.nan)
            s = f(v, 1 if c == "train_time_s" else 2)
            if c == "mcc" and std and not np.isnan(r.get("mcc_std", np.nan)):
                s += rf"$\pm${r['mcc_std']:.1f}"
            full = tab.loc[[x for x in order if x in tab.index], c].notna().all() if c in best else False
            if full and not np.isnan(v) and abs(v - best[c]) < 1e-9:
                s = rf"\textbf{{{s}}}"
            cells.append(s)
        lines.append(names.get(m, m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip\parbox{\textwidth}{\scriptsize " + note + "}"]
    lines += [r"\end{table*}", ""]
    return "\n".join(lines)

def write(name, text):
    text = text.replace("{table*}", "{table}")   # one-column preprint: table* floats get deferred to the end
    text = text.replace(r"\begin{tabular}", r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}")
    text = text.replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")
    with open(os.path.join(T, name), "w") as fh:
        fh.write(text)
    print("wrote", name)

# ---------------------------------------------------------------------------
# N-BaIoT
# ---------------------------------------------------------------------------
nb_path = os.path.join(R, "nbaiot_results.csv")   # design A (1 seed) + design B (3 seeds)
if not os.path.exists(nb_path):
    nb_path = os.path.join(R, "nbaiot_crossdevice_results.csv")
nb = pd.read_csv(nb_path)
NB_ORDER = ["Parallel-DBLSTM-CNN", "LSTM", "CNN", "BiLSTM-only", "LSTM-CNN",
            "Random Forest", "Decision Tree", "XGBoost"]
nbA = nb[nb.design == "A"].groupby("model")[COLS].mean()
def nbB(e):                       # design B: mean over the three seeds, plus s.d. of MCC
    d = nb[nb.base == e]; t = d.groupby("model")[COLS].mean(); t["mcc_std"] = d.groupby("model").mcc.std(); return t
write("nbaiot_A.tex", table(nbA, NB_ORDER, NB_NAMES,
      "N-BaIoT, design A (leave-one-device-out): mean over the nine unseen test devices, threshold 0.5. "
      "Bold = best value in the column.", "tab:nbaiot_A",
      "Acc, Prec, Rec, F1, MCC, FPR, ROC-AUC and PR-AUC in \\%. Train = final training time on a Tesla P100/T4 GPU "
      "(trees on CPU); Inf. = inference time in ms per 1000 flows. CNN branch only and BiLSTM branch only are "
      "the two branches of the proposed model trained alone (ablation)."))
for e, cap in [("B1_gafgyt_to_mirai", "trained on Gafgyt (and benign), tested on the unseen Mirai family"),
               ("B2_mirai_to_gafgyt", "trained on Mirai (and benign), tested on the unseen Gafgyt family")]:
    t = nbB(e)
    write(f"nbaiot_{e.split('_')[0]}.tex", table(t, NB_ORDER, NB_NAMES,
          f"N-BaIoT, design {e.split('_')[0]}: {cap}. Threshold 0.5; mean over three seeds (MCC: mean$\\pm$s.d.).",
          f"tab:nbaiot_{e.split('_')[0]}", std=True))

# per-device MCC
P = nb[nb.design == "A"].pivot(index="exp", columns="model", values="mcc")[[m for m in NB_ORDER if m in set(nb.model)]]
lines = [r"\begin{table}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{N-BaIoT design A: MCC (\%) on each unseen test device.}", r"\label{tab:nbaiot_dev}",
         r"\begin{tabular}{l" + "r" * P.shape[1] + "}", r"\toprule",
         "Device & " + " & ".join({"Parallel-DBLSTM-CNN": "Prop.", "LSTM": "LSTM", "CNN": "CNN-br.",
                                   "BiLSTM-only": "BiLSTM-br.", "LSTM-CNN": "P-LSTM-CNN", "Random Forest": "RF",
                                   "Decision Tree": "DT", "XGBoost": "XGB"}[c] for c in P.columns) + r" \\", r"\midrule"]
for e, r in P.iterrows():
    lines.append(e.replace("A_dev", "") + " & " + " & ".join(f(v) for v in r.values) + r" \\")
lines.append(r"\midrule")
lines.append("Mean rank & " + " & ".join(f(v) for v in P.rank(axis=1, ascending=False).mean().values) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
write("nbaiot_dev.tex", "\n".join(lines))

# ---------------------------------------------------------------------------
# CTU-13 and CICIDS2017
# ---------------------------------------------------------------------------
status = {}
for ds, title, lab in [("ctu13", "CTU-13", "ctu"), ("cicids2017", "CICIDS2017", "cic")]:
    res, complete = load_net(ds)
    status[ds] = complete
    miss = "" if complete else (" Cells marked -- were not printed in the run log; they are filled from the "
                                "results file when it is available.")
    descA = {"ctu13": "design A (leave-one-botnet-family-out): mean over the seven unseen families of the 3-seed mean",
             "cicids2017": "design A (leave-one-attack-family-out): mean over the six unseen families of the 3-seed mean"}[ds]
    descB = {"ctu13": "design B (official CTU-13 split, scenarios 1, 2, 6, 8, 9 as test): mean over 3 seeds",
             "cicids2017": "design B (temporal split, all families seen in training): mean over 3 seeds"}[ds]
    note = ("Values in \\%, threshold 0.5. MCC in design B is mean$\\pm$s.d. over seeds. Train = final training "
            "time (s); Inf. = ms per 1000 flows." + miss)
    write(f"{lab}_A.tex", table(res["A"], NET_ORDER, NET_NAMES, f"{title}, {descA}.", f"tab:{lab}_A", note))
    write(f"{lab}_B.tex", table(res["B"], NET_ORDER, NET_NAMES, f"{title}, {descB}.", f"tab:{lab}_B", note, std=True))
    res[ds] = res
    globals()[f"RES_{lab}"] = res


# Validation-threshold metrics printed in the logs: (vt_mcc, vt_f1, vt_recall, vt_fpr)
VT = {
 "ctu13": {
  "A": {"Parallel-DBLSTM-CNN-v1": (78.916, 82.374, 81.868, 3.832), "LSTM": (74.988, 78.529, 74.548, 1.479),
        "CNN": (71.370, 74.782, 72.203, 3.840), "LSTM-CNN": (60.289, 64.203, 61.246, 3.629),
        "Random Forest": (66.303, 70.823, 73.048, 5.825), "Decision Tree": (65.531, 68.013, 61.653, 1.577)},
  "B": {"Parallel-DBLSTM-CNN-v1": (90.382, 94.919, 92.849, 2.652), "LSTM": (90.697, 95.145, 93.286, 2.715),
        "CNN": (88.560, 93.897, 90.919, 2.634), "LSTM-CNN": (89.318, 94.324, 91.656, 2.577),
        "Random Forest": (84.635, 91.111, 84.445, 0.892), "Decision Tree": (82.304, 89.596, 82.124, 1.158)}},
 "cicids2017": {
  "A": {"Parallel-DBLSTM-CNN-v1": (23.296, 37.524, 57.055, 34.346), "LSTM": (28.072, 39.415, 62.766, 31.079),
        "CNN": (22.221, 31.291, 46.845, 25.749), "LSTM-CNN": (21.258, 30.495, 46.177, 23.890),
        "Random Forest": (24.871, 31.509, 51.088, 17.134), "Decision Tree": (13.774, 21.473, 39.463, 28.533),
        "XGBoost": (32.744, 39.509, 56.916, 20.401)},
  "B": {"Parallel-DBLSTM-CNN-v1": (95.689, 97.309, 95.097, 0.223), "LSTM": (91.286, 94.316, 90.665, 0.905),
        "CNN": (89.813, 93.194, 87.555, 0.124), "LSTM-CNN": (95.071, 96.915, 94.277, 0.183),
        "Random Forest": (89.466, 93.085, 87.432, 0.276), "Decision Tree": (89.176, 93.512, 94.307, 4.885),
        "XGBoost": (97.518, 98.474, 97.055, 0.042)}}}
VT_COLS = ["vt_mcc", "vt_f1", "vt_recall", "vt_fpr"]

def vt_table(ds):
    """Design A/B validation-threshold metrics: CSV if present, else log values."""
    out = {}
    files = [os.path.join(R, x) for x in {"ctu13": ["ctu13_v3_results.csv", "ctu13_xgboost_results.csv"],
                                          "cicids2017": ["cicids2017_results.csv"]}[ds]]
    frames = [pd.read_csv(p) for p in files if os.path.exists(p)]
    df = pd.concat(frames, ignore_index=True) if frames else None
    for des in ("A", "B"):
        rows = {m: dict(zip(VT_COLS, v)) for m, v in VT[ds][des].items()}
        if df is not None:
            d = df[(df.design == des) & (df.ctx == "seq")]
            g = d.groupby(["model", "base"])[VT_COLS].mean().groupby("model").mean()
            for m, r in g.iterrows():
                rows[m] = r.to_dict()
        out[des] = pd.DataFrame(rows).T
    return out

def compact(blocks, order, names, caption, label, note=""):
    """blocks: list of (title, DataFrame, [(col, header, lower_is_better)])."""
    ncol = sum(len(b[2]) for b in blocks)
    lines = [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * ncol + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(b[2])}}}{{c}}{{{b[0]}}}" for b in blocks) + r" \\"]
    k = 2; cm = []
    for b in blocks:
        cm.append(rf"\cmidrule(lr){{{k}-{k + len(b[2]) - 1}}}"); k += len(b[2])
    lines += ["".join(cm), "Model & " + " & ".join(h for b in blocks for _, h, _ in b[2]) + r" \\", r"\midrule"]
    for m in order:
        if not any(m in b[1].index for b in blocks): continue
        cells = []
        for _, t, cols in blocks:
            for c, _, low in cols:
                if m not in t.index or c not in t.columns or pd.isna(t.loc[m, c]):
                    cells.append("--"); continue
                v = float(t.loc[m, c]); s = f(v, 1 if "time" in c else 2)
                if c == "mcc" and "mcc_std" in t.columns and not pd.isna(t.loc[m].get("mcc_std", np.nan)):
                    s += rf"$\pm${t.loc[m, 'mcc_std']:.1f}"
                if "time" not in c:
                    col = t.loc[[x for x in order if x in t.index], c].astype(float)
                    if col.notna().all() and round(v, 2) == round(col.min() if low else col.max(), 2):
                        s = rf"\textbf{{{s}}}"
                cells.append(s)
        lines.append(names.get(m, m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(r"\par\smallskip\parbox{\textwidth}{\scriptsize " + note + "}")
    lines += [r"\end{table*}", ""]
    return "\n".join(lines)

MAINC = [("mcc", "MCC", False), ("roc_auc", "ROC-AUC", False), ("pr_auc", "PR-AUC", False),
         ("train_time_s", "Train (s)", True)]
VTC = [("vt_mcc", "MCC", False), ("vt_f1", "F1", False), ("vt_recall", "Recall", False), ("vt_fpr", "FPR", True)]
NOTE = ("MCC, ROC-AUC and PR-AUC in \\%; MCC at the default threshold 0.5. Train = time of the final training run "
        "(GPU for deep models, CPU for trees). Bold = best value in the column.")

nbB1 = nbB("B1_gafgyt_to_mirai")
nbB2 = nbB("B2_mirai_to_gafgyt")
write("main_nbaiot.tex", compact(
    [("A: unseen device (mean of 9)", nbA, MAINC), ("B1: Gafgyt $\\rightarrow$ Mirai", nbB1, MAINC[:3]),
     ("B2: Mirai $\\rightarrow$ Gafgyt", nbB2, MAINC[:3])],
    NB_ORDER, NB_NAMES, "N-BaIoT results under the common metric set.", "tab:main_nbaiot",
    NOTE + " Design A: one seed, mean of 9 devices. Design B: mean$\pm$s.d.\ over 3 seeds. CNN branch only and BiLSTM branch only are the two branches of the proposed model "
    "trained alone (ablation)."))
for ds, title, lab, da, db in [("ctu13", "CTU-13", "ctu", "A: unseen family (mean of 7)", "B: official split"),
                               ("cicids2017", "CICIDS2017", "cic", "A: unseen attack family (mean of 6)",
                                "B: temporal split")]:
    res = globals()[f"RES_{lab}"]
    write(f"main_{lab}.tex", compact([(da, res["A"], MAINC), (db, res["B"], MAINC)], NET_ORDER, NET_NAMES,
          f"{title} results under the common metric set.", f"tab:main_{lab}",
          NOTE + " Design A: mean over families of the 3-seed mean. Design B: mean$\\pm$s.d. over 3 seeds."))
    vt = vt_table(ds)
    write(f"vt_{lab}.tex", compact([(da, vt["A"], VTC), (db, vt["B"], VTC)], NET_ORDER, NET_NAMES,
          f"{title}: metrics at the decision threshold chosen on the validation data (\\%).", f"tab:vt_{lab}",
          "The threshold maximising validation MCC is applied to the test data. Bold = best in the column."))

# ---------------------------------------------------------------------------
# Architecture variants (exploratory): MCC and PR-AUC, both datasets, both designs
# ---------------------------------------------------------------------------
VAR = [("Parallel-DBLSTM-CNN-v1", "v1 (proposed, pre-specified)"),
       ("Parallel-DBLSTM-CNN-v2", "v2: attention + gated fusion"),
       ("v2-concat-fusion", "v2, concatenation fusion"), ("v2-no-attention", "v2, no attention"),
       ("v2-no-skip", "v2, no target-flow skip"), ("BiLSTM-only-v2", "v2, BiLSTM branch only"),
       ("CNN-only-v2", "v2, CNN branch only"),
       ("Parallel-DBLSTM-CNN-v4", "v4: quantile input + num. embeddings + EMA"),
       ("v4-no-ema", "v4, no EMA"), ("v4-no-numemb", "v4, no numerical embeddings"),
       ("v4-no-quantile", "v4, no quantile input")]
lines = [r"\begin{table*}[!htbp]", r"\centering", r"\scriptsize",
         r"\caption{Exploratory architecture variants of DBLSTM--CNN (threshold-0.5 MCC and PR-AUC, \%, "
         r"same protocol and seeds as Tables~\ref{tab:main_ctu} and \ref{tab:main_cic}). These variants were designed after the "
         r"first test results were seen, so they are reported for completeness and are not used as the proposed model.}",
         r"\label{tab:variants}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{CTU-13} & \multicolumn{4}{c}{CICIDS2017} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Variant & MCC A & PR-AUC A & MCC B & PR-AUC B & MCC A & PR-AUC A & MCC B & PR-AUC B \\", r"\midrule"]
for m, lab_ in VAR:
    cells = []
    for lab in ("ctu", "cic"):
        res = globals()[f"RES_{lab}"]
        for des in ("A", "B"):
            t = res[des]
            for c in ("mcc", "pr_auc"):
                cells.append(f(t.loc[m, c]) if m in t.index else "--")
    # reorder to MCC A, PR A, MCC B, PR B per dataset
    lines.append(lab_ + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
write("variants.tex", "\n".join(lines))

# ---------------------------------------------------------------------------
# IoT-23 (same layout as CTU-13 / CICIDS2017), only when its results file exists
# ---------------------------------------------------------------------------
iot = os.path.join(R, "iot23_results.csv")
if os.path.exists(iot):
    d = pd.read_csv(iot)
    res = {des: agg_multiseed(d, des) for des in ("A", "B")}
    write("main_iot.tex", compact([("A: unseen malware family", res["A"], MAINC), ("B: temporal split", res["B"], MAINC)],
          NET_ORDER, NET_NAMES, "IoT-23 results under the common metric set.", "tab:main_iot",
          NOTE + " Design A: mean over families of the 3-seed mean. Design B: mean$\\pm$s.d. over 3 seeds."))
    vt = {des: d[(d.design == des) & (d.ctx == "seq")].groupby(["model", "base"])[VT_COLS].mean().groupby("model").mean()
          for des in ("A", "B")}
    write("vt_iot.tex", compact([("A: unseen malware family", vt["A"], VTC), ("B: temporal split", vt["B"], VTC)],
          NET_ORDER, NET_NAMES, "IoT-23: metrics at the decision threshold chosen on the validation data (\\%).",
          "tab:vt_iot", "The threshold maximising validation MCC is applied to the test data."))
    status["iot23"] = True
else:
    status["iot23"] = False
print("complete results files:", status)
