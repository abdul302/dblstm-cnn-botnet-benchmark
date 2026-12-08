# Redraws two figures of the paper in one consistent palette (vector PDF):
#  reliability.pdf : CTU-13 and CICIDS2017 reliability diagrams in one row (A and B designs)
#  cd_mcc.pdf      : critical-difference diagram from cross_dataset/summary_mcc.csv
# usage: python figs.py OUTDIR SUMMARY_MCC_CSV CTU_DIR[,CTU_DIR2] CIC_DIR[,CIC_DIR2]
import sys, os, glob, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT, SUMM, CTU, CIC = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
PAL = [("Parallel-DBLSTM-CNN-v1", "DBLSTM-CNN", "#6C3483", "o"), ("LSTM", "LSTM", "#CA6F1E", "D"),
       ("XGBoost", "XGBoost", "#2471A3", "^"), ("Random_Forest", "Random Forest", "#1E8449", "s")]
NB = 15
def load(dirs, des, mdl):
    ys, ps = [], []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "per_run", f"{des}_*_{mdl}.npz"), recursive=True):
            stem = os.path.basename(f)[:-4]
            if "_noctx" in stem or not re.match(rf"^{des}_[A-Za-z]+(_s\d+)?_{mdl}$", stem): continue
            z = np.load(f, allow_pickle=False); ys.append(z["y"]); ps.append(z["p"])
    return (np.concatenate(ys), np.concatenate(ps)) if ys else (None, None)

panels = [(CTU, "A", "CTU-13 A: unseen family"), (CTU, "B", "CTU-13 B: official split"),
          (CIC, "A", "CICIDS2017 A: unseen family"), (CIC, "B", "CICIDS2017 B: temporal split")]
fig, ax = plt.subplots(2, 4, figsize=(7.2, 2.85), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08, "wspace": 0.12},
                       sharex=True)
e = np.linspace(0, 1, NB + 1)
for k, (dirs, des, title) in enumerate(panels):
    a, h = ax[0, k], ax[1, k]
    a.plot([0, 1], [0, 1], color="#999999", ls=":", lw=0.8)
    for mdl, lab, col, mk in PAL:
        y, p = load(dirs, des, mdl)
        if y is None: print("missing", des, mdl, dirs); continue
        idx = np.clip(np.digitize(p, e[1:-1]), 0, NB - 1); ok = [b for b in range(NB) if (idx == b).sum() > 50]
        a.plot([p[idx == b].mean() for b in ok], [y[idx == b].mean() for b in ok], "-", marker=mk, ms=2.6, lw=0.9,
               color=col, label=lab)
        h.step((e[:-1] + e[1:]) / 2, np.bincount(idx, minlength=NB) / len(p) * 100, where="mid", color=col, lw=0.8)
    a.set_title(title, fontsize=7.5, loc="left", color="#333333")
    a.set_xlim(0, 1); a.set_ylim(-0.02, 1.02); h.set_yscale("log"); h.set_ylim(0.01, 100)
    for z in (a, h):
        z.grid(color="#eeeeee", lw=0.5); z.tick_params(length=2)
        for s in ("top", "right"): z.spines[s].set_visible(False)
    h.set_xticks([0, 0.5, 1]); h.set_xticklabels(["0", "0.5", "1"])
    if k == 0: a.set_ylabel("observed botnet share"); h.set_ylabel("% flows")
    else: a.set_yticklabels([]); h.set_yticklabels([])
fig.text(0.5, 0.005, "predicted probability", ha="center")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
fig.subplots_adjust(left=0.075, right=0.995, top=0.85, bottom=0.12)
fig.savefig(os.path.join(OUT, "reliability.pdf")); plt.close(fig)

# critical-difference diagram
s = pd.read_csv(SUMM).set_index("model")["mean_rank"].sort_values()
names = {"DBLSTM-CNN": "DBLSTM-CNN", "XGBoost": "XGBoost", "CNN": "CNN", "LSTM": "LSTM", "RF": "Random Forest", "DT": "Decision Tree"}
k_, n_, q = len(s), 36, 2.850                      # q_0.05 for k = 6 (Demsar 2006)
CD = q * np.sqrt(k_ * (k_ + 1) / (6 * n_)); print("CD", round(CD, 3), s.round(2).to_dict())
fig, a = plt.subplots(figsize=(6.0, 1.55)); a.set_xlim(7.75, -0.75); a.set_ylim(-2.9, 1.3); a.axis("off")
a.plot([6, 1], [0, 0], color="#333333", lw=0.8)
for r in range(1, 7):
    a.plot([r, r], [0, 0.12], color="#333333", lw=0.8); a.text(r, 0.22, str(r), ha="center", va="bottom")
a.plot([6, 6 - CD], [0.85, 0.85], color="#C0392B", lw=1.6); a.text(6 - CD / 2, 0.95, f"CD = {CD:.2f}", ha="center",
       va="bottom", color="#C0392B")
col = {"DBLSTM-CNN": "#6C3483", "LSTM": "#CA6F1E", "XGBoost": "#2471A3", "RF": "#1E8449", "CNN": "#555555", "DT": "#555555"}
best = list(s.index[:3]); worst = list(s.index[3:])
for i, m in enumerate(best):
    y = -0.55 - 0.55 * i; r = s[m]
    a.plot([r, r, 0.95], [0, y, y], color=col[m], lw=0.9)
    a.text(0.9, y, f"{names[m]} ({r:.2f})", ha="left", va="center", color=col[m], fontweight="bold" if m == "DBLSTM-CNN" else None)
for i, m in enumerate(worst):
    y = -0.55 - 0.55 * i; r = s[m]
    a.plot([r, r, 6.05], [0, y, y], color=col[m], lw=0.9)
    a.text(6.1, y, f"{names[m]} ({r:.2f})", ha="right", va="center", color=col[m])
# cliques: maximal groups whose rank range < CD
rk = s.values; cl = []
for i in range(k_):
    j = max(j for j in range(k_) if rk[j] - rk[i] < CD)
    if j > i and not any(a0 <= i and j <= b0 for a0, b0 in cl): cl.append((i, j))
for c, (i, j) in enumerate(cl):
    y = -2.1 - 0.3 * c
    a.plot([rk[i] - 0.03, rk[j] + 0.03], [y, y], color="#222222", lw=2.0, solid_capstyle="butt")
print("cliques", [(s.index[i], s.index[j]) for i, j in cl])
fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
fig.savefig(os.path.join(OUT, "cd_mcc.pdf")); plt.close(fig)
