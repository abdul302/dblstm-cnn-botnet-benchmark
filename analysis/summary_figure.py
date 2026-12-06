"""Summary figure: mean MCC at tau=0.5 per test setting, known vs unseen families.
Reads the 36 cross-dataset blocks (cross_dataset/blocks.csv) and writes figures/summary_mcc.pdf/.png."""
import os, sys
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "cross_dataset", "blocks.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "results", "figures")
d = pd.read_csv(BLOCKS)
def setting(r):
    if r.block.startswith("A_"): return (r.dataset, "A")
    return (r.dataset, r.block.split("_")[0])
d["key"] = d.apply(setting, axis=1)
m = d.groupby(["key", "model"]).mcc.mean().unstack()
panels = [("Families seen in training", [(("N-BaIoT","A"),"N-BaIoT\nnew device"), (("CTU-13","B"),"CTU-13\nofficial"),
                                         (("CICIDS2017","B"),"CICIDS\ntemporal"), (("IoT-23","B"),"IoT-23\ntemporal")]),
          ("Families unseen in training", [(("N-BaIoT","B1"),"N-BaIoT\nG→M"), (("N-BaIoT","B2"),"N-BaIoT\nM→G"),
                                         (("CTU-13","A"),"CTU-13\nnew family"), (("CICIDS2017","A"),"CICIDS\nnew family"),
                                         (("IoT-23","A"),"IoT-23\nnew family")])]
models = [("DBLSTM-CNN","DBLSTM-CNN","#6C3483"), ("LSTM","LSTM","#CA6F1E"), ("XGBoost","XGBoost","#2471A3"), ("RF","Random Forest","#1E8449")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios":[4,5]}, sharey=True)
w = 0.19
for ax, (title, items) in zip(axes, panels):
    x = np.arange(len(items))
    for j, (col, lab, c) in enumerate(models):
        v = [m.loc[[k], col].values[0] for k, _ in items]
        ax.bar(x + (j-1.5)*w, v, w*0.9, color=c, label=lab, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in items], fontsize=8)
    ax.set_title(title, fontsize=9, color="#333333", loc="left")
    ax.set_ylim(-5, 102); ax.axhline(0, color="#999999", lw=0.6)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0); ax.tick_params(length=0)
axes[0].set_ylabel("MCC at τ = 0.5 (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "summary_mcc.pdf")); fig.savefig(os.path.join(OUT, "summary_mcc.png"), dpi=200)
print(m.round(1).to_string())
