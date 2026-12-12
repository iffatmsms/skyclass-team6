"""Result charts for the pitch -> docs/results/*.png  (run from repo root)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix

OUT = Path("docs/results"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})
P = [f"p{i}" for i in range(7)]
short = ["Clear sky", "Cumulonimbus/Nimbostratus", "Cumulus", "Stratocumulus/Altostratus",
         "Stratus", "Cirrostratus/Cirrus", "Altocumulus/Cirrocumulus"]

m = pd.read_csv("skyclass-dataset/manifest.csv")
ho = m[m.image_id.isin(pd.read_csv("shared/holdout_ids.csv").image_id)][["image_id", "label"]]
ho["label"] = ho.label.astype(int)
def scores(name):
    d = ho.merge(pd.read_csv(f"preds/{name}_holdout.csv"), on="image_id")
    y, p = d.label.to_numpy(), d[P].to_numpy().argmax(1)
    return (f1_score(y, p, labels=range(7), average="macro", zero_division=0),
            f1_score(y, p, labels=range(7), average=None, zero_division=0), confusion_matrix(y, p, labels=range(7)))

# 1) leaderboard progression ------------------------------------------------
lb = [("#1", "", 80.63), ("#2", "", 93.67), ("#4", "A alone", 93.81),
      ("#5", "A + B", 96.05), ("#10", "A + 2×B + A-ft\n(4 models)", 97.12)]
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(lb)); y = [v for *_, v in lb]
ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, zorder=3)
for xi, (_, lab, v) in zip(x, lb):
    if lab or xi == 0:
        ax.annotate(f"{v:.2f} %" + (f"\n{lab}" if lab else ""), (xi, v), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=11, color=TEXT)
ax.set_xticks(x, [s for s, *_ in lb]); ax.set_xlabel("Submission")
ax.set_ylabel("Macro-F1 (validation leaderboard, %)"); ax.set_ylim(75, 101)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("Leaderboard: combining different models gives the jumps", loc="left", color=TEXT, fontsize=13)
plt.tight_layout(); fig.savefig(OUT / "1_leaderboard.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)

# 2) model comparison on holdout --------------------------------------------
models = [("A: frozen ConvNeXt + LogReg (a_rotaug)", "a_rotaug"),
          ("B: fine-tuned ConvNeXt-Tiny (b_convnext_tiny_384)", "b_convnext_tiny_384"),
          ("A + B ensemble (average of probabilities)", "ens_a_rotaug+b_convnext_tiny_384")]
res = {n: scores(n) for _, n in models}
fig, ax = plt.subplots(figsize=(8, 3.2))
vals = [res[n][0] for _, n in models]
cols = [GRAY, GRAY, BLUE]
ax.barh(range(3), vals, color=cols, height=0.55)
for i, v in enumerate(vals):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=12, color=TEXT)
ax.set_yticks(range(3), [l for l, _ in models]); ax.invert_yaxis()
ax.set_xlim(0.85, 0.94); ax.set_xlabel("Macro-F1 on our internal holdout (277 images)")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("Two different approaches – combined they beat each one alone", loc="left", color=TEXT, fontsize=13)
plt.tight_layout(); fig.savefig(OUT / "2_models.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)

# 3) per-class F1 of the ensemble -------------------------------------------
_, pc, cm = res["ens_a_rotaug+b_convnext_tiny_384"]
counts = m[m.split == "train"].label.astype(int).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(range(7), pc, color=BLUE, height=0.6)
for i, v in enumerate(pc):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=11, color=TEXT)
ax.set_yticks(range(7), [f"{i} {s}  (n={counts[i]})" for i, s in enumerate(short)]); ax.invert_yaxis()
ax.set_xlim(0.7, 1.02); ax.set_xlabel("F1 per class (holdout) – n = training images")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("Every class is recognised – even rare ones (n = 60–64)", loc="left", color=TEXT, fontsize=13)
plt.tight_layout(); fig.savefig(OUT / "3_per_class.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)

# 4) confusion matrix of the ensemble ---------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2f8", "#257de0", "#0b3d7a"])
norm = cm / cm.sum(1, keepdims=True)
ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if norm[i, j] > 0.5 else TEXT)
ax.set_xticks(range(7), range(7)); ax.set_yticks(range(7), [f"{i} {s}" for i, s in enumerate(short)])
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Confusion matrix (A+B ensemble, holdout)\nDiagonal = correct; most errors: 3 ↔ 4 (two grey cloud decks)",
             loc="left", color=TEXT, fontsize=12)
plt.tight_layout(); fig.savefig(OUT / "4_confusion.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.png")))
print("ensemble per-class", np.round(pc, 3)); print(cm)
