"""Cluster plot (t-SNE of frozen DINOv2 features) + overfitting curves -> docs/results/
Run from repo root. Needs features/vit_base_patch14_dinov2.lvd142m_224_tta4.npz (from a_baseline.ipynb)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

OUT = Path("docs/results"); OUT.mkdir(parents=True, exist_ok=True)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
names = ["Clear sky", "Cb/Ns", "Cumulus", "Sc/As", "Stratus", "Cs/Ci", "Ac/Cc"]

m = pd.read_csv("skyclass-dataset/manifest.csv")
F = np.load("features/vit_base_patch14_dinov2.lvd142m_224_tta4.npz")["F"]
tr_mask = (m.split == "train").to_numpy()
y_all = m.label.to_numpy()
ho_ids = set(pd.read_csv("shared/holdout_ids.csv").image_id)
is_ho = m.image_id.isin(ho_ids).to_numpy()

# ---- 1) t-SNE cluster plot of all labelled images -----------------------------------------
X, y = F[tr_mask], y_all[tr_mask].astype(int)
Z = TSNE(n_components=2, perplexity=35, random_state=0, init="pca").fit_transform(StandardScaler().fit_transform(X))
fig, ax = plt.subplots(figsize=(9, 7.5))
for c in range(7):
    s = y == c
    ax.scatter(Z[s, 0], Z[s, 1], s=16, color=CAT[c], alpha=0.75, edgecolors="white", linewidths=0.4, label=f"{c} {names[c]}")
for c in range(7):
    cx, cy = np.median(Z[y == c], axis=0)
    ax.text(cx, cy, f"{c} {names[c]}", ha="center", va="center", fontsize=12, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc=CAT[c], ec="white", lw=1.5))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=11, markerscale=1.8)
ax.set_title("Each dot = one training image (1,381). Position = how similar the pretrained model finds them\n"
             "Classes form clusters by themselves – 3 Sc/As and 4 Stratus overlap (our main error)",
             loc="left", color=TEXT, fontsize=12)
plt.tight_layout(); fig.savefig(OUT / "5_clusters.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)

# ---- 2) overfitting curves (logistic regression on the same features) ---------------------
trn = tr_mask & ~is_ho; hol = tr_mask & is_ho
Xtr, ytr, Xho, yho = F[trn], y_all[trn].astype(int), F[hol], y_all[hol].astype(int)
f1 = lambda a, b: f1_score(a, b, labels=range(7), average="macro", zero_division=0)
clf = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))

Cs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3]
cc = []
for C in Cs:
    mdl = clf(C).fit(Xtr, ytr)
    cc.append((f1(ytr, mdl.predict(Xtr)), f1(yho, mdl.predict(Xho))))
cc = np.array(cc)

fracs = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
rng = np.random.default_rng(0); lc = []
bestC = Cs[int(cc[:, 1].argmax())]
for fr in fracs:
    r = []
    for seed in range(3):
        idx = np.concatenate([rng.permutation(np.where(ytr == c)[0])[:max(2, int(fr * (ytr == c).sum()))] for c in range(7)])
        mdl = clf(bestC).fit(Xtr[idx], ytr[idx])
        r.append((f1(ytr[idx], mdl.predict(Xtr[idx])), f1(yho, mdl.predict(Xho))))
    lc.append((int(fr * len(ytr)), *np.mean(r, 0)))
lc = np.array(lc)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
ax.plot(Cs, cc[:, 0], color=CAT[1], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5)
ax.plot(Cs, cc[:, 1], color=CAT[0], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5)
ax.set_xscale("log"); ax.set_ylim(0.5, 1.03)
ax.text(Cs[-1], cc[-1, 0] + 0.02, "training images", color=TEXT, ha="right", fontsize=11)
ax.text(Cs[-1], cc[-1, 1] - 0.05, "holdout (unseen)", color=TEXT, ha="right", fontsize=11)
ax.axvline(bestC, color=TEXT2, lw=1, ls="--")
ax.text(bestC, 0.53, f" best C = {bestC:g}", color=TEXT2, fontsize=10)
ax.set_xlabel("C: model freedom (left = strongly regularised, right = free)")
ax.set_ylabel("Macro-F1"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("Too free → memorises training images (overfitting)", loc="left", color=TEXT, fontsize=12)

ax = axes[1]
ax.plot(lc[:, 0], lc[:, 1], color=CAT[1], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5)
ax.plot(lc[:, 0], lc[:, 2], color=CAT[0], lw=2, marker="o", ms=7, markeredgecolor="white", markeredgewidth=1.5)
ax.set_ylim(0.5, 1.03)
ax.text(lc[-1, 0], lc[-1, 1] + 0.02, "training images", color=TEXT, ha="right", fontsize=11)
ax.text(lc[-1, 0], lc[-1, 2] - 0.05, "holdout (unseen)", color=TEXT, ha="right", fontsize=11)
ax.set_xlabel("Number of training images"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("More data → the gap shrinks, holdout still rising", loc="left", color=TEXT, fontsize=12)
plt.tight_layout(); fig.savefig(OUT / "6_overfitting.png", bbox_inches="tight", pad_inches=0.25); plt.close(fig)

print("C curve (C, train, holdout):"); [print(f"  {C:g}: {a:.3f} {b:.3f}") for C, (a, b) in zip(Cs, cc)]
print("learning curve (n, train, holdout):"); [print(f"  {int(n)}: {a:.3f} {b:.3f}") for n, a, b in lc]
