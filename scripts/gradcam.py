"""Grad-CAM figures for B's fine-tuned ConvNeXt-Tiny (512 px).

Usage (from repo root):
    python3 scripts/gradcam.py --weights b_convnext_tiny_512_nojitter.pt
    python3 scripts/gradcam.py --random-weights      # pipeline smoke test only

Outputs (docs/gradcam/):
    gradcam_per_class.png   one correct holdout example per class
    gradcam_errors.png      Stratus predicted as Nimbostratus, CAM for class 1 vs 4
    takeaways.txt           numbers for the pitch
"""
import argparse, json
from pathlib import Path

import numpy as np, pandas as pd, torch, timm
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

ap = argparse.ArgumentParser()
ap.add_argument("--weights")
ap.add_argument("--random-weights", action="store_true")
ap.add_argument("--out", default="docs/gradcam")
args = ap.parse_args()

DATA = Path("skyclass-dataset")
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
SIZE = 512
classes = json.loads((DATA / "classes.json").read_text())
short = ["Clear", "Cb/Ns", "Cumulus", "Sc/As", "Stratus", "Cs/Ci", "Ac/Cc"]

# ---- model ----
model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=7)
if not args.random_weights:
    sd = torch.load(args.weights, map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
model.eval()

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

def load(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
    rgb = np.asarray(Image.alpha_composite(bg, im).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    return rgb, ((x - MEAN) / STD)[None]

# ---- holdout predictions (computed with the model itself) ----
m = pd.read_csv(DATA / "manifest.csv")
ho_ids = set(pd.read_csv("shared/holdout_ids.csv").image_id)
ho = m[m.image_id.isin(ho_ids)].reset_index(drop=True)
ho["label"] = ho.label.astype(int)

probs = []
with torch.no_grad():
    for i in range(0, len(ho), 16):
        xs = torch.cat([load(DATA / p)[1] for p in ho.path[i:i + 16]])
        probs.append(model(xs).softmax(1).numpy())
        print(f"\rpredict {min(i + 16, len(ho))}/{len(ho)}", end="", flush=True)
print()
probs = np.concatenate(probs)
ho["pred"] = probs.argmax(1)
ho["conf"] = probs.max(1)
from sklearn.metrics import f1_score
f1 = f1_score(ho.label, ho.pred, labels=range(7), average="macro", zero_division=0)
print(f"holdout Macro-F1 of this model: {f1:.4f}")

cam = GradCAM(model=model, target_layers=[model.stages[-1]])
def gradcam(x, cls):
    return cam(input_tensor=x, targets=[ClassifierOutputTarget(int(cls))])[0]

# sky-circle mask: pixels that are not black border
yy, xx = np.mgrid[:SIZE, :SIZE]
circle = ((xx - SIZE / 2 + .5) ** 2 + (yy - SIZE / 2 + .5) ** 2) <= (SIZE / 2) ** 2

def inside_share(heat, rgb):
    sky = circle & (rgb.sum(-1) > 15)
    return heat[sky].sum() / max(heat.sum(), 1e-8), sky.mean()

# ---- figure 1: one confident correct example per class ----
fig, axes = plt.subplots(2, 7, figsize=(21, 6.6))
shares = []
for c in range(7):
    cand = ho[(ho.label == c) & (ho.pred == c)].sort_values("conf", ascending=False)
    ax_o, ax_c = axes[0, c], axes[1, c]
    for a in (ax_o, ax_c): a.axis("off")
    if cand.empty:
        ax_o.set_title(f"{c} {short[c]}\n(no correct example)", fontsize=10); continue
    r = cand.iloc[0]
    rgb, x = load(DATA / r.path)
    heat = gradcam(x, c)
    shares.append(inside_share(heat, rgb)[0])
    ax_o.imshow(rgb); ax_o.set_title(f"{c} {short[c]}\npred {short[r.pred]} ({r.conf:.0%})", fontsize=10)
    ax_c.imshow(show_cam_on_image(rgb / 255.0, heat, use_rgb=True))
fig.suptitle("Where does the model look? Grad-CAM for the predicted class (one correct holdout image per class)", fontsize=13)
plt.tight_layout(); fig.savefig(OUT / "gradcam_per_class.png", dpi=110); plt.close(fig)

# ---- figure 2: Stratus (4) predicted as Cb/Ns (1) ----
err = ho[(ho.label == 4) & (ho.pred == 1)].sort_values("conf", ascending=False).head(3)
if err.empty:  # fall back to any error
    err = ho[ho.label != ho.pred].sort_values("conf", ascending=False).head(3)
n = len(err)
if n:
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.4 * n), squeeze=False)
    for row, (_, r) in zip(axes, err.iterrows()):
        rgb, x = load(DATA / r.path)
        p = probs[r.name]
        for a in row: a.axis("off")
        row[0].imshow(rgb); row[0].set_title(f"true {short[r.label]}, pred {short[r.pred]}", fontsize=10)
        for a, c in ((row[1], r.pred), (row[2], r.label)):
            a.imshow(show_cam_on_image(rgb / 255.0, gradcam(x, c), use_rgb=True))
            a.set_title(f"Grad-CAM for '{short[c]}' (p={p[c]:.0%})", fontsize=10)
    fig.suptitle("Errors: what does the model look at for the wrong vs. the true class?", fontsize=12)
    plt.tight_layout(); fig.savefig(OUT / "gradcam_errors.png", dpi=110); plt.close(fig)

# ---- attention inside the sky circle over all correct holdout images ----
all_shares, sky_frac = [], []
for i, r in ho[ho.label == ho.pred].iterrows():
    rgb, x = load(DATA / r.path)
    s, f = inside_share(gradcam(x, r.pred), rgb)
    all_shares.append(s); sky_frac.append(f)
    print(f"\rcam {len(all_shares)}/{(ho.label == ho.pred).sum()}", end="", flush=True)
print()

cm = pd.crosstab(ho.label, ho.pred).reindex(index=range(7), columns=range(7), fill_value=0)
txt = (f"Model holdout Macro-F1: {f1:.4f}\n"
       f"Share of Grad-CAM attention inside the sky area (mean over {len(all_shares)} correct holdout images): "
       f"{np.mean(all_shares):.1%} (sky area covers {np.mean(sky_frac):.1%} of the image)\n"
       f"Stratus->Cb/Ns errors: {int(cm.loc[4, 1])} of {int(cm.loc[4].sum())}; "
       f"Sc/As->Stratus errors: {int(cm.loc[3, 4])} of {int(cm.loc[3].sum())}\n")
(OUT / "takeaways.txt").write_text(txt)
print(txt)
