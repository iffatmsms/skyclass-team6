"""Collects all results for the LightningChart dashboard into dashboard/data.js.
Run from the repo root: .venv/bin/python dashboard/export_data.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "skyclass-dataset"
P = [f"p{i}" for i in range(7)]
CLASSES = ["Clear sky", "Cumulonimbus / Nimbostratus", "Cumulus", "Stratocumulus / Altostratus",
           "Stratus", "Cirrostratus / Cirrus", "Altocumulus / Cirrocumulus"]
m = pd.read_csv(D / "manifest.csv").set_index("image_id")

def load(name, kind="holdout"):
    return pd.read_csv(ROOT / "preds" / f"{name}_{kind}.csv").set_index("image_id").sort_index()

def scores(name):
    df = load(name); y = m.loc[df.index, "label"].astype(int).values; pred = df[P].values.argmax(1)
    return y, pred, df[P].values

models = {"a_logreg": "ConvNeXt 224px, 4 rotations", "a_rotaug": "ConvNeXt 224px, rotations as training samples",
          "a_convnext384": "ConvNeXt 384px", "a_dinov2": "DINOv2 ViT-B 224px",
          "b_convnext_tiny_384": "B: fine-tuned ConvNeXt-Tiny 384px"}
models = {k: v for k, v in models.items() if (ROOT / "preds" / f"{k}_holdout.csv").exists()}
f1 = lambda y, p: float(f1_score(y, p, labels=range(7), average="macro", zero_division=0))

experiments, per_class = [], {}
for name, label in models.items():
    y, pred, _ = scores(name)
    experiments.append({"name": name, "label": label, "f1": round(f1(y, pred), 4)})
    per_class[name] = [round(float(v), 4) for v in f1_score(y, pred, labels=range(7), average=None, zero_division=0)]
if {"a_logreg", "a_dinov2"} <= models.keys():
    y, _, pa = scores("a_logreg"); _, _, pb = scores("a_dinov2")
    experiments.append({"name": "ens_logreg_dinov2", "label": "Ensemble 0.7 ConvNeXt + 0.3 DINOv2 (weights chosen on holdout)",
                        "f1": round(f1(y, (0.7 * pa + 0.3 * pb).argmax(1)), 4)})

if {"a_rotaug", "b_convnext_tiny_384"} <= models.keys():
    y, _, pa = scores("a_rotaug"); _, _, pb = scores("b_convnext_tiny_384")
    experiments.append({"name": "ens_a_b", "label": "Ensemble A + B (0.5 a_rotaug + 0.5 b_convnext_tiny_384)",
                        "f1": round(f1(y, (0.5 * pa + 0.5 * pb).argmax(1)), 4)})

best = "a_rotaug" if "a_rotaug" in models else "a_logreg"
y, pred, _ = scores(best)
cm = confusion_matrix(y, pred, labels=range(7))

train = m[m.split == "train"]
hidden_pred = load(best, "hidden")[P].values.argmax(1)
dist = {"train": [round(float(v), 4) for v in train.label.astype(int).value_counts(normalize=True).reindex(range(7), fill_value=0)],
        "hidden_pred": [round(float(v), 4) for v in pd.Series(hidden_pred).value_counts(normalize=True).reindex(range(7), fill_value=0)],
        "train_counts": [int(v) for v in train.label.astype(int).value_counts().reindex(range(7), fill_value=0)]}

tta_file = ROOT / "dashboard" / "exp_tta.json"
rotation = json.loads(tta_file.read_text()) if tta_file.exists() else {}

data = {"classes": CLASSES, "best": best, "holdout_n": int(len(y)), "experiments": experiments,
        "per_class_f1": per_class, "confusion": {"model": best, "matrix": cm.tolist()},
        "distribution": dist, "rotation": rotation,
        "leaderboard": {"validation_macro_f1": 93.67, "rank": 6, "teams": 12, "as_of": "15:16"}}
(ROOT / "dashboard" / "data.js").write_text("window.DASH_DATA = " + json.dumps(data, indent=1) + ";\n")
print("wrote dashboard/data.js:", [e["name"] for e in experiments])
