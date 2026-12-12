# skyclass-team6 – Cloud type classification from all-sky images

**TU Berlin Machine Learning Hackathon, 12 Dec 2026 – Team 6**

A ground-based fisheye camera photographs the whole sky (180°). Our task: predict which of **7 cloud types** an image shows. Knowing the cloud type helps forecast short-term **solar power**, supports **weather forecasting** and complements **earth observation**.

![Three training images per class](docs/img/samples.jpg)

| Class | Name | Train images |
|---|---|---|
| 0 | Clear sky | 223 |
| 1 | Cumulonimbus / Nimbostratus | 64 |
| 2 | Cumulus | 118 |
| 3 | Stratocumulus / Altostratus | 491 |
| 4 | Stratus | 216 |
| 5 | Cirrostratus / Cirrus | 209 |
| 6 | Altocumulus / Cirrocumulus | 60 |

**Metric:** `f1_score(y, pred, labels=range(7), average="macro", zero_division=0)` – every class counts equally, so the rare classes 1 and 6 matter as much as class 3.

**What makes it hard**
- Only 1,381 labelled training images (175 validation + 177 test images without labels).
- Strong class imbalance: 491 vs. 60 images (8×).
- The split is by **observation day**: test images come from other days, with different light and sun position.
- Fisheye artefacts: the sun, glare, and the transparent corners outside the circle.

## Team and workflow

| Role | Who | Work | Notebook |
|---|---|---|---|
| A – Baseline | Larissa | Frozen pretrained backbone (timm) as feature extractor + logistic regression, on a Mac (MPS) | `a_baseline.ipynb` |
| B – Fine-tuning | Vanessa | Fine-tuning a timm model on GPU with rotation/flip augmentation and class weights | `b_finetune.ipynb` |
| C – Eval & submissions | Iffat | Shared holdout, evaluation, ensembles, all leaderboard submissions, pitch | `c_eval.ipynb` |

To work in parallel and still compare everything fairly, we agreed on one contract:

1. **One shared holdout** – `shared/holdout_ids.csv`, 20 % of the training images, stratified (`train_test_split(test_size=0.2, stratify=label, random_state=42)`). Every model is evaluated only on these 277 images.
2. **One output format** – every model writes class probabilities:
   - `preds/<name>_holdout.csv` → `image_id, p0 … p6` for the holdout images
   - `preds/<name>_hidden.csv` → same, for all validation + test images
3. Only C submits to the leaderboard, so the probabilities can be ensembled first.

## Approach A – frozen backbone + logistic regression

```
fisheye image (RGBA 769×769)
  → RGB, transparent corners set to black, resize to 224 px
  → 4 rotations (0°, 90°, 180°, 270°)
  → ConvNeXt-Base (ImageNet-22k, frozen) → 1024 features per rotation
  → StandardScaler + LogisticRegression(class_weight="balanced")
  → probabilities p0 … p6
```

The backbone is never trained, so a full run takes a few minutes on a laptop. Class weights handle the imbalance. For the hidden predictions the classifier is refit on all training images.

### Experiments

All numbers are Macro-F1 on the shared holdout (277 images). With this few images, differences of about ±0.01 are noise.

| Question | Variant | Holdout F1 |
|---|---|---|
| Starting point | ConvNeXt-Base, 224 px, mean features of 4 rotations (`a_logreg`) | 0.905 |
| Does a newer self-supervised backbone help? | DINOv2 ViT-B/14, 224 px (`a_dinov2`) | 0.869 |
| Does higher resolution help? | ConvNeXt-Base fine-tuned at 384 px (`a_convnext384`) | 0.881 |
| Do the models make different mistakes? | 0.7 × `a_logreg` + 0.3 × `a_dinov2` | 0.923\* |
| Do rotations help? | see below | |
| Can rotations also help in training? | each rotation as an extra training sample, average probabilities over 4 rotations (`a_rotaug`) | **0.911** |

\* Ensemble weights were chosen on the same holdout, so this value is slightly optimistic.

`a_rotaug` is also better in 5-fold cross-validation on the training part (0.905 vs. 0.901 for `a_logreg`). Combining ConvNeXt, ConvNeXt-384 and DINOv2 features in one classifier, or other regularisation values, stayed within 0.89–0.91.

### Key finding: the sky has no "up"

Normal photos have a top and a bottom; all-sky images do not. We tested how much this matters (ConvNeXt-Base 224 px, only the rotations change):

![Rotation experiment](docs/img/exp_tta.png)

| Variant | Holdout F1 |
|---|---|
| No rotation | 0.879 |
| No rotation, but holdout images rotated by 90° | **0.814** |
| Mean of 2 rotations (0°, 180°) | 0.873 |
| Mean of 4 rotations | **0.905** |

A model without rotations loses clearly when the camera orientation changes. Averaging over four rotations makes it independent of the orientation and gives the best single model; using the rotations as extra training samples (`a_rotaug`) adds a little more.

### Where the model fails

![Confusion matrix and per-class F1 of a_rotaug](docs/img/a_rotaug_report.png)

- Most errors are between **Stratocumulus/Altostratus and Stratus** – two grey, closed cloud decks that are hard to tell apart for humans too. For solar forecasting this error matters little: both let little sun through.
- The rare classes are the weakest: Cumulonimbus/Nimbostratus 0.85, Altocumulus/Cirrocumulus 0.88.
- Predictions on the hidden images have almost the same class distribution as the training data (e.g. classes 1 and 6 each ≈ 4.5 %), so no class is ignored.

## Results

- Best single model of A: **`a_rotaug`, holdout Macro-F1 0.911**.
- Validation leaderboard: best team score **93.67 %** (rank 6 of 12 at 15:16). The final ranking uses a separate test set.
- Holdout scores are not comparable to the leaderboard: the leaderboard images come from other days.

## Repository

```
a_baseline.ipynb        A – feature extraction, logistic regression, all A variants
b_finetune.ipynb        B – fine-tuning on GPU
c_eval.ipynb            C – evaluation, ensembles, submissions
skyclass_starter.ipynb  official starter notebook
shared/holdout_ids.csv  shared holdout (do not change)
preds/                  probabilities of every model (holdout + hidden)
docs/img/               figures used in this README
```

## Reproduce approach A

```bash
python3 -m venv .venv
.venv/bin/pip install timm torch torchvision scikit-learn pandas pillow tqdm nbconvert ipykernel
# put the dataset into ./skyclass-dataset (manifest.csv, classes.json, images/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace a_baseline.ipynb
```

Change `BACKBONE`, `SIZE`, `TTA` and `NAME` in the settings cell for other variants. Features are cached in `features/`; the second run of the same backbone takes seconds.

**Not pushed:** cached features (`features/`), model weights (`*.pt`, `*.pth`) and the team access code (see `.gitignore`).
