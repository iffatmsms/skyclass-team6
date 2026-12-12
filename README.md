# skyclass-team6 – Cloud type classification from all-sky images

**TU Berlin Machine Learning Hackathon, 12 Dec 2026 – Team 6**

A ground-based fisheye camera photographs the whole sky (180°). Our task: predict which of **7 cloud types** an image shows. Knowing the cloud type helps forecast short-term **solar power**, supports **weather forecasting** and complements **earth observation**.

> **TL;DR** – Final model: equal-weight ensemble of 4 ConvNeXt models (1 frozen + logistic regression, 3 fine-tuned). **97.12 % Macro-F1** on the validation leaderboard. Key insight: the sky has no "up", so we use rotations in training and prediction. Grad-CAM shows the model looks at the clouds.
> **All results and figures on one page: [docs/RESULTS.md](docs/RESULTS.md)**

![Leaderboard progress](docs/results/1_leaderboard.png)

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

## Approach B – fine-tuning on GPU

`b_finetune.ipynb` (Google Colab, T4 GPU) fine-tunes the whole network instead of freezing it:

- **Model:** `convnext_tiny.fb_in22k_ft_in1k` (timm), AdamW (lr 2e-4, weight decay 0.05), one-cycle schedule, label smoothing 0.1, drop path 0.1.
- **Augmentation:** random rotation up to 180°, horizontal and vertical flips, light random crop (85–100 %) – again because the sky has no orientation.
- **Imbalance:** class-weighted loss.
- **Prediction:** average over 8 views (4 rotations × mirror).
- Trained on the same split as everyone else; the shared holdout is never used for training. The best epoch is picked by holdout Macro-F1, so B's holdout scores are slightly optimistic.

| Run | Setting | Holdout F1 |
|---|---|---|
| `b_convnext_tiny_384` | 384 px, 12 epochs, with colour jitter | 0.918 without TTA (best epoch 5), **0.906** with 8-view TTA |
| `b_convnext_tiny_512_nojitter` | 512 px, 8 epochs, without colour jitter | 0.905 |

**Finding of B: brightness is a signal, not noise.** With colour jitter, Nimbostratus was often predicted as Stratus (4 of 13 holdout images) – the two grey decks differ mainly in brightness. Run 2 therefore turns colour jitter off.

## Ensemble A + B

Averaging the probabilities of A and B per image beats every single model on the holdout:

| Combination | Holdout F1 |
|---|---|
| `a_rotaug` alone | 0.911 |
| `b_convnext_tiny_384` alone | 0.906 |
| **0.5 × `a_rotaug` + 0.5 × `b_convnext_tiny_384`** | **0.923** (0.923–0.924 for weights 0.3–0.7, so not a tuning artefact) |
| 0.5 × `a_rotaug` + 0.5 × `b_convnext_tiny_512_nojitter` | 0.917 |
| `a_rotaug` + both B runs | 0.917 |

The frozen-feature model (A) and the fine-tuned model (B) make different mistakes, so they correct each other.

## Late additions: fine-tuned ConvNeXt-Base

In the last hour we fine-tuned a larger model, ConvNeXt-Base (224 px, rotation and flip augmentation), twice:

| Run | Training data | Holdout F1 | Predictions |
|---|---|---|---|
| `a_ft_base224` | training images **plus pseudo-labels**: hidden images where A + B were very confident, with their predicted class as label | 0.898 | `preds/a_ft_base224_*` |
| `a_ft_base224_s1` | training images only, other random seed, 4 epochs | 0.887 | `preds/a_ft_base224_s1_*` |
| `a_pseudo` | approach A retrained with the same pseudo-labels | 0.918 | `preds/a_pseudo_*` |

Pseudo-labelling is a common semi-supervised method, but note: it uses the unlabelled submission images. We say this openly.

## Where does the model look? (Grad-CAM)

Grad-CAM heatmaps for the fine-tuned ConvNeXt-Tiny (512 px): red = regions that drove the decision.

![Grad-CAM per class](docs/gradcam/gradcam_per_class.png)

- On 259 correctly classified holdout images, **92.6 % of the attention lies inside the sky area** (which covers 78.5 % of the image) – the model uses the clouds, not the black border.
- For structured clouds it looks at the clouds themselves (single Cumulus heaps, small Altocumulus cells); for uniform Stratus decks at the ring near the horizon.
- Error case: Stratus images predicted as Nimbostratus show small dark spots – most likely water drops or dirt on the camera dome. The model reads them as "rain" ([figure](docs/gradcam/gradcam_errors.png)).
- Overfitting check and a t-SNE cluster plot of the image features: see [docs/RESULTS.md](docs/RESULTS.md).

## Results

- Best single models: **`a_rotaug` 0.911** (A) and **`b_convnext_tiny_384` 0.906** (B) holdout Macro-F1; best holdout ensemble **A + B 0.923**.
- **Validation leaderboard: best team score 97.12 % Macro-F1** (submissions #10 and #14), rank 7 of 12 at 18:20. The final ranking uses a separate test set.
- **Final model** (submission #10, file `submissions/sub10_best_A_2B_ftbase_97.12.csv`): equal-weight average of `a_rotaug` + `b_convnext_tiny_384` + `b_convnext_tiny_512_nojitter` + `a_ft_base224`.
- Holdout scores are not comparable to the leaderboard: the leaderboard images come from other days. On the holdout the 4-model ensemble scores 0.917, below A + B (0.923); on the leaderboard it is clearly better (97.12 % vs. 96.05 %). With only 175 validation and 277 holdout images, differences of about 1 point are within noise.

### All leaderboard submissions

Validation Macro-F1 as shown on the hackathon site (175 images). For the ranking, the best of the last 10 submissions counts.

| # | Time | Model | Validation |
|---|---|---|---|
| 1 | 14:33 | first submission | 80.63 % |
| 2 | 14:49 | – | 93.67 % |
| 3 | 15:16 | – | 93.67 % |
| 4 | 16:06 | A alone | 93.81 % |
| 5 | 16:12 | A + B | 96.05 % |
| 6 | 16:35 | – | 93.67 % |
| 7 | 17:08 | `a_rotaug` + `b_convnext_tiny_384` | 96.05 % |
| 8 | 17:09 | `a_rotaug` + both B runs | 96.05 % |
| 9 | 17:59 | `a_rotaug` + `a_pseudo` + B | 95.09 % |
| **10** | **17:59** | **`a_rotaug` + both B runs + `a_ft_base224`** | **97.12 %** |
| 11 | 17:59 | `a_rotaug` + B + `a_ft_base224` | 96.61 % |
| 12 | 18:00 | as #10, `a_ft_base224` double weight | 95.83 % |
| 13 | 18:02 | – | 95.77 % |
| **14** | **18:04** | **#10 re-submitted, so the best file stays in the last 10** | **97.12 %** |
| 15 | 18:14 | – | 95.31 % |
| 16 | 18:20 | `a_rotaug` + both B runs + `a_ft_base224` + `a_ft_base224_s1` | 94.91 % |
| 17 | 18:20 | `a_rotaug` + both B runs + `a_ft_base224_s1` (no pseudo-labels) | 95.33 % |

– = model not documented in the repo.

**What happened at 18:20:** we added the second ConvNeXt-Base run (`a_ft_base224_s1`, trained without pseudo-labels) to the ensemble, once together with the first fine-tune (#16) and once instead of it (#17). Both scored lower (94.91 % and 95.33 %), so they did not improve our best score of 97.12 %; that score still counts because #10 and #14 are within the last 10 submissions. Other teams improved in the meantime, so our validation rank moved from 6 to 7. The second fine-tune was weaker on its own (holdout 0.887) and the run without pseudo-labels did not help the ensemble.

## Repository

```
a_baseline.ipynb        A – feature extraction, logistic regression, all A variants
b_finetune.ipynb        B – fine-tuning on GPU
c_eval.ipynb            C – evaluation, ensembles, submissions
skyclass_starter.ipynb  official starter notebook
shared/holdout_ids.csv  shared holdout (do not change)
preds/                  probabilities of every model (holdout + hidden)
submissions/            best leaderboard submission (#10, 97.12 %)
models/                 B – fine-tuned ConvNeXt-Tiny 512 weights (fp16), for Grad-CAM
docs/RESULTS.md         all results and figures on one page
docs/img/               figures of approach A
docs/results/           result charts (leaderboard, models, per-class F1, confusion matrix, clusters, overfitting)
docs/gradcam/           Grad-CAM heatmaps
scripts/                gradcam.py, results_figures.py, embedding_overfitting.py (regenerate the figures)
```

## Reproduce approach A

```bash
python3 -m venv .venv
.venv/bin/pip install timm torch torchvision scikit-learn pandas pillow tqdm nbconvert ipykernel
# put the dataset into ./skyclass-dataset (manifest.csv, classes.json, images/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace a_baseline.ipynb
```

Change `BACKBONE`, `SIZE`, `TTA` and `NAME` in the settings cell for other variants. Features are cached in `features/`; the second run of the same backbone takes seconds.

**Not pushed:** cached features (`features/`) and the team access code (see `.gitignore`). Model weights are ignored by default; only B's Grad-CAM model in `models/` was added on purpose.
