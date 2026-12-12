# Results at a glance – Team 6

> Open in VS Code and press **Cmd+Shift+V** for a preview with all images.

## Our solution in one sentence
A program recognises which of 7 cloud types is visible in an all-sky camera photo – with **97.12 % Macro-F1** on the official validation leaderboard. Benefit: better short-term forecasts of solar power.

---

## 1. The data – what the model sees
![Sample images](img/samples.jpg)

**What you see:** fisheye photos of the whole sky, 3 per cloud class. Black border = outside the camera.
**Takeaway:** some classes look very similar (e.g. 3 and 4: both grey cloud decks).

---

## 2. Leaderboard – our progress
![Leaderboard](results/1_leaderboard.png)

**What you see:** the score of each submission on the website.
**Takeaway:** model A alone: 93.81 %. A and B averaged: **96.05 %** – the biggest jump. A 4-model ensemble with a fine-tuned ConvNeXt-Base later reached **97.12 %** (see the README for all submissions).

---

## 3. Two approaches, better together
![Models](results/2_models.png)

**What you see:** score on our internal holdout (277 images that no model saw during training).
- **A (Larissa):** a pretrained image model stays frozen; a simple classifier learns on top. Fast, runs on a laptop.
- **B (Vanessa):** a pretrained image model is fully retrained on clouds (fine-tuning, GPU).
- **A + B:** probabilities averaged.

**Takeaway:** A and B make *different* mistakes – averaged, they cancel out (“second opinion”).

---

## 4. The most important trick: the sky has no “up”
![Rotation](img/exp_tta.png)

**What you see:** score with and without rotating the images.
**Takeaway:** without rotation the model breaks down on rotated images (0.88 → 0.81). Averaged over 4 rotations (0°, 90°, 180°, 270°): **0.91**.

---

## 5. How good is each cloud type?
![Per class](results/3_per_class.png)

**What you see:** F1 per class (1.0 = perfect). n = number of training images.
**Takeaway:** all classes are recognised, including the rare ones (classes 1 and 6, only ~60 images). Weakest class: 1 (storm/rain clouds).

---

## 6. Where does the model make mistakes?
![Confusion matrix](results/4_confusion.png)

**How to read it:** row = what it really was, column = what the model said. **Diagonal = correct.** Everything off the diagonal = errors.
**Takeaway:** almost everything is on the diagonal. Most common error: Stratocumulus (3) → Stratus (4), 4 of 98. Both are grey cloud decks, hard for humans too – and hardly relevant for solar power (both let little sun through).

---

## 6b. How does the model “see” the classes? (cluster plot)
![Clusters](results/5_clusters.png)

**What you see:** each point = one training image. Images that the pretrained model (DINOv2, frozen – it never learned clouds) finds similar lie close together. Colour = true class. (2D projection with t-SNE)
**Takeaway:** the classes already form **groups on their own** – that is why “pretrained model + simple classifier” (approach A) works. Where colours mix, errors occur: **3 Sc/As and 4 Stratus** blend into each other.

---

## 6c. Overfitting – do we have it under control?
![Overfitting](results/6_overfitting.png)

**Overfitting = memorising instead of understanding.** The model is perfect on the training images but worse on new images.
**What you see:** orange = score on the training images, blue = on unseen holdout images. (Logistic regression on DINOv2 features)
- **Left:** give the model too much freedom (right side) and training reaches 1.00 while the holdout drops → overfitting. We pick the point where blue is highest (regularisation).
- **Right:** with more training images the gap shrinks and blue keeps rising → **more data would help**.

**Takeaway:** yes, there is a gap between training and holdout (~0.98 vs. ~0.88) – normal with only 1,381 images. Our countermeasures: frozen model (few trainable parameters), regularisation, rotations as augmentation, class weights, selection on a separate holdout, ensembling. **The proof:** on the leaderboard (images from *other days*, never seen) we reach 97.12 % – the model generalises.

---

## 7. Where does the model look? (Grad-CAM)
![Grad-CAM](gradcam/gradcam_per_class.png)

**What you see:** top the photo, bottom a heatmap: **red = where the model looked for its decision**, blue = unimportant. (Model B, 512 px)
**Takeaway:**
- The model looks **at the sky, not at the black border**: over 259 correctly classified holdout images, **92.6 % of the attention lies inside the sky area** (which covers only 78.5 % of the image).
- For clouds with structure it looks **at the clouds themselves**: Cumulus → individual cloud puffs, Altocumulus → small cloud patches.
- For uniform decks (Stratus) there is no structure in the middle → it looks at the ring at the horizon.
- Honestly: for “Clear sky” it partly looks at the **camera mast** (line at the top right) – a sign that models can take shortcuts via image artefacts.

![Grad-CAM errors](gradcam/gradcam_errors.png)

**What you see:** Stratus images that the model wrongly classified as rain cloud (Cb/Ns) – heatmaps for the wrong and the right class side by side.
**Takeaway:** for “rain cloud” the model looks at **small dark spots** – probably water drops or dirt on the camera dome. Drops = rain = Nimbostratus: a logical but wrong shortcut for the model. Idea for the future: mask dome artefacts or add more such images to training.

---

## Where is what?
| What | Where |
|---|---|
| All figures | `docs/results/`, `docs/img/`, `docs/gradcam/` |
| Regenerate figures | `python3 scripts/results_figures.py`, `python3 scripts/gradcam.py --weights models/b_convnext_tiny_512_nojitter.pt` |
| Code model A | `a_baseline.ipynb` |
| Code model B | `b_finetune.ipynb` |
| Evaluation, ensemble, submissions | `c_eval.ipynb` |
| Predictions of all models | `preds/` |
| Best submission | `submissions/` |
