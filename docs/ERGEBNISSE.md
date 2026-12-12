# Ergebnisse auf einen Blick – Team 6

> In VS Code öffnen und **Cmd+Shift+V** drücken → Vorschau mit allen Bildern.

## Unsere Lösung in einem Satz
Ein Programm erkennt aus einem Himmelskamera-Foto, welcher von 7 Wolkentypen zu sehen ist – mit **97,12 % Macro-F1** auf der offiziellen Rangliste (Validierung). Nutzen: bessere Kurzzeit-Prognose von Solarstrom.

---

## 1. Die Daten – was das Modell sieht
![Beispielbilder](img/samples.jpg)

**Was man sieht:** Fisheye-Fotos des ganzen Himmels, je 3 pro Wolkenklasse. Schwarzer Rand = außerhalb der Kamera.
**Aussage:** Manche Klassen sehen sich sehr ähnlich (z. B. 3 und 4: beides graue Decken).

---

## 2. Rangliste – unser Fortschritt
![Leaderboard](results/1_leaderboard.png)

**Was man sieht:** Score jeder Abgabe auf der Website.
**Aussage:** Modell A allein: 93,81 %. A und B gemittelt: 96,05 %. Bestwert **97,12 %** (#10): Mittel aus 4 Modellen – A (`a_rotaug`), A feinjustiert mit Pseudo-Labels (`a_ft_base224`: zusätzlich trainiert auf unbeschrifteten Abgabebildern, die A+B sehr sicher vorhergesagt haben – offen angegeben, siehe README), B 384 px und B 512 px. Datei: `submissions/sub10_best_A_2B_ftbase_97.12.csv`.\n\nEhrlich: Zwischen 96,05 % und 97,12 % liegen nur ~1–2 der 175 Validierungsbilder; auf unserem Holdout sind beide Ensembles gleich gut (0,92).

---

## 3. Zwei Ansätze, zusammen besser
![Modelle](results/2_models.png)

**Was man sieht:** Score auf unserem internen Holdout (277 Bilder, die kein Modell beim Lernen gesehen hat).
- **A (Larissa):** fertiges Bildmodell bleibt unverändert, ein einfacher Klassifikator lernt obendrauf. Schnell, läuft auf dem Laptop.
- **B (Vanessa):** fertiges Bildmodell wird komplett auf Wolken weitertrainiert (Fine-Tuning, GPU).
- **A + B:** Wahrscheinlichkeiten gemittelt.

**Aussage:** A und B machen *unterschiedliche* Fehler – gemittelt gleichen sie sich aus („Zweitmeinung“).

---

## 4. Der wichtigste Trick: Der Himmel hat kein „Oben“
![Rotation](img/exp_tta.png)

**Was man sieht:** Score mit und ohne Drehen der Bilder.
**Aussage:** Ohne Drehung bricht das Modell bei gedrehten Bildern ein (0,88 → 0,81). Mit 4 Drehungen (0°, 90°, 180°, 270°) gemittelt: **0,91**.

---

## 5. Wie gut ist jede Wolkenart?
![Pro Klasse](results/3_per_class.png)

**Was man sieht:** F1 pro Klasse (1,0 = perfekt). n = Anzahl Trainingsbilder.
**Aussage:** Alle Klassen werden erkannt, auch die seltenen (Klasse 1 und 6, nur ~60 Bilder). Schwächste Klasse: 1 (Gewitterwolken).

---

## 6. Wo macht das Modell Fehler?
![Confusion Matrix](results/4_confusion.png)

**So liest man sie:** Zeile = was es wirklich war, Spalte = was das Modell gesagt hat. **Diagonale = richtig.** Alles daneben = Fehler.
**Aussage:** Fast alles liegt auf der Diagonale. Häufigster Fehler: Stratocumulus (3) → Stratus (4), 4 von 98. Beides graue Wolkendecken, auch für Menschen schwer – und für Solarstrom kaum relevant (beide lassen wenig Sonne durch).

---

## 6b. Wie „sieht“ das Modell die Klassen? (Cluster-Bild)
![Cluster](results/5_clusters.png)

**Was man sieht:** Jeder Punkt = ein Trainingsbild. Bilder, die das vortrainierte Modell (DINOv2, eingefroren – hat nie Wolken gelernt) ähnlich findet, liegen nah beieinander. Farbe = echte Klasse. (2D-Projektion mit t-SNE)
**Aussage:** Die Klassen bilden schon **von allein Gruppen** – deshalb funktioniert „fertiges Modell + einfacher Klassifikator“ (Ansatz A). Wo Farben sich mischen, entstehen Fehler: **3 Sc/As und 4 Stratus** gehen ineinander über.

---

## 6c. Overfitting – haben wir es im Griff?
![Overfitting](results/6_overfitting.png)

**Overfitting = auswendig lernen statt verstehen.** Das Modell ist auf den Trainingsbildern perfekt, auf neuen Bildern aber schlechter.
**Was man sieht:** Orange = Score auf den Trainingsbildern, blau = auf ungesehenen Holdout-Bildern. (Logistische Regression auf DINOv2-Merkmalen)
- **Links:** Gibt man dem Modell zu viel Freiheit (rechts), wird Training 1,00, aber Holdout sinkt → Overfitting. Wir wählen den Punkt, an dem Blau am höchsten ist (Regularisierung).
- **Rechts:** Mit mehr Trainingsbildern wird die Lücke kleiner und Blau steigt noch → **mehr Daten würden helfen**.

**Aussage:** Ja, eine Lücke zwischen Training und Holdout gibt es (~0,98 vs. ~0,88) – bei nur 1.381 Bildern normal. Dagegen haben wir: eingefrorenes Modell (wenig lernbare Parameter), Regularisierung, Rotationen als Augmentation, Klassengewichte, Auswahl auf einem separaten Holdout, Ensemble. **Der Beweis:** Auf der Rangliste (Bilder von *anderen Tagen*, nie gesehen) erreichen wir 96,05 % – das Modell generalisiert.

---

## 7. Wohin schaut das Modell? (Grad-CAM)
![Grad-CAM](gradcam/gradcam_per_class.png)

**Was man sieht:** Oben das Foto, unten eine Heatmap: **rot = hier hat das Modell für seine Entscheidung hingeschaut**, blau = unwichtig. (Modell B, 512 px)
**Aussage:**
- Das Modell schaut **in den Himmel, nicht auf den schwarzen Rand**: Über 259 richtig erkannte Holdout-Bilder liegen **92,6 % der Aufmerksamkeit im Himmelsbereich** (der nur 78,5 % des Bildes ausmacht).
- Bei Wolken mit Struktur schaut es **auf die Wolken selbst**: Cumulus → einzelne Wolkenballen, Altocumulus → kleine Wolkenfelder.
- Bei gleichmäßigen Decken (Stratus) gibt es keine Struktur in der Mitte → es schaut auf den Ring am Horizont.
- Ehrlich: Bei „Clear sky“ schaut es teils auf den **Kameramast** (Strich oben rechts) – ein Hinweis, dass Modelle auch Abkürzungen über Bild-Artefakte nehmen können.

![Grad-CAM Fehler](gradcam/gradcam_errors.png)

**Was man sieht:** Stratus-Bilder, die das Modell fälschlich als Regenwolke (Cb/Ns) erkannt hat – Heatmap für die falsche und die richtige Klasse nebeneinander.
**Aussage:** Für „Regenwolke“ schaut das Modell auf **kleine dunkle Flecken** – vermutlich Wassertropfen oder Schmutz auf der Kamerakuppel. Tropfen = Regen = Nimbostratus: für das Modell eine logische, aber falsche Abkürzung. Idee für die Zukunft: Kuppel-Artefakte maskieren oder mehr solcher Bilder ins Training.

---

## Wo liegt was?
| Was | Wo |
|---|---|
| Alle Diagramme | `docs/results/`, `docs/img/`, `docs/gradcam/` |
| Diagramme neu erzeugen | `python3 scripts/results_figures.py`, `python3 scripts/gradcam.py --weights models/b_convnext_tiny_512_nojitter.pt` |
| Code Modell A | `a_baseline.ipynb` |
| Code Modell B | `b_finetune.ipynb` |
| Auswertung, Ensemble, Abgaben | `c_eval.ipynb` |
| Vorhersagen aller Modelle | `preds/` |
