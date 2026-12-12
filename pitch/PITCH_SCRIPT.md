# Pitch-Skript – Team 6 (ca. 2 Minuten, 3 Personen)

Folien: `pitch/Team6_Pitch.pptx` (Sprechernotizen sind in den Folien enthalten; neu erzeugen mit `python3 scripts/make_pitch.py`).

## Iffat (Folie 1–2): Wer wir sind & Problem, ca. 40 s

**Folie 1:** „Hallo, wir sind Team 6 – Vanessa, Larissa und ich, Iffat. Unsere Frage: **Welche Wolken sind gerade am Himmel?** Automatisch, aus einem einzigen Kamerabild.“

**Folie 2:** „Eine Fischaugen-Kamera fotografiert den ganzen Himmel. Wir sollen erkennen, welche von **7 Wolkenarten** zu sehen ist. Warum? Wolken entscheiden, wie viel Sonne auf Solaranlagen fällt – wer sie automatisch erkennt, kann **Solarstrom besser vorhersagen**.
Die Schwierigkeit: nur **1.381 Bilder**, manche Wolkenarten nur 60 Mal, und getestet wird auf Bildern von **ganz anderen Tagen**.“

→ „Larissa erklärt euch unseren wichtigsten Trick.“

## Larissa (Folie 3–4): Erkenntnis & Ansatz, ca. 45 s

**Folie 3:** „Normale Fotos haben oben und unten – **der Himmel nicht.** Die vortrainierten Modelle kennen aber nur normale Fotos. Dreht man ein Testbild um 90 Grad, fällt unser Score von **0,88 auf 0,81**. Unsere Lösung: Wir schauen jedes Bild in **4 Drehungen** an, beim Training und bei der Vorhersage – das bringt **0,905**.“

**Folie 4:** „Mit so wenig Daten trainieren wir nicht von null, sondern nutzen **ConvNeXt** – ein Modell, das schon Millionen Fotos kennt. Ich habe es eingefroren und einen einfachen Klassifikator draufgesetzt, Vanessa hat es komplett auf Wolken weitertrainiert. Jedes Modell allein schafft etwa 0,90. Weil sie **unterschiedliche Fehler** machen, mitteln wir vier Modelle – wie eine Zweitmeinung beim Arzt.“

→ „Was das gebracht hat, zeigt euch Vanessa.“

## Vanessa (Folie 5–7): Ergebnis, Grad-CAM & Abschluss, ca. 40 s

**Folie 5:** „Ein Modell allein: 93,8 %. Zwei Ansätze kombiniert: 96 %. **Alle vier zusammen: 97,12 % Macro-F1** – auf Bildern von Tagen, die das Modell nie gesehen hat. Alle sieben Klassen werden erkannt, auch die seltenen.“

**Folie 6:** „Wir wollten wissen: Schaut das Modell wirklich auf die Wolken? Mit **Grad-CAM** sehen wir es – rot heißt wichtig. **92,6 % der Aufmerksamkeit liegen im Himmel**, nicht auf dem Rand. Und wir haben einen spannenden Fehler entdeckt: **Wassertropfen auf der Kamera** hält das Modell für Regenwolken.“

**Folie 7:** „Unsere drei Learnings: die Eigenschaften der Daten nutzen, verschiedene Modelle kombinieren, und prüfen, was das Modell sieht. Als Nächstes: Kamera-Artefakte ausblenden und mehr Daten. **Danke!** Alles findet ihr auf GitHub.“

## Fragen – wer antwortet?

- **Overfitting / Bewertung / Ensemble → Iffat:** „Training etwa 0,98, ungesehene Bilder etwa 0,9 – bei 1.381 Bildern normal. Auf Bildern von anderen Tagen erreichen wir 97 %, das Modell generalisiert.“
- **Rotation / eingefrorenes Modell / Pseudo-Labels → Larissa**
- **Fine-Tuning / Grad-CAM → Vanessa**
