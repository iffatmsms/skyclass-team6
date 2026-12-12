"""Minimal 2-minute pitch deck -> pitch/Team6_Pitch.pptx  (run from repo root)."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from PIL import Image

TEXT, TEXT2, BLUE, LIGHT = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xEE, 0xF4, 0xFC)
W, H = 13.333, 7.5
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]

def text(slide, s, x, y, w, h, size=20, color=TEXT, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align; p.space_after = Pt(6)
        for r in p.runs: r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold; r.font.name = "Helvetica Neue"
    return tb

def image(slide, path, x, y, max_w, max_h):
    iw, ih = Image.open(path).size; s = min(max_w / iw, max_h / ih)
    w, h = iw * s, ih * s
    slide.shapes.add_picture(path, Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), Inches(w), Inches(h))

def slide(title, notes, kicker=None):
    s = prs.slides.add_slide(BLANK)
    if kicker: text(s, kicker, 0.7, 0.45, 12, 0.4, 14, BLUE, True)
    text(s, title, 0.7, 0.75, 12, 0.9, 32, TEXT, True)
    s.notes_slide.notes_text_frame.text = notes
    return s

def footer(s, n):
    text(s, f"Team 6 · Cloud type classification · {n}", 0.7, H - 0.55, 8, 0.3, 11, TEXT2)

# 1 title -----------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(2.3), Inches(0.12), Inches(2.2))
bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
text(s, "Which clouds are in the sky?", 1.1, 2.2, 11, 1, 44, TEXT, True)
text(s, "Cloud type classification from all-sky camera images", 1.1, 3.15, 11, 0.6, 24, TEXT2)
text(s, "Team 6 · Iffat Mosrefa Masum · Vanessa Marinov · Larissa Ngongo Milly", 1.1, 3.9, 11, 0.5, 18, TEXT)
text(s, "TU Berlin Machine Learning Hackathon · 12 Dec 2026", 1.1, H - 1.0, 11, 0.4, 14, TEXT2)
s.notes_slide.notes_text_frame.text = ("(10 s) Hallo, wir sind Team 6 – Iffat, Vanessa und Larissa. "
    "Unsere Frage: Welche Wolken sind gerade am Himmel – automatisch, aus einem Kamerabild.")

# 2 problem ---------------------------------------------------------------------------------
s = slide("7 cloud types from one fisheye photo of the sky", kicker="PROBLEM", notes=(
    "(20 s) Eine Kamera fotografiert den ganzen Himmel. Wir sollen erkennen, welche von 7 Wolkenarten zu sehen ist. "
    "Warum? Wolken bestimmen, wie viel Sonne auf Solaranlagen fällt – das hilft bei Solarstrom-Prognosen. "
    "Schwierig: nur 1.381 Trainingsbilder, seltene Klassen mit nur 60 Bildern, und die Testbilder sind von anderen Tagen."))
image(s, "docs/img/samples.jpg", 0.7, 1.75, 8.3, 4.9)
text(s, "Why: clouds decide how much sun reaches solar panels → better solar power forecasts\n\n"
        "Hard: only 1,381 labelled images\n\nRare classes: 60 vs. 491 images\n\nTest images from other days",
     9.3, 2.0, 3.5, 4.6, 17, TEXT)
footer(s, 2)

# 3 key insight -----------------------------------------------------------------------------
s = slide('The sky has no "up"', kicker="KEY INSIGHT", notes=(
    "(25 s) Normale Fotos haben oben und unten – ein Himmelsfoto nicht. Vortrainierte Modelle kennen aber nur normale Fotos. "
    "Dreht man ein Testbild um 90 Grad, fällt der Score von 0,88 auf 0,81 (orange). "
    "Unsere Lösung: Jedes Bild wird in 4 Drehungen angeschaut, im Training und bei der Vorhersage – das bringt 0,905 (blau)."))
image(s, "docs/img/exp_tta.png", 0.7, 1.8, 8.6, 4.6)
text(s, "Rotate a test image by 90° → score drops to 0.81\n\nLook at every image in 4 rotations, in training and prediction → 0.905",
     9.6, 2.4, 3.2, 4, 19, TEXT)
footer(s, 3)

# 4 approach --------------------------------------------------------------------------------
s = slide("Four different models vote together", kicker="APPROACH", notes=(
    "(25 s) Mit so wenig Daten trainieren wir nicht von null, sondern nutzen ConvNeXt – ein Modell, das schon Millionen Fotos kennt. "
    "Wir haben es auf zwei Arten angepasst: einmal eingefroren mit einem einfachen Klassifikator obendrauf, "
    "und dreimal komplett weitertrainiert, in verschiedenen Größen. Jedes Modell allein schafft etwa 0,90. "
    "Weil sie unterschiedliche Fehler machen, mitteln wir ihre Wahrscheinlichkeiten – wie eine Zweitmeinung beim Arzt. "
    "Ein gemeinsamer Holdout hat uns erlaubt, alle Modelle fair zu vergleichen."))
models = [("Frozen ConvNeXt-Base", "+ logistic regression · 224 px"),
          ("Fine-tuned ConvNeXt-Base", "224 px · with pseudo-labels"),
          ("Fine-tuned ConvNeXt-Tiny", "384 px"),
          ("Fine-tuned ConvNeXt-Tiny", "512 px")]
for i, (a, b) in enumerate(models):
    y = 1.9 + i * 1.15
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(y), Inches(4.6), Inches(0.95))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.fill.background()
    text(s, a, 0.9, y + 0.08, 4.3, 0.4, 17, TEXT, True); text(s, b, 0.9, y + 0.48, 4.3, 0.4, 14, TEXT2)
arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(5.6), Inches(3.75), Inches(1.0), Inches(0.6))
arrow.fill.solid(); arrow.fill.fore_color.rgb = BLUE; arrow.line.fill.background()
avg = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(3.3), Inches(2.6), Inches(1.5))
avg.fill.solid(); avg.fill.fore_color.rgb = BLUE; avg.line.fill.background()
text(s, "Average of\nprobabilities", 6.9, 3.55, 2.6, 1.1, 20, RGBColor(255, 255, 255), True, PP_ALIGN.CENTER)
text(s, "Each model alone ≈ 0.90\n\nThey make different mistakes → the average beats every single model",
     9.9, 2.6, 3.0, 3.5, 18, TEXT)
footer(s, 4)

# 5 result ----------------------------------------------------------------------------------
s = slide("97.12 % Macro-F1", kicker="RESULT", notes=(
    "(15 s) Ein Modell allein: 93,8 Prozent. Zwei Ansätze kombiniert: 96,05. "
    "Alle vier zusammen: 97,12 Prozent Macro-F1 auf der Validierungs-Rangliste – und das auf Bildern von Tagen, die das Modell nie gesehen hat. "
    "Alle sieben Klassen werden erkannt, auch die seltenen."))
image(s, "docs/results/1_leaderboard.png", 0.7, 1.8, 7.9, 4.9)
text(s, "1 model: 93.81 %\n2 approaches: 96.05 %\n4 models: 97.12 %\n\non images from days the model never saw\n\nall 7 classes recognised (F1 0.85–0.98)",
     8.9, 2.2, 3.9, 4.5, 19, TEXT)
footer(s, 5)

# 6 grad-cam --------------------------------------------------------------------------------
s = slide("Where does the model look?", kicker="GRAD-CAM", notes=(
    "(20 s) Mit Grad-CAM sehen wir, wohin das Modell schaut: rot heißt wichtig. "
    "92,6 Prozent der Aufmerksamkeit liegen im Himmel – das Modell schaut auf die Wolken, nicht auf den schwarzen Rand. "
    "Und wir haben einen spannenden Fehler gefunden: Tropfen auf der Kamerakuppel hält das Modell für Regenwolken."))
image(s, "docs/gradcam/gradcam_per_class.png", 0.5, 1.75, 12.3, 3.9)
text(s, "92.6 % of the attention lies on the sky, not on the border\n"
        "Most interesting error: water drops on the camera dome look like \"rain clouds\" to the model",
     0.7, 5.75, 12, 1.1, 18, TEXT)
footer(s, 6)

# 7 takeaways -------------------------------------------------------------------------------
s = slide("What we learned", kicker="TAKEAWAYS", notes=(
    "(10 s) Drei Erkenntnisse: Rotation nutzen, verschiedene Modelle kombinieren, und mit Grad-CAM prüfen, worauf das Modell schaut. "
    "Nächste Schritte: Kamera-Artefakte ausblenden und mehr Daten. Danke! Alles ist auf GitHub."))
for i, (a, b) in enumerate([("Use the physics of the data", "the sky has no \"up\" → rotations"),
                            ("Combine different models", "4 × ≈0.90 → 97.12 %"),
                            ("Check what the model sees", "Grad-CAM: clouds ✓, camera drops ✗")]):
    y = 1.9 + i * 1.3
    text(s, str(i + 1), 0.7, y, 0.6, 0.8, 36, BLUE, True)
    text(s, a, 1.4, y + 0.02, 7, 0.5, 24, TEXT, True); text(s, b, 1.4, y + 0.55, 7, 0.5, 18, TEXT2)
text(s, "Next: mask camera artefacts · more training data", 0.7, 5.9, 8, 0.5, 18, TEXT2)
text(s, "Thank you!", 9.0, 2.4, 3.8, 0.8, 36, TEXT, True)
text(s, "github.com/iffatmsms/skyclass-team6", 9.0, 3.3, 3.8, 0.5, 15, BLUE)
footer(s, 7)

Path("pitch").mkdir(exist_ok=True)
prs.save("pitch/Team6_Pitch.pptx"); print("saved pitch/Team6_Pitch.pptx")
