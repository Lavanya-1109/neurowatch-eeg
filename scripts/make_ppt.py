"""Builds NeuroWatch_Presentation.pptx from results/metrics.json and figures/ (real numbers only)."""

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
M = json.load(open(ROOT / "results" / "metrics.json"))
F = ROOT / "figures"
NAVY, RED, GREY, LIGHT = RGBColor(14, 17, 23), RGBColor(214, 40, 40), RGBColor(90, 98, 115), RGBColor(240, 244, 250)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, content, size=18, bold=False, color=NAVY, align=None, bullets=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    lines = content if isinstance(content, list) else [content]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " + line) if bullets else line
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
        p.space_after = Pt(8 if bullets else 4)
        if align:
            p.alignment = align
    return tb


def slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    acc = s.shapes.add_shape(1, 0, Inches(1.05), prs.slide_width, Inches(0.06))
    acc.fill.solid()
    acc.fill.fore_color.rgb = RED
    acc.line.fill.background()
    text(s, 0.5, 0.18, 12.3, 0.8, title, 30, True, RGBColor(255, 255, 255))
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def image(s, name, x, y, w, h):
    path = F / name
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def callout(s, x, y, w, h, big, small, color=RED):
    box = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    text(s, x, y + 0.1, w, h * 0.6, big, 30, True, color, PP_ALIGN.CENTER)
    text(s, x, y + h * 0.58, w, h * 0.4, small, 13, False, GREY, PP_ALIGN.CENTER)


E, B = M["models"]["ensemble"], M["models"]["ensemble"]["binary"]
BC = B["at_chosen"]
LK = M["leakage"]

# 1 ----- title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, 0.8, 2.0, 11.5, 1.2, "🧠 NeuroWatch", 54, True, RGBColor(255, 255, 255))
text(s, 0.8, 3.2, 11.5, 1.2, "Detecting epileptic seizures from EEG brain signals with Machine Learning", 28, False, RGBColor(200, 210, 230))
text(s, 0.8, 5.3, 11.5, 0.6, "ML Laboratory Project  ·  Third Year, Computer Engineering", 18, False, RGBColor(150, 160, 185))
text(s, 0.8, 5.8, 11.5, 0.6, "Lavanya Sharma  ·  Roll No. 1024030227  ·  Guide: Dr. Manisha Panjeta", 16, False, RGBColor(150, 160, 185))

# 2 ----- problem
s = slide("Why this problem?", "Epilepsy is among the most common neurological disorders. The key idea: an automated EEG reader can watch continuously.")
text(s, 0.6, 1.5, 7.2, 5, [
    "Epilepsy affects tens of millions of people worldwide (WHO: ~50 million).",
    "Seizures are unpredictable and can be dangerous; EEG is the standard test.",
    "Reading hours of EEG by hand is slow and needs a trained neurologist.",
    "Goal: a machine-learning model that reads 1-second EEG windows and raises an alarm when it sees seizure activity.",
    "Active research area: deep learning for EEG, trustworthy / explainable medical AI.",
], 20, bullets=True)
callout(s, 8.4, 1.8, 4.3, 1.5, "EEG → ML → alarm", "single-channel brain signal in, seizure probability out")
callout(s, 8.4, 3.7, 4.3, 1.5, "Not a diagnosis", "decision support demo on a public research dataset", GREY)

# 3 ----- dataset
s = slide("Dataset: Bonn University EEG (UCI / Kaggle)")
text(s, 0.6, 1.4, 5.4, 5.5, [
    f"{M['n_segments']:,} segments from {M['n_recordings']} recordings (23 one-second segments each).",
    "Each segment = 178 EEG samples at ~173.6 Hz (single channel).",
    "5 classes, perfectly balanced (2,300 each):",
    "   1 Seizure (ictal)",
    "   2 Interictal, tumour region",
    "   3 Interictal, healthy region",
    "   4 Healthy, eyes closed  ·  5 Healthy, eyes open",
    "No missing values. Source: Andrzejak et al., 2001.",
], 17, bullets=False)
image(s, "01_eda_examples.png", 6.2, 1.3, 6.8, 5.9)

# 4 ----- pipeline
s = slide("Machine-learning pipeline", "Walk through each box: this is the lifecycle of an ML project.")
image(s, "00_pipeline.png", 0.4, 1.5, 12.5, 2.6)
text(s, 0.6, 4.3, 12.2, 3, [
    "Data → EDA → split by recording (no leakage) → features or raw signal → train → validate → test once → deploy as a live demo.",
    "Validation data picks the model and the alarm threshold; the test set (100 unseen recordings) is used only once at the end.",
    "Everything is reproducible: fixed seeds, one command (python scripts/train.py).",
], 19, bullets=True)

# 5 ----- EDA
s = slide("Exploratory data analysis: what does a seizure look like?")
image(s, "02_eda_amplitude_spectrum.png", 0.4, 1.4, 8.3, 4.2)
text(s, 8.9, 1.6, 4.2, 5, [
    "Seizure segments have far higher amplitude and large rhythmic spikes.",
    "Their power spectrum is much higher at low frequencies.",
    "Healthy eyes-open vs eyes-closed and tumour vs healthy region look alike: these will be the hard classes.",
], 17, bullets=True)

# 6 ----- leakage
s = slide("The most important decision: how to split the data")
image(s, "03_leakage.png", 0.5, 1.4, 5.6, 4.6)
text(s, 6.4, 1.6, 6.5, 5, [
    "Each recording is cut into 23 similar segments.",
    "A random row split puts near-copies of the same brain activity in train AND test = data leakage.",
    f"Same Random Forest: {LK['random_row_split_acc']:.1%} (leaky) vs {LK['by_recording_split_acc']:.1%} (honest).",
    "We split by recording: 300 train / 100 validation / 100 test recordings, stratified by class.",
    "Limitation: patient IDs are not in the file, so recordings of the same person may still appear in different parts.",
], 18, bullets=True)

# 7 ----- features
s = slide("Feature engineering (classical ML)")
text(s, 0.6, 1.4, 5.6, 5.5, [
    "20 interpretable features per segment:",
    "Statistics: mean, std, min, max, peak-to-peak, RMS, skewness, kurtosis",
    "Complexity: line length, zero-crossings, Hjorth mobility and complexity",
    "Frequency (Welch PSD): relative power in delta, theta, alpha, beta, gamma; spectral entropy; peak frequency; total power",
    "Top features by permutation importance: " + ", ".join(n for n, _ in M["top_features"][:3]) + ".",
], 17, bullets=True)
image(s, "10_feature_importance.png", 6.4, 1.4, 6.6, 4.8)

# 8 ----- models
s = slide("Models compared")
text(s, 0.6, 1.4, 6.3, 5.6, [
    "Logistic Regression: linear baseline",
    "Random Forest: 400 trees on the 20 features",
    "Gradient Boosting: boosted trees",
    "1D CNN (deep learning): learns filters directly from the raw 178-sample signal. 3 conv blocks (Conv → BatchNorm → ReLU → MaxPool), global avg+max pooling, dropout; AdamW + OneCycle; gain/noise/shift augmentation; best epoch by validation F1.",
    "Ensemble: average of all four models' probabilities (soft voting).",
    "Model selection: GroupKFold cross-validation on training recordings + a separate validation set.",
], 17, bullets=True)
image(s, "04_cnn_training.png", 7.0, 1.6, 6.0, 3.0)
cv = M["cv"]
text(s, 7.0, 4.9, 6.0, 2, [f"CV macro-F1 (5 folds): LR {cv['logreg']['mean']:.3f} · RF {cv['random_forest']['mean']:.3f} · GB {cv['grad_boosting']['mean']:.3f}"], 15, color=GREY)

# 9 ----- results 5-class
s = slide("Results: all 5 classes (unseen test recordings)")
image(s, "05_model_comparison.png", 0.4, 1.4, 7.0, 4.2)
rows = [("Model", "Accuracy", "Macro-F1")]
names = {"logreg": "Logistic Reg.", "random_forest": "Random Forest", "grad_boosting": "Grad. Boosting", "cnn": "1D CNN", "ensemble": "Ensemble"}
for k, v in M["models"].items():
    rows.append((names[k], f"{v['five_class']['accuracy']:.3f}", f"{v['five_class']['macro_f1']:.3f}"))
tbl = s.shapes.add_table(len(rows), 3, Inches(7.7), Inches(1.7), Inches(5.2), Inches(0.5 * len(rows))).table
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        cell = tbl.cell(i, j)
        cell.text = c
        cell.text_frame.paragraphs[0].font.size = Pt(15)
        cell.text_frame.paragraphs[0].font.bold = i == 0
text(s, 0.6, 5.8, 12.2, 1.5, ["Chance level is 20%. The ensemble is the best model by validation macro-F1.", "A hard 5-way problem: several classes differ only subtly (see error analysis)."], 17, bullets=True)

# 10 ----- seizure detection
s = slide("Results: seizure vs everything else")
image(s, "06_roc_pr.png", 0.3, 1.4, 7.6, 3.4)
image(s, "08_confusion_binary.png", 8.2, 1.3, 4.6, 3.8)
callout(s, 0.6, 5.2, 3.0, 1.6, f"{BC['sensitivity']:.1%}", "sensitivity: seizures caught")
callout(s, 3.9, 5.2, 3.0, 1.6, f"{BC['specificity']:.1%}", "specificity: normal segments passed")
callout(s, 7.2, 5.2, 2.8, 1.6, f"{B['roc_auc']:.3f}", "ROC-AUC", GREY)
callout(s, 10.3, 5.2, 2.6, 1.6, f"{BC['precision']:.2f}", "precision (per 1-s window)", GREY)

# 11 ----- error analysis
s = slide("Error analysis: where and why it fails")
image(s, "07_confusion_5class.png", 0.5, 1.4, 5.8, 5.4)
text(s, 6.6, 1.6, 6.3, 5, [
    "Seizures are rarely confused with other classes: they look very different.",
    "Most errors: tumour-region vs healthy-region interictal EEG, and eyes open vs eyes closed.",
    "These pairs differ only slightly in a single channel, so even a good model struggles: this limits the 5-class score.",
    f"Per-second precision is {BC['precision']:.2f}. In the live demo we require the signal to stay suspicious for 2 windows in a row, which cuts false alarms.",
], 18, bullets=True)

# 12 ----- trust
s = slide("Trustworthy AI: calibration, abstention, explanation")
image(s, "09_calibration_selective.png", 0.3, 1.3, 7.2, 3.1)
image(s, "11_occlusion.png", 7.7, 1.3, 5.4, 2.4)
sel = M["selective"]
text(s, 0.6, 4.6, 12.2, 2.8, [
    f"Calibration: seizure probabilities are well calibrated (ECE {B['ece']:.3f}).",
    f"Selective prediction: answering only when confidence ≥ 0.9 keeps {sel['conf>=0.90']['coverage']:.0%} of segments at {sel['conf>=0.90']['accuracy']:.1%} accuracy (vs {sel['conf>=0.00']['accuracy']:.1%} always answering). Unsure cases can be deferred to a doctor.",
    "Explainability: occlusion shows which part of the signal drove the decision (the spikes in a seizure).",
], 17, bullets=True)

# 13 ----- demo
s = slide("Live demo: NeuroWatch app", "Demo script: 1) Play healthy→seizure and point at the alarm. 2) Move the threshold. 3) Segment explorer: pick a hard class. 4) Model report tab.")
image(s, "12_demo_screenshot.png", 0.4, 1.3, 8.2, 5.9)
text(s, 8.9, 1.6, 4.2, 5.5, [
    "Streams real unseen EEG recordings second by second.",
    "Red shading = P(seizure); alarm fires when it stays high.",
    "Choose model, threshold and smoothing live.",
    "Segment explorer with explanation, upload your own EEG CSV, full model report.",
], 16, bullets=True)

# 14 ----- limitations
s = slide("Limitations and future work")
text(s, 0.6, 1.5, 6.0, 5.5, [
    "Limitations",
    "Single-channel, one public dataset (Bonn); no patient IDs, so patient-level generalisation is untested.",
    "Not clinically validated; not a medical device.",
    "Segments are short and pre-selected; real EEG has noise, artefacts and many channels.",
    f"5-class accuracy is limited ({E['five_class']['accuracy']:.1%}).",
], 17, bullets=True)
text(s, 6.9, 1.5, 6.0, 5.5, [
    "Future work",
    "Test on multi-channel, patient-wise benchmarks (e.g. CHB-MIT).",
    "Time-frequency models (spectrogram CNN, transformers) and self-supervised pre-training.",
    "Conformal prediction for guaranteed uncertainty.",
    "Domain-shift robustness and on-device deployment.",
], 17, bullets=True)

# 15 ----- conclusion
s = slide("Conclusion")
text(s, 0.6, 1.5, 12.2, 3.2, [
    "Built an end-to-end ML pipeline for EEG seizure detection: EDA, leak-free split, features, 4 models + ensemble, validation, one-shot test, deployment.",
    f"Seizure detection on unseen recordings: ROC-AUC {B['roc_auc']:.3f}, sensitivity {BC['sensitivity']:.1%}, specificity {BC['specificity']:.1%}.",
    f"Honest evaluation matters: a random split would claim {LK['random_row_split_acc']:.0%} instead of {LK['by_recording_split_acc']:.0%} on the hard 5-class task.",
    "Added trust features: calibration, abstention and explanations.",
], 19, bullets=True)
text(s, 0.6, 4.9, 12.2, 2.3, [
    "References (please double-check before submission)",
    "Andrzejak et al. (2001), Phys. Rev. E 64, 061907: the Bonn EEG dataset.",
    "Breiman (2001), Random Forests, Machine Learning 45.   ·   Kingma & Ba (2015), Adam.",
    "Pedregosa et al. (2011), scikit-learn.   ·   Paszke et al. (2019), PyTorch.",
], 13, color=GREY)

prs.save(ROOT / "NeuroWatch_Presentation.pptx")
print("saved", ROOT / "NeuroWatch_Presentation.pptx", len(prs.slides), "slides")
