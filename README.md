# 🧠 NeuroWatch: EEG seizure detection with Machine Learning

An end-to-end ML project: read 1-second EEG brain-signal windows and detect **epileptic seizures**,
with a live demo app, honest evaluation and explanations.

## Run it (5 minutes)

1. Put `Epileptic Seizure Recognition.csv` (the Kaggle / UCI file) into `data/`.
2. In a terminal (Python 3.12 recommended):

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
python scripts/train.py
```
```bash
streamlit run app/app.py
```

`train.py` takes 1 to 3 minutes: it trains all models, writes `models/`, `figures/` and `results/metrics.json`.
After training, rebuild the slides with your own numbers: `python scripts/make_ppt.py`.
Tests: `python -m pytest -q`.

The ready-made deck is `NeuroWatch_Presentation.pptx` (15 slides; speaker notes on the demo slide).
The project report is `NeuroWatch_Report.pdf` (15 pages).
Prepare for questions with `VIVA_QA.md`.

## The app (what you will see)

An editorial, soft-charcoal interface with a top bar (Overview, Live monitor, Segment explorer, Upload EEG,
Model report) and a global **Settings** popover (model, alarm threshold, windows in a row, replay speed).

* **Overview:** a large headline, a contour-line brain drawn from real held-out EEG (an illustration, not a
  prediction), three headline numbers and a small status strip. Detail lives on the other pages.
* **Live monitor:** replays real unseen recordings window by window (not a live feed): a glowing EEG trace, the
  model's P(seizure) against the alarm threshold, and a real spectrogram of the same signal. Play, pause, restart,
  scrub, previous/next recording, event log. The true onset appears only when the replay reaches it.
* **Segment explorer:** any test segment with its verdict, confidence, occlusion map, spectral fingerprint and a
  table of what every model says.
* **Upload EEG:** drag-and-drop CSV/TXT with validation and clear errors, the same scope view, and a
  per-window predictions download.
* **Model report:** comparison, ROC/PR curves from the real test predictions, operating points, confusion
  matrices, calibration, selective prediction, feature importance and method.

Design rules: `CLAUDE.md`. Tokens: `app/theme.css`. Fonts (Inter Tight, JetBrains Mono) load from Google Fonts;
offline, system fonts are used.

## The ML pipeline

| Stage | What we did | Code |
|---|---|---|
| Problem | seizure vs normal brain activity (binary) and 5-way brain-state classification | |
| Data | Bonn EEG: 11,500 one-second segments, 500 recordings, 178 samples at ~173.6 Hz, 5 balanced classes | `src/eeg/data.py` |
| EDA | amplitude, spectra, example signals | `scripts/train.py` section 2 |
| Split | **by recording** (300 / 100 / 100) so near-identical segments never leak between train and test | `split_by_recording` |
| Features | 20 time and frequency features (band powers, Hjorth, line length ...) | `src/eeg/features.py` |
| Models | Logistic Regression, Random Forest, Gradient Boosting, **1D CNN** (PyTorch), soft-vote ensemble | `src/eeg/models.py`, `cnn.py` |
| Selection | GroupKFold CV on train recordings; validation set picks model and alarm threshold | `train.py` |
| Test | used once: accuracy, macro-F1, sensitivity, specificity, ROC/PR, confusion, calibration | `train.py` |
| Trust | calibration, abstention (selective prediction), occlusion explanations | `explain.py` |
| Deploy | Streamlit app: live monitor, segment explorer, upload, report | `app/app.py` |

## Results (unseen test recordings; from `results/metrics.json`)

<!-- RESULTS:START -->
| Model | Seizure ROC-AUC | Sensitivity | Specificity | Precision | 5-class accuracy | 5-class macro-F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.995 | 0.976 | 0.953 | 0.838 | 0.697 | 0.695 |
| Random Forest | 0.998 | 0.998 | 0.960 | 0.863 | 0.728 | 0.725 |
| Gradient Boosting | 0.995 | 0.987 | 0.951 | 0.835 | 0.719 | 0.719 |
| 1D CNN | 0.996 | 0.976 | 0.972 | 0.898 | 0.730 | 0.728 |
| **Ensemble (soft vote) (best on validation)** | 0.998 | 0.970 | 0.976 | 0.908 | 0.734 | 0.732 |

* Operating threshold (sensitivity / specificity / precision) is chosen on **validation** data: best Youden's J among
  thresholds with at least 95% sensitivity. The test set is used once.
* Best model (Ensemble (soft vote)): per 1-second window, precision 0.91 (45 false positives among
  1,840 normal test segments). The app requires the signal to stay suspicious for several windows in a row to reduce false alarms.
* **Leakage experiment:** the same Random Forest scores 79.9% with a random row split and
  73.4% when whole recordings are held out (5 classes). The honest number is the lower one.
* Hard cases: tumour-region vs healthy-region interictal EEG, and eyes open vs eyes closed.
* Selective prediction: answering only when confidence is at least 0.9 keeps 26% of segments at 97.7% accuracy.

These numbers are regenerated from `results/metrics.json` by `scripts/sync_docs.py` (run at the end of `scripts/train.py`).
The CNN is not bit-for-bit deterministic across machines, so a retrain on another computer gives slightly different values.
<!-- RESULTS:END -->

## Limitations (say these out loud in the viva)

* One public dataset, single EEG channel; no patient IDs in the file, so recordings from the same person can land
  in different splits. Patient-level generalisation is untested.
* Short, pre-selected segments; real clinical EEG is multi-channel, noisy and much longer.
* Research demo, **not a medical device**.
* Dataset: Andrzejak et al. 2001, Phys. Rev. E 64, 061907 (UCI "Epileptic Seizure Recognition"). Check the
  reference details before submitting.
