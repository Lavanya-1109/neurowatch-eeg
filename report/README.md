# Project report (LaTeX)

`main.tex` + `chapters/` is the full report (about 45 pages): front matter, 8 chapters, references, 5 appendices.
Every number in the text, every table and every figure is generated from **your** results, so nothing has to be typed by hand.

## 1. Build the assets (on the computer where you ran `python scripts/train.py`)

```bash
python scripts/make_report.py
```

This needs the saved `models/`, the dataset CSV and `results/metrics.json` from the same training run. It writes

* `report/figures/*.pdf`: transparent vector figures (diagrams and plots), drawn for white paper
* `report/generated/numbers.tex`, `tab_*.tex`, `code/*.py`: number macros, tables, code excerpts
* `results/test_predictions.npz`: the test-set probabilities (so the figures can be rebuilt without the models)

If the saved models do not reproduce `results/metrics.json` (for example you retrained on another machine) the
script stops and tells you to run `python scripts/train.py` again. That is deliberate.

## 2. Add your details and screenshots

* Open `main.tex` and edit the block **Your details** (roll number, college, university, guide, HOD, year).
* Put five screenshots of the running app into `report/figures/ui/` (about 1400 px wide; macOS: Cmd+Shift+4):
  `ui-overview.png`, `ui-live.png` (copied automatically from your slide screenshot), `ui-explorer.png`, `ui-upload.png`, `ui-report.png`.
  A missing file shows a placeholder frame, so the report still compiles.

## 3. Compile

**Overleaf (easiest):** zip the whole `report/` folder, *New project* then *Upload project*, set `main.tex` as the main
document and compile with pdfLaTeX (compile twice so the table of contents fills in).

**Locally (TeX Live / MacTeX):**

```bash
cd report
latexmk -pdf main.tex
```

Required packages are all standard (mathpazo, microtype, geometry, booktabs, caption, subcaption, titlesec, fancyhdr,
listings, hyperref, xcolor, amsmath, enumitem, setspace).

## Re-running after a new training run

`python scripts/train.py`, then `python scripts/make_report.py`, then compile again. The text updates itself.
