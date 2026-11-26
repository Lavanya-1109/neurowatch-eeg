"""Rewrite the numbers in README.md and VIVA_QA.md from results/metrics.json.

Run automatically at the end of scripts/train.py, so documentation can never drift from the results.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRETTY = {"logreg": "Logistic Regression", "random_forest": "Random Forest", "grad_boosting": "Gradient Boosting",
          "cnn": "1D CNN", "ensemble": "Ensemble (soft vote)"}  # fmt: skip


def main() -> None:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    best = m["best_model"]
    rows = ["| Model | Seizure ROC-AUC | Sensitivity | Specificity | Precision | 5-class accuracy | 5-class macro-F1 |", "|---|---|---|---|---|---|---|"]
    for k, v in m["models"].items():
        b, c, f = v["binary"], v["binary"]["at_chosen"], v["five_class"]
        name = PRETTY[k] + (" (best on validation)" if k == best else "")
        name = f"**{name}**" if k == best else name
        rows.append(f"| {name} | {b['roc_auc']:.3f} | {c['sensitivity']:.3f} | {c['specificity']:.3f} | {c['precision']:.3f} | {f['accuracy']:.3f} | {f['macro_f1']:.3f} |")
    bc = m["models"][best]["binary"]["at_chosen"]
    lk, sel = m["leakage"], m["selective"]
    block = "\n".join(rows) + f"""

* Operating threshold (sensitivity / specificity / precision) is chosen on **validation** data: best Youden's J among
  thresholds with at least 95% sensitivity. The test set is used once.
* Best model ({PRETTY[best]}): per 1-second window, precision {bc['precision']:.2f} ({bc['fp']} false positives among
  {bc['tn'] + bc['fp']:,} normal test segments). The app requires the signal to stay suspicious for several windows in a row to reduce false alarms.
* **Leakage experiment:** the same Random Forest scores {lk['random_row_split_acc']:.1%} with a random row split and
  {lk['by_recording_split_acc']:.1%} when whole recordings are held out (5 classes). The honest number is the lower one.
* Hard cases: tumour-region vs healthy-region interictal EEG, and eyes open vs eyes closed.
* Selective prediction: answering only when confidence is at least 0.9 keeps {sel['conf>=0.90']['coverage']:.0%} of segments at {sel['conf>=0.90']['accuracy']:.1%} accuracy.

These numbers are regenerated from `results/metrics.json` by `scripts/sync_docs.py` (run at the end of `scripts/train.py`).
The CNN is not bit-for-bit deterministic across machines, so a retrain on another computer gives slightly different values."""
    readme = (ROOT / "README.md").read_text()
    a, b = readme.index("<!-- RESULTS:START -->"), readme.index("<!-- RESULTS:END -->")
    (ROOT / "README.md").write_text(readme[: a + len("<!-- RESULTS:START -->")] + "\n" + block + "\n" + readme[b:])

    mb = m["models"][best]
    values = {"leak_rand": f"{lk['random_row_split_acc']:.1%}", "leak_group": f"{lk['by_recording_split_acc']:.1%}",
              "acc5": f"{mb['five_class']['accuracy']:.0%}", "auc": f"{mb['binary']['roc_auc']:.3f}",
              "ece": f"{mb['binary']['ece']:.3f}", "sel_cov": f"{sel['conf>=0.90']['coverage']:.0%}",
              "sel_acc": f"{sel['conf>=0.90']['accuracy']:.1%}", "best": PRETTY[best]}  # fmt: skip
    viva = (ROOT / "docs" / "VIVA_QA.template.md").read_text()
    for k, v in values.items():
        viva = viva.replace(f"@@{k}@@", v)
    (ROOT / "VIVA_QA.md").write_text(viva)
    print("synced README.md and VIVA_QA.md from results/metrics.json")


if __name__ == "__main__":
    main()
