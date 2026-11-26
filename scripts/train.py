"""Full ML pipeline: load -> EDA -> leak-free split -> features -> models -> evaluation -> save.

Run:  python scripts/train.py        (about 1-3 minutes on a laptop CPU)
Every number in the README / slides comes from results/metrics.json written here.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    roc_auc_score, roc_curve,
)  # fmt: skip
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402

from eeg.data import FS, SEIZURE, SHORT_NAMES, load_dataset, split_by_recording  # noqa: E402
from eeg.explain import occlusion_importance  # noqa: E402
from eeg.features import FEATURE_NAMES, extract_features  # noqa: E402
from eeg.models import PRETTY, SoftVote, feature_models  # noqa: E402

FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
for d in (FIG, RES, MOD):
    d.mkdir(exist_ok=True)
SEED = 13
plt.rcParams.update({"figure.dpi": 130, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})  # fmt: skip
COL = {"seizure": "#d62728", "ok": "#2a7de1", "grey": "#7f7f7f", "green": "#2ca02c"}
CLS_COL = ["#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#1f77b4"]


def banner(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}", flush=True)


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, bbox_inches="tight")
    plt.close()


def ece(p, y, bins=10):
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p > lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def binary_report(y_true_bin, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true_bin, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": tp / max(tp + fp, 1), "f1": 2 * tp / (2 * tp + fp + fn),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}  # fmt: skip


def pick_threshold(y_bin, p, min_sens=0.95):
    """Operating point chosen on VALIDATION data: among thresholds that catch at least
    `min_sens` of seizures, the one with the best sensitivity + specificity (Youden's J)."""
    fpr, tpr, thr = roc_curve(y_bin, p)
    ok = (tpr >= min_sens) & np.isfinite(thr)
    j = np.where(ok, tpr - fpr, -np.inf)
    return float(np.clip(thr[int(np.argmax(j))], 1e-6, 1.0))


# ---------------------------------------------------------------------------------------------
banner("1. DATA")
ds = load_dataset()
print(f"segments {ds.X.shape}, recordings {len(set(ds.rec))}, classes {np.bincount(ds.y).tolist()}")
split = split_by_recording(ds, SEED)
tr, va, te = split["train"], split["val"], split["test"]
print({k: (len(v), len(set(ds.rec[v]))) for k, v in split.items()}, "(segments, recordings)")
json.dump({"test_recordings": sorted(int(r) for r in set(ds.rec[te])),
           "val_recordings": sorted(int(r) for r in set(ds.rec[va]))}, open(MOD / "split.json", "w"))  # fmt: skip
y_bin = (ds.y == SEIZURE).astype(int)
metrics: dict = {"n_segments": len(ds), "n_recordings": int(len(set(ds.rec))),
                 "split_segments": {k: len(v) for k, v in split.items()},
                 "split_recordings": {k: len(set(ds.rec[v])) for k, v in split.items()}}  # fmt: skip

# ---------------------------------------------------------------------------------------------
banner("2. EXPLORATORY DATA ANALYSIS")
fig, axs = plt.subplots(5, 1, figsize=(9, 8), sharex=True)
rng = np.random.default_rng(3)
t = np.arange(178) / FS
for k, ax in enumerate(axs):
    i = rng.choice(np.where(ds.y == k)[0])
    ax.plot(t, ds.X[i], color=CLS_COL[k], lw=1.2)
    ax.set_ylabel(SHORT_NAMES[k], rotation=0, ha="right", va="center")
    ax.set_ylim(-1000, 1000) if k else ax.set_ylim(-1900, 2100)
axs[-1].set_xlabel("time (s), one 1-second EEG segment per class")
savefig("01_eda_examples.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
stds = [ds.X[ds.y == k].std(axis=1) for k in range(5)]
bp = ax[0].boxplot(stds, tick_labels=SHORT_NAMES, patch_artist=True, showfliers=False)
for patch, c in zip(bp["boxes"], CLS_COL, strict=True):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax[0].set_ylabel("signal std (amplitude)")
ax[0].set_title("Seizures are much higher in amplitude")
ax[0].tick_params(axis="x", rotation=20)
for k in range(5):
    f, p = welch(ds.X[ds.y == k], fs=FS, nperseg=64, nfft=256, axis=1)
    ax[1].semilogy(f, p.mean(axis=0), color=CLS_COL[k], label=SHORT_NAMES[k])
ax[1].set_xlim(0, 60)
ax[1].set_xlabel("frequency (Hz)")
ax[1].set_ylabel("mean power")
ax[1].set_title("Average power spectrum per class")
ax[1].legend(fontsize=8)
savefig("02_eda_amplitude_spectrum.png")
print("EDA figures saved. No missing values; 5 classes perfectly balanced (2300 each).")

# ---------------------------------------------------------------------------------------------
banner("3. WHY THE SPLIT MATTERS (leakage experiment)")
rf_probe = make_pipeline(FunctionTransformer(extract_features),
                         RandomForestClassifier(200, n_jobs=-1, random_state=SEED))  # fmt: skip
rand_tr, rand_te = train_test_split(np.arange(len(ds)), test_size=0.2, stratify=ds.y, random_state=SEED)
acc_rand = accuracy_score(ds.y[rand_te], clone(rf_probe).fit(ds.X[rand_tr], ds.y[rand_tr]).predict(ds.X[rand_te]))
acc_group = accuracy_score(ds.y[te], clone(rf_probe).fit(ds.X[tr], ds.y[tr]).predict(ds.X[te]))
metrics["leakage"] = {"random_row_split_acc": acc_rand, "by_recording_split_acc": acc_group}
print(f"5-class accuracy  random row split: {acc_rand:.3f}   split by recording: {acc_group:.3f}")
fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(["Random rows\n(leaky)", "By recording\n(honest)"], [acc_rand, acc_group],
              color=[COL["grey"], COL["ok"]])  # fmt: skip
ax.bar_label(bars, fmt="%.3f")
ax.set_ylim(0, 1.05)
ax.set_ylabel("5-class test accuracy (Random Forest)")
ax.set_title("Same model, same data, different split")
savefig("03_leakage.png")

# ---------------------------------------------------------------------------------------------
banner("4. MODELS: cross-validation on TRAIN recordings (GroupKFold)")
models = feature_models(SEED)
metrics["cv"] = {}
for name, m in models.items():
    sc = cross_val_score(m, ds.X[tr], ds.y[tr], groups=ds.rec[tr], cv=GroupKFold(5),
                         scoring="f1_macro", n_jobs=1)  # fmt: skip
    metrics["cv"][name] = {"mean": float(sc.mean()), "std": float(sc.std())}
    print(f"{PRETTY[name]:24s} CV macro-F1 {sc.mean():.3f} +- {sc.std():.3f}")

banner("5. TRAINING")
for name, m in models.items():
    t0 = time.time()
    m.fit(ds.X[tr], ds.y[tr])
    joblib.dump(m, MOD / f"{name}.joblib")
    print(f"{PRETTY[name]:24s} trained in {time.time() - t0:.1f}s")
try:
    from eeg.cnn import CNNClassifier

    t0 = time.time()
    cnn = CNNClassifier(epochs=40, seed=SEED, width=32, p_drop=0.2).fit(ds.X[tr], ds.y[tr], ds.X[va], ds.y[va])
    cnn.save(MOD / "cnn.pt")
    models["cnn"] = cnn
    print(f"{PRETTY['cnn']:24s} trained in {time.time() - t0:.1f}s, best val macro-F1 {max(cnn.history['val_f1']):.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(cnn.history["train_loss"], label="train (with augmentation)")
    ax[0].plot(cnn.history["val_loss"], label="validation")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("cross-entropy loss")
    ax[0].legend()
    ax[1].plot(cnn.history["val_f1"], color=COL["green"])
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation macro-F1")
    savefig("04_cnn_training.png")
except ImportError:
    print("torch not installed: skipping the CNN")

# ---------------------------------------------------------------------------------------------
if "cnn" in models:
    models["ensemble"] = SoftVote({k: v for k, v in models.items()})  # average of all four models
banner("6. EVALUATION (validation picks the threshold; TEST is used once)")
probs = {n: {"val": m.predict_proba(ds.X[va]), "test": m.predict_proba(ds.X[te])} for n, m in models.items()}
metrics["models"] = {}
for n in models:
    pv, pt = probs[n]["val"], probs[n]["test"]
    yt = ds.y[te]
    sv, st = pv[:, SEIZURE], pt[:, SEIZURE]
    thr = pick_threshold(y_bin[va], sv)
    entry = {
        "five_class": {"accuracy": accuracy_score(yt, pt.argmax(1)),
                       "macro_f1": f1_score(yt, pt.argmax(1), average="macro"),
                       "val_macro_f1": f1_score(ds.y[va], pv.argmax(1), average="macro"),
                       "confusion": confusion_matrix(yt, pt.argmax(1), labels=range(5)).tolist()},
        "binary": {"roc_auc": roc_auc_score(y_bin[te], st), "pr_auc": average_precision_score(y_bin[te], st),
                   "at_0.5": binary_report(y_bin[te], st, 0.5),
                   "at_chosen": binary_report(y_bin[te], st, thr), "ece": ece(st, y_bin[te])},
    }  # fmt: skip
    metrics["models"][n] = entry
    b = entry["binary"]
    print(f"{PRETTY[n]:24s} 5-class acc {entry['five_class']['accuracy']:.3f} macroF1 "
          f"{entry['five_class']['macro_f1']:.3f} | seizure AUC {b['roc_auc']:.4f} "
          f"sens {b['at_chosen']['sensitivity']:.3f} spec {b['at_chosen']['specificity']:.3f}")  # fmt: skip
best = max(models, key=lambda n: metrics["models"][n]["five_class"]["val_macro_f1"])
metrics["best_model"] = best
print("best model by VALIDATION macro-F1:", PRETTY[best])

# figures: model comparison, ROC/PR, confusions, calibration, risk-coverage
names = list(models)
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.38
ax.bar(np.arange(len(names)) - w / 2, [metrics["models"][n]["five_class"]["macro_f1"] for n in names], w,
       label="5-class macro-F1", color=COL["ok"])  # fmt: skip
ax.bar(np.arange(len(names)) + w / 2, [metrics["models"][n]["binary"]["roc_auc"] for n in names], w,
       label="Seizure vs rest ROC-AUC", color=COL["seizure"])  # fmt: skip
ax.set_xticks(range(len(names)), [PRETTY[n].replace(" (deep learning)", "") for n in names], rotation=12)
ax.set_ylim(0.5, 1.02)
ax.legend(loc="lower right")
ax.set_title("Test-set comparison (unseen recordings)")
savefig("05_model_comparison.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for n in names:
    s = probs[n]["test"][:, SEIZURE]
    fpr, tpr, _ = roc_curve(y_bin[te], s)
    pr, rc, _ = precision_recall_curve(y_bin[te], s)
    lab = f"{PRETTY[n].split(' (')[0]} (AUC {metrics['models'][n]['binary']['roc_auc']:.3f})"
    ax[0].plot(fpr, tpr, label=lab)
    ax[1].plot(rc, pr, label=PRETTY[n].split(" (")[0])
ax[0].plot([0, 1], [0, 1], "k:", lw=1)
ax[0].set_xlabel("false positive rate")
ax[0].set_ylabel("true positive rate (sensitivity)")
ax[0].set_title("ROC: seizure vs non-seizure")
ax[0].legend(fontsize=8, loc="lower right")
ax[1].set_xlabel("recall")
ax[1].set_ylabel("precision")
ax[1].set_title("Precision-recall")
ax[1].set_ylim(0.5, 1.02)
savefig("06_roc_pr.png")

cm = np.array(metrics["models"][best]["five_class"]["confusion"])
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")  # fmt: skip
ax.set_xticks(range(5), SHORT_NAMES, rotation=30)
ax.set_yticks(range(5), SHORT_NAMES)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title(f"5-class confusion ({PRETTY[best].split(' (')[0]}, test)")
ax.grid(False)
savefig("07_confusion_5class.png")

bb = metrics["models"][best]["binary"]["at_chosen"]
cmb = np.array([[bb["tn"], bb["fp"]], [bb["fn"], bb["tp"]]])
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(cmb / cmb.sum(1, keepdims=True), cmap="Reds", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, cmb[i, j], ha="center", va="center", fontsize=14)
ax.set_xticks([0, 1], ["No seizure", "Seizure"])
ax.set_yticks([0, 1], ["No seizure", "Seizure"])
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title(f"Seizure detection (threshold {bb['threshold']:.2f})")
ax.grid(False)
savefig("08_confusion_binary.png")

# calibration of the seizure probability + selective prediction (abstain when unsure)
s_best, p_best = probs[best]["test"][:, SEIZURE], probs[best]["test"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
edges = np.linspace(0, 1, 11)
mids, obs = [], []
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    m = (s_best > lo) & (s_best <= hi)
    if m.sum() >= 5:
        mids.append(s_best[m].mean())
        obs.append(y_bin[te][m].mean())
ax[0].plot([0, 1], [0, 1], "k:", label="perfect")
ax[0].plot(mids, obs, "o-", color=COL["seizure"], label=f"model (ECE {metrics['models'][best]['binary']['ece']:.3f})")
ax[0].set_xlabel("predicted seizure probability")
ax[0].set_ylabel("observed seizure frequency")
ax[0].set_title("Calibration (reliability diagram)")
ax[0].legend()
conf, correct = p_best.max(1), p_best.argmax(1) == ds.y[te]
taus = np.linspace(0, 0.99, 100)
cov = [(conf >= t_).mean() for t_ in taus]
accs = [correct[conf >= t_].mean() if (conf >= t_).any() else np.nan for t_ in taus]
ax[1].plot(cov, accs, color=COL["ok"])
ax[1].set_xlabel("fraction of segments the model answers (coverage)")
ax[1].set_ylabel("accuracy on answered segments")
ax[1].set_title("Selective prediction: abstain when unsure")
ax[1].invert_xaxis()
savefig("09_calibration_selective.png")
metrics["selective"] = {f"conf>={t_:.2f}": {"coverage": float((conf >= t_).mean()),
                                             "accuracy": float(correct[conf >= t_].mean())}
                        for t_ in (0.0, 0.5, 0.7, 0.9)}  # fmt: skip
print("selective prediction:", {k: (round(v["coverage"], 3), round(v["accuracy"], 3)) for k, v in metrics["selective"].items()})

# ---------------------------------------------------------------------------------------------
banner("7. INTERPRETATION")
rf = models["random_forest"]
base = f1_score(ds.y[va], rf.predict(ds.X[va]), average="macro")
Fva = extract_features(ds.X[va])
clf = rf[-1]
imp = []
rg = np.random.default_rng(SEED)
for j in range(Fva.shape[1]):
    drops = []
    for _ in range(3):
        Fp = Fva.copy()
        Fp[:, j] = rg.permutation(Fp[:, j])
        drops.append(base - f1_score(ds.y[va], clf.predict(Fp), average="macro"))
    imp.append(np.mean(drops))
order = np.argsort(imp)[::-1][:10]
metrics["top_features"] = [(FEATURE_NAMES[i], float(imp[i])) for i in order]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([FEATURE_NAMES[i] for i in order][::-1], [imp[i] for i in order][::-1], color=COL["ok"])
ax.set_xlabel("drop in validation macro-F1 when the feature is shuffled")
ax.set_title("Which features matter? (permutation importance, Random Forest)")
savefig("10_feature_importance.png")
print("top features:", metrics["top_features"][:5])

pred_fn = models[best].predict_proba
cand = te[(ds.y[te] == SEIZURE)]
i = cand[int(np.argmax(pred_fn(ds.X[cand])[:, SEIZURE]))]
heat, p0 = occlusion_importance(pred_fn, ds.X[i])
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(t, ds.X[i], color="black", lw=1)
m = np.abs(heat).max() or 1
ax.fill_between(t, ds.X[i].min(), ds.X[i].max(), where=heat > 0.1 * m, color=COL["seizure"], alpha=0.25,
                label="regions the model relied on")  # fmt: skip
ax.set_xlabel("time (s)")
ax.set_ylabel("EEG")
ax.set_title(f"Occlusion explanation, seizure segment (P(seizure) = {p0:.2f})")
ax.legend(loc="upper right")
savefig("11_occlusion.png")

# ---------------------------------------------------------------------------------------------
banner("8. PIPELINE DIAGRAM")
fig, ax = plt.subplots(figsize=(11, 2.3))
ax.axis("off")
steps = ["Raw EEG\n11,500 segments", "EDA &\nquality checks", "Split by\nrecording", "Features\n(20) / raw signal",
         "Train models\nLR · RF · GB · CNN", "Validate\n& pick threshold", "Test once\nmetrics + errors", "Deploy\nlive demo"]  # fmt: skip
for k, s in enumerate(steps):
    x = k * 1.3
    ax.add_patch(plt.Rectangle((x, 0.2), 1.1, 0.9, fc="#e8f0fe", ec="#2a7de1", lw=1.5, zorder=2))
    ax.text(x + 0.55, 0.65, s, ha="center", va="center", fontsize=8.5, zorder=3)
    if k < len(steps) - 1:
        ax.annotate("", (x + 1.28, 0.65), (x + 1.12, 0.65), arrowprops={"arrowstyle": "->", "color": "#2a7de1"})
ax.set_xlim(-0.1, len(steps) * 1.3)
ax.set_ylim(0, 1.3)
savefig("00_pipeline.png")

json.dump(metrics, open(RES / "metrics.json", "w"), indent=2, default=float)
print("\nsaved results/metrics.json, models/, figures/")
import runpy  # noqa: E402

runpy.run_path(str(ROOT / "scripts" / "sync_docs.py"), run_name="__main__")  # README / VIVA numbers follow the results
