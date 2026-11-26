"""Build every asset the LaTeX report needs, from the real models, data and results/metrics.json.

    python scripts/make_report.py

Writes
  report/figures/*.pdf (+ .png)   transparent, vector, designed for white paper (diagrams AND data plots)
  report/generated/numbers.tex    \\newcommand macros used in the prose, so text always matches the results
  report/generated/tab_*.tex      tables
  report/generated/code/*.py      code excerpts (extracted from the real source files)
  results/test_predictions.npz    test-set probabilities of every model (lets the report be rebuilt without models)

The script refuses to run if the saved models do not reproduce results/metrics.json (stale models), unless
--allow-mismatch is given (only meant for testing).
"""

import argparse
import ast
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from scipy.signal import spectrogram, welch  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from eeg.data import FS, N_SAMPLES, SEIZURE, SHORT_NAMES, load_dataset, recording_signal, split_by_recording  # noqa: E402
from eeg.explain import alarm_times, occlusion_importance, sliding_probs  # noqa: E402
from eeg.features import FEATURE_NAMES, extract_features  # noqa: E402

REP, FIG, GEN = ROOT / "report", ROOT / "report" / "figures", ROOT / "report" / "generated"
RES = ROOT / "results"
CODE = GEN / "code"
SEED = 13
PRETTY = {"logreg": "Logistic Regression", "random_forest": "Random Forest", "grad_boosting": "Gradient Boosting",
          "cnn": "1D CNN", "ensemble": "Ensemble"}  # fmt: skip
ORDER = ["logreg", "random_forest", "grad_boosting", "cnn", "ensemble"]

# ink palette for white paper; backgrounds are always transparent
INK, GREY, LIGHT = "#222B33", "#7A858F", "#C9D0D6"
BLUE, RED, TEAL, AMBER, VIOLET = "#2F5D8A", "#B4483C", "#3E7F78", "#B7852E", "#6B5B95"
CLS = [RED, AMBER, VIOLET, TEAL, BLUE]  # seizure, tumour region, healthy region, eyes closed, eyes open
MODEL_COL = {"logreg": GREY, "random_forest": TEAL, "grad_boosting": AMBER, "cnn": VIOLET, "ensemble": BLUE}
SEQ = LinearSegmentedColormap.from_list("paper", ["#F4F6F8", "#B9CBDD", "#5F86AD", "#2F5D8A", "#14263A"])

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "legend.frameon": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.facecolor": "none", "savefig.transparent": True, "pdf.fonttype": 42,
    "grid.color": LIGHT, "grid.linewidth": 0.5, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
})  # fmt: skip


def tex(s) -> str:
    return str(s).replace("_", " ").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", transparent=True, dpi=220)
    plt.close(fig)
    print("  figure", name)


# ------------------------------------------------------------------ schematic helpers
def box(ax, x, y, w, h, text, ec=INK, fc="none", fs=8, lw=1.0, ls="-", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.3, weight=weight)


def arrow(ax, p, q, rad=0.0, ls="-", color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))


def new_schematic(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl), ax.set_ylim(0, yl), ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------- A. diagrams
def fig_pipeline(m):
    fig, ax = new_schematic(6.4, 3.1, 100, 47)
    top = [("Raw EEG", f"{m['n_recordings']} recordings\n{m['n_segments']:,} segments"), ("Quality checks", "and exploratory\nanalysis"),
           ("Split by recording", "train / validation / test\n(whole recordings)"), ("Representation", "20 features\nor the raw signal")]  # fmt: skip
    bot = [("Training", "LR, RF, GB, 1D CNN\nand ensemble"), ("Validation", "model choice and\nalarm threshold"),
           ("Test (once)", "metrics, intervals,\nerror analysis"), ("Deployment", "Streamlit application\nand this report")]  # fmt: skip
    xs = [1, 26.5, 52, 77.5]
    for i, (x, (a, b)) in enumerate(zip(xs, top, strict=True)):
        box(ax, x, 28, 21.5, 15, f"{a}\n{b}", fs=7.6)
        ax.text(x, 44.2, str(i + 1), fontsize=8, weight="bold")
        if i < 3:
            arrow(ax, (x + 21.5, 35.5), (xs[i + 1], 35.5))
    for i, (x, (a, b)) in enumerate(zip(xs[::-1], bot, strict=True)):
        box(ax, x, 3, 21.5, 15, f"{a}\n{b}", fs=7.6, fc="none")
        ax.text(x, 19.2, str(i + 5), fontsize=8, weight="bold")
        if i < 3:
            arrow(ax, (x, 10.5), (xs[::-1][i + 1] + 21.5, 10.5))
    arrow(ax, (xs[3] + 10.75, 28), (xs[3] + 10.75, 18), rad=0.0)
    save(fig, "fig_pipeline")


def fig_split():
    rng = np.random.default_rng(4)
    n_rec, n_seg = 8, 14
    row = rng.choice(3, n_rec, p=[0.5, 0.25, 0.25])
    row[:3] = [0, 1, 2]
    rand = rng.choice(3, (n_rec, n_seg), p=[0.6, 0.2, 0.2])
    byrec = np.repeat(row[:, None], n_seg, axis=1)
    cmap = mpl.colors.ListedColormap(["#9DB7D0", "#E2C98F", "#D9958C"])
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for ax, data, title in zip(axs, (rand, byrec), ("(a) random rows: leaky", "(b) whole recordings: used in this work"), strict=True):
        ax.imshow(data, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, n_seg, 1), minor=True), ax.set_yticks(np.arange(-0.5, n_rec, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2), ax.tick_params(which="both", length=0)
        ax.set_xticks([]), ax.set_yticks(range(n_rec), [f"rec. {i + 1}" for i in range(n_rec)], fontsize=7.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("1-second segments of a recording (in time order)", fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in ("#9DB7D0", "#E2C98F", "#D9958C")]
    fig.legend(handles, ["train", "validation", "test"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.13, "Schematic: 8 recordings of 14 segments each (the real data: 500 recordings of 23 segments).", ha="center", fontsize=7.5, color=GREY)
    save(fig, "fig_split")


def fig_leakage(m):
    lk = m["leakage"]
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    vals = [lk["random_row_split_acc"], lk["by_recording_split_acc"]]
    bars = ax.bar(["random\nsegments", "whole\nrecordings"], vals, color=[GREY, BLUE], width=0.55, edgecolor=INK, linewidth=0.5)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{100 * v:.1f}%", ha="center", fontsize=8.5)
    ax.set_ylim(0.5, 0.9), ax.set_ylabel("five-state test accuracy"), ax.grid(axis="y")
    save(fig, "fig_leakage")


def fig_cnn(cfg):
    w = cfg.get("width", 32)
    fig, ax = new_schematic(6.4, 2.35, 100, 34)
    L = N_SAMPLES
    blocks = [("Input", f"1 × {L}"), ("Conv 7 · BN\nReLU · Pool 2", f"{w} × {L // 2}"), ("Conv 5 · BN\nReLU · Pool 2", f"{2 * w} × {L // 4}"),
              ("Conv 3 · BN\nReLU · Pool 2", f"{4 * w} × {L // 8}"), ("Global pooling\navg ‖ max", f"{8 * w}"),
              (f"Dropout {cfg.get('p_drop', 0.2):g}\nLinear", "5 logits")]  # fmt: skip
    bw, gap = 13.6, 3.2
    for i, (a, b) in enumerate(blocks):
        x = 0.5 + i * (bw + gap)
        box(ax, x, 11, bw, 17, a, fs=7.4, fc="none" if i not in (0, 5) else "none", ls="-" if i not in (0, 5) else (0, (3, 2)))
        ax.text(x + bw / 2, 6.4, b, ha="center", fontsize=7.6, color=BLUE)
        if i < len(blocks) - 1:
            arrow(ax, (x + bw, 19.5), (x + bw + gap, 19.5))
    ax.text(0.5, 1.8, "tensor shape (channels × length) below each stage; softmax over the 5 logits gives the class probabilities", fontsize=7.4, color=GREY)
    save(fig, "fig_cnn")


def fig_system():
    fig, ax = new_schematic(6.4, 4.1, 100, 66)
    ax.set_ylim(-7, 59.5)
    ax.text(1, 58, "Offline: python scripts/train.py", fontsize=8.5, weight="bold")
    ax.text(55, 58, "Online: streamlit run app/app.py", fontsize=8.5, weight="bold")
    left = [("Bonn EEG CSV", "data/"), ("eeg.data", "load, split by recording"), ("eeg.features · eeg.cnn", "20 features | raw signal"),
            ("eeg.models", "LR, RF, GB, CNN, ensemble")]  # fmt: skip
    for i, (a, b) in enumerate(left):
        y = 44 - i * 12.5
        box(ax, 1, y, 40, 9.5, f"{a}\n{b}", fs=7.5)
        if i < 3:
            arrow(ax, (21, y), (21, y - 3))
    box(ax, 1, -4, 40, 8.5, "models/   results/metrics.json\nfigures/   test_predictions.npz", fs=7.3, ls=(0, (3, 2)))
    arrow(ax, (21, 6.5 + 0.0), (21, 4.5))
    arrow(ax, (41, 0.2), (55, 22), rad=-0.25)
    box(ax, 55, 18, 44, 9.5, "core.py\ncached loading, scenarios, spectra", fs=7.5)
    arrow(ax, (77, 27.5), (77, 31))
    pages = ["Over-\nview", "Live\nmonitor", "Segment\nexplorer", "Upload\nEEG", "Model\nreport"]
    for i, p in enumerate(pages):
        box(ax, 55 + i * 9, 31, 8.4, 12, p, fs=5.9)
    box(ax, 55, 47, 21, 8, "ui.py\ncomponents, charts", fs=7)
    box(ax, 78, 47, 21, 8, "visuals.py\nscope, illustration", fs=7)
    arrow(ax, (65, 47), (65, 43.2)), arrow(ax, (88, 47), (88, 43.2))
    box(ax, 55, 3, 44, 9.5, "eeg.explain\nsliding windows, alarm rule, occlusion", fs=7.3)
    arrow(ax, (77, 12.5), (77, 18))
    save(fig, "fig_system")


# ------------------------------------------------------------------ B. data figures
def fig_eda(ds):
    rng = np.random.default_rng(3)
    t = np.arange(N_SAMPLES) / FS
    fig, axs = plt.subplots(5, 1, figsize=(6.4, 4.4), sharex=True)
    for k, ax in enumerate(axs):
        i = rng.choice(np.where(ds.y == k)[0])
        ax.plot(t, ds.X[i], color=CLS[k], lw=0.9)
        ax.set_ylim(-1900, 2100) if k == 0 else ax.set_ylim(-1000, 1000)
        ax.set_ylabel(SHORT_NAMES[k], rotation=0, ha="right", va="center", fontsize=8.2)
        ax.tick_params(labelsize=7.5)
    axs[-1].set_xlabel("time (s)  ·  amplitude in µV (note the different vertical range of the seizure trace)")
    save(fig, "fig_eda_examples")

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7))
    bp = ax[0].boxplot([ds.X[ds.y == k].std(axis=1) for k in range(5)], tick_labels=SHORT_NAMES, patch_artist=True, showfliers=False,
                       medianprops={"color": INK}, widths=0.6)  # fmt: skip
    for patch, c in zip(bp["boxes"], CLS, strict=True):
        patch.set_facecolor(c), patch.set_alpha(0.55), patch.set_edgecolor(INK)
    ax[0].set_ylabel("standard deviation of a segment (µV)")
    ax[0].tick_params(axis="x", rotation=25, labelsize=7.5)
    ax[0].set_title("(a) amplitude")
    for k in range(5):
        f, p = welch(ds.X[ds.y == k], fs=FS, nperseg=64, nfft=256, axis=1)
        ax[1].semilogy(f, p.mean(axis=0), color=CLS[k], lw=1.2, label=SHORT_NAMES[k])
    ax[1].set_xlim(0, 60), ax[1].set_xlabel("frequency (Hz)"), ax[1].set_ylabel("mean power (µV²/Hz)")
    ax[1].legend(fontsize=7), ax[1].set_title("(b) mean power spectrum")
    save(fig, "fig_eda_amp_psd")

    F = extract_features(ds.X)
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    w = 0.16
    for k in range(5):
        vals = [F[ds.y == k, FEATURE_NAMES.index(f"rel_{b}")].mean() for b in bands]
        ax.bar(np.arange(5) + (k - 2) * w, vals, w, color=CLS[k], alpha=0.8, label=SHORT_NAMES[k], edgecolor=INK, linewidth=0.4)
    ax.set_xticks(range(5), ["δ  0.5–4 Hz", "θ  4–8 Hz", "α  8–13 Hz", "β  13–30 Hz", "γ  30–60 Hz"])
    ax.set_ylabel("mean relative band power"), ax.legend(ncol=5, fontsize=7, loc="upper right", columnspacing=1.0, handlelength=1.2)
    ax.set_ylim(0, 0.82)
    save(fig, "fig_bandpower")


def spec(sig):
    f, t, s = spectrogram(np.asarray(sig, float), fs=FS, nperseg=128, noverlap=112, nfft=512)
    k = f <= 40
    return f[k], t, 10 * np.log10(s[k] + 1e-6)


def fig_spectrograms(ds, split_info):
    rng = np.random.default_rng(5)
    te = split_info["test_recordings"]
    cls_of = {r: int(ds.y[np.where(ds.rec == r)[0][0]]) for r in te}
    healthy = [r for r in te if cls_of[r] == 4]
    seiz = [r for r in te if cls_of[r] == 0]
    sigs = [recording_signal(ds, int(rng.choice(healthy)))[: 12 * 178], recording_signal(ds, int(rng.choice(seiz)))[: 12 * 178]]
    S = [spec(s) for s in sigs]
    vmin, vmax = min(x[2].min() for x in S), max(x[2].max() for x in S)
    vmin = max(vmin, vmax - 60)
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 3.3), gridspec_kw={"height_ratios": [1, 1.3]}, sharex="col")
    for j, (sig, (f, t, Z), name) in enumerate(zip(sigs, S, ("Healthy, eyes open", "Seizure"), strict=True)):
        tt = np.arange(len(sig)) / FS
        axs[0, j].plot(tt, sig, color=CLS[4] if j == 0 else CLS[0], lw=0.6)
        axs[0, j].set_title(name), axs[0, j].set_ylabel("µV" if j == 0 else "")
        im = axs[1, j].pcolormesh(t, f, Z, cmap=SEQ, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        axs[1, j].set_xlabel("time (s)"), axs[1, j].set_ylabel("Hz" if j == 0 else "")
    cb = fig.colorbar(im, ax=axs[1, :], pad=0.02, fraction=0.04)
    cb.set_label("power (dB)", fontsize=8), cb.outline.set_linewidth(0.5)
    save(fig, "fig_spectrograms")


# ------------------------------------------------------------------ C. predictions
def load_predictions(ds, allow_mismatch):
    m = json.loads((RES / "metrics.json").read_text())
    info = json.loads((ROOT / "models" / "split.json").read_text()) if (ROOT / "models" / "split.json").exists() else None
    split = split_by_recording(ds, SEED)
    te = split["test"]
    y, rec = ds.y[te], ds.rec[te]
    cache = RES / "test_predictions.npz"
    models = None
    try:
        from eeg.models import load_models

        models = load_models(ROOT / "models")
    except Exception as e:  # noqa: BLE001
        print("  (could not load models:", e, ")")
    if models and all(k in models for k in ORDER):
        probs = {k: models[k].predict_proba(ds.X[te]) for k in ORDER}
        np.savez_compressed(cache, y=y, rec=rec, **{f"p_{k}": v for k, v in probs.items()})
    elif cache.exists():
        z = np.load(cache)
        probs = {k: z[f"p_{k}"] for k in ORDER}
        y, rec = z["y"], z["rec"]
        print("  using cached", cache.name)
    else:
        raise SystemExit("No saved models and no results/test_predictions.npz: run `python scripts/train.py` first.")
    bad = []
    for k in ORDER:
        acc = float((probs[k].argmax(1) == y).mean())
        auc = float(roc_auc_score((y == SEIZURE).astype(int), probs[k][:, SEIZURE]))
        if abs(acc - m["models"][k]["five_class"]["accuracy"]) > 1e-6 or abs(auc - m["models"][k]["binary"]["roc_auc"]) > 1e-6:
            bad.append((k, acc, m["models"][k]["five_class"]["accuracy"], auc, m["models"][k]["binary"]["roc_auc"]))
    if bad and not allow_mismatch:
        for k, a, ma, u, mu in bad:
            print(f"  MISMATCH {k}: recomputed acc {a:.4f} / auc {u:.4f}  vs  metrics.json acc {ma:.4f} / auc {mu:.4f}")
        raise SystemExit("\nThe saved models do not reproduce results/metrics.json (they come from a different training run).\n"
                         "Run `python scripts/train.py` once more, then rerun this script.")
    if bad:
        print("  WARNING: models differ from metrics.json (--allow-mismatch): figures built from the saved models, tables from metrics.json")
    return m, info, probs, y, rec, models


def chosen_thr(m, k):
    return float(m["models"][k]["binary"]["at_chosen"]["threshold"])


def fig_compare(m):
    names = [PRETTY[k] for k in ORDER]
    meas = [("Seizure ROC-AUC", lambda v: v["binary"]["roc_auc"], "o", BLUE), ("Sensitivity", lambda v: v["binary"]["at_chosen"]["sensitivity"], "^", RED),
            ("Specificity", lambda v: v["binary"]["at_chosen"]["specificity"], "s", TEAL), ("5-state accuracy", lambda v: v["five_class"]["accuracy"], "D", AMBER)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for i, k in enumerate(ORDER):
        vals = [f(m["models"][k]) for _, f, _, _ in meas]
        ax.plot([min(vals), max(vals)], [i, i], color=LIGHT, lw=1.5, zorder=1)
    for label, f, mk, c in meas:
        ax.scatter([f(m["models"][k]) for k in ORDER], range(5), marker=mk, s=34, color=c, label=label, zorder=3, edgecolor=INK, linewidth=0.4)
    ax.set_yticks(range(5), names), ax.invert_yaxis(), ax.set_xlim(0.66, 1.005)
    ax.set_xlabel("score on the held-out test recordings (axis starts at 0.66)"), ax.grid(axis="x")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.16), fontsize=7.6, columnspacing=1.2)
    save(fig, "fig_compare")


def fig_cnn_training():
    try:
        import torch

        h = torch.load(ROOT / "models" / "cnn.pt", map_location="cpu", weights_only=False)
        hist, cfg = h["hist"], h.get("cfg", {})
    except Exception as e:  # noqa: BLE001
        print("  skipped CNN training curve:", e)
        return {}, 0
    ep = np.arange(1, len(hist["val_f1"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    ax[0].plot(ep, hist["train_loss"], color=BLUE, label="training (augmented)"), ax[0].plot(ep, hist["val_loss"], color=RED, label="validation")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("cross-entropy loss"), ax[0].legend()
    ax[1].plot(ep, hist["val_f1"], color=TEAL)
    b = int(np.argmax(hist["val_f1"]))
    ax[1].scatter([ep[b]], [hist["val_f1"][b]], color=INK, zorder=3, s=18)
    ax[1].annotate(f"best epoch {ep[b]}", (ep[b], hist["val_f1"][b]), xytext=(-14, -44), textcoords="offset points", ha="center", fontsize=7.5, arrowprops={"arrowstyle": "-", "lw": 0.6})
    ax[1].set_xlabel("epoch"), ax[1].set_ylabel("validation macro-F1")
    save(fig, "fig_cnn_training")
    return cfg, b + 1


def fig_roc_pr(probs, y, m):
    yb = (y == SEIZURE).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for k in ORDER:
        s = probs[k][:, SEIZURE]
        fpr, tpr, _ = roc_curve(yb, s)
        pr, rc, _ = precision_recall_curve(yb, s)
        ax[0].plot(fpr, tpr, color=MODEL_COL[k], lw=1.3, label=f"{PRETTY[k]} ({m['models'][k]['binary']['roc_auc']:.3f})")
        ax[1].plot(rc, pr, color=MODEL_COL[k], lw=1.3, label=PRETTY[k])
        c = m["models"][k]["binary"]["at_chosen"]
        ax[0].scatter([1 - c["specificity"]], [c["sensitivity"]], color=MODEL_COL[k], s=16, zorder=4, edgecolor=INK, linewidth=0.4)
    ax[0].plot([0, 1], [0, 1], color=GREY, lw=0.7, ls="--")
    ax[0].set_xlabel("false positive rate"), ax[0].set_ylabel("true positive rate (sensitivity)"), ax[0].legend(loc="lower right", fontsize=7, title="ROC-AUC", title_fontsize=7)
    ax[0].set_title("(a) ROC (dots: chosen operating points)")
    ax[1].set_xlabel("recall"), ax[1].set_ylabel("precision"), ax[1].set_ylim(0.45, 1.02), ax[1].set_title("(b) precision–recall")
    save(fig, "fig_roc_pr")


def fig_threshold(probs, y, m, best):
    yb = (y == SEIZURE).astype(int)
    s = probs[best][:, SEIZURE]
    th = np.logspace(-3, np.log10(0.999), 300)
    sens = np.array([(s[yb == 1] >= t).mean() for t in th])
    spec = np.array([(s[yb == 0] < t).mean() for t in th])
    prec = np.array([yb[s >= t].mean() if (s >= t).any() else np.nan for t in th])
    thr = chosen_thr(m, best)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(th, sens, color=RED, label="sensitivity"), ax.plot(th, spec, color=TEAL, label="specificity"), ax.plot(th, prec, color=AMBER, label="precision")
    ax.axvline(thr, color=INK, lw=0.9, ls="--"), ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.text(thr * 0.94, 0.07, f"chosen on validation: {thr:.3f}", fontsize=7.4, ha="right"), ax.text(0.53, 0.07, "0.5", fontsize=7.4, color=GREY)
    ax.set_xscale("log"), ax.set_xlim(1e-3, 1), ax.set_ylim(0, 1.03), ax.set_xlabel("alarm threshold on P(seizure) (log scale)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=7.8), ax.grid(axis="y")
    save(fig, "fig_threshold")


def heat(ax, cm, names, fs=7.5, normalise=True):
    cm = np.asarray(cm, float)
    frac = cm / cm.sum(1, keepdims=True)
    ax.imshow(frac if normalise else cm, cmap=SEQ, vmin=0, vmax=1, aspect="equal")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=fs, color="white" if frac[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=fs), ax.set_yticks(range(len(names)), names, fontsize=fs)
    ax.set_xlabel("predicted"), ax.set_ylabel("true"), ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_confusions(m, best):
    cm = m["models"][best]["five_class"]["confusion"]
    fig, ax = plt.subplots(figsize=(3.9, 3.5))
    heat(ax, cm, SHORT_NAMES, 7.8)
    save(fig, "fig_confusion5")
    bc = m["models"][best]["binary"]["at_chosen"]
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    heat(ax, [[bc["tn"], bc["fp"]], [bc["fn"], bc["tp"]]], ["no seizure", "seizure"], 8.5)
    save(fig, "fig_confusion_bin")
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 4.4))
    for ax, k in zip(axs.ravel(), ORDER, strict=False):
        heat(ax, m["models"][k]["five_class"]["confusion"], [n.split()[0] for n in SHORT_NAMES], 6.3)
        ax.set_title(PRETTY[k], fontsize=8.5)
        ax.set_xlabel(""), ax.set_ylabel("")
    axs.ravel()[-1].axis("off")
    save(fig, "fig_confusion_all")
    # per-state recall for every model
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    w = 0.16
    for i, k in enumerate(ORDER):
        c = np.array(m["models"][k]["five_class"]["confusion"], float)
        ax.bar(np.arange(5) + (i - 2) * w, np.diag(c) / c.sum(1), w, color=MODEL_COL[k], label=PRETTY[k], edgecolor=INK, linewidth=0.4)
    ax.set_xticks(range(5), SHORT_NAMES), ax.set_ylabel("recall"), ax.set_ylim(0, 1.18), ax.legend(ncol=5, fontsize=7, loc="upper center", columnspacing=1.0, handlelength=1.2)
    ax.grid(axis="y")
    save(fig, "fig_recall_state")


def fig_calibration(probs, y, best):
    yb = (y == SEIZURE).astype(int)
    s = probs[best][:, SEIZURE]
    edges = np.linspace(0, 1, 11)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mk = (s > lo) & (s <= hi)
        if mk.sum() >= 5:
            xs.append(s[mk].mean()), ys.append(yb[mk].mean()), ns.append(int(mk.sum()))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.1, 1]})
    ax[0].plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax[0].plot(xs, ys, color=BLUE, marker="o", ms=4, lw=1.2)
    ax[0].set_xlabel("predicted P(seizure)"), ax[0].set_ylabel("observed frequency of seizure"), ax[0].set_title("(a) reliability diagram")
    ax[1].hist(s, bins=np.logspace(-4, 0, 30), color=BLUE, alpha=0.75, edgecolor=INK, linewidth=0.3)
    ax[1].set_xscale("log"), ax[1].set_yscale("log"), ax[1].set_xlabel("predicted P(seizure)"), ax[1].set_ylabel("segments"), ax[1].set_title("(b) distribution")
    save(fig, "fig_calibration")


def fig_selective(probs, y):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    taus = np.linspace(0, 0.99, 200)
    for k in ORDER:
        conf, ok = probs[k].max(1), probs[k].argmax(1) == y
        pts = [((conf >= t).mean(), ok[conf >= t].mean()) for t in taus if (conf >= t).sum() >= 30]
        c, a = zip(*pts, strict=True)
        ax.plot(c, a, color=MODEL_COL[k], lw=1.3, label=PRETTY[k])
    ax.set_xlabel("share of segments answered (coverage)"), ax.set_ylabel("accuracy on answered segments")
    ax.invert_xaxis(), ax.grid(), ax.legend(ncol=1, fontsize=7.4, loc="lower right")
    save(fig, "fig_selective")


def fig_features(m):
    items = m["top_features"][:10][::-1]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.barh([tex(n) for n, _ in items], [v for _, v in items], color=BLUE, height=0.62)
    ax.set_xlabel("drop in validation macro-F1 when the feature is shuffled"), ax.grid(axis="x")
    save(fig, "fig_features")


def fig_occlusion(ds, probs, y, rec, best, models):
    from eeg.data import split_by_recording as sbr

    te = sbr(ds, SEED)["test"]
    fn = models[best].predict_proba if models else None
    if fn is None:
        print("  skipped occlusion (needs saved models)")
        return
    seiz_rows = te[y == SEIZURE]
    top_seiz = seiz_rows[int(np.argmax(probs[best][y == SEIZURE][:, SEIZURE]))]
    eo_rows = te[y == 4]
    mid = eo_rows[int(np.argsort(probs[best][y == 4].max(1))[len(eo_rows) // 2])]
    t = np.arange(N_SAMPLES) / FS
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 3.5), sharex=True)
    for ax, row, tgt, name in zip(axs, (top_seiz, mid), (SEIZURE, None), ("Seizure segment, explained for the class “Seizure”", "Eyes-open segment, explained for the predicted class"), strict=True):
        x = ds.X[row]
        p = fn(x[None])[0]
        tg = int(p.argmax()) if tgt is None else tgt
        imp, base = occlusion_importance(fn, x, target=tg)
        mx = np.abs(imp).max() or 1
        ax.pcolormesh(np.r_[t, t[-1] + 1 / FS], [x.min() * 1.1, x.max() * 1.1], (imp / mx)[None, :], cmap="RdBu_r", vmin=-1, vmax=1, alpha=0.35, shading="flat", rasterized=True)
        ax.plot(t, x, color=INK, lw=0.9)
        ax.set_title(f"{name}  (P = {base:.2f})", fontsize=8.6), ax.set_ylabel("µV")
    axs[-1].set_xlabel("time (s)")
    save(fig, "fig_occlusion")


# --------------------------------------------------------------- D. replay evaluation
def replay_eval(ds, info, models, m, best, consec=2):
    if not models:
        print("  skipped replay evaluation (needs saved models)")
        return None
    te = info["test_recordings"]
    cls_of = {r: int(ds.y[np.where(ds.rec == r)[0][0]]) for r in te}
    healthy = [r for r in te if cls_of[r] in (3, 4)]
    seiz = [r for r in te if cls_of[r] == SEIZURE]
    n = min(len(healthy), len(seiz))
    out, example = {}, None
    for k in ORDER:
        thr = float(np.clip(chosen_thr(m, k), 0.02, 0.99))
        rows = []
        for seed in range(n):
            a, b = recording_signal(ds, healthy[seed % len(healthy)]), recording_signal(ds, seiz[seed % len(seiz)])
            cut = 12 * 178
            sig = np.concatenate([a[:cut], b[: 14 * 178]])
            starts, pr = sliding_probs(models[k].predict_proba, sig)
            p = pr[:, SEIZURE]
            al = alarm_times(p, thr, consec)
            t_al = None if al is None else (starts[al] + N_SAMPLES) / FS
            rows.append({"false_alarm": t_al is not None and t_al <= cut / FS, "t_alarm": t_al, "delay": None if t_al is None else t_al - cut / FS})
            if k == best and seed == 0:
                example = (sig, starts, p, thr, al, cut)
        out[k] = rows
    return out, example, n


def fig_replay(example, consec=2):
    sig, starts, p, thr, al, cut = example
    t = np.arange(len(sig)) / FS
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 3.3), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    axs[0].plot(t, sig, color=INK, lw=0.5)
    axs[0].axvline(cut / FS, color=GREY, ls="--", lw=0.9), axs[0].text(cut / FS - 0.15, axs[0].get_ylim()[1] * 0.85, "true onset (stitch point)", ha="right", fontsize=7.6, color=GREY)
    axs[0].set_ylabel("EEG (µV)")
    mid = (starts + N_SAMPLES / 2) / FS
    axs[1].plot(mid, p, color=RED, lw=1.2, marker="o", ms=2.2), axs[1].axhline(thr, color=BLUE, ls="--", lw=0.9)
    axs[1].text(0.3, thr * 1.25 + 0.02, f"threshold {thr:.3f}", fontsize=7.6, color=BLUE)
    axs[1].fill_between(mid, 0, 1, where=p >= thr, color=RED, alpha=0.08, step="mid", lw=0)
    axs[1].set_ylabel("P(seizure)"), axs[1].set_xlabel("time (s)"), axs[1].set_ylim(0, 1.05)
    if al is not None:
        ta = (starts[al] + N_SAMPLES) / FS
        for ax in axs:
            ax.axvline(ta, color=RED, lw=1.1)
        axs[1].text(ta + 0.15, 0.55, f"alarm after {consec} consecutive\nwindows above threshold", fontsize=7.6, color=RED)
    save(fig, "fig_replay_example")


def fig_replay_delays(rep, m):
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for i, k in enumerate(ORDER):
        d = [r["delay"] for r in rep[k] if r["delay"] is not None and not r["false_alarm"]]
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), color=MODEL_COL[k], s=14, alpha=0.8, edgecolor=INK, linewidth=0.3)
        if d:
            ax.plot([np.median(d)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4)
    ax.set_yticks(range(5), [PRETTY[k] for k in ORDER]), ax.invert_yaxis(), ax.set_xlabel("detection delay after the true onset (s); bar = median"), ax.grid(axis="x")
    save(fig, "fig_replay_delays")


# ---------------------------------------------------------------- E. bootstrap + tables
def bootstrap(probs, y, rec, m, B=1000):
    rng = np.random.default_rng(SEED)
    recs = np.unique(rec)
    rows_of = {r: np.where(rec == r)[0] for r in recs}
    yb = (y == SEIZURE).astype(int)
    res = {k: {"acc": [], "f1": [], "auc": [], "sens": [], "spec": []} for k in ORDER}
    for _ in range(B):
        idx = np.concatenate([rows_of[r] for r in rng.choice(recs, len(recs))])
        for k in ORDER:
            p = probs[k][idx]
            thr = chosen_thr(m, k)
            s, yy = p[:, SEIZURE], yb[idx]
            res[k]["acc"].append((p.argmax(1) == y[idx]).mean())
            res[k]["f1"].append(f1_score(y[idx], p.argmax(1), average="macro"))
            res[k]["auc"].append(roc_auc_score(yy, s))
            res[k]["sens"].append((s[yy == 1] >= thr).mean())
            res[k]["spec"].append((s[yy == 0] < thr).mean())
    return {k: {q: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for q, v in d.items()} for k, d in res.items()}


def write_tables(m, best, ci, rep, nrep):
    GEN.mkdir(parents=True, exist_ok=True)

    def w(name, text):
        (GEN / name).write_text(text)

    def row_name(k):
        return (r"\textbf{" + PRETTY[k] + "}") if k == best else PRETTY[k]

    L = [r"\begin{tabular}{lcccccc}", r"\toprule", r"Model & ROC-AUC & Sens. & Spec. & Prec. & Acc.\textsubscript{5} & F1\textsubscript{5} \\", r"\midrule"]
    for k in ORDER:
        v = m["models"][k]
        c = v["binary"]["at_chosen"]
        L.append(f"{row_name(k)} & {v['binary']['roc_auc']:.3f} & {c['sensitivity']:.3f} & {c['specificity']:.3f} & {c['precision']:.3f} & {v['five_class']['accuracy']:.3f} & {v['five_class']['macro_f1']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_models.tex", "\n".join(L))

    L = [r"\begin{tabular}{lcc}", r"\toprule", r"Model & CV macro-F1 (5 folds, train) & Validation macro-F1 \\", r"\midrule"]
    for k in ORDER:
        cv = m["cv"].get(k)
        L.append(f"{PRETTY[k]} & {f'{cv['mean']:.3f} $\\pm$ {cv['std']:.3f}' if cv else '--'} & {m['models'][k]['five_class']['val_macro_f1']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_cv.tex", "\n".join(L))

    sp, sr = m["split_segments"], m["split_recordings"]
    w("tab_split.tex", "\n".join([r"\begin{tabular}{lrr}", r"\toprule", r"Part & Recordings & Segments \\", r"\midrule",
                                   *[f"{n} & {sr[k]} & {sp[k]:,} \\\\" for n, k in (("Training", "train"), ("Validation", "val"), ("Test", "test"))],
                                   r"\midrule", f"Total & {sum(sr.values())} & {sum(sp.values()):,} \\\\", r"\bottomrule", r"\end{tabular}"]))

    L = [r"\begin{tabular}{lcccccccc}", r"\toprule", r" & \multicolumn{2}{c}{threshold 0.5} & \multicolumn{6}{c}{threshold chosen on validation} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-9}", r"Model & Sens. & Spec. & $\tau$ & Sens. & Spec. & TP / FN & FP / TN & F1 \\", r"\midrule"]
    for k in ORDER:
        b0, b1 = m["models"][k]["binary"]["at_0.5"], m["models"][k]["binary"]["at_chosen"]
        L.append(f"{row_name(k)} & {b0['sensitivity']:.3f} & {b0['specificity']:.3f} & {b1['threshold']:.3f} & {b1['sensitivity']:.3f} & {b1['specificity']:.3f} & {b1['tp']} / {b1['fn']} & {b1['fp']} / {b1['tn']} & {b1['f1']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_ops.tex", "\n".join(L))

    def fmt(c):
        return f"{c[0]:.3f}--{c[1]:.3f}"

    L = [r"\begin{tabular}{lccccc}", r"\toprule", r"Model & ROC-AUC & Sens. & Spec. & Acc.\textsubscript{5} & F1\textsubscript{5} \\", r"\midrule"]
    for k in ORDER:
        v, b = m["models"][k], ci[k]
        c = v["binary"]["at_chosen"]
        L.append(f"{row_name(k)} & {v['binary']['roc_auc']:.3f} ({fmt(b['auc'])}) & {c['sensitivity']:.3f} ({fmt(b['sens'])}) & {c['specificity']:.3f} ({fmt(b['spec'])}) & {v['five_class']['accuracy']:.3f} ({fmt(b['acc'])}) & {v['five_class']['macro_f1']:.3f} ({fmt(b['f1'])}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_ci.tex", "\n".join(L))

    cm = np.array(m["models"][best]["five_class"]["confusion"], float)
    prec, rec = np.diag(cm) / np.maximum(cm.sum(0), 1), np.diag(cm) / cm.sum(1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    L = [r"\begin{tabular}{lrccc}", r"\toprule", r"Brain state & Support & Precision & Recall & F1 \\", r"\midrule"]
    for i, nme in enumerate(SHORT_NAMES):
        L.append(f"{nme} & {int(cm[i].sum())} & {prec[i]:.3f} & {rec[i]:.3f} & {f1[i]:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    w("tab_perclass.tex", "\n".join(L))

    if rep:
        L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Model & Alarms before onset & Seizures detected & Median delay (s) & Max delay (s) \\", r"\midrule"]
        for k in ORDER:
            r = rep[k]
            fa = sum(x["false_alarm"] for x in r)
            d = [x["delay"] for x in r if x["delay"] is not None and not x["false_alarm"]]
            L.append(f"{row_name(k)} & {fa} / {nrep} & {len(d)} / {nrep} & {np.median(d):.1f} & {max(d):.1f} \\\\" if d else f"{row_name(k)} & {fa} / {nrep} & 0 / {nrep} & -- & -- \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        w("tab_replay.tex", "\n".join(L))

    pk = ["numpy", "scipy", "pandas", "scikit-learn", "torch", "matplotlib", "streamlit", "altair", "pillow"]
    vers = []
    for p in pk:
        try:
            vers.append((p, metadata.version(p)))
        except metadata.PackageNotFoundError:
            vers.append((p, "n/a"))
    L = [r"\begin{tabular}{ll}", r"\toprule", r"Component & Version \\", r"\midrule", f"Python & {platform.python_version()} \\\\", f"Operating system & {tex(platform.platform(terse=True))} \\\\"]
    L += [f"{tex(p)} & {v} \\\\" for p, v in vers] + [r"\bottomrule", r"\end{tabular}"]
    w("tab_env.tex", "\n".join(L))


def write_numbers(m, best, ci, rep, nrep, n_params, best_epoch, cfg):
    mb = m["models"][best]
    bc = mb["binary"]["at_chosen"]
    cm = np.array(mb["five_class"]["confusion"], float)
    sel = m["selective"]
    lk = m["leakage"]
    macros = {}

    def add(name, val):
        macros[name] = str(val)

    def model_macros(prefix, k):
        v = m["models"][k]
        c = v["binary"]["at_chosen"]
        add(f"{prefix}Name", PRETTY[k]), add(f"{prefix}Auc", f"{v['binary']['roc_auc']:.3f}"), add(f"{prefix}Sens", f"{c['sensitivity']:.3f}")
        add(f"{prefix}Spec", f"{c['specificity']:.3f}"), add(f"{prefix}Prec", f"{c['precision']:.3f}"), add(f"{prefix}Acc", f"{v['five_class']['accuracy']:.3f}")
        add(f"{prefix}Fone", f"{v['five_class']['macro_f1']:.3f}"), add(f"{prefix}Thr", f"{c['threshold']:.3f}"), add(f"{prefix}Ece", f"{v['binary']['ece']:.3f}")
        add(f"{prefix}TP", c["tp"]), add(f"{prefix}FN", c["fn"]), add(f"{prefix}FP", c["fp"]), add(f"{prefix}TN", c["tn"])
        add(f"{prefix}AccPct", f"{100 * v['five_class']['accuracy']:.1f}")

    model_macros("Best", best)
    for pre, k in (("Lr", "logreg"), ("Rf", "random_forest"), ("Gb", "grad_boosting"), ("Cnn", "cnn"), ("Ens", "ensemble")):
        model_macros(pre, k)
    add("BestAccCI", f"{ci[best]['acc'][0]:.3f}--{ci[best]['acc'][1]:.3f}"), add("BestSensCI", f"{ci[best]['sens'][0]:.3f}--{ci[best]['sens'][1]:.3f}")
    add("BestSpecCI", f"{ci[best]['spec'][0]:.3f}--{ci[best]['spec'][1]:.3f}"), add("BestAucCI", f"{ci[best]['auc'][0]:.3f}--{ci[best]['auc'][1]:.3f}")
    add("NSeg", f"{m['n_segments']:,}".replace(",", r"\,")), add("NRec", m["n_recordings"])
    for k, nm in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        add(f"N{nm}Rec", m["split_recordings"][k]), add(f"N{nm}Seg", f"{m['split_segments'][k]:,}".replace(",", r"\,"))
    add("LeakRand", f"{100 * lk['random_row_split_acc']:.1f}"), add("LeakGroup", f"{100 * lk['by_recording_split_acc']:.1f}")
    add("LeakGap", f"{100 * (lk['random_row_split_acc'] - lk['by_recording_split_acc']):.1f}")
    for k, nm in (("logreg", "Lr"), ("random_forest", "Rf"), ("grad_boosting", "Gb")):
        add(f"Cv{nm}", f"{m['cv'][k]['mean']:.3f} $\\pm$ {m['cv'][k]['std']:.3f}")
    add("SelCovNine", f"{100 * sel['conf>=0.90']['coverage']:.0f}"), add("SelAccNine", f"{100 * sel['conf>=0.90']['accuracy']:.1f}")
    add("SelAccAll", f"{100 * sel['conf>=0.00']['accuracy']:.1f}"), add("SelCovSeven", f"{100 * sel['conf>=0.70']['coverage']:.0f}"), add("SelAccSeven", f"{100 * sel['conf>=0.70']['accuracy']:.1f}")
    add("BestFPrate", f"{100 * bc['fp'] / (bc['fp'] + bc['tn']):.1f}"), add("BestMissRate", f"{100 * bc['fn'] / (bc['fn'] + bc['tp']):.1f}")
    rec = np.diag(cm) / cm.sum(1)
    order = np.argsort(rec)
    add("WorstState", SHORT_NAMES[order[0]]), add("WorstRecall", f"{100 * rec[order[0]]:.0f}"), add("SecondWorstState", SHORT_NAMES[order[1]]), add("SecondWorstRecall", f"{100 * rec[order[1]]:.0f}")
    add("SeizRecall", f"{100 * rec[0]:.1f}")
    pairs = sorted(((cm[i, j] + cm[j, i], i, j) for i in range(5) for j in range(i + 1, 5)), reverse=True)[:2]
    add("BestPos", bc["tp"] + bc["fn"]), add("BestNeg", bc["fp"] + bc["tn"])
    top2 = [frozenset((i, j)) for _, i, j in pairs]
    if set(top2) == {frozenset((1, 2)), frozenset((3, 4))}:
        add("PairsExplain", "The first pair consists of the two seizure-free intracranial classes and the second of the eyes-open and eyes-closed scalp recordings: in each pair the two classes were recorded in the same way")
    else:
        add("PairsExplain", "These are the pairs of states whose waveforms and spectra overlap most (Figure~\\ref{fig:bandpower})")
    names_top3 = [n for n, _ in m["top_features"][:3]]
    add("GammaCaution", "The appearance of a high-frequency band among the leading features deserves caution: it may reflect genuine differences, but the 50~Hz peak noted in Chapter~\\ref{ch:data} lies in the same band." if "rel_gamma" in names_top3 else "")
    fpr = bc["fp"] / (bc["fp"] + bc["tn"])
    for nm, prev in (("PpvOnePct", 0.01), ("PpvTenthPct", 0.001)):
        add(nm, f"{100 * bc['sensitivity'] * prev / (bc['sensitivity'] * prev + fpr * (1 - prev)):.1f}")
    others = [k for k in ORDER if k != "ensemble"]
    best_single = max(others, key=lambda k: m["models"][k]["five_class"]["macro_f1"])
    gain = 100 * (m["models"]["ensemble"]["five_class"]["macro_f1"] - m["models"][best_single]["five_class"]["macro_f1"])
    if gain > 0.05:
        add("EnsVsSingle", f"The ensemble improves the five-state macro-F1 by {gain:.1f} percentage points over its best member, the {PRETTY[best_single]}")
    elif gain < -0.05:
        add("EnsVsSingle", f"The ensemble is {-gain:.1f} percentage points below its best member, the {PRETTY[best_single]}, in five-state macro-F1, so averaging did not help here")
    else:
        add("EnsVsSingle", f"The ensemble and its best member, the {PRETTY[best_single]}, have the same five-state macro-F1")
    # the two most confused pairs (off-diagonal, symmetric)
    add("PairOne", f"{SHORT_NAMES[pairs[0][1]]} and {SHORT_NAMES[pairs[0][2]]}"), add("PairOneN", int(pairs[0][0]))
    add("PairTwo", f"{SHORT_NAMES[pairs[1][1]]} and {SHORT_NAMES[pairs[1][2]]}"), add("PairTwoN", int(pairs[1][0]))
    for i, (nme, imp) in enumerate(m["top_features"][:3]):
        add(f"TopFeat{'ABC'[i]}", tex(nme)), add(f"TopFeat{'ABC'[i]}Imp", f"{imp:.3f}")
    add("CnnParams", f"{n_params:,}".replace(",", r"\,") if n_params else "n/a"), add("CnnBestEpoch", best_epoch or "n/a")
    add("CnnWidth", cfg.get("width", 32)), add("CnnDrop", f"{cfg.get('p_drop', 0.2):g}")
    # data-dependent sentences
    test_rank = sorted(ORDER, key=lambda k: -m["models"][k]["five_class"]["macro_f1"])
    if test_rank[0] == best:
        add("BestRankSentence", f"The {PRETTY[best]} was also the strongest model on the test set by macro-F1")
    else:
        add("BestRankSentence", f"On the test set the {PRETTY[test_rank[0]]} had the highest macro-F1 ({m['models'][test_rank[0]]['five_class']['macro_f1']:.3f}), slightly above the {PRETTY[best]} that was selected on validation data; differences of this size are within the sampling uncertainty reported in Table~\\ref{{tab:ci}}")
    dcnn = 100 * (m["models"]["cnn"]["five_class"]["accuracy"] - m["models"]["random_forest"]["five_class"]["accuracy"])
    if abs(dcnn) < 1.0:
        add("CnnVsRf", f"The 1D CNN and the Random Forest differ by only {abs(dcnn):.1f} percentage points in five-state accuracy, so on this dataset the network does not clearly beat hand-crafted features")
    elif dcnn > 0:
        add("CnnVsRf", f"The 1D CNN is {dcnn:.1f} percentage points more accurate than the Random Forest in five-state accuracy")
    else:
        add("CnnVsRf", f"The Random Forest is {-dcnn:.1f} percentage points more accurate than the 1D CNN in five-state accuracy")
    if rep:
        r = rep[best]
        d = [x["delay"] for x in r if x["delay"] is not None and not x["false_alarm"]]
        add("ReplayN", nrep), add("ReplayFA", sum(x["false_alarm"] for x in r)), add("ReplayDet", len(d))
        add("ReplayMedian", f"{np.median(d):.1f}" if d else "n/a"), add("ReplayMax", f"{max(d):.1f}" if d else "n/a")
    else:
        for n in ("ReplayN", "ReplayFA", "ReplayDet", "ReplayMedian", "ReplayMax"):
            add(n, "n/a")
    try:
        gh = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        gh = "n/a"
    add("GitHash", gh), add("PyVersion", platform.python_version())
    out = ["% Generated by scripts/make_report.py: do not edit by hand."]
    out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (GEN / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"  numbers.tex with {len(macros)} macros")


def extract_code():
    CODE.mkdir(parents=True, exist_ok=True)
    targets = [("src/eeg/data.py", "split_by_recording", "code_split.py"), ("src/eeg/features.py", "extract_features", "code_features.py"),
               ("src/eeg/cnn.py", "EEGNet1D", "code_cnn.py"), ("src/eeg/explain.py", "alarm_times", "code_alarm.py"),
               ("scripts/train.py", "pick_threshold", "code_threshold.py")]  # fmt: skip
    for path, name, out in targets:
        src = (ROOT / path).read_text()
        tree = ast.parse(src)
        node = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        text = f"# {path}\n" + "\n".join(src.splitlines()[node.lineno - 1 : node.end_lineno]) + "\n"
        (CODE / out).write_text(text.encode("ascii", "replace").decode())
    print("  code excerpts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-mismatch", action="store_true", help="testing only: build even if the saved models differ from metrics.json")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True), GEN.mkdir(parents=True, exist_ok=True)
    print("loading data and predictions")
    ds = load_dataset()
    m, info, probs, y, rec, models = load_predictions(ds, args.allow_mismatch)
    best = m["best_model"]
    print("diagrams")
    fig_pipeline(m), fig_split(), fig_system(), fig_leakage(m)
    cfg, best_epoch = fig_cnn_training()
    fig_cnn(cfg or {"width": 32, "p_drop": 0.2})
    n_params = 0
    try:
        from eeg.cnn import EEGNet1D

        n_params = sum(p.numel() for p in EEGNet1D(**({"width": cfg.get("width", 32), "p_drop": cfg.get("p_drop", 0.2)})).parameters())
    except Exception:  # noqa: BLE001
        pass
    print("data figures")
    fig_eda(ds)
    if info:
        fig_spectrograms(ds, info)
    print("result figures")
    fig_compare(m), fig_roc_pr(probs, y, m), fig_threshold(probs, y, m, best), fig_confusions(m, best)
    fig_calibration(probs, y, best), fig_selective(probs, y), fig_features(m), fig_occlusion(ds, probs, y, rec, best, models)
    print("replay evaluation")
    rep_all = replay_eval(ds, info, models, m, best) if info else None
    rep, nrep = (None, 0)
    if rep_all:
        rep, example, nrep = rep_all
        fig_replay(example), fig_replay_delays(rep, m)
    print(f"bootstrap ({args.bootstrap} resamples of the test recordings)")
    ci = bootstrap(probs, y, rec, m, args.bootstrap)
    print("tables, macros, code")
    write_tables(m, best, ci, rep, nrep)
    write_numbers(m, best, ci, rep, nrep, n_params, best_epoch, cfg or {})
    extract_code()
    demo = ROOT / "figures" / "12_demo_screenshot.png"
    ui = FIG / "ui"
    ui.mkdir(exist_ok=True)
    if demo.exists() and not (ui / "ui-live.png").exists():
        (ui / "ui-live.png").write_bytes(demo.read_bytes())
    print("\nDone. Next: put your 5 screenshots in report/figures/ui/ (see report/README.md), then compile report/main.tex.")


if __name__ == "__main__":
    main()
