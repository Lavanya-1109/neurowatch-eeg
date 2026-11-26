"""NeuroWatch: EEG seizure detection demo.   Run:  streamlit run app/app.py"""

import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from eeg.data import CLASS_NAMES, FS, SEIZURE, SHORT_NAMES, load_dataset, recording_signal  # noqa: E402
from eeg.explain import alarm_times, occlusion_importance, sliding_probs  # noqa: E402
from eeg.models import PRETTY, load_models  # noqa: E402

st.set_page_config(page_title="NeuroWatch · EEG seizure detection", page_icon="🧠", layout="wide")
CLS_COL = ["#ff4b4b", "#ff9f43", "#a29bfe", "#2ecc71", "#4da3ff"]
BG, FG = "#0e1117", "#e6e6e6"

st.markdown(
    """<style>
.block-container{padding-top:1.4rem}
.alarm{padding:14px 18px;border-radius:12px;font-size:1.15rem;font-weight:600}
.alarm.on{background:#5c1a1a;border:1px solid #ff4b4b;color:#ffd6d6}
.alarm.off{background:#12351f;border:1px solid #2ecc71;color:#d6ffe4}
.alarm.idle{background:#1b2232;border:1px solid #3b4660;color:#c9d3ea}
.small{opacity:.7;font-size:.85rem}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models and data…")
def load_everything():
    models = load_models(ROOT / "models")
    ds = load_dataset()
    split = json.loads((ROOT / "models" / "split.json").read_text())
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    return models, ds, split, metrics


try:
    models, ds, split, metrics = load_everything()
except Exception as e:  # noqa: BLE001
    st.error("Models or data not found. Run `python scripts/train.py` first.")
    st.code(str(e))
    st.stop()

test_recs = split["test_recordings"]  # recordings the models NEVER saw during training
rec_class = {r: int(ds.y[np.where(ds.rec == r)[0][0]]) for r in test_recs}

# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧠 NeuroWatch")
    st.caption("EEG seizure detection · ML lab project")
    default = "ensemble" if "ensemble" in models else metrics["best_model"]
    names = list(models)
    model_key = st.selectbox("Model", names, index=names.index(default), format_func=lambda k: PRETTY[k])
    chosen = metrics["models"].get(model_key, {}).get("binary", {}).get("at_chosen", {})
    thr = st.slider("Alarm threshold  P(seizure) ≥", 0.05, 0.99, float(np.clip(chosen.get("threshold", 0.5), 0.05, 0.99)),
                    0.01, help="Lower = catches more seizures but more false alarms.")  # fmt: skip
    consecutive = st.slider("Consecutive windows needed", 1, 4, 2,
                            help="Requiring the signal to stay suspicious for a few windows cuts false alarms.")  # fmt: skip
    speed = st.select_slider("Playback speed", ["slow", "normal", "fast"], "normal")
    st.divider()
    st.caption("All demo recordings come from the **held-out test set**: recordings the model never saw in training.")
    st.warning("Research demo on a public dataset. **Not a medical device.**")

model = models[model_key]
predict = model.predict_proba


def style(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color("#3b4660")
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)


def trace_figure(signal, starts, p_seiz, upto=None, onset=None, alarm_idx=None):
    """EEG trace on top; seizure-probability strip below. `upto` = samples revealed so far."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    fig.patch.set_facecolor(BG)
    t = np.arange(len(signal)) / FS
    lim = np.percentile(np.abs(signal), 99.5) * 1.1
    n = len(signal) if upto is None else upto
    a1.plot(t[:n], signal[:n], color="#9ad1ff", lw=0.8)
    # shade windows (their centre second) by seizure probability
    for s, p in zip(starts, p_seiz, strict=True):
        if upto is None or s + 178 <= n:
            a1.axvspan(s / FS, (s + 178) / FS, color="#ff4b4b", alpha=0.35 * float(p), lw=0)
    a1.set_ylim(-lim, lim)
    a1.set_ylabel("EEG (µV)")
    if onset is not None:
        a1.axvline(onset / FS, color="#ffd166", ls="--", lw=1.2)
        a1.text(onset / FS + 0.1, lim * 0.85, "true seizure onset (stitch point)", color="#ffd166", fontsize=9)
    if alarm_idx is not None and (upto is None or starts[alarm_idx] + 178 <= n):
        x = (starts[alarm_idx] + 178) / FS
        a1.axvline(x, color="#ff4b4b", lw=2)
        a1.text(x + 0.1, -lim * 0.9, "🚨 ALARM", color="#ff4b4b", fontsize=11, fontweight="bold")
    mid = (np.array(starts) + 89) / FS
    k = len(mid) if upto is None else int(np.sum(np.array(starts) + 178 <= n))
    a2.fill_between(mid[:k], 0, p_seiz[:k], color="#ff4b4b", alpha=0.6)
    a2.plot(mid[:k], p_seiz[:k], color="#ff7b7b", lw=1.5)
    a2.axhline(thr, color="#ffd166", ls=":", lw=1)
    a2.set_ylim(0, 1.02)
    a2.set_ylabel("P(seizure)")
    a2.set_xlabel("time (s)")
    a1.set_xlim(0, len(signal) / FS)
    for a in (a1, a2):
        style(a)
        a.grid(alpha=0.15)
    plt.tight_layout()
    return fig


def banner(kind, text):
    st.markdown(f'<div class="alarm {kind}">{text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------------- tabs
st.title("🧠 NeuroWatch")
st.caption("A machine-learning EEG monitor: it reads brain signals second by second and raises an alarm when it sees a seizure.")  # fmt: skip
tab_live, tab_seg, tab_up, tab_rep = st.tabs(["🩺 Live monitor", "🔍 Segment explorer", "📁 Upload EEG", "📊 Model report"])

# ---------------------------------------------------------------------------- LIVE MONITOR
with tab_live:
    c1, c2 = st.columns([1.2, 2])
    scenario = c1.radio(
        "Scenario",
        ["Healthy → Seizure (stitched)", "A single recording"],
        help="The stitched scenario joins a healthy recording and a seizure recording so you can watch the alarm trigger at the onset.",
    )
    healthy = [r for r in test_recs if rec_class[r] in (3, 4)]
    seiz = [r for r in test_recs if rec_class[r] == SEIZURE]
    seed = c1.number_input("Pick example #", 0, 99, 0, help="Different held-out recordings")
    if scenario.startswith("Healthy"):
        r1, r2 = healthy[seed % len(healthy)], seiz[seed % len(seiz)]
        a, b = recording_signal(ds, r1), recording_signal(ds, r2)
        cut = 12 * 178  # 12 s of healthy EEG, then the seizure recording
        signal, onset = np.concatenate([a[:cut], b[: 14 * 178]]), cut
        c1.caption(f"Healthy recording ({CLASS_NAMES[rec_class[r1]]}) followed by a seizure recording. Both are real, unseen recordings.")  # fmt: skip
    else:
        pool = c1.selectbox("Recording type", ["Seizure", "Healthy: eyes open", "Healthy: eyes closed", "Interictal: tumour region", "Interictal: healthy region"])  # fmt: skip
        cls = ["Seizure", "Tumour", "Healthy: eyes open", "Healthy: eyes closed", "Interictal"]  # noqa: F841
        want = {"Seizure": 0, "Interictal: tumour region": 1, "Interictal: healthy region": 2,
                "Healthy: eyes closed": 3, "Healthy: eyes open": 4}[pool]  # fmt: skip
        cands = [r for r in test_recs if rec_class[r] == want]
        signal, onset = recording_signal(ds, cands[seed % len(cands)]), None
    starts, probs = sliding_probs(predict, signal)
    p_seiz = probs[:, SEIZURE]
    alarm = alarm_times(p_seiz, thr, consecutive)
    play = c2.button("▶ Play live", type="primary")
    status, plot = c2.empty(), c2.empty()
    if play:
        delay = {"slow": 0.28, "normal": 0.12, "fast": 0.04}[speed]
        for k in range(8, len(starts) + 1):
            upto = starts[k - 1] + 178
            al = alarm if (alarm is not None and alarm < k) else None
            fig = trace_figure(signal, starts, p_seiz, upto, onset, al)
            plot.pyplot(fig)
            plt.close(fig)
            if al is not None:
                banner_html = "on"
                status.markdown(f'<div class="alarm on">🚨 SEIZURE ALARM · P(seizure) = {p_seiz[k - 1]:.2f}</div>', unsafe_allow_html=True)  # fmt: skip
            else:
                status.markdown(f'<div class="alarm off">✅ Monitoring · P(seizure) = {p_seiz[k - 1]:.2f}</div>', unsafe_allow_html=True)  # fmt: skip
            time.sleep(delay)
    else:
        plot.pyplot(trace_figure(signal, starts, p_seiz, None, onset, alarm))
        status.markdown('<div class="alarm idle">Press ▶ Play live to stream the recording</div>', unsafe_allow_html=True)  # fmt: skip
    m1, m2, m3 = c2.columns(3)
    m1.metric("Windows analysed", len(starts))
    m2.metric("Peak P(seizure)", f"{p_seiz.max():.2f}")
    if alarm is None:
        m3.metric("Alarm", "none")
    elif onset is not None:
        lat = (starts[alarm] + 178 - onset) / FS
        m3.metric("Alarm delay after onset", f"{lat:.1f} s")
    else:
        m3.metric("First alarm at", f"{(starts[alarm] + 178) / FS:.1f} s")

# ------------------------------------------------------------------------ SEGMENT EXPLORER
with tab_seg:
    st.write("Pick any 1-second EEG segment from the **unseen test recordings**, see the model's full prediction and **why** (which part of the signal it relied on).")  # fmt: skip
    te_rows = np.where(np.isin(ds.rec, test_recs))[0]
    c1, c2 = st.columns([1, 2])
    want = c1.selectbox("True class", ["Any", *SHORT_NAMES])
    rows = te_rows if want == "Any" else te_rows[ds.y[te_rows] == SHORT_NAMES.index(want)]
    idx = int(rows[c1.slider("Segment #", 0, len(rows) - 1, 0)])
    x = ds.X[idx]
    pr = predict(x[None])[0]
    top = int(pr.argmax())
    c1.metric("True class", SHORT_NAMES[ds.y[idx]])
    c1.metric("Predicted", SHORT_NAMES[top], delta="correct ✅" if top == ds.y[idx] else "wrong ❌", delta_color="off")
    conf = float(pr.max())
    if conf < 0.6:
        c1.warning(f"⚠️ Low confidence ({conf:.0%}). A real system would defer this one to a clinician.")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    fig.patch.set_facecolor(BG)
    ax.barh(SHORT_NAMES[::-1], pr[::-1], color=CLS_COL[::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability")
    style(ax)
    plt.tight_layout()
    c1.pyplot(fig)
    plt.close(fig)
    target = SEIZURE if st.checkbox("Explain the seizure probability (otherwise the predicted class)", True) else top
    imp, base = occlusion_importance(predict, x, target=target)
    fig, ax = plt.subplots(figsize=(8.4, 4))
    fig.patch.set_facecolor(BG)
    t = np.arange(178) / FS
    lim = max(np.abs(x).max() * 1.1, 50)
    m = np.abs(imp).max() or 1
    ax.plot(t, x, color="#9ad1ff", lw=1.2)
    ax.fill_between(t, -lim, lim, where=imp > 0.15 * m, color="#ff4b4b", alpha=0.3, label="supports this class")
    ax.fill_between(t, -lim, lim, where=imp < -0.15 * m, color="#4da3ff", alpha=0.25, label="argues against")
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("EEG (µV)")
    ax.set_title(f"Occlusion explanation for “{SHORT_NAMES[target]}”  (P = {base:.2f})")
    ax.legend(facecolor=BG, labelcolor=FG, loc="upper right")
    style(ax)
    plt.tight_layout()
    c2.pyplot(fig)
    plt.close(fig)
    c2.caption("Occlusion: hide a small window of the signal and measure how much the probability drops. Red regions are where the model looks.")  # fmt: skip

# ---------------------------------------------------------------------------------- UPLOAD
with tab_up:
    st.write("Upload a CSV with EEG numbers (one column or one row, sampled at ~173.6 Hz). Every 178 samples = 1 second is analysed.")  # fmt: skip
    demo = recording_signal(ds, seiz[0])[: 6 * 178]
    st.download_button("⬇️ Download a sample CSV (6 s of a real seizure recording)", "\n".join(f"{v:.0f}" for v in demo), "sample_eeg.csv")  # fmt: skip
    up = st.file_uploader("EEG CSV", type=["csv", "txt"])
    if up:
        try:
            vals = np.array([float(v) for v in io.StringIO(up.getvalue().decode()).read().replace(",", "\n").split() if v.strip()], dtype=np.float32)  # fmt: skip
        except ValueError:
            vals = np.array([])
            st.error("Could not read numbers from that file. Expected plain numbers separated by commas or new lines.")
        if len(vals) >= 178:
            s_, pb = sliding_probs(predict, vals)
            ps = pb[:, SEIZURE]
            al = alarm_times(ps, thr, consecutive)
            banner("on" if al is not None else "off", "🚨 Seizure-like activity detected" if al is not None else "✅ No seizure-like activity")  # fmt: skip
            st.pyplot(trace_figure(vals, s_, ps, None, None, al))
            st.caption("Heads-up: the model was trained on one specific EEG setup (single channel, 173.6 Hz, Bonn dataset). Data from other devices may not transfer.")  # fmt: skip
        elif len(vals):
            st.warning("Need at least 178 samples (1 second).")

# ---------------------------------------------------------------------------------- REPORT
with tab_rep:
    st.subheader("How well does it work? (test set: 100 unseen recordings)")
    rows = []
    for k, v in metrics["models"].items():
        b = v["binary"]["at_chosen"]
        rows.append({"Model": PRETTY[k], "Seizure ROC-AUC": round(v["binary"]["roc_auc"], 4),
                     "Sensitivity": round(b["sensitivity"], 3), "Specificity": round(b["specificity"], 3),
                     "5-class accuracy": round(v["five_class"]["accuracy"], 3),
                     "5-class macro-F1": round(v["five_class"]["macro_f1"], 3)})  # fmt: skip
    st.dataframe(rows, hide_index=True)
    lk = metrics["leakage"]
    st.info(f"**Why the split matters:** a random row split scores {lk['random_row_split_acc']:.1%} on 5 classes, but only {lk['by_recording_split_acc']:.1%} when whole recordings are held out. The honest number is the lower one.")  # fmt: skip
    for row in [("05_model_comparison.png", "06_roc_pr.png"), ("07_confusion_5class.png", "08_confusion_binary.png"), ("09_calibration_selective.png", "10_feature_importance.png")]:  # fmt: skip
        cols = st.columns(2)
        for c, f in zip(cols, row, strict=True):
            c.image(str(ROOT / "figures" / f))
