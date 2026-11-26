import streamlit as st

import core
import ui
from eeg.data import FS, N_SAMPLES, SHORT_NAMES
from eeg.models import PRETTY

rt, c = core.runtime(), core.cfg()
M, T = rt.metrics, ui.T

MODEL_NOTES = {
    "logreg": "Linear baseline on 19 hand-made EEG features.",
    "random_forest": "400 decision trees on the same 19 features.",
    "grad_boosting": "Boosted decision trees on the 19 features.",
    "cnn": "1D convolutional network reading the raw signal.",
    "ensemble": "Averages the probabilities of all four models.",
}


# ---- callbacks: widgets write into the shared settings dict (other pages read it)
def _set_model():
    c["model"] = st.session_state["w_model"]
    c["threshold"] = core.recommended_threshold(c["model"])  # each model has its own best threshold


def _set(key, wkey):
    def cb():
        v = st.session_state[wkey]
        if v is not None:  # segmented controls can be de-selected: keep the previous setting
            c[key] = v

    return cb


def _reset():
    c["threshold"], c["consecutive"], c["speed"] = core.recommended_threshold(c["model"]), 2, "normal"
    for k in ("w_cons", "w_speed"):
        st.session_state.pop(k, None)


# ================================================================== HERO
with st.container(key="hero"):
    left, right = st.columns([1, 1.12], gap="large", vertical_alignment="center")
    with left:
        ui.html(f"""
        <div class="nw-kicker teal">Neural signal intelligence console</div>
        <h1 class="nw-h1" style="font-size:3rem">Neuro<em>Watch</em></h1>
        <p class="nw-sub">Reads EEG brain signals one second at a time and uses machine learning to flag
        epileptic seizure activity, with calibrated probabilities, honest evaluation and explanations.</p>
        <dl class="nw-meta">
          <dt>Dataset</dt><dd>Bonn EEG (UCI / Kaggle) · {M['n_recordings']} recordings · {M['n_segments']:,} segments</dd>
          <dt>Signal</dt><dd>single channel · {FS:.2f} Hz · {N_SAMPLES} samples per window</dd>
          <dt>Models</dt><dd>{len([k for k in rt.models if k != 'ensemble'])} + ensemble: LogReg · RF · GB · 1D CNN</dd>
          <dt>Evaluation</dt><dd>{M['split_recordings']['test']} unseen recordings · split by recording</dd>
        </dl>""")
    with right:
        ex = core.hero_examples()
        ui.hero_scope(ex["healthy"], ex["seizure"], FS)

    b1, b2, b3, _sp = st.columns([1.45, 1.6, 1.45, 1.5], gap="small")
    with b1, st.container(key="cta_primary"):
        st.page_link("views/live.py", label="Start live demo", icon=":material/play_arrow:")
    with b2, st.container(key="cta_explore"):
        st.page_link("views/explorer.py", label="Explore a segment", icon=":material/search:")
    with b3, st.container(key="cta_upload"):
        st.page_link("views/upload.py", label="Upload EEG data", icon=":material/upload:")

# ================================================================== PERFORMANCE
mm = M["models"][c["model"]]
bc = mm["binary"]["at_chosen"]
cur = core.test_curves(c["model"])
ui.html(f"""<div style="margin:1.6rem 0 .7rem" class="nw-panelhead"><div><div class="nw-kicker">Performance</div>
<div class="nw-h2">{ui.esc(PRETTY[c['model']])} on {M['split_recordings']['test']} recordings it never saw</div></div>
<div>{ui.chip('held-out test set', 'teal')}</div></div>""")
cards = st.columns(4, gap="small")
specs = [
    ("rank", "Seizure ROC-AUC", "Chance a random seizure window is ranked above a random normal one. 1.0 = perfect ranking.",
     f"{mm['binary']['roc_auc']:.3f}", "ranking quality, threshold-free", ui.spark_roc(*cur["roc"])),
    ("seiz", "Sensitivity", "Share of seizure windows that were caught (also called recall). Missing a seizure is the costly error.",
     f"{bc['sensitivity']:.1%}", f"{bc['tp']} of {bc['tp'] + bc['fn']} seizure windows caught", ui.gauge(bc["sensitivity"], color=T["coral"])),
    ("norm", "Specificity", "Share of normal windows correctly left alone. Low specificity means false alarms.",
     f"{bc['specificity']:.1%}", f"{bc['tn']} of {bc['tn'] + bc['fp']} normal windows passed", ui.gauge(bc["specificity"], color=T["lime"])),
    ("multi", "5-state accuracy", "Accuracy when telling all five brain states apart. Chance level is 20%. Bars: recall per state.",
     f"{mm['five_class']['accuracy']:.1%}", "bars = recall per state · chance 20%", ui.class_recall_bars(mm["five_class"]["confusion"], SHORT_NAMES)),
]
for i, (col, spec) in enumerate(zip(cards, specs, strict=True)):
    with col:
        ui.html(ui.metric_card(*spec, delay=i * 0.07))

st.write("")
# ================================================================== CONTROL CENTER
with ui.panel("control"):
    ui.panel_title("Control center", "Instrument settings, shared by every page", ui.chip("applies to all pages", "teal"))
    g1, g2, g3 = st.columns([1.2, 1.25, 1.2], gap="large")
    with g1:
        ui.kicker("01 · Model")
        names = list(rt.models)
        st.selectbox("Model", names, index=names.index(c["model"]), format_func=lambda k: PRETTY[k], key="w_model",
                     on_change=_set_model, label_visibility="collapsed",
                     help="The ensemble was best on validation data.")  # fmt: skip
        ui.html(f'<div class="nw-cap" style="margin-top:.4rem">{MODEL_NOTES.get(c["model"], "")}</div>')
    with g2:
        ui.kicker("02 · Alarm logic")
        st.slider("Alarm threshold: P(seizure) ≥", 0.02, 0.99, float(c["threshold"]), 0.01, key="w_thr",
                  on_change=_set("threshold", "w_thr"),
                  help="Lower catches more seizures but raises more false alarms. The default was chosen on validation data.")  # fmt: skip
        st.segmented_control("Windows in a row", [1, 2, 3, 4], default=int(c["consecutive"]), key="w_cons",
                             on_change=_set("consecutive", "w_cons"),
                             help="The signal must stay above the threshold this many windows in a row before the alarm fires.")  # fmt: skip
        ui.html(f'<div class="nw-cap" style="margin-top:.2rem">recommended threshold for this model: <span class="nw-mono">{core.recommended_threshold(c["model"]):.2f}</span></div>')
    with g3:
        ui.kicker("03 · Playback")
        st.segmented_control("Speed", ["slow", "normal", "fast"], default=c["speed"], key="w_speed",
                             on_change=_set("speed", "w_speed"), format_func=str.title)  # fmt: skip
        ui.html('<div style="height:.7rem"></div>')
        st.button("Reset defaults", on_click=_reset, icon=":material/restart_alt:", width="stretch")

st.write("")
# ================================================================== LEADERBOARD + MONTAGE
lb, mon = st.columns([1.65, 1], gap="medium")
with lb, ui.panel("leaderboard"):
    ui.panel_title("Model leaderboard", "Held-out test recordings. The active model is highlighted.")
    ui.leaderboard(M["models"], PRETTY, c["model"])
with mon, ui.panel("montage"):
    ui.panel_title("Signal montage", "What the five brain states look like")
    ui.montage(SHORT_NAMES, core.class_examples(), T["classes"])

st.write("")
# ================================================================== SIGNAL PATH + SPLIT
fl, sp = st.columns([1.65, 1], gap="medium")
with fl, ui.panel("path"):
    ui.panel_title("Signal path", "From raw EEG to an alarm")
    ui.flow([
        ("Read", f"EEG is cut into 1-second windows ({N_SAMPLES} samples at {FS:.1f} Hz), overlapping by half."),
        ("Describe", "19 hand-made features (band power, signal complexity) or the raw signal for the CNN."),
        ("Predict", "Four models and their ensemble output a probability for each of the five brain states."),
        ("Alarm", "When P(seizure) stays above the threshold for several windows in a row, an alarm is raised."),
    ])
with sp, ui.panel("split"):
    lk = M["leakage"]
    ui.panel_title("Why the split matters", "Same Random Forest, different split")
    ui.bar_rows([
        ("Random rows (leaky)", lk["random_row_split_acc"], T["muted"], f"{lk['random_row_split_acc']:.1%}"),
        ("By recording (honest)", lk["by_recording_split_acc"], T["teal"], f"{lk['by_recording_split_acc']:.1%}"),
    ])
    ui.html('<div class="nw-cap" style="margin-top:.8rem">Segments cut from one recording look alike. Splitting random rows leaks them into the test set and inflates the score. Whole recordings are held out here.</div>')
