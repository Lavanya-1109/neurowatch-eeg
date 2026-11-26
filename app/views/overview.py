import streamlit as st

import core
import ui
from eeg.data import FS, SHORT_NAMES
from eeg.models import PRETTY

rt, c = core.runtime(), core.cfg()
M = rt.metrics


# ---- callbacks: widgets write into the shared settings dict (so other pages see them)
def _set_model():
    c["model"] = st.session_state["w_model"]
    c["threshold"] = core.recommended_threshold(c["model"])  # each model has its own best threshold


def _set(key, wkey):
    def cb():
        c[key] = st.session_state[wkey]

    return cb


def _reset():
    c["threshold"], c["consecutive"], c["speed"] = core.recommended_threshold(c["model"]), 2, "normal"


# ---- hero
n_rec = M["n_recordings"]
st.markdown(
    f"""<div class="nw-hero"><h1>🧠 NeuroWatch</h1>
<p>A machine-learning monitor that reads EEG brain signals one second at a time and raises an alarm
when it sees epileptic seizure activity.</p>
{ui.pill(f"{M['n_segments']:,} EEG segments", "info")}{ui.pill(f"{n_rec} recordings", "info")}
{ui.pill(f"{len(rt.models)} models compared", "info")}{ui.pill("tested on 100 unseen recordings", "ok")}
</div>""",
    unsafe_allow_html=True,
)
b1, b2, b3, _ = st.columns([1.2, 1.3, 1.3, 4])
b1.page_link("views/live.py", label="Start live demo", icon=":material/play_circle:")
b2.page_link("views/explorer.py", label="Explore a segment", icon=":material/search_insights:")
b3.page_link("views/upload.py", label="Try your own EEG", icon=":material/upload_file:")

# ---- KPIs for the active model
mm = M["models"][c["model"]]
bc = mm["binary"]["at_chosen"]
ui.section("Performance of the active model", f"{PRETTY[c['model']]} on 100 recordings the models never saw")
ui.kpi_row([
    ("Seizure ROC-AUC", f"{mm['binary']['roc_auc']:.3f}", "How well it ranks seizure windows above normal ones (1.0 = perfect)."),
    ("Sensitivity", f"{bc['sensitivity']:.1%}", "Share of seizure windows caught."),
    ("Specificity", f"{bc['specificity']:.1%}", "Share of normal windows correctly left alone."),
    ("5-state accuracy", f"{mm['five_class']['accuracy']:.1%}", "Harder task: tell 5 brain states apart. Chance level is 20%."),
])  # fmt: skip

# ---- control center (sliders live here)
with st.container(border=True):
    ui.section("Control center", "These settings apply to every page.")
    k1, k2, k3, k4 = st.columns([1.6, 2, 1.6, 1.4])
    names = list(rt.models)
    k1.selectbox("Model", names, index=names.index(c["model"]), format_func=lambda k: PRETTY[k],
                 key="w_model", on_change=_set_model,
                 help="The ensemble averages all four models and was best on validation data.")  # fmt: skip
    k2.slider("Alarm threshold: P(seizure) ≥", 0.02, 0.99, float(c["threshold"]), 0.01, key="w_thr",
              on_change=_set("threshold", "w_thr"),
              help="Lower = catches more seizures but raises more false alarms. The default was chosen on validation data.")  # fmt: skip
    k3.slider("Windows in a row", 1, 4, int(c["consecutive"]), key="w_cons",
              on_change=_set("consecutive", "w_cons"),
              help="The signal must stay suspicious this many windows before the alarm fires. More = fewer false alarms, slower alarm.")  # fmt: skip
    k4.select_slider("Playback speed", ["slow", "normal", "fast"], c["speed"], key="w_speed",
                     on_change=_set("speed", "w_speed"))  # fmt: skip
    st.button("Reset to recommended", on_click=_reset, icon=":material/restart_alt:")

# ---- gallery of brain states
with st.container(border=True):
    ui.section("What brain activity looks like", "One real 1-second EEG segment per state. Seizures stand out: large, rhythmic spikes.")  # fmt: skip
    for col, name, sig, colr in zip(st.columns(5), SHORT_NAMES, core.class_examples(), ui.TOKENS["classes"], strict=True):
        col.caption(name)
        col.altair_chart(ui.mini_trace(sig, FS, colr), width="stretch")

# ---- how it works
ui.section("How it works")
steps = [
    ("1 · Read", "EEG is cut into 1-second windows (178 samples at ~173.6 Hz)."),
    ("2 · Describe", "19 hand-made features (brain-wave band power, signal complexity) or the raw signal for the CNN."),
    ("3 · Predict", "Logistic Regression, Random Forest, Gradient Boosting, 1D CNN and their ensemble output class probabilities."),
    ("4 · Alarm", "If P(seizure) stays above the threshold for several windows in a row, raise an alarm."),
]  # fmt: skip
for col, (head, body) in zip(st.columns(4), steps, strict=True):
    with col.container(border=True, height=150):
        st.markdown(f'<div class="nw-step">{head}</div>', unsafe_allow_html=True)
        st.write(body)

# ---- leaderboard
with st.container(border=True):
    ui.section("Model leaderboard", "All numbers are on the held-out test recordings.")
    rows = [
        {"Model": PRETTY[k], "Seizure ROC-AUC": v["binary"]["roc_auc"], "Sensitivity": v["binary"]["at_chosen"]["sensitivity"],
         "Specificity": v["binary"]["at_chosen"]["specificity"], "5-state accuracy": v["five_class"]["accuracy"]}
        for k, v in M["models"].items()
    ]  # fmt: skip
    rows.sort(key=lambda r: -r["5-state accuracy"])
    prog = lambda lo: st.column_config.ProgressColumn(min_value=lo, max_value=1.0, format="%.3f")  # noqa: E731
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Seizure ROC-AUC": prog(0.9), "Sensitivity": prog(0.9), "Specificity": prog(0.9),
        "5-state accuracy": prog(0.0)})  # fmt: skip
    lk = M["leakage"]
    st.info(
        f"**Why the split matters.** Splitting random rows would score {lk['random_row_split_acc']:.1%} on the 5-state task; "
        f"holding out whole recordings gives the honest {lk['by_recording_split_acc']:.1%}.",
        icon=":material/lightbulb:",
    )
