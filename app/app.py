"""NeuroWatch entry point.  Run:  python -m streamlit run app/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import core  # noqa: E402
import ui  # noqa: E402
from eeg.models import PRETTY  # noqa: E402

st.set_page_config(page_title="NeuroWatch · EEG seizure detection", page_icon="🧠", layout="wide",
                   initial_sidebar_state="collapsed")  # fmt: skip
ui.inject_css()

ok, missing = core.ready()
if not ok:
    ui.html(ui.logo_html())
    st.write("")
    ui.notice("error", "Setup is not finished", f"Missing: {missing}. Put Epileptic Seizure Recognition.csv in data/, "
              "run `python scripts/train.py`, then reload this page.")  # fmt: skip
    st.stop()

PAGES = [
    ("overview", st.Page("views/overview.py", title="Overview", default=True)),
    ("live", st.Page("views/live.py", title="Live monitor")),
    ("explorer", st.Page("views/explorer.py", title="Segment explorer")),
    ("upload", st.Page("views/upload.py", title="Upload EEG")),
    ("report", st.Page("views/report.py", title="Model report")),
]
nav = st.navigation([p for _, p in PAGES], position="hidden")
rt, c = core.runtime(), core.cfg()
MODEL_NOTES = {
    "logreg": "Linear baseline on 20 hand-made EEG features.",
    "random_forest": "400 decision trees on the same 20 features.",
    "grad_boosting": "Boosted decision trees on the 20 features.",
    "cnn": "1D convolutional network reading the raw signal.",
    "ensemble": "Averages the probabilities of all four models.",
}


# ---- settings callbacks: widgets write into the shared cfg dict (every page reads it)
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


with st.container(key="topnav"):
    cols = st.columns([2.7, 0.85, 1.1, 1.35, 1.05, 1.05, 1.15], gap="small", vertical_alignment="center")
    with cols[0]:
        ui.html(ui.logo_html())
    for col, (slug, page) in zip(cols[1:6], PAGES, strict=True):
        with col, st.container(key=f"nav_{slug}{'__active' if page.url_path == nav.url_path else ''}"):
            st.page_link(page, label=page.title)
    with cols[6], st.popover("Settings", width="stretch"):
        ui.html('<div class="nw-kicker" style="margin-bottom:1rem">Instrument settings</div>')
        names = list(rt.models)
        st.selectbox("Model", names, index=names.index(c["model"]), format_func=lambda k: PRETTY[k], key="w_model", on_change=_set_model)
        ui.html(f'<div class="nw-cap" style="margin:-.3rem 0 1.2rem">{MODEL_NOTES.get(c["model"], "")}</div>')
        st.slider("Alarm threshold · P(seizure) ≥", 0.02, 0.99, float(c["threshold"]), 0.01, key="w_thr", on_change=_set("threshold", "w_thr"),
                  help="Lower catches more seizures but raises more false alarms. The default was chosen on validation data.")  # fmt: skip
        ui.html(f'<div class="nw-cap" style="margin:-.3rem 0 1.2rem">Recommended for this model: <span class="nw-mono">{core.recommended_threshold(c["model"]):.2f}</span></div>')
        st.segmented_control("Windows in a row", [1, 2, 3, 4], default=int(c["consecutive"]), key="w_cons", on_change=_set("consecutive", "w_cons"),
                             help="The signal must stay above the threshold this many windows in a row before the alarm fires.")  # fmt: skip
        st.segmented_control("Replay speed", ["slow", "normal", "fast"], default=c["speed"], key="w_speed", on_change=_set("speed", "w_speed"), format_func=str.title)  # fmt: skip
        st.button("Reset to recommended", on_click=_reset, width="stretch")

nav.run()

ui.html("""<hr class="nw-rule" style="margin:6rem 0 1.4rem"><div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap">
<div class="nw-tags"><span>NeuroWatch</span><span>Research demo</span><span>Public Bonn EEG dataset</span></div>
<div class="nw-note">Not a medical device. Do not use for diagnosis or treatment decisions.</div></div>""")
