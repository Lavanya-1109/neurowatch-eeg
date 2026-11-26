import random

import numpy as np
import streamlit as st

import core
import ui
from eeg.data import FS, N_SAMPLES, SEIZURE, SHORT_NAMES

c = core.cfg()
T = ui.T

ui.page_header("Signal · inspection", "Segment explorer",
               "Inspect any 1-second EEG segment from the unseen test recordings, see the model's verdict and why.",
               ui.chip("held-out test recordings", "teal"))  # fmt: skip


def state_tag(i: int) -> str:
    return f'<span class="nw-chip" style="color:var(--text)"><i style="background:{T["classes"][i]}"></i>{ui.esc(SHORT_NAMES[i])}</span>'


@st.fragment  # only this workspace reruns when a control changes
def explorer():
    rail, work = st.columns([1, 3.2], gap="medium")
    with rail, ui.panel("rail"):
        ui.kicker("Selection", "teal")
        want = st.radio("True brain state", ["Any", *SHORT_NAMES], key="ex_class")
        rows = core.test_rows(None if want == "Any" else SHORT_NAMES.index(want))
        st.session_state.setdefault("ex_i", 0)
        st.session_state.ex_i = min(st.session_state.ex_i, len(rows) - 1)
        i = st.slider("Segment", 0, max(len(rows) - 1, 1), key="ex_i", help=f"{len(rows)} segments match.")
        explain = st.segmented_control("Explain", ["Prediction", "Seizure"], default="Prediction", key="ex_what",
                                       help="Which class probability the explanation chart refers to.") or "Prediction"  # fmt: skip
        if st.button("Random segment", icon=":material/casino:", width="stretch"):
            st.session_state.ex_i = random.randrange(len(rows))
            st.rerun(scope="fragment")

    rep = core.segment_report(c["model"], int(rows[i]), SEIZURE if explain == "Seizure" else None)
    probs, true, x = rep["probs"], rep["true"], rep["x"]
    top = int(probs.argmax())
    conf = float(probs.max())
    with work:
        ui.readouts([
            ("Segment", f"{i + 1}", f"/ {len(rows)}", "teal"),
            (f"Window · {N_SAMPLES} samples", f"{N_SAMPLES / FS:.3f}", "s"),
            ("Peak-to-peak", f"{float(np.ptp(x)):.0f}", "µV"),
            ("RMS amplitude", f"{float(np.sqrt(np.mean(x.astype(float) ** 2))):.0f}", "µV"),
        ])
        with ui.scope_panel("explorer"):
            ui.html(f'<div class="nw-panelhead"><div class="nw-kicker teal">CH 1 · occlusion map</div><div>{state_tag(true)}<span class="nw-cap" style="margin:0 .4rem">true</span></div></div>')
            st.altair_chart(ui.explain_chart(x, FS, rep["imp"], SHORT_NAMES[rep["target"]]), width="stretch")
            ui.html(f'<div class="nw-note">Occlusion: a small window of the signal is hidden and the drop in P(“{ui.esc(SHORT_NAMES[rep["target"]])}”) is measured '
                    f'(now {rep["base"]:.2f}). Coral = pushed the probability up, blue = pulled it down.</div>')
        pa, pb = st.columns([1.5, 1], gap="medium")
        with pa, ui.panel("probs"):
            ui.panel_title("Model prediction", f"Class probabilities · {core.model_name()}")
            st.altair_chart(ui.prob_bars(SHORT_NAMES, probs, 190), width="stretch")
        with pb, ui.panel("verdict"):
            ui.panel_title("Verdict")
            ok = top == true
            ui.html(f"""<div class="nw-cap">TRUE</div>{state_tag(true)}
            <div class="nw-cap" style="margin-top:.7rem">PREDICTED</div>{state_tag(top)}
            <div style="margin-top:.8rem">{ui.chip('correct' if ok else 'wrong', 'ok' if ok else 'alert')}</div>
            <div class="nw-cap nw-mono" style="margin:.9rem 0 .35rem">CONFIDENCE {conf:.0%}</div>
            {ui.gauge(conf, color=T['teal'] if conf >= 0.6 else T['coral'])}""")
            if conf < 0.6:
                ui.notice("warn", "Low confidence", "A real system would defer this segment to a clinician.")


explorer()
