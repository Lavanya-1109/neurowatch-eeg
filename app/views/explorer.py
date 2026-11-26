import streamlit as st

import core
import ui
from eeg.data import FS, SEIZURE, SHORT_NAMES

c = core.cfg()
ui.page_header("Segment explorer", "Inspect any 1-second EEG segment from the unseen test recordings and see why the model decided what it did.", "🔍")  # fmt: skip


@st.fragment  # only this page section reruns when a control changes
def explorer():
    with st.container(border=True):
        want = st.segmented_control("True brain state", ["Any", *SHORT_NAMES], default="Any", key="ex_class") or "Any"
        rows = core.test_rows(None if want == "Any" else SHORT_NAMES.index(want))
        if "ex_i" not in st.session_state:
            st.session_state.ex_i = 0
        st.session_state.ex_i = min(st.session_state.ex_i, len(rows) - 1)
        a, b, d = st.columns([3, 1.6, 1.2], vertical_alignment="bottom")
        i = a.slider("Segment", 0, len(rows) - 1, key="ex_i", help=f"{len(rows)} segments match.")
        explain = b.segmented_control("Explain", ["Prediction", "Seizure"], default="Prediction", key="ex_what",
                                      help="Which class probability to explain.") or "Prediction"  # fmt: skip
        if d.button("Random", icon=":material/casino:", width="stretch"):
            import random

            st.session_state.ex_i = random.randrange(len(rows))
            st.rerun(scope="fragment")

    rep = core.segment_report(c["model"], int(rows[i]), SEIZURE if explain == "Seizure" else None)
    probs, true, x = rep["probs"], rep["true"], rep["x"]
    top = int(probs.argmax())
    left, right = st.columns([1, 1.7])
    with left:
        with st.container(border=True):
            m1, m2 = st.columns(2)
            m1.metric("True state", SHORT_NAMES[true])
            m2.metric("Predicted", SHORT_NAMES[top], delta="correct" if top == true else "wrong",
                      delta_color="normal" if top == true else "inverse")  # fmt: skip
            conf = float(probs.max())
            st.progress(conf, text=f"Confidence {conf:.0%}")
            if conf < 0.6:
                st.warning("Low confidence. A real system would defer this one to a clinician.", icon=":material/warning:")
            st.altair_chart(ui.prob_bars(SHORT_NAMES, probs), width="stretch")
    with right:
        with st.container(border=True):
            st.altair_chart(ui.explain_chart(x, FS, rep["imp"], SHORT_NAMES[rep["target"]]), width="stretch")
            st.caption(
                f"Occlusion: hide a small window of the signal and measure how much P(“{SHORT_NAMES[rep['target']]}”) "
                f"drops (now {rep['base']:.2f}). **Red** regions pushed the probability up, **blue** regions pulled it down."
            )  # fmt: skip


explorer()
