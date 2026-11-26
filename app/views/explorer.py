import random

import numpy as np
import streamlit as st

import core
import ui
from eeg.data import FS, N_SAMPLES, SEIZURE, SHORT_NAMES

c = core.cfg()
T = ui.T

ui.page_head("Segment explorer", 'Inspect one second<br><span class="a">of brain activity.</span>',
             "Pick any 1-second segment from the unseen test recordings. See what the model decided, how confident it is, and which part of the signal drove it.",
             ui.chip("Held-out test recordings", "cyan"))  # fmt: skip


@st.fragment  # only this workspace reruns when a control changes
def explorer():
    with st.container(key="exbar"):
        want = st.segmented_control("True brain state", ["Any", *SHORT_NAMES], default="Any", key="ex_class") or "Any"
        rows = core.test_rows(None if want == "Any" else SHORT_NAMES.index(want))
        st.session_state.setdefault("ex_i", 0)
        st.session_state.ex_i = min(st.session_state.ex_i, len(rows) - 1)
        a, b, d = st.columns([3, 1.5, 1], gap="large", vertical_alignment="bottom")
        i = a.slider("Segment", 0, max(len(rows) - 1, 1), key="ex_i", help=f"{len(rows)} segments match.")
        explain = b.segmented_control("Explain", ["Prediction", "Seizure"], default="Prediction", key="ex_what",
                                      help="Which class probability the explanation refers to.") or "Prediction"  # fmt: skip
        if d.button("Random segment", width="stretch"):
            st.session_state.ex_i = random.randrange(len(rows))
            st.rerun(scope="fragment")

    row = int(rows[i])
    rep = core.segment_report(c["model"], row, SEIZURE if explain == "Seizure" else None)
    probs, true, x = rep["probs"], rep["true"], rep["x"]
    top = int(probs.argmax())
    conf = float(probs.max())
    ok = top == true

    main, side = st.columns([1.9, 1], gap="large")
    with main, st.container(key="ex_stage"):
        ui.html(ui.stage_head(f"CH 1 · segment {i + 1} of {len(rows)}", f"{N_SAMPLES / FS:.3f} s · {float(np.ptp(x)):.0f} µV p-p · {float(np.sqrt(np.mean(x.astype(float) ** 2))):.0f} µV RMS"))
        st.altair_chart(ui.explain_chart(x, FS, rep["imp"], SHORT_NAMES[rep["target"]]), width="stretch")
    with side:
        ui.html(f"""<div class="nw-kicker muted">Verdict · {ui.esc(core.model_name())}</div>
        <div class="nw-verdict">{ui.state_tag(SHORT_NAMES[top], T["classes"][top])}</div>
        <div style="display:flex;gap:.6rem;align-items:center;flex-wrap:wrap">{ui.chip("correct" if ok else "wrong", "cyan" if ok else "alert")}
        <span class="nw-cap">True state: {ui.esc(SHORT_NAMES[true])}</span></div>
        <div class="nw-mono" style="font-size:2.2rem;font-weight:300;margin:1.4rem 0 .2rem;letter-spacing:-.04em">{conf:.0%}</div>
        <div class="nw-cap">confidence in this answer</div>""")
        if conf < 0.6:
            st.write("")
            ui.notice("warn", "Low confidence", "A real system would defer this segment to a clinician.")
        st.altair_chart(ui.prob_bars(SHORT_NAMES, probs, 190), width="stretch")
    st.caption("Occlusion map: a small window of the signal is hidden and the drop in probability is measured. Warm regions pushed the probability up; periwinkle regions pulled it down.")

    ui.html('<div style="height:2.4rem"></div>')
    l, r = st.columns([1.5, 1], gap="large")
    with l:
        ui.html('<div class="nw-sec"><div class="t">Spectral fingerprint</div><div class="d">Power of this segment by frequency (dB). Seizure activity concentrates energy at low frequencies.</div></div>')
        psd = core.segment_psd(row)
        st.altair_chart(ui.psd_chart(psd["f"], psd["p"]), width="stretch")
        ui.bar_rows([(b, v, T["peri"], f"{v:.0%}") for b, v in psd["rel"].items()])
    with r:
        ui.html('<div class="nw-sec"><div class="t">Do the models agree?</div><div class="d">Every model\'s answer for this segment.</div></div>')
        rows_html = "".join(
            f'<tr class="{"on" if m["key"] == c["model"] else ""}"><td class="name">{ui.esc(m["model"].split(" (")[0])}</td>'
            f'<td>{ui.esc(SHORT_NAMES[m["pred"]])}</td><td>{m["conf"]:.0%}</td></tr>' for m in core.model_agreement(row))
        ui.html(f'<table class="nw-table"><thead><tr><th>Model</th><th>Says</th><th>Confidence</th></tr></thead><tbody>{rows_html}</tbody></table>')


explorer()
