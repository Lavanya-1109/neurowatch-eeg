import io

import numpy as np
import pandas as pd
import streamlit as st

import core
import ui
from eeg.data import FS, SEIZURE, recording_signal
from eeg.explain import alarm_times, sliding_probs

c = core.cfg()
rt = core.runtime()
T = ui.T

ui.page_header("Signal · inference", "Upload EEG",
               "Run the model on a signal it has never seen: your own CSV or a built-in sample.",
               ui.chip(f"model · {core.model_name()}", "teal"))  # fmt: skip

seiz = [r for r in rt.test_recs if rt.rec_class[r] == SEIZURE]
healthy = [r for r in rt.test_recs if rt.rec_class[r] in (3, 4)]
sample_seiz = recording_signal(rt.ds, seiz[0])[: 8 * 178]
sample_ok = recording_signal(rt.ds, healthy[0])[: 8 * 178]

left, right = st.columns([1.55, 1], gap="medium")
with left, ui.panel("drop"):
    ui.panel_title("Drop EEG data", "Drag a file onto the area below, or browse")
    up = st.file_uploader("EEG file", type=["csv", "txt"], label_visibility="collapsed")
    ui.html("""<dl class="nw-meta" style="margin:.9rem 0 0">
      <dt>Formats</dt><dd>.csv · .txt (up to 200 MB)</dd>
      <dt>Content</dt><dd>plain numbers, one column or one row, comma or newline separated</dd>
      <dt>Sampling</dt><dd>≈173.6 Hz, single channel, microvolt scale</dd>
      <dt>Minimum</dt><dd>178 samples (1 second)</dd></dl>""")
with right, ui.panel("samples"):
    ui.panel_title("No file handy?", "Real recordings from the held-out test set")
    if st.button("Use seizure sample", icon=":material/bolt:", width="stretch"):
        st.session_state.up_sample = ("Sample: seizure recording (8 s)", sample_seiz)
    if st.button("Use healthy sample", icon=":material/check_circle:", width="stretch"):
        st.session_state.up_sample = ("Sample: healthy recording (8 s)", sample_ok)
    st.download_button("Download the seizure sample as CSV", "\n".join(f"{v:.0f}" for v in sample_seiz),
                       "sample_eeg.csv", icon=":material/download:", width="stretch")  # fmt: skip

st.write("")
label, vals = None, None
if up is not None:
    try:
        with st.status("Reading file…", expanded=False) as stat:
            text = up.getvalue().decode(errors="ignore").replace(",", "\n")
            vals = np.array([float(v) for v in io.StringIO(text).read().split() if v.strip()], dtype=np.float32)
            stat.update(label=f"Read {len(vals):,} values", state="complete")
        label = f"Uploaded: {up.name}"
    except ValueError:
        vals = None
        ui.notice("error", "Could not read that file", "Expected plain numbers separated by commas or new lines. Remove headers and text columns, then try again.")  # fmt: skip
elif "up_sample" in st.session_state:
    label, vals = st.session_state.up_sample

if vals is None and up is None:
    ui.notice("info", "Waiting for a signal", "Drop a file above or use one of the samples to see the prediction.")
elif vals is not None:
    if len(vals) < 178:
        ui.notice("warn", "Signal too short", f"Need at least 178 samples (1 second); this file has {len(vals)}.")
    elif not np.isfinite(vals).all():
        ui.notice("error", "Invalid values", "The file contains NaN or infinite values. Clean the data and upload again.")
    else:
        if float(np.abs(vals).max()) > 5000 or float(vals.std()) < 1:
            ui.notice("warn", "Unusual amplitude", f"Values span ±{float(np.abs(vals).max()):.0f} (std {float(vals.std()):.1f}). The models were trained on microvolt-scale Bonn EEG, so predictions may not be meaningful.")  # fmt: skip
            st.write("")
        prog = st.progress(0.0, text="Cutting the signal into 1-second windows…")
        starts, pb = sliding_probs(core.predict_fn(), vals)
        prog.progress(1.0, text="Analysis complete")
        prog.empty()
        p = pb[:, SEIZURE]
        alarm = alarm_times(p, c["threshold"], c["consecutive"])
        with ui.scope_panel("upload"):
            ui.html(f'<div class="nw-panelhead"><div class="nw-kicker teal">{ui.esc(label)}</div><div class="nw-mono" style="font-size:.8rem;color:var(--muted)">{len(vals) / FS:.1f} s · {len(starts)} windows</div></div>')  # fmt: skip
            if alarm is not None:
                ui.banner("alert", "SEIZURE-LIKE ACTIVITY DETECTED", f"first alarm at {(starts[alarm] + 178) / FS:.1f} s")
            else:
                ui.banner("ok", "NO SEIZURE-LIKE ACTIVITY DETECTED", f"peak P(seizure) {p.max():.2f}")
            ui.show_trace(vals, FS, starts, p, c["threshold"], None, None, alarm)
        st.write("")
        ui.readouts([
            ("Windows analysed", f"{len(starts)}"),
            ("Peak P(seizure)", f"{p.max():.2f}", "", "alert" if alarm is not None else "ok"),
            ("Windows above threshold", f"{int((p >= c['threshold']).sum())}", f"/ {len(starts)}"),
            ("Threshold", f"{c['threshold']:.2f}", f"· {c['consecutive']} in a row"),
        ])
        with st.expander("Per-window probabilities"):
            st.dataframe(pd.DataFrame({"window start (s)": starts / FS, "P(seizure)": p}), hide_index=True, width="stretch")
        ui.html('<div class="nw-note">Heads-up: the models were trained on one EEG setup (single channel, 173.6 Hz, Bonn dataset). Data from other devices may not transfer.</div>')  # fmt: skip
