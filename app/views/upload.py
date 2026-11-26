import io

import numpy as np
import pandas as pd
import streamlit as st

import core
import ui
import visuals
from eeg.data import FS, SEIZURE, recording_signal
from eeg.explain import alarm_times, sliding_probs

c = core.cfg()
rt = core.runtime()

ui.page_head("Upload EEG", 'Bring your own<br><span class="a">signal.</span>',
             "Run the model on a recording it has never seen: drop in a CSV or text file of EEG values, or try a built-in sample.",
             ui.chip(f"Model · {core.model_name().split(' (')[0]}", "peri"))  # fmt: skip

seiz = [r for r in rt.test_recs if rt.rec_class[r] == SEIZURE]
healthy = [r for r in rt.test_recs if rt.rec_class[r] in (3, 4)]
sample_seiz = recording_signal(rt.ds, seiz[0])[: 8 * 178]
sample_ok = recording_signal(rt.ds, healthy[0])[: 8 * 178]

left, right = st.columns([1.5, 1], gap="large")
with left:
    with st.container(key="upload_drop"):
        up = st.file_uploader("EEG file", type=["csv", "txt"], label_visibility="collapsed")
    ui.html("""<div class="nw-cap" style="margin-top:.9rem;line-height:1.8">
      <b style="color:var(--text);font-weight:500">Accepted:</b> .csv or .txt, up to 200 MB · plain numbers, one column or one row, separated by commas or new lines<br>
      <b style="color:var(--text);font-weight:500">Expected signal:</b> single channel, about 173.6 Hz, microvolt scale · at least 178 samples (1 second)</div>""")
with right:
    ui.html('<div class="nw-kicker muted" style="margin-bottom:1rem">No file at hand?</div>')
    if st.button("Use a seizure sample", width="stretch"):
        st.session_state.up_sample = ("Sample: seizure recording (8 s)", sample_seiz)
    if st.button("Use a healthy sample", width="stretch"):
        st.session_state.up_sample = ("Sample: healthy recording (8 s)", sample_ok)
    st.download_button("Download the seizure sample as CSV", "\n".join(f"{v:.0f}" for v in sample_seiz), "sample_eeg.csv", width="stretch")
    ui.html('<div class="nw-note" style="margin-top:.8rem">Samples are real recordings from the held-out test set.</div>')

ui.html('<div style="height:2.4rem"></div>')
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
        ui.notice("error", "Could not read that file", "Expected plain numbers separated by commas or new lines. Remove headers and text columns, then try again.")
elif "up_sample" in st.session_state:
    label, vals = st.session_state.up_sample

if vals is None and up is None:
    ui.notice("", "Waiting for a signal", "Drop a file above or use one of the samples to see the prediction.")
elif vals is not None:
    if len(vals) < 178:
        ui.notice("warn", "Signal too short", f"Need at least 178 samples (1 second); this file has {len(vals)}.")
    elif not np.isfinite(vals).all():
        ui.notice("error", "Invalid values", "The file contains NaN or infinite values. Clean the data and upload again.")
    else:
        if float(np.abs(vals).max()) > 5000 or float(vals.std()) < 1:
            ui.notice("warn", "Unusual amplitude", f"Values span ±{float(np.abs(vals).max()):.0f} (std {float(vals.std()):.1f}). The models were trained on microvolt-scale Bonn EEG, so predictions may not be meaningful.")
            ui.html('<div style="height:1rem"></div>')
        prog = st.progress(0.0, text="Cutting the signal into 1-second windows…")
        starts, pb = sliding_probs(core.predict_fn(), vals)
        prog.progress(0.7, text="Computing the time–frequency view…")
        spec = core.spectro(vals)
        prog.progress(1.0, text="Analysis complete")
        prog.empty()
        p = pb[:, SEIZURE]
        alarm = alarm_times(p, c["threshold"], c["consecutive"])
        if alarm is not None:
            ui.line_status("alert", "Seizure-like activity detected", f"first alarm at {(starts[alarm] + 178) / FS:.1f} s")
        else:
            ui.line_status("ok", "No seizure-like activity detected", f"peak P(seizure) {p.max():.2f}")
        with st.container(key="scope_stage"):
            ui.html(ui.stage_head(ui.esc(label), f"{len(vals) / FS:.1f} s · {len(starts)} windows"))
            ui.html(visuals.png_img(visuals.scope_png(vals, FS, starts, p, c["threshold"], None, None, alarm, spec), "EEG trace, seizure probability and spectrogram"))
        ui.html('<div style="height:2.2rem"></div>')
        ui.spec_row([
            ("Windows analysed", f"{len(starts)}"),
            ("Peak P(seizure)", f"{p.max():.2f}", "", "", "alert" if alarm is not None else "cyan"),
            ("Above threshold", f"{int((p >= c['threshold']).sum())}", f"/ {len(starts)}", f"threshold {c['threshold']:.2f} · {c['consecutive']} in a row"),
        ], tight=True)
        table = pd.DataFrame({"window_start_s": starts / FS, "window_end_s": (starts + 178) / FS, "p_seizure": p, "above_threshold": p >= c["threshold"]})
        st.download_button("Download per-window predictions (CSV)", table.to_csv(index=False), "neurowatch_predictions.csv", icon=":material/download:")
        ui.html('<div class="nw-note" style="margin-top:1rem">The models were trained on one EEG setup (single channel, 173.6 Hz, Bonn dataset). Data from other devices may not transfer.</div>')
