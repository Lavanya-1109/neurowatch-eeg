import io

import numpy as np
import streamlit as st

import core
import ui
from eeg.data import FS, SEIZURE, recording_signal
from eeg.explain import alarm_times, sliding_probs

c = core.cfg()
rt = core.runtime()
ui.page_header("Upload EEG", "Run the model on a signal it has never seen. One column or one row of numbers, sampled at about 173.6 Hz.", "📁")  # fmt: skip

seiz = [r for r in rt.test_recs if rt.rec_class[r] == SEIZURE]
healthy = [r for r in rt.test_recs if rt.rec_class[r] in (3, 4)]
sample_seiz = recording_signal(rt.ds, seiz[0])[: 8 * 178]
sample_ok = recording_signal(rt.ds, healthy[0])[: 8 * 178]

left, right = st.columns([1.3, 1])
with left, st.container(border=True):
    up = st.file_uploader("Drop an EEG CSV here", type=["csv", "txt"], help="Numbers separated by commas or new lines.")
with right, st.container(border=True):
    st.markdown("**No file handy?**")
    s1, s2 = st.columns(2)
    if s1.button("Use seizure sample", icon=":material/bolt:", width="stretch"):
        st.session_state.up_sample = ("Sample: seizure recording (8 s)", sample_seiz)
    if s2.button("Use healthy sample", icon=":material/check_circle:", width="stretch"):
        st.session_state.up_sample = ("Sample: healthy recording (8 s)", sample_ok)
    st.download_button("Download the seizure sample as CSV", "\n".join(f"{v:.0f}" for v in sample_seiz),
                       "sample_eeg.csv", icon=":material/download:", width="stretch")  # fmt: skip

label, vals = None, None
if up is not None:
    try:
        text = up.getvalue().decode(errors="ignore").replace(",", "\n")
        vals = np.array([float(v) for v in io.StringIO(text).read().split() if v.strip()], dtype=np.float32)
        label = f"Uploaded: {up.name}"
    except ValueError:
        st.error("Could not read numbers from that file. Expected plain numbers separated by commas or new lines.")
elif "up_sample" in st.session_state:
    label, vals = st.session_state.up_sample

if vals is None:
    st.info("Upload a file or pick a sample to see the prediction.", icon=":material/info:")
elif len(vals) < 178:
    st.warning(f"Need at least 178 samples (1 second); got {len(vals)}.")
else:
    starts, pb = sliding_probs(core.predict_fn(), vals)
    p = pb[:, SEIZURE]
    alarm = alarm_times(p, c["threshold"], c["consecutive"])
    ui.banner("bad" if alarm is not None else "ok",
              "🚨 Seizure-like activity detected" if alarm is not None else "✅ No seizure-like activity detected")  # fmt: skip
    with st.container(border=True):
        ui.show_trace(vals, FS, starts, p, c["threshold"], None, None, alarm)
        st.caption(f"{label} · {len(vals) / FS:.1f} s · model: {core.model_name()}")
    ui.kpi_row([("Windows analysed", str(len(starts)), None), ("Peak P(seizure)", f"{p.max():.2f}", None),
                ("Windows above threshold", f"{int((p >= c['threshold']).sum())}", None)])  # fmt: skip
    st.caption("Heads-up: the models were trained on one EEG setup (single channel, 173.6 Hz, Bonn dataset). Data from other devices may not transfer.")  # fmt: skip
