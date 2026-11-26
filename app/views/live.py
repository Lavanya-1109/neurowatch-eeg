import streamlit as st

import core
import ui
from eeg.data import FS, SEIZURE
from eeg.explain import alarm_times

c = core.cfg()
MIN_K = 6  # windows shown when playback starts
DELAY = {"slow": 0.6, "normal": 0.3, "fast": 0.15}
STEP = 2  # windows revealed per tick (1 s of signal): fewer, lighter frames keep the browser in sync

ui.page_header("Live monitor", "Stream real, unseen EEG recordings and watch the model react second by second.", "🩺")

# ---- scenario picker
with st.container(border=True):
    a, b, d = st.columns([1.6, 2, 1.2])
    scenario_label = a.segmented_control("Scenario", ["Healthy → Seizure", "Single recording"],
                                         default="Healthy → Seizure", key="live_scenario",
                                         help="Healthy → Seizure joins two real recordings so the true onset is known.") or "Healthy → Seizure"  # fmt: skip
    scenario = "stitched" if scenario_label.startswith("Healthy") else "single"
    rec_type = "Seizure"
    if scenario == "single":
        rec_type = b.selectbox("Recording type", list(core.REC_TYPES), key="live_type")
    else:
        b.caption("A healthy recording for 12 s, then a seizure recording.")
    seed = d.number_input("Example", 0, max(core.n_examples(scenario, rec_type) - 1, 0), 0, key="live_seed",
                          help="Different held-out recordings.")  # fmt: skip

sc = core.build_scenario(c["model"], scenario, rec_type, int(seed))
starts, probs, signal, onset = sc["starts"], sc["probs"], sc["signal"], sc["onset"]
p = probs[:, SEIZURE]
n = len(starts)

# ---- playback state (reset whenever the selection changes)
sig = (c["model"], scenario, rec_type, int(seed))
S = st.session_state
if S.get("live_sig") != sig:
    S.update(live_sig=sig, live_k=None, live_play=False, live_toasted=False)
S.setdefault("live_k", None)
S.setdefault("live_play", False)


def _toggle():
    if S.live_play:
        S.live_play = False
    else:
        if S.live_k is None or S.live_k >= n:
            S.live_k, S.live_toasted = MIN_K, False
        S.live_play = True


def _restart():
    S.live_k, S.live_play, S.live_toasted = MIN_K, True, False


bp, br, _ = st.columns([1, 1, 5])
bp.button("Pause" if S.live_play else "Play", on_click=_toggle, type="primary", width="stretch",
          icon=":material/pause:" if S.live_play else ":material/play_arrow:")  # fmt: skip
br.button("Restart", on_click=_restart, width="stretch", icon=":material/replay:")


def stage():
    thr, consec = c["threshold"], c["consecutive"]
    k = S.live_k
    if S.live_play:
        k = (k or MIN_K) + STEP
        if k >= n:
            k, S.live_play = n, False
        S.live_k = k
    shown = n if k is None else k
    alarm = alarm_times(p[:shown], thr, consec)
    cur = float(p[shown - 1])

    if alarm is not None:
        ui.banner("bad", f"🚨 SEIZURE ALARM &nbsp;·&nbsp; P(seizure) = {cur:.2f}")
        if S.live_play and not S.get("live_toasted"):
            st.toast("Seizure alarm raised", icon="🚨")
            S.live_toasted = True
    elif k is None:
        ui.banner("idle", "Press Play to stream this recording")
    else:
        ui.banner("ok", f"✅ Monitoring &nbsp;·&nbsp; P(seizure) = {cur:.2f}")

    with st.container(border=True):
        ui.show_trace(signal, FS, starts, p, thr, k, onset, alarm)
        st.caption(f"{sc['note']}  Red shading = model's seizure probability per window; dashed amber = alarm threshold.")  # fmt: skip

    full_alarm = alarm_times(p, thr, consec)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Window", f"{shown} / {n}", border=True)
    m2.metric("P(seizure) now", f"{cur:.2f}", border=True)
    m3.metric("Peak so far", f"{float(p[:shown].max()):.2f}", border=True)
    if alarm is None:
        m4.metric("Alarm", "none yet" if k is not None else ("none" if full_alarm is None else "will fire"), border=True)
    elif onset is not None:
        m4.metric("Alarm delay", f"{(starts[alarm] + 178 - onset) / FS:.1f} s", help="Time from the true seizure onset to the alarm.", border=True)  # fmt: skip
    else:
        m4.metric("First alarm at", f"{(starts[alarm] + 178) / FS:.1f} s", border=True)
    if S.live_play is False and k is not None and k >= n:
        st.rerun()  # refresh the Play button label once playback finishes


run_every = DELAY[c["speed"]] if S.live_play else None
st.fragment(run_every=run_every)(stage)()

with st.expander("How to read this chart"):
    st.markdown(
        "- **Top:** the EEG signal (microvolts). Red shading shows how seizure-like the model thinks each 1-second window is.\n"
        "- **Bottom:** the seizure probability over time; the amber line is the alarm threshold.\n"
        "- The alarm fires when the probability stays above the threshold for the chosen number of windows in a row. "
        "Change these settings on the **Overview** page."
    )
