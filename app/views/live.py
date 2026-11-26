import streamlit as st

import core
import ui
from eeg.data import FS, SEIZURE
from eeg.explain import alarm_times

c = core.cfg()
S = st.session_state
T = ui.T
MIN_K = 6  # windows shown when playback starts
DELAY = {"slow": 0.6, "normal": 0.3, "fast": 0.15}
STEP = 2  # windows revealed per tick (1 s of signal): fewer, lighter frames keep the browser in sync

ui.page_header("Signal · replay", "Live monitor",
               "Replays real, unseen EEG recordings window by window and shows how the model reacts.",
               ui.chip("replay of real recordings · not a live feed", "teal"))  # fmt: skip

# ---- instrument bar
with ui.panel("livebar"):
    a, b, d, e, f = st.columns([2.1, 1.5, 0.75, 0.75, 0.8], gap="small", vertical_alignment="bottom")
    scenario_label = a.segmented_control("Scenario", ["Healthy → Seizure", "Single recording"], default="Healthy → Seizure",
                                         key="live_scenario", help="Healthy → Seizure joins two real recordings so the true onset is known.") or "Healthy → Seizure"  # fmt: skip
    scenario = "stitched" if scenario_label.startswith("Healthy") else "single"
    rec_type = "Seizure"
    if scenario == "single":
        rec_type = b.selectbox("Recording type", list(core.REC_TYPES), key="live_type")
    else:
        b.caption("12 s healthy recording, then a seizure recording.")
    seed = d.number_input("Example", 0, max(core.n_examples(scenario, rec_type) - 1, 0), 0, key="live_seed",
                          help="Different held-out recordings.")  # fmt: skip

sc = core.build_scenario(c["model"], scenario, rec_type, int(seed))
starts, probs, signal, onset = sc["starts"], sc["probs"], sc["signal"], sc["onset"]
p = probs[:, SEIZURE]
n = len(starts)

# ---- playback state (reset whenever the selection changes)
sig = (c["model"], scenario, rec_type, int(seed))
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


e.button("Pause" if S.live_play else "Play", on_click=_toggle, type="primary", width="stretch",
         icon=":material/pause:" if S.live_play else ":material/play_arrow:")  # fmt: skip
f.button("Restart", on_click=_restart, width="stretch", icon=":material/replay:")


def tc(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def stage():
    thr, consec = c["threshold"], c["consecutive"]
    k = S.live_k
    just_finished = False
    if S.live_play:
        k = (k or MIN_K) + STEP
        if k >= n:
            k, S.live_play, just_finished = n, False, True
        S.live_k = k
    shown = n if k is None else k
    alarm = alarm_times(p[:shown], thr, consec)
    cur = float(p[shown - 1])
    t_now = (starts[shown - 1] + 178) / FS
    S.alarm_state = "alert" if alarm is not None else ("ok" if k is not None else S.get("alarm_state", "armed"))

    main, side = st.columns([3.2, 1], gap="medium")
    with main, ui.scope_panel("main"):
        ui.html(f"""<div class="nw-panelhead"><div class="nw-kicker teal">CH 1 · single-channel EEG · {FS:.2f} Hz</div>
        <div class="nw-mono" style="font-size:.85rem;color:var(--muted)">T <span style="color:var(--text)">{tc(t_now)}</span> / {tc(len(signal) / FS)}</div></div>""")
        if alarm is not None:
            ui.banner("alert", "SEIZURE ALARM", f"P(seizure) {cur:.2f}")
            if S.live_play and not S.get("live_toasted"):
                st.toast("Seizure alarm raised", icon="🚨")
                S.live_toasted = True
        elif k is None:
            ui.banner("idle", "READY · press Play to replay this recording", f"{n} windows")
        else:
            ui.banner("ok", "MONITORING", f"P(seizure) {cur:.2f}")
        ui.show_trace(signal, FS, starts, p, thr, k, onset, alarm)
        ui.html(f'<div class="nw-note">{sc["note"]} Coral shading = the model\'s seizure probability per window. Dashed lime line = alarm threshold ({thr:.2f}).</div>')
    with side:
        with ui.panel("prob"):
            ui.kicker("P(seizure) now")
            tone = "var(--coral)" if cur >= thr else "var(--lime)"
            ui.html(f'<div class="nw-big" style="color:{tone};margin:.5rem 0 .7rem">{cur:.2f}</div>{ui.gauge(cur, thr, T["coral"] if cur >= thr else T["lime"])}'
                    f'<div class="nw-cap nw-mono" style="margin-top:.45rem">threshold {thr:.2f} · {consec} in a row</div>')
        full_alarm = alarm_times(p, thr, consec)
        ui.html(ui.readout("Window", f"{shown}", f"/ {n}"))
        ui.html(ui.readout("Peak so far", f"{float(p[:shown].max()):.2f}", tone="alert" if p[:shown].max() >= thr else ""))
        if alarm is None:
            ui.html(ui.readout("Alarm", "none yet" if k is not None else ("none" if full_alarm is None else "will fire")))
        elif onset is not None:
            ui.html(ui.readout("Alarm delay", f"{(starts[alarm] + 178 - onset) / FS:.1f}", "s", "alert", "Time from the true seizure onset (stitch point) to the alarm."))
        else:
            ui.html(ui.readout("First alarm at", f"{(starts[alarm] + 178) / FS:.1f}", "s", "alert"))
        with ui.panel("log"):
            ui.kicker("Event log")
            ev = ['<div><span>00:00.0</span><b>Replay started</b></div>']
            if onset is not None and t_now >= onset / FS:
                ev.append(f'<div><span>{tc(onset / FS)}</span><b>True seizure onset</b></div>')
            if alarm is not None:
                ev.append(f'<div class="alert"><span>{tc((starts[alarm] + 178) / FS)}</span><b>ALARM raised</b></div>')
            ui.html(f'<div class="nw-log" style="margin-top:.5rem">{"".join(ev)}</div>')
    if just_finished:
        st.rerun()  # refresh the Play button label once playback finishes (one-shot, no loop)


st.fragment(run_every=DELAY[c["speed"]] if S.live_play else None)(stage)()

with st.expander("How to read this screen"):
    st.markdown(
        "- **Top trace:** the EEG signal in microvolts. Coral shading shows how seizure-like the model thinks each 1-second window is.\n"
        "- **Lower strip:** the seizure probability over time; the lime line is the alarm threshold.\n"
        "- The alarm fires when the probability stays above the threshold for the chosen number of windows in a row. "
        "Change these settings in the **Control center** on the Overview page.\n"
        "- This is a **replay of real recordings the models never saw**, not a live measurement."
    )
