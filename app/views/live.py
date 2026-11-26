import streamlit as st

import core
import ui
import visuals
from eeg.data import FS, SEIZURE
from eeg.explain import alarm_times

c = core.cfg()
S = st.session_state
MIN_K = 6  # windows shown when playback starts
# A frame takes ~0.3 s to render, so ticks must be spaced wider than that: Streamlit interrupts a fragment
# run that is still going when the next tick fires, and the later elements would never be drawn.
DELAY = {"slow": 1.2, "normal": 0.8, "fast": 0.6}
STEP = {"slow": 2, "normal": 3, "fast": 5}  # windows revealed per tick

ui.page_head("Live monitor", 'Watch the signal.<br><span class="a">Watch the model.</span>',
             "A replay of real, unseen recordings, window by window. The model's seizure probability and a time–frequency view appear as the signal arrives.",
             ui.chip("Replay · not a live feed", "peri"))  # fmt: skip

# ---- selection bar (single thin row)
S.setdefault("live_seed", 0)
with st.container(key="livebar"):
    a, b, d, e, f, g = st.columns([1.9, 1.5, 0.95, 0.8, 0.8, 0.9], gap="small", vertical_alignment="bottom")
    scenario_label = a.segmented_control("Scenario", ["Healthy → Seizure", "Single recording"], default="Healthy → Seizure", key="live_scenario",
                                         help="Healthy → Seizure joins two real recordings, so the true onset is known.") or "Healthy → Seizure"  # fmt: skip
    scenario = "stitched" if scenario_label.startswith("Healthy") else "single"
    rec_type = "Seizure"
    if scenario == "single":
        rec_type = b.selectbox("Recording type", list(core.REC_TYPES), key="live_type")
    n_ex = max(core.n_examples(scenario, rec_type), 1)
    S.live_seed = int(S.live_seed) % n_ex
    d.markdown(f'<div class="nw-cap" style="padding-bottom:.55rem">Example <b class="nw-mono">{S.live_seed + 1}</b> of {n_ex}</div>', unsafe_allow_html=True)

    def _step(delta):
        S.live_seed = (int(S.live_seed) + delta) % n_ex

    e.button("← Prev", on_click=_step, args=(-1,), width="stretch")
    f.button("Next →", on_click=_step, args=(1,), width="stretch")

seed = int(S.live_seed)
sc = core.build_scenario(c["model"], scenario, rec_type, seed)
starts, probs, signal, onset, spec = sc["starts"], sc["probs"], sc["signal"], sc["onset"], sc["spec"]
p = probs[:, SEIZURE]
n = len(starts)

# ---- playback state (reset whenever the selection changes)
sig = (c["model"], scenario, rec_type, seed)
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


with g:
    st.button("Pause" if S.live_play else "Play", on_click=_toggle, type="primary", width="stretch",
              icon=":material/pause:" if S.live_play else ":material/play_arrow:")  # fmt: skip


def tc(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def stage():
    thr, consec = c["threshold"], c["consecutive"]
    k = S.live_k
    just_finished = False
    if S.live_play:
        k = (k or MIN_K) + STEP[c["speed"]]
        if k >= n:
            k, S.live_play, just_finished = n, False, True
        S.live_k = k
    shown = n if k is None else k
    alarm = alarm_times(p[:shown], thr, consec)
    cur = float(p[shown - 1])
    t_now = (starts[shown - 1] + 178) / FS
    S.alarm_state = "alert" if alarm is not None else ("ok" if k is not None else S.get("alarm_state", "armed"))

    if alarm is not None:
        ui.line_status("alert", "Seizure alarm", f"P(seizure) {cur:.2f}")
        if S.live_play and not S.get("live_toasted"):
            st.toast("Seizure alarm raised", icon="🚨")
            S.live_toasted = True
    elif k is None:
        ui.line_status("", "Ready. Press Play to replay this recording.", f"{n} windows")
    else:
        ui.line_status("ok", "Monitoring", f"P(seizure) {cur:.2f}")

    png = visuals.scope_png(signal, FS, starts, p, thr, k, onset, alarm, spec)
    with st.container(key="scope_stage"):
        ui.html(ui.stage_head(f"EEG · single channel · {FS:.2f} Hz", f"T {tc(t_now)} / {tc(len(signal) / FS)}"))
        ui.html(visuals.png_img(png, "EEG trace, seizure probability and spectrogram"))
    ui.html(f'<div class="nw-note" style="margin:.7rem 0 2.4rem">{sc["note"]} Top: the signal, shaded by the model\'s seizure probability. Middle: P(seizure) against the alarm threshold. Bottom: power by frequency band (δ θ α β) from the same signal.</div>')

    full_alarm = alarm_times(p, thr, consec)
    if alarm is None:
        alarm_cell = ("Alarm", "—", "", "not raised yet" if k is not None else ("none in this recording" if full_alarm is None else "will be raised"), "")
    elif onset is not None:
        alarm_cell = ("Alarm delay", f"{(starts[alarm] + 178 - onset) / FS:.1f}", "s", "After the true onset.", "alert")
    else:
        alarm_cell = ("First alarm", f"{(starts[alarm] + 178) / FS:.1f}", "s", "", "alert")
    left, right = st.columns([2.6, 1.3], gap="large")
    with left:
        ui.spec_row([
            ("P(seizure) now", f"{cur:.2f}", "", f"threshold {thr:.2f} · {consec} in a row", "alert" if cur >= thr else "cyan"),
            ("Peak so far", f"{float(p[:shown].max()):.2f}", "", "", "alert" if p[:shown].max() >= thr else ""),
            ("Window", f"{shown}", f"/ {n}", "overlapping 1 s windows"),
            alarm_cell,
        ], tight=True)
    with right:
        ev = ['<div><span>00:00.0</span><b>Replay started</b></div>']
        if onset is not None and t_now >= onset / FS:
            ev.append(f'<div><span>{tc(onset / FS)}</span><b>True seizure onset</b></div>')
        if alarm is not None:
            ev.append(f'<div class="alert"><span>{tc((starts[alarm] + 178) / FS)}</span><b>Alarm raised</b></div>')
        ui.html(f'<div class="nw-kicker muted" style="padding-top:1.2rem;border-top:1px solid var(--line)">Event log</div><div class="nw-log">{"".join(ev)}</div>')
    if just_finished:
        st.rerun()  # refresh the Play button label once playback finishes (one-shot, no loop)


st.fragment(run_every=DELAY[c["speed"]] if S.live_play else None)(stage)()

# ---- scrub (only while paused / finished, so it never fights the playback loop)
if not S.live_play:
    shown_now = n if S.live_k is None else min(S.live_k, n)
    key = f"pos_{shown_now}_{S.live_sig}"

    def _scrub():
        S.live_k, S.live_play = int(S[key]), False

    st.slider("Scrub through the recording · window", MIN_K, n, shown_now, key=key, on_change=_scrub,
              help="Move to any point of the replay. Playback pauses.")  # fmt: skip
    st.button("Restart replay", on_click=_restart, icon=":material/replay:")
