import streamlit as st

import core
import ui
import visuals
from eeg.data import FS
from eeg.models import PRETTY

rt, c = core.runtime(), core.cfg()
M = rt.metrics
mm = M["models"][c["model"]]
bc = mm["binary"]["at_chosen"]
SPACE = '<div style="height:{}rem"></div>'

# ================================================================== HERO
left, right = st.columns([1.08, 1], gap="large", vertical_alignment="center")
with left:
    ui.html("""
    <div class="nw-rise">
      <div class="nw-kicker">NeuroWatch / EEG seizure detection / Research</div>
      <h1 class="nw-display">Listening to<br>the brain.<br>Flagging seizures.<br><span class="a">Showing its doubt.</span></h1>
      <p class="nw-lede">NeuroWatch reads EEG one second at a time, estimates how likely a seizure is, and says so when it is unsure.
      Built and tested on real recordings the models never saw.</p>
    </div>""")
    ui.html(SPACE.format(2))
    a, b, d = st.columns([1.05, 1.05, 1.0], gap="small", vertical_alignment="center")
    with a, st.container(key="cta_primary"):
        st.page_link("views/live.py", label="Open monitor", icon=":material/arrow_outward:")
    with b, st.container(key="cta_explore"):
        st.page_link("views/explorer.py", label="Explore data", icon=":material/arrow_outward:")
    with d, st.container(key="cta_text"):
        st.page_link("views/upload.py", label="Upload EEG", icon=":material/arrow_outward:")
with right:
    ex = core.hero_examples()
    ui.html(visuals.brain_field(ex["healthy"], ex["seizure"]))
    ui.html('<div class="nw-note" style="margin-top:.6rem">Illustration. Each line is displaced by real held-out EEG: healthy on the left, a seizure recording on the right. It is not a prediction.</div>')

ui.html(f'<div class="nw-tags" style="margin-top:3rem"><span>Real EEG</span><span>Held-out evaluation</span><span>Calibrated probabilities</span><span>{FS:.2f} Hz single channel</span></div>')

# ================================================================== PERFORMANCE
ui.eyebrow(f"Performance · {PRETTY[c['model']]} · {M['split_recordings']['test']} recordings never seen in training")
ui.spec_row([
    ("Seizure ROC-AUC", f"{mm['binary']['roc_auc']:.3f}", "", "How reliably a seizure window is ranked above a normal one.", "",
     "Chance that a random seizure window scores higher than a random normal window. 1.0 is perfect."),
    ("Sensitivity", f"{bc['sensitivity'] * 100:.1f}", "%", f"{bc['tp']} of {bc['tp'] + bc['fn']} seizure windows were caught.", "",
     "Share of seizure windows caught (recall). Missing a seizure is the costly error."),
    ("Specificity", f"{bc['specificity'] * 100:.1f}", "%", f"{bc['tn']} of {bc['tn'] + bc['fp']} normal windows were left alone.", "",
     "Share of normal windows correctly passed. Low specificity means false alarms."),
])

# ================================================================== STATUS
ui.html(SPACE.format(4.5))
ui.status_row([
    ("Model", f'<span class="nw-dot"></span>{ui.esc(PRETTY[c["model"]])}'),
    ("Alarm rule", f'P ≥ {c["threshold"]:.2f} · {c["consecutive"]} in a row'),
    ("Data", f'{M["n_segments"]:,} segments · {M["n_recordings"]} recordings'),
    ("Evaluation", "split by recording · test set used once"),
])
ui.html('<div class="nw-note" style="margin-top:1.2rem">Change the model, threshold and replay speed any time from <b>Settings</b> in the top bar. Detailed results are in <b>Model report</b>.</div>')
