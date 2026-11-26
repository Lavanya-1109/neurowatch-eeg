"""NeuroWatch entry point.  Run:  python -m streamlit run app/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import core  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="NeuroWatch · Neural Signal Intelligence", page_icon="🧠", layout="wide",
                   initial_sidebar_state="auto")  # fmt: skip
ui.inject_css()

ok, missing = core.ready()
if not ok:
    ui.brand()
    ui.notice("error", "Setup is not finished", f"Missing: {missing}. Put Epileptic Seizure Recognition.csv in data/, "
              "run `python scripts/train.py`, then reload this page.")  # fmt: skip
    st.stop()

PAGES = [  # (slug used for CSS icon + key, page)
    ("overview", st.Page("views/overview.py", title="Overview", default=True)),
    ("live", st.Page("views/live.py", title="Live monitor")),
    ("explorer", st.Page("views/explorer.py", title="Segment explorer")),
    ("upload", st.Page("views/upload.py", title="Upload EEG")),
    ("report", st.Page("views/report.py", title="Model report")),
]
nav = st.navigation([p for _, p in PAGES], position="hidden")

with st.sidebar:
    ui.brand()
    ui.side_section("Navigate")
    for slug, page in PAGES:
        active = page.url_path == nav.url_path
        with st.container(key=f"nav_{slug}{'__active' if active else ''}"):
            st.page_link(page, label=page.title)
    ui.side_section("System status")
    c = core.cfg()
    ui.sidebar_status(core.model_name(), len(core.runtime().models), c["threshold"], c["consecutive"],
                      st.session_state.get("alarm_state", "armed"))  # fmt: skip
    ui.html('<div class="nw-note" style="margin:1rem .4rem 0">Research demo on a public dataset.<br>Not a medical device.</div>')

nav.run()
