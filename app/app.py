"""NeuroWatch entry point.  Run:  python -m streamlit run app/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

import core  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="NeuroWatch · EEG seizure detection", page_icon="🧠", layout="wide")
ui.inject_css()

ok, missing = core.ready()
if not ok:
    st.title("🧠 NeuroWatch")
    st.error(f"Setup is not finished. Missing: {missing}")
    st.markdown("1. Put `Epileptic Seizure Recognition.csv` in `data/`\n2. Run `python scripts/train.py`\n3. Reload this page")  # fmt: skip
    st.stop()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("views/live.py", title="Live monitor", icon=":material/monitor_heart:"),
    st.Page("views/explorer.py", title="Segment explorer", icon=":material/search_insights:"),
    st.Page("views/upload.py", title="Upload EEG", icon=":material/upload_file:"),
    st.Page("views/report.py", title="Model report", icon=":material/analytics:"),
]
nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.divider()
    c = core.cfg()
    st.caption("ACTIVE MODEL")
    st.markdown(f"**{core.model_name()}**")
    st.markdown(
        ui.pill(f"alarm ≥ {c['threshold']:.2f}", "warn") + ui.pill(f"{c['consecutive']} in a row", "info"),
        unsafe_allow_html=True,
    )
    st.page_link("views/overview.py", label="Change settings", icon=":material/tune:")
    st.divider()
    st.caption("Research demo on a public dataset. **Not a medical device.**")

nav.run()
