# NeuroWatch: guide for AI assistants

ML lab project: EEG seizure detection (Bonn dataset). Pipeline in `scripts/train.py`, library in
`src/eeg/`, Streamlit app in `app/`. Numbers shown anywhere must come from `results/metrics.json`.
Never invent medical claims: it is a research demo, **not a medical device**.

## Commands
`python -m pytest -q` · `python scripts/train.py` · `python -m streamlit run app/app.py` ·
`python scripts/make_ppt.py`. Give the user one command per line, no shell prompt.

## UI design system (Streamlit 1.67, dark theme)
Do NOT invent new styles. Reuse the components in `app/ui.py` and native Streamlit widgets.

**Tokens** (defined once: `.streamlit/config.toml` + `app/ui.py::TOKENS`)
| token | value | use |
|---|---|---|
| bg / surface | #0b1020 / #131a2e | page / cards |
| primary (blue) | #5b8def | actions, EEG trace |
| danger (red) | #ff4b5c | seizure, alarm only |
| success (green) | #2ecc71 | "all clear" only |
| warn (amber) | #ffb020 | thresholds, low confidence |
| text / muted | #e6eaf5 / #8b95b3 | body / captions |
Colour has meaning: red = seizure, green = normal, amber = caution. Never use red for decoration.
Class colours (5 brain states) are fixed in `TOKENS["classes"]`.

**Layout**: left sidebar = vertical navigation via `st.navigation` (pages in `app/views/`).
Each page: `ui.page_header(title, subtitle)` → content in `st.container(border=True)` cards →
spacing from `st.columns` / `st.container`, never empty `st.write("")` hacks. Max 4 KPI cards per row
(`st.metric(border=True)`). Settings (model, threshold, smoothing, speed) live on the Overview page
in the Control Center and are read everywhere through `core.cfg()`.

**Components**: `ui.page_header`, `ui.section`, `ui.pill`, `ui.banner`, `ui.kpi_row`,
`ui.show_trace`, `ui.prob_bars`, `ui.mini_trace`, `ui.explain_chart`. Add a new component to `ui.py` first, then use it.

**Performance**: `@st.cache_resource` for models/data, `@st.cache_data` for per-selection
computation (`core.build_scenario`, occlusion), `st.fragment` for anything that reruns often
(live playback, explorer), settings changed through callbacks. No heavy work at page top level.

**Copy**: plain language for a non-expert audience; state limitations; no hype words.

## Visual QA (required for UI changes)
Run the app, screenshot each page with Playwright at 1440x900 and 390x844, fix spacing/overflow
one page at a time, re-screenshot. Do not rewrite the whole app for a local fix.
