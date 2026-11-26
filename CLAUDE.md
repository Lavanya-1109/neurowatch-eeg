# NeuroWatch: guide for AI assistants

ML lab project: EEG seizure detection (Bonn dataset). Pipeline in `scripts/train.py`, library in
`src/eeg/`, Streamlit app in `app/`. Numbers shown anywhere must come from `results/metrics.json`.
Never invent medical claims: it is a research demo, **not a medical device**.

## Commands
`python -m pytest -q` · `python scripts/train.py` · `python -m streamlit run app/app.py` ·
`python scripts/make_ppt.py`. Give the user one command per line, no shell prompt.

## UI design system: "Neural Signal Intelligence Console" (Streamlit 1.67, dark)
Do NOT invent new styles. Reuse `app/ui.py` components and the tokens in `app/theme.css` (:root).

**Tokens** (single source: `app/theme.css` :root, mirrored in `app/ui.py::TOKENS` and `.streamlit/config.toml`)
| token | value | use |
|---|---|---|
| bg / bg2 / panel / line | #080F1B / #0D1827 / #142438 / #263A50 | page / panels / inset surfaces / borders |
| teal | #54E4CF | primary accent, EEG traces, actions, active nav |
| lime | #C5F36A | normal / all-clear states, alarm threshold line |
| coral | #FF776F | seizure and alarm states ONLY |
| text / muted | #ECF3FA / #8FA3B9 | body / captions |
Fonts: Space Grotesk (headings, UI) + IBM Plex Mono (technical labels, numbers, timestamps).
Five brain-state colours are fixed in `TOKENS["classes"]`. Colour carries meaning: coral = seizure,
lime = normal, teal = signal. No extra glows, shadows or gradients (one subtle gradient in the hero only).

**Honesty rule**: decorative visuals must be labelled. Real EEG traces say "REAL EEG · held-out"; the
hero scan cursor is documented as decorative; the Live monitor is labelled a *replay*, not a live feed.
Never fake signals or numbers: all values come from `results/metrics.json` or the models.

**Shell**: `app/app.py` = custom branded sidebar rail (`st.navigation(position="hidden")` + keyed
`st.page_link`s with CSS-mask icons and a key-based active state `nav_<slug>__active`) + system status.
Pages live in `app/views/`. Shared settings (model, threshold, windows in a row, speed) are edited only
in the Overview "Control center" and read through `core.cfg()` (widgets rebuilt from the dict, so state
survives page changes).

**Components** (`app/ui.py`): `page_header`, `panel`/`scope_panel` (keyed containers), `panel_title`,
`kicker`, `chip`, `readout(s)`, `gauge`, `banner`, `notice`, `metric_card`, `leaderboard`, `flow`,
`bar_rows`, `hero_scope`, `montage`, charts: `show_trace`, `prob_bars`, `explain_chart`,
`compare_chart`, `curve_chart`, `confusion_chart`, `hbar_chart`; all charts go through `ui.finish()`.
HTML is rendered with `st.html` (`ui.html`). `st.html` strips inline `<svg>`, so SVG is embedded with
`ui.svg_img` (base64 image; its own CSS animation still runs). CSS is minified before injection
(a blank line would break a `<style>` block in markdown).

**Styling hooks**: only `data-testid`, `role`, and `st-key-*` classes (from container keys). Prefix
custom classes with `nw-`. Respect `prefers-reduced-motion`; keep focus outlines.

**Performance**: `@st.cache_resource` for models/data, `@st.cache_data` for per-selection work
(`core.build_scenario`, `core.segment_report`, `core.test_curves`), `st.fragment` for playback and the
explorer, callbacks for settings. The live replay advances 2 windows per tick; a finishing replay
triggers exactly one `st.rerun()`.

**Copy**: plain language for a non-expert audience; state limitations; no hype words.

## Visual QA (required for UI changes)
Run the app and screenshot each page with Playwright at 1440, 1280 and 390 px wide (use a tall viewport,
widgets below the fold are not rendered). Fix spacing/overflow one page at a time. Always restart
`streamlit run` after editing `app/ui.py` or `theme.css` before re-screenshotting.
