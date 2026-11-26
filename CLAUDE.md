# NeuroWatch: guide for AI assistants

ML lab project: EEG seizure detection (Bonn dataset). Pipeline in `scripts/train.py`, library in
`src/eeg/`, Streamlit app in `app/`. Numbers shown anywhere must come from `results/metrics.json`.
Never invent medical claims: it is a research demo, **not a medical device**.

## Commands
`python -m pytest -q` · `python scripts/train.py` · `python -m streamlit run app/app.py` ·
`python scripts/make_ppt.py`. Give the user one command per line, no shell prompt.

## UI design system v3: editorial, soft charcoal (Streamlit 1.67)
Inspired by research-technology sites: huge tight display type, thin hairlines, square corners, whitespace.
Do NOT invent new styles. Reuse `app/ui.py` components and the tokens in `app/theme.css` (:root).

**Tokens** (source: `app/theme.css` :root; mirrored in `ui.TOKENS`, `visuals.py` and `.streamlit/config.toml`)
| token | value | use |
|---|---|---|
| bg / bg2 / surface | #0F1417 / #12181C / #161D22 | page / stage panels / popovers |
| line / line2 | #252E35 / #323D46 | hairlines / control borders |
| text / muted / dim | #F1F3F2 / #8B959D / #5F6A73 | body / captions / meta |
| peri | #9AA2FF | brand emphasis, EEG trace, active states |
| blue | #4A4FEE | the single primary button per screen |
| cyan | #7CC4D0 | normal / all-clear / thresholds |
| alert | #EA8472 | seizure and alarm ONLY |
Fonts: Inter Tight (display + UI; tight tracking on headings) and JetBrains Mono (numbers, timestamps).
Square corners everywhere (`baseRadius = "none"`). No glow, shadows or card fills except the scope stage.
Five brain-state colours: `TOKENS["classes"]` (seizure=alert, tumour=sand, healthy area=peri, eyes closed=cyan, eyes open=silver).

**Honesty rule**: decorative graphics are labelled. The hero brain is an *illustration* whose contour lines are
displaced by real held-out EEG (never a prediction); the Live monitor is a *replay*, not a live feed; the true
onset is only drawn once the replay reaches it. Never fake signals or numbers.

**Layout**: no sidebar. `app/app.py` builds a top bar (logo, keyed `st.page_link`s with an underline for the active
page, `nav_<slug>__active`) and a global **Settings** popover (model, alarm threshold, windows in a row, replay speed).
Settings live ONLY there and are read through `core.cfg()`. Pages (`app/views/`): Overview is minimal by design (hero,
3 numbers, a status strip); detail belongs on the other pages. Page header = `ui.page_head(kicker, title, lede)`;
sections are separated by whitespace and hairlines, not boxes.

**Graphics** (`app/visuals.py`): `logo_mark`, `brain_field`, `scope_png` (matplotlib: glow trace + probability +
real spectrogram, one time axis), `png_img`, `svg_img`. Charts in `ui.py` (Altair) all go through `ui.finish()`.
`st.html` strips inline `<svg>`, so SVG is embedded as an image (its CSS animation still runs). Fast-changing frames
are inlined as data URIs: Streamlit's media server deletes a frame before the browser fetches it.

**Live replay rules**: a frame takes ~0.3 s to render, so fragment ticks must be spaced wider (see `DELAY` / `STEP`
in `views/live.py`); Streamlit interrupts a fragment run that is still going when the next tick fires, and the
later elements would never draw. A finishing replay triggers exactly one `st.rerun()`.

**Styling hooks**: only `data-testid`, `role`, `st-key-*` classes. Prefix custom classes `nw-`. Minify CSS before
injecting (a blank line breaks a `<style>` block in markdown). Respect `prefers-reduced-motion`; keep focus outlines.

**Performance**: `@st.cache_resource` for models/data; `@st.cache_data` for per-selection work (`core.build_scenario`,
`segment_report`, `segment_psd`, `model_agreement`, `test_curves`); `st.fragment` for playback and the explorer.

## Visual QA (required for UI changes)
Screenshot every page with Playwright at 1440x900, 1280x800 and 390 px wide (use a tall viewport: widgets below the fold
are not rendered). Restart `streamlit run` after editing `ui.py`, `visuals.py` or `theme.css`. Verify interactions in a real
browser (settings, replay, upload valid / invalid / too-short files), not only with AppTest.
