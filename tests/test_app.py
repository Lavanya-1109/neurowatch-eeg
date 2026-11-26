"""Smoke + interaction tests: every page renders and the shared settings keep working."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READY = (ROOT / "models" / "split.json").exists() and any((ROOT / "data").glob("*.csv"))
pytestmark = pytest.mark.skipif(not READY, reason="run scripts/train.py first (needs data + models)")

PAGES = ["views/overview.py", "views/live.py", "views/explorer.py", "views/upload.py", "views/report.py"]


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240).run()


def _errors(at):
    return [str(e.value) for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app()
    if page != PAGES[0]:
        at = at.switch_page(page).run()
    assert not _errors(at)


def test_threshold_setting_is_shared_across_pages():
    at = _app()
    at.slider(key="w_thr").set_value(0.33).run()
    at = at.switch_page("views/live.py").run()
    assert not _errors(at)
    assert abs(at.session_state["cfg"]["threshold"] - 0.33) < 1e-6


def test_model_switch_resets_threshold_and_every_page_still_renders():
    at = _app()
    at.selectbox(key="w_model").select("random_forest").run()
    cfg = at.session_state["cfg"]
    assert cfg["model"] == "random_forest"
    from importlib import import_module

    import json

    rec = json.loads((ROOT / "results" / "metrics.json").read_text())["models"]["random_forest"]["binary"]["at_chosen"]["threshold"]
    assert abs(cfg["threshold"] - max(0.02, min(0.99, rec))) < 1e-6
    for page in PAGES[1:]:
        at = at.switch_page(page).run()
        assert not _errors(at), page
    assert import_module  # keep linters quiet about the local import


def test_playback_controls_and_upload_sample():
    at = _app().switch_page("views/live.py").run()
    [b for b in at.button if b.label == "Play"][0].click().run()
    assert not _errors(at)
    assert at.session_state["live_play"] is True
    at = at.switch_page("views/upload.py").run()
    [b for b in at.button if "seizure sample" in b.label][0].click().run()
    assert not _errors(at)
    assert at.session_state["up_sample"][0].startswith("Sample: seizure")
