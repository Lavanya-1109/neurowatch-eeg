"""Smoke tests: every page of the Streamlit app renders without an exception."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READY = (ROOT / "models" / "split.json").exists() and any((ROOT / "data").glob("*.csv"))
pytestmark = pytest.mark.skipif(not READY, reason="run scripts/train.py first (needs data + models)")


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()


@pytest.mark.parametrize("page", ["views/overview.py", "views/live.py", "views/explorer.py",
                                  "views/upload.py", "views/report.py"])
def test_page_renders(page):
    at = _app()
    if page != "views/overview.py":
        at = at.switch_page(page).run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_threshold_setting_is_shared_across_pages():
    at = _app()
    at.slider(key="w_thr").set_value(0.33).run()
    at = at.switch_page("views/live.py").run()
    assert not at.exception
    assert abs(at.session_state["cfg"]["threshold"] - 0.33) < 1e-6
