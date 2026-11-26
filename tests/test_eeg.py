import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eeg.data import DEFAULT_PATH, load_dataset, split_by_recording  # noqa: E402
from eeg.explain import alarm_times, occlusion_importance  # noqa: E402
from eeg.features import FEATURE_NAMES, extract_features  # noqa: E402
from eeg.models import SoftVote  # noqa: E402


def test_features_shape_and_finite():
    X = np.random.default_rng(0).normal(size=(7, 178)) * 100
    F = extract_features(X)
    assert F.shape == (7, len(FEATURE_NAMES)) and np.isfinite(F).all()


def test_sine_power_lands_in_right_band():
    t = np.arange(178) / 173.61
    alpha = 100 * np.sin(2 * np.pi * 10 * t)[None]  # 10 Hz = alpha band
    delta = 100 * np.sin(2 * np.pi * 2 * t)[None]
    names = FEATURE_NAMES
    assert extract_features(alpha)[0, names.index("rel_alpha")] > 0.5
    assert extract_features(delta)[0, names.index("rel_delta")] > 0.5


def test_alarm_needs_consecutive_windows():
    p = np.array([0.1, 0.9, 0.1, 0.9, 0.95, 0.9])
    assert alarm_times(p, 0.5, consecutive=2) == 4
    assert alarm_times(p, 0.5, consecutive=1) == 1
    assert alarm_times(np.zeros(5), 0.5) is None


def test_occlusion_finds_the_informative_region():
    # toy "model": seizure probability depends only on the energy in samples 60..90
    def predict(X):
        p = np.clip((X[:, 60:90] ** 2).mean(axis=1) / 1e4, 0, 1)
        return np.stack([p, 1 - p], axis=1)

    x = np.zeros(178, dtype=np.float32)
    x[60:90] = 100
    imp, _ = occlusion_importance(predict, x, target=0)
    assert imp[60:90].mean() > 10 * np.abs(imp[:40]).mean() + 1e-6


def test_softvote_averages():
    class Fixed:
        def __init__(self, p):
            self.p = np.array(p)

        def predict_proba(self, X):
            return np.tile(self.p, (len(X), 1))

    sv = SoftVote({"a": Fixed([1, 0]), "b": Fixed([0, 1])})
    assert np.allclose(sv.predict_proba(np.zeros((2, 3))), 0.5)


@pytest.mark.skipif(not Path(DEFAULT_PATH).exists(), reason="dataset csv not in data/")
def test_split_has_no_recording_leakage_and_500_recordings():
    ds = load_dataset()
    assert len(set(ds.rec)) == 500 and len(ds) == 11500
    sp = split_by_recording(ds, 13)
    recs = {k: set(ds.rec[v]) for k, v in sp.items()}
    assert not (recs["train"] & recs["test"]) and not (recs["train"] & recs["val"])
    assert not (recs["val"] & recs["test"])
    assert sum(len(v) for v in sp.values()) == len(ds)
