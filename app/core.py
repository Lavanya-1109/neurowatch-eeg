"""Cached loading, cross-page settings and cached computations (no UI code here)."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from eeg.data import FS, SEIZURE, Dataset, load_dataset, recording_signal  # noqa: E402
from eeg.explain import alarm_times, occlusion_importance, sliding_probs  # noqa: E402
from eeg.models import PRETTY, load_models  # noqa: E402

REC_TYPES = {
    "Seizure": 0, "Interictal: tumour region": 1, "Interictal: healthy region": 2,
    "Healthy: eyes closed": 3, "Healthy: eyes open": 4,
}  # fmt: skip


@dataclass
class Runtime:
    models: dict
    ds: Dataset
    test_recs: list
    rec_class: dict
    metrics: dict


@st.cache_resource(show_spinner="Loading models and EEG data…")
def runtime() -> Runtime:
    models = load_models(ROOT / "models")
    ds = load_dataset()
    split = json.loads((ROOT / "models" / "split.json").read_text())
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    recs = split["test_recordings"]
    rec_class = {r: int(ds.y[np.where(ds.rec == r)[0][0]]) for r in recs}
    return Runtime(models, ds, recs, rec_class, metrics)


def ready() -> tuple[bool, str]:
    need = [ROOT / "models" / "split.json", ROOT / "results" / "metrics.json"]
    missing = [p.name for p in need if not p.exists()]
    try:
        load_dataset()
    except FileNotFoundError:
        missing.append("data/Epileptic Seizure Recognition.csv")
    return (not missing), ", ".join(missing)


# ------------------------------------------------------------ settings shared by all pages
def recommended_threshold(model_key: str) -> float:
    rt = runtime()
    thr = rt.metrics["models"].get(model_key, {}).get("binary", {}).get("at_chosen", {}).get("threshold", 0.5)
    return float(np.clip(thr, 0.02, 0.99))


def cfg() -> dict:
    """Settings dict kept in session_state (survives page changes; widgets are rebuilt from it)."""
    rt = runtime()
    c = st.session_state.setdefault("cfg", {})
    if "model" not in c:
        c["model"] = "ensemble" if "ensemble" in rt.models else rt.metrics["best_model"]
        c["consecutive"], c["speed"] = 2, "normal"
    c.setdefault("threshold", recommended_threshold(c["model"]))
    return c


def predict_fn():
    return runtime().models[cfg()["model"]].predict_proba


def model_name(key: str | None = None) -> str:
    return PRETTY[key or cfg()["model"]]


# ------------------------------------------------------------------- cached computations
@st.cache_data(show_spinner=False)
def build_scenario(model_key: str, scenario: str, rec_type: str, seed: int) -> dict:
    """The EEG trace for a demo scenario plus the model's window-by-window probabilities."""
    rt = runtime()
    if scenario == "stitched":
        healthy = [r for r in rt.test_recs if rt.rec_class[r] in (3, 4)]
        seiz = [r for r in rt.test_recs if rt.rec_class[r] == SEIZURE]
        r1, r2 = healthy[seed % len(healthy)], seiz[seed % len(seiz)]
        a, b = recording_signal(rt.ds, r1), recording_signal(rt.ds, r2)
        cut = 12 * 178
        signal, onset = np.concatenate([a[:cut], b[: 14 * 178]]), cut
        note = f"Healthy recording ({rec_name(rt, r1)}) followed by a seizure recording."
    else:
        pool = [r for r in rt.test_recs if rt.rec_class[r] == REC_TYPES[rec_type]]
        r = pool[seed % len(pool)]
        signal, onset, note = recording_signal(rt.ds, r), None, f"One {rec_type.lower()} recording."
    starts, probs = sliding_probs(rt.models[model_key].predict_proba, signal)
    return {"signal": signal.astype(np.float32), "onset": onset, "starts": starts, "probs": probs, "note": note}


def rec_name(rt: Runtime, r: int) -> str:
    from eeg.data import CLASS_NAMES

    return CLASS_NAMES[rt.rec_class[r]].lower()


def n_examples(scenario: str, rec_type: str) -> int:
    rt = runtime()
    if scenario == "stitched":
        return min(sum(c in (3, 4) for c in rt.rec_class.values()), sum(c == 0 for c in rt.rec_class.values()))
    return sum(c == REC_TYPES[rec_type] for c in rt.rec_class.values())


@st.cache_data(show_spinner=False)
def test_rows(class_idx: int | None) -> np.ndarray:
    rt = runtime()
    rows = np.where(np.isin(rt.ds.rec, rt.test_recs))[0]
    return rows if class_idx is None else rows[rt.ds.y[rows] == class_idx]


@st.cache_data(show_spinner=False)
def segment_report(model_key: str, row: int, target: int | None) -> dict:
    rt = runtime()
    x = rt.ds.X[row]
    fn = rt.models[model_key].predict_proba
    probs = fn(x[None])[0]
    tgt = int(probs.argmax()) if target is None else target
    imp, base = occlusion_importance(fn, x, target=tgt)
    return {"x": x, "probs": probs, "true": int(rt.ds.y[row]), "imp": imp, "base": base, "target": tgt}


@st.cache_data(show_spinner=False)
def class_examples(seed: int = 3) -> list[np.ndarray]:
    rt = runtime()
    rng = np.random.default_rng(seed)
    out = []
    for k in range(5):
        rows = test_rows(k)
        out.append(rt.ds.X[int(rng.choice(rows))])
    return out


__all__ = ["FS", "alarm_times"]
