"""Model-agnostic explanation by OCCLUSION: hide part of the signal and see how much the
seizure probability drops. Big drop = that part of the signal mattered."""

import numpy as np


def occlusion_importance(predict_proba, x: np.ndarray, target: int = 0, win: int = 16, stride: int = 4):
    x = np.asarray(x, dtype=np.float32)
    starts = list(range(0, len(x) - win + 1, stride))
    batch = np.tile(x, (len(starts) + 1, 1))
    for row, s in enumerate(starts, start=1):
        batch[row, s : s + win] = x.mean()
    probs = predict_proba(batch)[:, target]
    drops = probs[0] - probs[1:]
    imp, cnt = np.zeros(len(x)), np.zeros(len(x))
    for s, d in zip(starts, drops, strict=True):
        imp[s : s + win] += d
        cnt[s : s + win] += 1
    return imp / np.maximum(cnt, 1), float(probs[0])


def sliding_probs(predict_proba, signal: np.ndarray, win: int = 178, hop: int = 89):
    """Probabilities for every window of a long trace: (window start sample, probs (n, 5))."""
    starts = np.arange(0, len(signal) - win + 1, hop)
    windows = np.stack([signal[s : s + win] for s in starts])
    return starts, predict_proba(windows)


def alarm_times(p_seizure: np.ndarray, threshold: float, consecutive: int = 2) -> int | None:
    """Index of the first window where the seizure probability stayed >= threshold for
    `consecutive` windows in a row (smoothing = fewer false alarms). None if no alarm."""
    run = 0
    for i, p in enumerate(p_seizure):
        run = run + 1 if p >= threshold else 0
        if run >= consecutive:
            return i
    return None
