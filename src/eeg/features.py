"""Hand-crafted EEG features: time-domain statistics + frequency-band power.

Why: classical clinicians' features (brain-wave bands, signal energy, line length) are
interpretable and strong. They are also the baseline the deep model has to beat.
"""

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from eeg.data import FS

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 60)}
FEATURE_NAMES = [
    "mean", "std", "min", "max", "peak_to_peak", "rms", "skewness", "kurtosis", "line_length",
    "zero_cross_rate", "hjorth_mobility", "hjorth_complexity", "log_total_power",
    *[f"rel_{b}" for b in BANDS], "spectral_entropy", "peak_freq",
]  # fmt: skip


def extract_features(X: np.ndarray) -> np.ndarray:
    """(n, 178) raw segments -> (n, 20) feature matrix."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    eps = 1e-9
    dx, ddx = np.diff(X, axis=1), np.diff(X, n=2, axis=1)
    centred = X - X.mean(axis=1, keepdims=True)
    var, var_d, var_dd = X.var(axis=1) + eps, dx.var(axis=1) + eps, ddx.var(axis=1) + eps
    mobility = np.sqrt(var_d / var)
    complexity = np.sqrt(var_dd / var_d) / mobility
    zero_cross = (np.diff(np.sign(centred), axis=1) != 0).mean(axis=1)

    freqs, psd = welch(X, fs=FS, nperseg=64, noverlap=32, nfft=256, axis=1)
    keep = (freqs >= 0.5) & (freqs <= 60)
    f, p = freqs[keep], psd[:, keep] + eps
    total = p.sum(axis=1)
    rel = np.stack([p[:, (f >= lo) & (f < hi)].sum(axis=1) / total for lo, hi in BANDS.values()], 1)
    pn = p / total[:, None]
    entropy = -(pn * np.log2(pn)).sum(axis=1) / np.log2(pn.shape[1])

    cols = [
        X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1), np.ptp(X, axis=1),
        np.sqrt((X**2).mean(axis=1)), skew(X, axis=1), kurtosis(X, axis=1),
        np.abs(dx).sum(axis=1), zero_cross, mobility, complexity, np.log10(total),
        *rel.T, entropy, f[p.argmax(axis=1)],
    ]  # fmt: skip
    out = np.stack(cols, axis=1)
    return np.nan_to_num(out).astype(np.float32)
