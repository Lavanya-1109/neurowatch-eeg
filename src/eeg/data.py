"""Loading the Bonn / UCI "Epileptic Seizure Recognition" EEG dataset (the Kaggle copy).

11,500 rows = 500 recordings x 23 one-second segments; each segment is 178 samples
(sampling rate ~173.61 Hz). Class codes in the CSV are 1..5; we use 0..4 with 0 = SEIZURE.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FS = 173.61  # Hz (Andrzejak et al. 2001)
N_SAMPLES = 178
SEIZURE = 0
CLASS_NAMES = {
    0: "Seizure (ictal)",
    1: "Interictal: tumour region",
    2: "Interictal: healthy region",
    3: "Healthy: eyes closed",
    4: "Healthy: eyes open",
}
SHORT_NAMES = ["Seizure", "Tumour area", "Healthy area", "Eyes closed", "Eyes open"]
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "Epileptic Seizure Recognition.csv"


@dataclass
class Dataset:
    X: np.ndarray  # (n, 178) float32, raw microvolt-like units
    y: np.ndarray  # (n,) 0..4, 0 = seizure
    rec: np.ndarray  # (n,) recording id 0..499 (all 23 segments of a recording share it)
    chunk: np.ndarray  # (n,) position 1..23 of the segment inside its recording

    def __len__(self) -> int:
        return len(self.y)


def load_dataset(path: Path | str = DEFAULT_PATH) -> Dataset:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put the Kaggle file 'Epileptic Seizure Recognition.csv' in neuro-eeg/data/"
        )
    df = pd.read_csv(path)
    ids = df.iloc[:, 0].astype(str)
    feature_cols = [f"X{i}" for i in range(1, N_SAMPLES + 1)]
    y = df["y"].to_numpy() - 1
    chunk = ids.str.extract(r"^X(\d+)\.")[0].astype(int).to_numpy()
    # Recording key = class + the id suffix. The class is part of the key because the
    # source ids repeat across classes; this gives exactly 500 recordings of 23 segments.
    key = df["y"].astype(str) + "|" + ids.str.replace(r"^X\d+\.", "", regex=True)
    rec = pd.factorize(key)[0]
    return Dataset(df[feature_cols].to_numpy(np.float32), y.astype(int), rec, chunk)


def split_by_recording(
    ds: Dataset, seed: int = 13, frac: tuple[float, float, float] = (0.6, 0.2, 0.2)
) -> dict[str, np.ndarray]:
    """Train/val/test split where WHOLE RECORDINGS go to exactly one part (stratified by class).

    Segments cut from one recording look alike, so splitting random rows would put near-copies
    of the same brain activity in train and test and inflate the score (data leakage).
    """
    rng = np.random.default_rng(seed)
    part_of = {}
    for cls in np.unique(ds.y):
        recs = rng.permutation(np.unique(ds.rec[ds.y == cls]))
        a, b = int(len(recs) * frac[0]), int(len(recs) * (frac[0] + frac[1]))
        for name, chosen in zip(("train", "val", "test"), (recs[:a], recs[a:b], recs[b:]), strict=True):
            for r in chosen:
                part_of[r] = name
    names = np.array([part_of[r] for r in ds.rec])
    split = {n: np.where(names == n)[0] for n in ("train", "val", "test")}
    sets = {n: set(ds.rec[i]) for n, i in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    return split


def recording_signal(ds: Dataset, rec_id: int) -> np.ndarray:
    """All segments of one recording in time order, joined into one ~23.6 s trace."""
    idx = np.where(ds.rec == rec_id)[0]
    idx = idx[np.argsort(ds.chunk[idx])]
    return ds.X[idx].reshape(-1)
