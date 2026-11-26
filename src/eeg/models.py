"""Classical (feature-based) models as sklearn Pipelines, plus loading everything saved."""

from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from eeg.features import extract_features


def feature_models(seed: int = 13) -> dict:
    feats = lambda: FunctionTransformer(extract_features)  # noqa: E731
    return {
        "logreg": make_pipeline(feats(), StandardScaler(), LogisticRegression(max_iter=3000)),
        "random_forest": make_pipeline(
            feats(), RandomForestClassifier(400, n_jobs=-1, random_state=seed)
        ),
        "grad_boosting": make_pipeline(
            feats(), HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=seed)
        ),
    }


class SoftVote:
    """Ensemble: average the class probabilities of several models (often beats each member)."""

    name = "ensemble"

    def __init__(self, members: dict):
        self.members = members

    def predict_proba(self, X):
        return sum(m.predict_proba(X) for m in self.members.values()) / len(self.members)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


PRETTY = {"logreg": "Logistic Regression", "random_forest": "Random Forest",
          "grad_boosting": "Gradient Boosting", "cnn": "1D CNN (deep learning)", "ensemble": "Ensemble (soft vote)"}  # fmt: skip


def load_models(models_dir: Path) -> dict:
    models = {}
    for p in sorted(Path(models_dir).glob("*.joblib")):
        if p.stem in PRETTY:
            models[p.stem] = joblib.load(p)
    cnn = Path(models_dir) / "cnn.pt"
    if cnn.exists():
        try:
            from eeg.cnn import CNNClassifier

            models["cnn"] = CNNClassifier.load(cnn)
        except ImportError:
            pass  # torch not installed: the demo still works with the classical models
    if len(models) >= 2:
        models["ensemble"] = SoftVote({k: v for k, v in models.items() if k != "ensemble"})
    return models
