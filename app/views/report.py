import json

import streamlit as st

import core
import ui
from eeg.models import PRETTY

rt = core.runtime()
M = rt.metrics
FIG = core.ROOT / "figures"
ui.page_header("Model report", "How the models were built, tested and where they fail. Every number comes from results/metrics.json.", "📊")  # fmt: skip

best = M["best_model"]
mb = M["models"][best]
ui.kpi_row([
    ("Best model (validation)", PRETTY[best].split(" (")[0], None),
    ("Seizure ROC-AUC", f"{mb['binary']['roc_auc']:.3f}", None),
    ("Test recordings", f"{M['split_recordings']['test']}", "Never used for training or tuning."),
    ("Training recordings", f"{M['split_recordings']['train']}", None),
])  # fmt: skip

t1, t2, t3, t4, t5 = st.tabs(["Comparison", "Seizure detection", "Where it fails", "Trust & explainability", "Method"])


def fig(name, caption=None):
    with st.container(border=True):
        st.image(str(FIG / name), width="stretch")
        if caption:
            st.caption(caption)


with t1:
    a, b = st.columns(2)
    with a:
        fig("05_model_comparison.png", "5-state macro-F1 and seizure ROC-AUC on unseen recordings.")
    with b:
        fig("03_leakage.png", "Same model, different split: holding out whole recordings gives the honest score.")
    st.download_button("Download metrics.json", json.dumps(M, indent=2), "metrics.json", icon=":material/download:")
with t2:
    a, b = st.columns([1.7, 1])
    with a:
        fig("06_roc_pr.png", "ROC and precision-recall curves, seizure vs everything else.")
    with b:
        fig("08_confusion_binary.png", "Operating point chosen on validation data.")
    bc = mb["binary"]["at_chosen"]
    st.info(f"Per 1-second window: sensitivity {bc['sensitivity']:.1%}, specificity {bc['specificity']:.1%}, precision {bc['precision']:.2f}. "
            "The live monitor requires several suspicious windows in a row to cut false alarms.", icon=":material/info:")  # fmt: skip
with t3:
    a, b = st.columns([1, 1])
    with a:
        fig("07_confusion_5class.png", "Seizures are rarely confused; tumour vs healthy region and eyes open vs closed are the hard pairs.")
    with b:
        fig("01_eda_examples.png", "Example segment of each brain state.")
with t4:
    a, b = st.columns(2)
    with a:
        fig("09_calibration_selective.png", "Calibration (left) and selective prediction: abstaining when unsure (right).")
    with b:
        fig("11_occlusion.png", "Occlusion explanation of a seizure segment.")
    fig("10_feature_importance.png", "Permutation importance of the hand-made features (Random Forest).")
with t5:
    fig("00_pipeline.png", "The ML pipeline.")
    st.markdown(
        "- **Data:** Bonn EEG, 11,500 one-second segments from 500 recordings, 5 balanced classes.\n"
        "- **Split:** by recording (300 / 100 / 100) so near-identical segments never leak between train and test.\n"
        "- **Models:** Logistic Regression, Random Forest, Gradient Boosting on 19 features; 1D CNN on the raw signal; soft-vote ensemble.\n"
        "- **Selection:** GroupKFold cross-validation on training recordings; validation data picks the model and alarm threshold; the test set is used once.\n"
        "- **Limits:** one dataset, single channel, no patient IDs, not clinically validated. **Not a medical device.**"
    )
