import json

import altair as alt
import pandas as pd
import streamlit as st

import core
import ui
from eeg.data import SHORT_NAMES
from eeg.models import PRETTY

rt, c = core.runtime(), core.cfg()
M, T = rt.metrics, ui.T
FIG = core.ROOT / "figures"
best = M["best_model"]
mb = M["models"][best]

ui.page_header("Evaluation", "Model report",
               "How the models were built and tested, and where they fail. Every number comes from results/metrics.json.",
               ui.chip("test set used once", "teal"))  # fmt: skip
ui.readouts([
    ("Best on validation", PRETTY[best].split(" (")[0], "", "teal"),
    ("Seizure ROC-AUC", f"{mb['binary']['roc_auc']:.3f}"),
    ("Test recordings", f"{M['split_recordings']['test']}", "unseen", "", "Never used for training or tuning."),
    ("Training recordings", f"{M['split_recordings']['train']}"),
])
st.write("")

t1, t2, t3, t4, t5, t6 = st.tabs(["Comparison", "Seizure detection", "Where it fails", "Trust", "Features", "Method"])

# ------------------------------------------------------------------ comparison
with t1:
    a, b = st.columns([1.5, 1], gap="medium")
    with a, ui.panel("cmp"):
        ui.panel_title("All models, four measures", "Each dot is one measure on the held-out test recordings.")
        st.altair_chart(ui.compare_chart(M["models"], PRETTY), width="stretch")
    with b, ui.panel("cmp_split"):
        lk = M["leakage"]
        ui.panel_title("Split honesty", "Same Random Forest, different split")
        ui.bar_rows([("Random rows (leaky)", lk["random_row_split_acc"], T["muted"], f"{lk['random_row_split_acc']:.1%}"),
                     ("By recording (honest)", lk["by_recording_split_acc"], T["teal"], f"{lk['by_recording_split_acc']:.1%}")])  # fmt: skip
        ui.html('<div class="nw-cap" style="margin-top:.8rem">Holding out whole recordings gives the honest score.</div>')
    with ui.panel("cmp_table"):
        ui.panel_title("Leaderboard")
        ui.leaderboard(M["models"], PRETTY, c["model"])
    cv = pd.DataFrame([{"Model": PRETTY[k], "CV macro-F1 (mean)": v["mean"], "± std": v["std"]} for k, v in M["cv"].items()])
    with st.expander("Cross-validation on training recordings (GroupKFold, 5 folds)"):
        st.dataframe(cv, hide_index=True, width="stretch")
    st.download_button("Download metrics.json", json.dumps(M, indent=2), "metrics.json", icon=":material/download:")

# ------------------------------------------------------------ seizure detection
with t2:
    pick = st.multiselect("Models to overlay", list(M["models"]), default=list(M["models"]), format_func=lambda k: PRETTY[k].split(" (")[0])
    pick = pick or [best]
    curves = {k: core.test_curves(k) for k in pick}
    a, b = st.columns(2, gap="medium")
    with a, ui.panel("roc"):
        ui.panel_title("ROC curve", "Seizure vs everything else · computed from each model's test predictions")
        st.altair_chart(ui.curve_chart({PRETTY[k].split(" (")[0]: v["roc"] for k, v in curves.items()},
                                       "false positive rate", "sensitivity", diagonal=True), width="stretch")
    with b, ui.panel("pr"):
        ui.panel_title("Precision-recall curve")
        st.altair_chart(ui.curve_chart({PRETTY[k].split(" (")[0]: v["pr"] for k, v in curves.items()},
                                       "recall", "precision", ydom=(0.5, 1.02)), width="stretch")
    a, b = st.columns([1, 1.5], gap="medium")
    with a, ui.panel("cm2"):
        k2 = st.selectbox("Confusion matrix for", list(M["models"]), index=list(M["models"]).index(best), format_func=lambda k: PRETTY[k], key="rep_cm2")
        bc = M["models"][k2]["binary"]["at_chosen"]
        st.altair_chart(ui.confusion_chart([[bc["tn"], bc["fp"]], [bc["fn"], bc["tp"]]], ["No seizure", "Seizure"],
                                           f"Operating point {bc['threshold']:.2f}"), width="stretch")
    with b, ui.panel("ops"):
        ui.panel_title("Operating points", "Threshold 0.5 vs the threshold chosen on validation data")
        rows = []
        for k, v in M["models"].items():
            for nm, key in (("0.5", "at_0.5"), ("chosen", "at_chosen")):
                r = v["binary"][key]
                rows.append({"Model": PRETTY[k].split(" (")[0], "Threshold": f"{r['threshold']:.3f} ({nm})", "Sensitivity": r["sensitivity"],
                             "Specificity": r["specificity"], "Precision": r["precision"], "F1": r["f1"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=380,
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Sensitivity", "Specificity", "Precision", "F1")})

# --------------------------------------------------------------- where it fails
with t3:
    k3 = st.selectbox("Model", list(M["models"]), index=list(M["models"]).index(best), format_func=lambda k: PRETTY[k], key="rep_cm5")
    cm = M["models"][k3]["five_class"]["confusion"]
    a, b = st.columns([1.5, 1], gap="medium")
    with a, ui.panel("cm5"):
        ui.panel_title("Five-state confusion matrix", "Counts on the test set; colour = share of each true state")
        st.altair_chart(ui.confusion_chart(cm, SHORT_NAMES), width="stretch")
    with b, ui.panel("rec5"):
        ui.panel_title("Recall per state", "How often each true state is recognised")
        rec = [cm[i][i] / sum(cm[i]) for i in range(5)]
        ui.bar_rows([(n, r, T["classes"][i], f"{r:.0%}") for i, (n, r) in enumerate(zip(SHORT_NAMES, rec, strict=True))])
        ui.html('<div class="nw-cap" style="margin-top:.9rem">Seizures are rarely confused. The hard pairs are tumour region vs healthy region, and eyes open vs eyes closed: they differ only subtly in one channel.</div>')

# ------------------------------------------------------------------------ trust
with t4:
    k4 = st.selectbox("Model", list(M["models"]), index=list(M["models"]).index(best), format_func=lambda k: PRETTY[k], key="rep_trust")
    cur = core.test_curves(k4)
    a, b = st.columns(2, gap="medium")
    with a, ui.panel("calib"):
        ui.panel_title("Calibration", f"Predicted vs observed seizure frequency · ECE {M['models'][k4]['binary']['ece']:.3f}")
        df = pd.DataFrame(cur["calib"], columns=["pred", "obs", "n"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=T["line"], strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        pts = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), color=T["teal"]).encode(
            x=alt.X("pred:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title="predicted probability")),
            y=alt.Y("obs:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title="observed frequency")),
            tooltip=["pred", "obs", "n"])  # fmt: skip
        st.altair_chart(ui.finish(alt.layer(diag, pts).properties(height=300)), width="stretch")
    with b, ui.panel("sel"):
        ui.panel_title("Selective prediction", "Abstain when unsure: accuracy on the segments the model answers")
        df = pd.DataFrame(cur["selective"], columns=["coverage", "accuracy"])
        ln = alt.Chart(df).mark_line(color=T["lime"], strokeWidth=2).encode(
            x=alt.X("coverage:Q", scale=alt.Scale(domain=[0, 1], reverse=True), axis=alt.Axis(title="share of segments answered", format="%", tickCount=5)),
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.6, 1.0]), axis=alt.Axis(title="accuracy on answered segments", format="%")),
            tooltip=[alt.Tooltip("coverage:Q", format=".1%"), alt.Tooltip("accuracy:Q", format=".1%")])  # fmt: skip
        st.altair_chart(ui.finish(ln.properties(height=300)), width="stretch")
    sel = M["selective"]
    ui.html(f'<div class="nw-note">Best model ({PRETTY[best]}): answering only when confidence ≥ 0.9 keeps {sel["conf>=0.90"]["coverage"]:.0%} of segments at '
            f'{sel["conf>=0.90"]["accuracy"]:.1%} accuracy, against {sel["conf>=0.00"]["accuracy"]:.1%} when always answering.</div>')

# --------------------------------------------------------------------- features
with t5:
    a, b = st.columns(2, gap="medium")
    with a, ui.panel("feat"):
        ui.panel_title("Feature importance", "Permutation importance on validation data (Random Forest)")
        df = pd.DataFrame(M["top_features"], columns=["feature", "importance"])
        st.altair_chart(ui.hbar_chart(df, "importance", "feature", xtitle="drop in macro-F1 when shuffled", height=300), width="stretch")
    with b, ui.panel("occ"):
        ui.panel_title("Occlusion example", "A seizure segment explained at training time")
        st.image(str(FIG / "11_occlusion.png"), width="stretch")

# ----------------------------------------------------------------------- method
with t6:
    with ui.panel("method"):
        ui.panel_title("Pipeline")
        st.image(str(FIG / "00_pipeline.png"), width="stretch")
        st.markdown(
            "- **Data:** Bonn EEG, 11,500 one-second segments from 500 recordings, 5 balanced classes.\n"
            "- **Split:** by recording (300 / 100 / 100) so near-identical segments never leak between train and test.\n"
            "- **Models:** Logistic Regression, Random Forest, Gradient Boosting on 19 features; 1D CNN on the raw signal; soft-vote ensemble.\n"
            "- **Selection:** GroupKFold cross-validation on training recordings; validation data picks the model and alarm threshold; the test set is used once.\n"
            "- **Limits:** one dataset, single channel, no patient IDs, not clinically validated. **Not a medical device.**"
        )
    with st.expander("Static figures from training time"):
        names = [("05_model_comparison.png", "Model comparison"), ("06_roc_pr.png", "ROC and PR"), ("07_confusion_5class.png", "Five-state confusion"),
                 ("08_confusion_binary.png", "Binary confusion"), ("09_calibration_selective.png", "Calibration and selective prediction"),
                 ("10_feature_importance.png", "Feature importance"), ("03_leakage.png", "Leakage experiment"), ("01_eda_examples.png", "EEG examples")]
        cols = st.columns(2)
        for i, (f, cap) in enumerate(names):
            cols[i % 2].image(str(FIG / f), caption=cap, width="stretch")
