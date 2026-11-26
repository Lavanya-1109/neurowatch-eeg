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
KEYS = list(M["models"])

ui.page_head("Model report", 'How well does it work?<br><span class="a">Honestly.</span>',
             "How the models were built and tested, and where they fail. Every number comes from results/metrics.json or from the models' own predictions on the held-out recordings.",
             ui.chip("Test set used once", "cyan"))  # fmt: skip
ui.spec_row([
    ("Best on validation", PRETTY[best].split(" (")[0], "", "Chosen without touching the test set."),
    ("Seizure ROC-AUC", f"{mb['binary']['roc_auc']:.3f}", "", "On the held-out test recordings."),
    ("Test recordings", f"{M['split_recordings']['test']}", "", "Never used for training or tuning."),
], tight=True)
ui.html('<div style="height:2.4rem"></div>')

t1, t2, t3, t4, t5, t6 = st.tabs(["Comparison", "Seizure detection", "Where it fails", "Trust", "Features", "Method"])
GAP = '<div style="height:2.6rem"></div>'

with t1:
    ui.html(GAP)
    ui.section("All models, four measures", "Each mark is one measure on the held-out test recordings.")
    st.altair_chart(ui.compare_chart(M["models"], PRETTY), width="stretch")
    ui.html(GAP)
    ui.leaderboard(M["models"], PRETTY, c["model"])
    ui.html(GAP)
    a, b = st.columns(2, gap="large")
    with a:
        lk = M["leakage"]
        ui.section("Why the split matters", "Same Random Forest, different split. Holding out whole recordings gives the honest score.")
        ui.bar_rows([("Random rows (leaky)", lk["random_row_split_acc"], T["muted"], f"{lk['random_row_split_acc']:.1%}"),
                     ("By recording (honest)", lk["by_recording_split_acc"], T["peri"], f"{lk['by_recording_split_acc']:.1%}")])  # fmt: skip
    with b:
        ui.section("Cross-validation", "Macro-F1 on training recordings (GroupKFold, 5 folds).")
        cv = pd.DataFrame([{"Model": PRETTY[k], "Mean": v["mean"], "± std": v["std"]} for k, v in M["cv"].items()])
        st.dataframe(cv, hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Mean", "± std")})
    st.download_button("Download metrics.json", json.dumps(M, indent=2), "metrics.json", icon=":material/download:")

with t2:
    ui.html(GAP)
    pick = st.multiselect("Models to overlay", KEYS, default=KEYS, format_func=lambda k: PRETTY[k].split(" (")[0]) or [best]
    curves = {k: core.test_curves(k) for k in pick}
    ui.html('<div style="height:1rem"></div>')
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("ROC curve", "Seizure vs everything else, from each model's test predictions.")
        st.altair_chart(ui.curve_chart({PRETTY[k].split(" (")[0]: v["roc"] for k, v in curves.items()}, "false positive rate", "sensitivity", diagonal=True), width="stretch")
    with b:
        ui.section("Precision–recall curve", "How precise the alarms are as more seizures are caught.")
        st.altair_chart(ui.curve_chart({PRETTY[k].split(" (")[0]: v["pr"] for k, v in curves.items()}, "recall", "precision", ydom=(0.5, 1.02)), width="stretch")
    ui.html(GAP)
    a, b = st.columns([1, 1.5], gap="large")
    with a:
        k2 = st.selectbox("Confusion matrix for", KEYS, index=KEYS.index(best), format_func=lambda k: PRETTY[k], key="rep_cm2")
        bc = M["models"][k2]["binary"]["at_chosen"]
        st.altair_chart(ui.confusion_chart([[bc["tn"], bc["fp"]], [bc["fn"], bc["tp"]]], ["No seizure", "Seizure"], f"Operating point {bc['threshold']:.2f}"), width="stretch")
    with b:
        ui.section("Operating points", "Threshold 0.5 against the threshold chosen on validation data.")
        rows = []
        for k, v in M["models"].items():
            for nm, key in (("0.5", "at_0.5"), ("chosen", "at_chosen")):
                r = v["binary"][key]
                rows.append({"Model": PRETTY[k].split(" (")[0], "Threshold": f"{r['threshold']:.3f} ({nm})", "Sensitivity": r["sensitivity"],
                             "Specificity": r["specificity"], "Precision": r["precision"], "F1": r["f1"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=390,
                     column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Sensitivity", "Specificity", "Precision", "F1")})

with t3:
    ui.html(GAP)
    k3 = st.selectbox("Model", KEYS, index=KEYS.index(best), format_func=lambda k: PRETTY[k], key="rep_cm5")
    cm = M["models"][k3]["five_class"]["confusion"]
    ui.html('<div style="height:1rem"></div>')
    a, b = st.columns([1.5, 1], gap="large")
    with a:
        ui.section("Five-state confusion matrix", "Counts on the test set. Colour is the share of each true state.")
        st.altair_chart(ui.confusion_chart(cm, SHORT_NAMES), width="stretch")
    with b:
        ui.section("Recall per state", "How often each true state is recognised.")
        rec = [cm[i][i] / sum(cm[i]) for i in range(5)]
        ui.bar_rows([(n, r, T["classes"][i], f"{r:.0%}") for i, (n, r) in enumerate(zip(SHORT_NAMES, rec, strict=True))])
        ui.html('<div class="nw-cap" style="margin-top:1.4rem">Seizures are rarely confused. The hard pairs are tumour region vs healthy region, and eyes open vs eyes closed. They differ only subtly in one channel.</div>')

with t4:
    ui.html(GAP)
    k4 = st.selectbox("Model", KEYS, index=KEYS.index(best), format_func=lambda k: PRETTY[k], key="rep_trust")
    cur = core.test_curves(k4)
    ui.html('<div style="height:1rem"></div>')
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("Calibration", f"Predicted vs observed seizure frequency · ECE {M['models'][k4]['binary']['ece']:.3f}. Closer to the diagonal is better.")
        df = pd.DataFrame(cur["calib"], columns=["pred", "obs", "n"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=T["line2"], strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        pts = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), color=T["peri"]).encode(
            x=alt.X("pred:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title="predicted probability")),
            y=alt.Y("obs:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title="observed frequency")), tooltip=["pred", "obs", "n"])  # fmt: skip
        st.altair_chart(ui.finish(alt.layer(diag, pts).properties(height=300)), width="stretch")
    with b:
        ui.section("Selective prediction", "Abstain when unsure: accuracy on the segments the model chooses to answer.")
        df = pd.DataFrame(cur["selective"], columns=["coverage", "accuracy"])
        ln = alt.Chart(df).mark_line(color=T["cyan"], strokeWidth=2).encode(
            x=alt.X("coverage:Q", scale=alt.Scale(domain=[0, 1], reverse=True), axis=alt.Axis(title="share of segments answered", format="%", tickCount=5)),
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.6, 1.0]), axis=alt.Axis(title="accuracy on answered segments", format="%")),
            tooltip=[alt.Tooltip("coverage:Q", format=".1%"), alt.Tooltip("accuracy:Q", format=".1%")])  # fmt: skip
        st.altair_chart(ui.finish(ln.properties(height=300)), width="stretch")
    sel = M["selective"]
    ui.html(f'<div class="nw-cap" style="margin-top:1rem">Best model ({PRETTY[best]}): answering only when confidence is at least 0.9 keeps {sel["conf>=0.90"]["coverage"]:.0%} of segments at '
            f'{sel["conf>=0.90"]["accuracy"]:.1%} accuracy, against {sel["conf>=0.00"]["accuracy"]:.1%} when always answering.</div>')

with t5:
    ui.html(GAP)
    a, b = st.columns(2, gap="large")
    with a:
        ui.section("Feature importance", "Permutation importance on validation data (Random Forest).")
        df = pd.DataFrame(M["top_features"], columns=["feature", "importance"])
        st.altair_chart(ui.hbar_chart(df, "importance", "feature", xtitle="drop in macro-F1 when shuffled", height=320), width="stretch")
    with b:
        ui.section("Occlusion example", "A seizure segment explained at training time.")
        st.image(str(FIG / "11_occlusion.png"), width="stretch")

with t6:
    ui.html(GAP)
    ui.section("Pipeline")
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
