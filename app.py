from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from features import (INPUTS, QUESTIONS, build_pipeline, explain_one,  # noqa: F401  (build_pipeline: needed to unpickle)
                      rule_violations)

st.set_page_config(page_title="Employee Attrition Risk", layout="wide")

ORANGE, BLUE = "#eb6834", "#2a78d6"


@st.cache_resource
def load():
    artifact = joblib.load(Path(__file__).parent / "attrition_model.joblib")
    pipeline = artifact["pipeline"]
    explainer = shap.LinearExplainer(pipeline["model"], artifact["background"])
    return pipeline, explainer, artifact["threshold"], artifact["metrics"]


def ask(q: dict):
    """Render one question as the matching Streamlit input."""
    if q["kind"] == "int":
        return st.slider(q["label"], q["min"], q["max"], q["default"])
    if q["kind"] == "number":
        return st.number_input(q["label"], q["min"], q["max"], q["default"], step=q["step"])
    return st.selectbox(q["label"], q["options"], index=q["options"].index(q["default"]))


pipeline, explainer, threshold, metrics = load()

st.title("Employee Attrition Risk")
st.caption(
    f"Logistic regression trained on the IBM HR dataset. Held-out ROC AUC {metrics['roc_auc']:.2f}. "
    f"Average attrition in the data is {metrics['attrition_rate']:.0%}."
)

answers = {}
with st.form("employee"):
    groups = list(dict.fromkeys(q["group"] for q in QUESTIONS))
    for column, group in zip(st.columns(len(groups)), groups):
        with column:
            st.subheader(group)
            for q in (q for q in QUESTIONS if q["group"] == group):
                answers[q["col"]] = ask(q)
    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    employee = pd.DataFrame([answers])[INPUTS]

    problems = rule_violations(employee)
    if problems:
        st.error("These inputs are inconsistent, so no prediction was made:\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()

    prob = float(pipeline.predict_proba(employee)[0, 1])
    flagged = prob >= threshold

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Attrition risk", f"{prob:.0%}", f"{prob - metrics['attrition_rate']:+.0%} vs average", delta_color="inverse")
    m2.metric("Assessment", "Flagged as likely to leave" if flagged else "Not flagged")
    m3.metric("Flag threshold", f"{threshold:.0%}")

    top = explain_one(pipeline, explainer, employee).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["impact"], y=top["label"], orientation="h",
        marker_color=[ORANGE if v > 0 else BLUE for v in top["impact"]],
        hovertemplate="%{y}<br>%{x:+.2f} log-odds<extra></extra>",
    ))
    fig.update_layout(
        title="Why this prediction: what raised (orange) and lowered (blue) the risk",
        xaxis_title="Contribution to log-odds of leaving", height=420, margin=dict(l=0, r=0, t=50, b=0),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Contributions are exact SHAP values for the same model that produced the prediction, "
               "and they sum to the model's output.")
