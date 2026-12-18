"""RaisinSorter: web front end for the Group 5 GENML801 RBF-SVM model."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODEL_FILE = HERE / "model" / "raisin_svm_pipeline.joblib"
REFERENCE_FILE = HERE / "model" / "raisin_reference.csv"

st.set_page_config(page_title="RaisinSorter", page_icon="🍇", layout="centered")


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_FILE)
    return bundle["model"], bundle["features"]


@st.cache_data
def load_reference():
    return pd.read_csv(REFERENCE_FILE)


model, features = load_model()
reference = load_reference()

st.title("🍇 RaisinSorter")
st.caption("Besni or Kecimen? Enter seven size and shape measurements "
           "from a photographed raisin. Model: RBF support vector machine, "
           "GENML801 Group 5.")

example = reference.groupby("Class")[features].median()
choice = st.radio("Start from a typical…", ["Besni", "Kecimen", "Custom"],
                  horizontal=True, index=2)

values = {}
cols = st.columns(2)
for i, name in enumerate(features):
    lo, hi = float(reference[name].min()), float(reference[name].max())
    default = float(example.loc[choice, name] if choice != "Custom"
                    else reference[name].median())
    with cols[i % 2]:
        values[name] = st.number_input(name, min_value=0.0, value=default,
                                       format="%.4f" if hi <= 1 else "%.2f",
                                       help=f"Training range: {lo:g} to {hi:g}",
                                       key=f"{name}-{choice}")

if st.button("Classify raisin", type="primary"):
    row = pd.DataFrame([values])[features]
    label = model.predict(row)[0]
    st.success(f"Predicted variety: **{label}**")
    score = float(model.decision_function(row)[0])
    st.caption(f"SVM decision score: {score:+.3f} "
               "(sign picks the class; larger magnitude means farther from the boundary)")
    outside = [n for n in features
               if not reference[n].min() <= values[n] <= reference[n].max()]
    if outside:
        st.warning("Outside the training range, so treat this result with caution: "
                   + ", ".join(outside))

with st.expander("About this model"):
    st.markdown(
        "- Data: UCI Raisin dataset (CC BY 4.0), 900 raisins, two varieties.\n"
        "- Held-out test: 87.2% accuracy, macro F1 0.872.\n"
        "- Not validated on other cameras or growing conditions."
    )
