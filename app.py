"""Airline passenger satisfaction: prediction + SHAP explanation (Team 16, MSc Machine Learning)."""
import io, os
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import streamlit as st
from airline_pipeline import RATING_COLS, DEP, ARR, TECH_COLS   # noqa: F401  (import also registers classes for joblib)

st.set_page_config(page_title="Airline satisfaction predictor", page_icon="✈️", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource(show_spinner="Loading model…")
def load():
    pipe = joblib.load(os.path.join(HERE, "model_xgb.joblib"))
    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf.model_.get_booster()[: clf.best_iteration_ + 1])
    names = [n.split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
    return pipe, explainer, names

pipe, explainer, FEATS = load()

PRETTY = {"Customer Type_disloyal Customer": "Customer type = disloyal", "Type of Travel_Personal Travel": "Trip purpose = personal",
          "Gender_Male": "Gender = male", "Class": "Class (0 Eco, 1 Eco Plus, 2 Business)",
          ARR: "Arrival delay (min)", "Flight Distance": "Flight distance (km)", "Zero_Rating_Count": "Number of 0 ratings"}

def display_frame(raw):
    """Preprocessed model inputs shown in original units, so the plot reads 'Inflight wifi service = 5'."""
    fe = pipe.named_steps["fe"].transform(raw)
    out = {}
    for n in FEATS:
        if n == "Gender_Male":                         out[PRETTY[n]] = (fe["Gender"] == "Male").astype(int).values
        elif n == "Customer Type_disloyal Customer":   out[PRETTY[n]] = (fe["Customer Type"] == "disloyal Customer").astype(int).values
        elif n == "Type of Travel_Personal Travel":    out[PRETTY[n]] = (fe["Type of Travel"] == "Personal Travel").astype(int).values
        elif n == "Class":                             out[PRETTY[n]] = fe["Class"].map({"Eco": 0, "Eco Plus": 1, "Business": 2}).values
        elif n in (ARR, "Flight Distance"):            out[PRETTY[n]] = np.expm1(fe[n].values).round(0)
        else:                                          out[PRETTY.get(n, n)] = fe[n].values
    return pd.DataFrame(out, index=raw.index)

def explain(raw):
    Xt = pipe[:-1].transform(raw)
    sv = explainer.shap_values(Xt)
    disp = display_frame(raw)
    base = float(np.ravel(explainer.expected_value)[-1])
    expl = shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=disp.values, feature_names=list(disp.columns))
    return expl, pipe.predict_proba(raw)[:, 1]

def waterfall(expl_row, title):
    plt.figure(figsize=(8, 5.2))
    shap.plots.waterfall(expl_row, max_display=12, show=False)
    plt.title(title, fontsize=10); plt.tight_layout()
    fig = plt.gcf(); st.pyplot(fig); plt.close(fig)

def plain_language(expl_row, p):
    order = np.argsort(-np.abs(expl_row.values))[:3]
    bits = []
    for i in order:
        name, val, s = expl_row.feature_names[i], expl_row.data[i], expl_row.values[i]
        bits.append(f"**{name} = {val:g}** pushes the prediction {'towards *satisfied*' if s > 0 else 'towards *not satisfied*'} ({s:+.2f})")
    verdict = "satisfied" if p >= 0.5 else "neutral / dissatisfied"
    return f"The model predicts **{verdict}** (P(satisfied) = {p:.1%}). The three biggest drivers: " + "; ".join(bits) + "."

st.title("✈️ Airline passenger satisfaction predictor")
st.caption("XGBoost model with early stopping, trained on 129,880 survey responses (Kaggle: teejmahal20/airline-passenger-satisfaction). "
           "Explanations use SHAP values on the model's log-odds scale. Research project, not a decision system.")
tab1, tab2, tab3 = st.tabs(["Single passenger", "Batch CSV", "About"])

PRESETS = {
    "Business traveller, good service": dict(Gender="Male", Customer_Type="Loyal Customer", Age=42, Type_of_Travel="Business travel", Class="Business",
                                              dist=1500, dep=0, arr=0, rating=4, wifi=5),
    "Economy leisure traveller, poor service": dict(Gender="Female", Customer_Type="disloyal Customer", Age=24, Type_of_Travel="Personal Travel", Class="Eco",
                                                     dist=600, dep=35, arr=40, rating=2, wifi=2),
    "Economy leisure traveller, good service": dict(Gender="Male", Customer_Type="Loyal Customer", Age=40, Type_of_Travel="Personal Travel", Class="Eco",
                                                     dist=2200, dep=0, arr=0, rating=4, wifi=4),
    # Two real passengers from the held-out test set (index in the Kaggle data); both are truly satisfied.
    "Test-set row 51147 (true: satisfied)": dict(Gender="Male", Customer_Type="Loyal Customer", Age=27, Type_of_Travel="Business travel", Class="Business",
                                                  dist=749, dep=0, arr=0, rating=4, wifi=5, ratings={
        "Inflight wifi service": 5, "Departure/Arrival time convenient": 1, "Ease of Online booking": 5, "Gate location": 5, "Food and drink": 4,
        "Online boarding": 4, "Seat comfort": 4, "Inflight entertainment": 4, "On-board service": 3, "Leg room service": 4, "Baggage handling": 5,
        "Checkin service": 4, "Inflight service": 5, "Cleanliness": 4}),
    "Test-set row 128229 (true: satisfied)": dict(Gender="Male", Customer_Type="Loyal Customer", Age=40, Type_of_Travel="Personal Travel", Class="Eco",
                                                   dist=2239, dep=0, arr=0, rating=4, wifi=4, ratings={
        "Inflight wifi service": 4, "Departure/Arrival time convenient": 4, "Ease of Online booking": 4, "Gate location": 4, "Food and drink": 5,
        "Online boarding": 4, "Seat comfort": 5, "Inflight entertainment": 5, "On-board service": 4, "Leg room service": 4, "Baggage handling": 2,
        "Checkin service": 2, "Inflight service": 4, "Cleanliness": 5}),
}
with tab1:
    preset = st.selectbox("Start from an example passenger", list(PRESETS))
    P = PRESETS[preset]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Passenger & trip")
        gender = st.selectbox("Gender", ["Male", "Female"], index=["Male", "Female"].index(P["Gender"]), key=preset + "g")
        ctype = st.selectbox("Customer type", ["Loyal Customer", "disloyal Customer"], index=["Loyal Customer", "disloyal Customer"].index(P["Customer_Type"]), key=preset + "c")
        age = st.slider("Age", 7, 85, P["Age"], key=preset + "a")
        ttype = st.selectbox("Type of travel", ["Business travel", "Personal Travel"], index=["Business travel", "Personal Travel"].index(P["Type_of_Travel"]), key=preset + "t")
        cls = st.selectbox("Class", ["Eco", "Eco Plus", "Business"], index=["Eco", "Eco Plus", "Business"].index(P["Class"]), key=preset + "k")
        dist = st.slider("Flight distance (km)", 30, 5000, P["dist"], key=preset + "d")
        dep = st.slider("Departure delay (min)", 0, 600, P["dep"], key=preset + "dd")
        arr = st.slider("Arrival delay (min)", 0, 600, P["arr"], key=preset + "ad")
    ratings = {}
    st.caption("Service ratings: 1 = poor … 5 = excellent, **0 = not applicable / not used**.")
    half = len(RATING_COLS) // 2
    for col, cols in ((c2, RATING_COLS[:half]), (c3, RATING_COLS[half:])):
        with col:
            st.subheader("Service ratings" if cols is RATING_COLS[:half] else " ")
            for r in cols:
                default = P.get("ratings", {}).get(r, P["wifi"] if r == "Inflight wifi service" else P["rating"])
                ratings[r] = st.slider(r, 0, 5, default, key=preset + r)
    raw = pd.DataFrame([{"Gender": gender, "Customer Type": ctype, "Age": age, "Type of Travel": ttype, "Class": cls, "Flight Distance": dist,
                         **ratings, DEP: dep, ARR: arr}])
    expl, proba = explain(raw)
    p = float(proba[0])
    st.divider()
    m1, m2 = st.columns([1, 2])
    with m1:
        st.subheader("Prediction")
        (st.success if p >= 0.5 else st.error)(f"{'😀 Satisfied' if p >= 0.5 else '😕 Neutral / dissatisfied'}")
        st.metric("Probability of 'satisfied'", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        st.markdown(plain_language(expl[0], p))
    with m2:
        st.subheader("Why? SHAP explanation")
        waterfall(expl[0], f"SHAP waterfall — P(satisfied) = {p:.2f}")
        st.caption("Red bars push towards *satisfied*, blue bars towards *not satisfied*. Values are log-odds contributions; "
                   "E[f(X)] is the average passenger, f(x) this passenger.")

with tab2:
    st.write("Upload a CSV with the original dataset columns (the same columns as Kaggle's `train.csv`; `id`, `Unnamed: 0` and `satisfaction` are ignored).")
    need = ["Gender", "Customer Type", "Age", "Type of Travel", "Class", "Flight Distance", *RATING_COLS, DEP, ARR]
    template = pd.DataFrame([{"Gender": "Male", "Customer Type": "Loyal Customer", "Age": 42, "Type of Travel": "Business travel", "Class": "Business",
                              "Flight Distance": 1500, **{r: 4 for r in RATING_COLS}, DEP: 0, ARR: 0}])
    st.download_button("Download CSV template", template.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(up).drop(columns=TECH_COLS + ["satisfaction"], errors="ignore")
            miss = [c for c in need if c not in df.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            elif len(df) > 5000:
                st.error("Please upload at most 5,000 rows.")
            else:
                df = df[need]
                e, pr = explain(df)
                out = df.copy(); out["P(satisfied)"] = pr.round(4); out["prediction"] = np.where(pr >= 0.5, "satisfied", "neutral or dissatisfied")
                st.dataframe(out, use_container_width=True)
                st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")
                st.write(f"Satisfied: {(pr >= 0.5).mean():.1%} of {len(out)} passengers.")
                i = st.number_input("Explain row (0-based)", 0, len(out) - 1, 0)
                waterfall(e[int(i)], f"Row {int(i)}: P(satisfied) = {pr[int(i)]:.2f}")
        except Exception as ex:
            st.error(f"Could not process the file: {ex}")

with tab3:
    st.markdown("""
**Research question.** Does PCA on correlated survey ratings hurt tree-ensemble performance compared with domain-engineered indices,
and which service factors drive dissatisfaction?  
**Model.** Pipeline: conditional imputation → log-transform → `Zero_Rating_Count` → scaling/encoding → XGBoost (early stopping).
**Explanations.** `shap.TreeExplainer` (exact for trees).  
**Cautions.** Trained on one airline survey; correlations, not causes. A rating of 0 is documented as 'not applicable' for the wifi item (assumed for the other items) and behaves very
differently from a low rating — see the report.
""")
