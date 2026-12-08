"""Static HTML backup of the live demo: the same fitted Pipeline and SHAP code as app.py, for test-set rows 51147 and 128229."""
import base64, io, html, joblib, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from airline_pipeline import *
APP_URL = "https://mlproject-2lsuyc8cevvjl5r3sjjrnr.streamlit.app"
Xtr, Xte, ytr, yte = split()
pipe = joblib.load("model_xgb.joblib"); clf = pipe.named_steps["clf"]
explainer = shap.TreeExplainer(clf.model_.get_booster()[: clf.best_iteration_ + 1])
FEATS = [n.split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
PRETTY = {"Customer Type_disloyal Customer": "Customer type = disloyal", "Type of Travel_Personal Travel": "Trip purpose = personal",
          "Gender_Male": "Gender = male", "Class": "Class (0 Eco, 1 Eco Plus, 2 Business)",
          ARR: "Arrival delay (min)", "Flight Distance": "Flight distance (km)", "Zero_Rating_Count": "Number of 0 ratings"}
def display_frame(raw):                       # identical to app.py
    fe = pipe.named_steps["fe"].transform(raw); out = {}
    for n in FEATS:
        if n == "Gender_Male": out[PRETTY[n]] = (fe["Gender"] == "Male").astype(int).values
        elif n == "Customer Type_disloyal Customer": out[PRETTY[n]] = (fe["Customer Type"] == "disloyal Customer").astype(int).values
        elif n == "Type of Travel_Personal Travel": out[PRETTY[n]] = (fe["Type of Travel"] == "Personal Travel").astype(int).values
        elif n == "Class": out[PRETTY[n]] = fe["Class"].map({"Eco": 0, "Eco Plus": 1, "Business": 2}).values
        elif n in (ARR, "Flight Distance"): out[PRETTY[n]] = np.expm1(fe[n].values).round(0)
        else: out[PRETTY.get(n, n)] = fe[n].values
    return pd.DataFrame(out, index=raw.index)
cards = []
for idx in (51147, 128229):
    raw = Xte.loc[[idx]].drop(columns=TECH_COLS, errors="ignore")
    p = float(pipe.predict_proba(raw)[0, 1]); truth = "satisfied" if int(yte.loc[idx]) == 1 else "neutral or dissatisfied"
    sv = explainer.shap_values(pipe[:-1].transform(raw)); disp = display_frame(raw)
    base = float(np.ravel(explainer.expected_value)[-1])
    e = shap.Explanation(values=sv[0], base_values=base, data=disp.values[0], feature_names=list(disp.columns))
    plt.figure(figsize=(8, 5.2)); shap.plots.waterfall(e, max_display=12, show=False)
    plt.title(f"SHAP waterfall — P(satisfied) = {p:.2f}", fontsize=10); plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=130, facecolor="white"); plt.close()
    img = base64.b64encode(buf.getvalue()).decode()
    top = np.argsort(-np.abs(sv[0]))[:3]
    drivers = "; ".join(f"<b>{html.escape(disp.columns[i])} = {disp.values[0][i]:g}</b> ({sv[0][i]:+.2f})" for i in top)
    inputs = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in raw.iloc[0].items())
    pred = "Satisfied" if p >= 0.5 else "Neutral / dissatisfied"
    ok = (p >= 0.5) == (truth == "satisfied")
    cards.append(f"""<section><h2>Test-set row {idx} <span class="tag {'ok' if ok else 'bad'}">{'correct' if ok else 'misclassified'}</span></h2>
<div class="grid"><div><table class="in"><tr><th>Input</th><th>Value</th></tr>{inputs}</table></div>
<div><div class="pred {'pos' if p >= .5 else 'neg'}">{pred}</div><p class="big">P(satisfied) = {p:.1%}</p><p>True answer: <b>{truth}</b></p>
<p>Biggest drivers: {drivers}.</p><img alt="SHAP waterfall for row {idx}" src="data:image/png;base64,{img}"></div></div></section>""")
    print(idx, round(p, 4), truth)
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Demo backup — Team 16</title><style>
:root{{--ink:#1E2B2B;--teal:#137C7A;--bg:#ffffff;--panel:#EEF3F2;--line:#C9D6D4;--ok:#1d7a3a;--bad:#b3261e}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,Segoe UI,Arial,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px}} h1{{margin:0 0 4px;font-size:26px}} h2{{font-size:20px;margin:0 0 12px}}
.note{{background:var(--panel);padding:10px 14px;border-radius:8px}} section{{border:1px solid var(--line);border-radius:10px;padding:16px;margin:20px 0}}
.grid{{display:grid;grid-template-columns:minmax(0,340px) minmax(0,1fr);gap:20px}} @media(max-width:760px){{.grid{{grid-template-columns:1fr}}}}
table.in{{border-collapse:collapse;width:100%;font-size:13px}} table.in td,table.in th{{border-bottom:1px solid var(--line);padding:3px 6px;text-align:left}}
img{{max-width:100%;height:auto}} .pred{{display:inline-block;padding:6px 12px;border-radius:6px;font-weight:600;color:#fff}}
.pos{{background:var(--ok)}} .neg{{background:var(--bad)}} .big{{font-size:22px;margin:8px 0}} .tag{{font-size:13px;padding:2px 8px;border-radius:10px;color:#fff;vertical-align:middle}}
.ok{{background:var(--ok)}} .bad{{background:var(--bad)}}
</style></head><body><main>
<h1>Airline passenger satisfaction — demo backup</h1>
<p class="note">Static backup of our live demo, used only if the app does not load. It was generated with the <b>same fitted Pipeline
(model_xgb.joblib) and the same SHAP code</b> as the app. Live app: <a href="{APP_URL}">{APP_URL}</a></p>
{''.join(cards)}
</main></body></html>"""
open("demo_backup.html", "w", encoding="utf8").write(page); print("written", len(page) // 1024, "KB")
