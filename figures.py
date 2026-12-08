import json, joblib, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix
from airline_pipeline import *
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
Xtr, Xte, ytr, yte = split(); pipe = joblib.load("model_xgb.joblib"); clf = pipe.named_steps["clf"]
FEATS = [n.split("__", 1)[-1] for n in pipe[:-1].get_feature_names_out()]
PRETTY = {"Customer Type_disloyal Customer": "Customer type = disloyal", "Type of Travel_Personal Travel": "Trip purpose = personal", "Gender_Male": "Gender = male"}
def disp(raw):
    fe = pipe.named_steps["fe"].transform(raw); out = {}
    for n in FEATS:
        if n == "Gender_Male": out[PRETTY[n]] = (fe["Gender"] == "Male").astype(int).values
        elif n == "Customer Type_disloyal Customer": out[PRETTY[n]] = (fe["Customer Type"] == "disloyal Customer").astype(int).values
        elif n == "Type of Travel_Personal Travel": out[PRETTY[n]] = (fe["Type of Travel"] == "Personal Travel").astype(int).values
        elif n == "Class": out[n] = fe["Class"].map({"Eco": 0, "Eco Plus": 1, "Business": 2}).values
        elif n in (ARR, "Flight Distance"): out[n] = np.expm1(fe[n].values)
        else: out[n] = fe[n].values
    return pd.DataFrame(out, index=raw.index)
rng = np.random.RandomState(SEED); sidx = np.sort(rng.choice(len(Xte), size=3000, replace=False))
Xs, ys = Xte.iloc[sidx], yte.iloc[sidx].values
ex = shap.TreeExplainer(clf.model_.get_booster()[: clf.best_iteration_ + 1])
sv = ex.shap_values(pipe[:-1].transform(Xs)); base = float(np.ravel(ex.expected_value)[-1]); D = disp(Xs)
expl = shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=D.values, feature_names=list(D.columns))
proba = pipe.predict_proba(Xs)[:, 1]; pred = (proba >= .5).astype(int)
plt.figure(figsize=(7, 5.6)); shap.plots.beeswarm(expl, max_display=14, show=False); plt.tight_layout(); plt.savefig("figs/shap_beeswarm.png", dpi=170); plt.close()
cp = np.where((ys == 1) & (pred == 1))[0]; i_ok = cp[np.argmin(np.abs(proba[cp] - np.median(proba[cp])))]
wr = np.where(pred != ys)[0]; cw = np.where(ys[wr] == 1, 1 - proba[wr], proba[wr]); i_bad = wr[np.argmin(np.abs(cw - np.median(cw)))]
for i, nm, ttl in [(i_ok, "ok", "Correct prediction"), (i_bad, "bad", "Wrong prediction")]:
    plt.figure(figsize=(6.6, 4.6)); shap.plots.waterfall(expl[i], max_display=11, show=False); plt.title(f"{ttl}: actual {'satisfied' if ys[i] else 'not satisfied'}, P(sat.) = {proba[i]:.2f}", fontsize=9); plt.tight_layout(); plt.savefig(f"figs/shap_wf_{nm}.png", dpi=170); plt.close()
card = lambda i: Xs.iloc[i][["Gender", "Customer Type", "Age", "Type of Travel", "Class", "Flight Distance", ARR, "Inflight wifi service", "Online boarding", "Inflight entertainment", "Seat comfort", "Baggage handling", "Checkin service"]].to_dict()
imp = pd.Series(np.abs(sv).mean(0), index=D.columns).sort_values(ascending=False)
wifi = {int(v): float(sv[(Xs["Inflight wifi service"].values == v), list(D.columns).index("Inflight wifi service")].mean()) for v in range(6)}
cls = D["Class"].map({0: "Eco", 1: "Eco Plus", 2: "Business"}).values
by_class = pd.DataFrame({c: pd.DataFrame(sv, columns=D.columns)[cls == c].abs().mean() for c in ["Eco", "Eco Plus", "Business"]})
# full-test-set errors
pt = pipe.predict_proba(Xte)[:, 1]; yp = (pt >= .5).astype(int); cm = confusion_matrix(yte, yp)
fig, ax = plt.subplots(figsize=(4.4, 3.6)); lab = ["neutral/dissat.", "satisfied"]
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, xticklabels=lab, yticklabels=lab, ax=ax); ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title("XGBoost, test set (n = 25,976)"); plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=170); plt.close()
e = Xte.drop(columns=TECH_COLS, errors="ignore").copy(); e["y"] = yte.values; e["err"] = (yp != e.y).astype(int); e["fn"] = ((e.y == 1) & (yp == 0)).astype(int); e["fp"] = ((e.y == 0) & (yp == 1)).astype(int)
e["zeros"] = (Xte[RATING_COLS] == 0).sum(axis=1).clip(upper=2).map({0: "0", 1: "1", 2: "2+"}).values
e["delay"] = pd.cut(e[ARR].fillna(0), [-1, 0, 15, 60, 1e5], labels=["none", "1-15", "16-60", ">60"]); e["age"] = pd.cut(e.Age, [0, 20, 30, 40, 50, 60, 70, 200], right=False)
tabs = []
for c in ["Class", "Type of Travel", "Customer Type", "zeros", "delay", "age"]:
    g = e.groupby(c, observed=True).agg(n=("err", "size"), error=("err", "mean"), FN=("fn", "mean"), FP=("fp", "mean"), pos=("y", "mean")); g.index = [f"{c} = {i}" for i in g.index]; tabs.append(g)
seg = pd.concat(tabs); seg.to_csv("error_segments.csv")
# recall of satisfied within segments
rec = {c: {str(k): float(((e[e[c] == k].y == 1) & (yp[e[c].values == k] == 1)).sum() / max(1, (e[e[c] == k].y == 1).sum())) for k in e[c].unique()} for c in ["Class", "Type of Travel", "Customer Type"]}
# ablation bar chart
A = pd.DataFrame(json.load(open("ablation_results.json"))); X = A[A.model == "XGBoost"].reset_index(drop=True); ref = X.cv_pr[0]
lbl = ["- Zero_Rating_Count", "- log1p", "- cond. imputation", "- delay de-dup", "- ALL engineering", "- selector (no-op)", "SelectKBest k=12", "- tuning", "- tuning & early stop.", "- early stopping", "PCA 90% (ratings)", "PCA 3 comp. (ratings)", "Comfort_Index"]
d = (X.cv_pr[1:].values - ref) * 1e3
fig, ax = plt.subplots(figsize=(6.8, 4.2)); cols = ["#c0392b" if v < -1 else "#7f8c8d" for v in d]; ax.barh(lbl[::-1], d[::-1], color=cols[::-1]); ax.axvline(0, c="k", lw=.8)
ax.set_xlabel("change in CV PR-AUC vs. full pipeline (x 10$^{-3}$)"); ax.set_title("XGBoost ablation (5-fold stratified CV)"); plt.tight_layout(); plt.savefig("figs/ablation_xgb.png", dpi=170); plt.close()
json.dump(dict(i_ok=int(i_ok), i_bad=int(i_bad), card_ok=card(i_ok), card_bad=card(i_bad), p_ok=float(proba[i_ok]), p_bad=float(proba[i_bad]), y_bad=int(ys[i_bad]),
               ex_ok={k: float(v) for k, v in zip(D.columns, sv[i_ok])}, ex_bad={k: float(v) for k, v in zip(D.columns, sv[i_bad])}, base=base,
               imp=imp.head(12).round(3).to_dict(), wifi=wifi, by_class=by_class.loc[imp.head(8).index].round(3).to_dict(), cm=cm.tolist(), recall_seg=rec,
               n_sample_errors=int(len(wr))), open("fig_numbers.json", "w"), indent=1, default=str)
print(imp.head(8).round(2).to_dict()); print(cm.tolist()); print(seg.round(3).to_string()); print(rec); print(wifi)
