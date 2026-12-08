"""Recompute the Week 3 comparison table (same seeds/spaces): baseline LR, RF, SGD, XGBoost -> CV and test metrics."""
import json, time, joblib, numpy as np, pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import make_scorer, f1_score, precision_recall_fscore_support, accuracy_score, roc_auc_score, average_precision_score
from airline_pipeline import *
Xtr, Xte, ytr, yte = split()
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SC = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1_1": "f1", "f1_0": make_scorer(f1_score, pos_label=0), "roc": "roc_auc", "pr": "average_precision"}
def cl(v): return float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v
def test_m(pipe):
    yp = pipe.predict(Xte); s = pipe.predict_proba(Xte)[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, yp, labels=[0, 1])
    return dict(acc=accuracy_score(yte, yp), prec=p[1], rec=r[1], f1_0=f[0], f1_1=f[1], roc=roc_auc_score(yte, s), pr=average_precision_score(yte, s)), yp, s
R = {}
def save(): json.dump(R, open("w3_table.json", "w"), indent=1)
# baseline
pb = make_pipe(LogisticRegression()); r = cross_validate(pb, Xtr, ytr, cv=CV, scoring=SC, n_jobs=1); pb.fit(Xtr, ytr); t, yp, s = test_m(pb)
R["Logistic Regression (baseline)"] = dict(cv={m: [r[f"test_{m}"].mean(), r[f"test_{m}"].std()] for m in SC}, pre_cv=None, test=t, params={"C": 1.0}, tune_s=0, n_iter=0)
np.save("pred_LR.npy", np.c_[yp, s]); save(); print("LR done", flush=True)
def tune(name, default, tuned, space, n_iter):
    r0 = cross_validate(make_pipe(default), Xtr, ytr, cv=CV, scoring=SC, n_jobs=1)
    rs = RandomizedSearchCV(make_pipe(tuned), space, n_iter=n_iter, scoring=SC, refit="pr", cv=CV, random_state=SEED, n_jobs=1)
    t0 = time.time(); rs.fit(Xtr, ytr); ts = time.time() - t0; b = rs.best_index_
    t, yp, s = test_m(rs.best_estimator_)
    R[name] = dict(cv={m: [float(rs.cv_results_[f"mean_test_{m}"][b]), float(rs.cv_results_[f"std_test_{m}"][b])] for m in SC},
                   pre_cv={m: [r0[f"test_{m}"].mean(), r0[f"test_{m}"].std()] for m in SC}, test=t,
                   params={k.replace("clf__", "").replace("select__", "sel_"): cl(v) for k, v in rs.best_params_.items()}, tune_s=ts, n_iter=n_iter)
    np.save(f"pred_{name.split()[0]}.npy", np.c_[yp, s]); save(); print(name, "done", round(ts), flush=True)
tune("SGD linear SVM", SGDClassifier(loss="hinge", penalty="elasticnet", random_state=SEED), SGDClassifier(loss="hinge", penalty="elasticnet", random_state=SEED),
     {"clf__alpha": loguniform(1e-6, 1e-2), "clf__l1_ratio": uniform(0, 1), "clf__max_iter": [1000, 2000], "clf__class_weight": [None, "balanced"], "select__k": [12, 16, 20, "all"]}, 40)
tune("Random Forest", RandomForestClassifier(random_state=SEED, n_jobs=1), RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
     {"clf__max_depth": [8, 12, 16, 20, None], "clf__min_samples_leaf": [1, 2, 5, 10], "clf__min_samples_split": [2, 5, 10], "clf__max_features": ["sqrt", 0.3, 0.5], "clf__criterion": ["gini", "entropy"]}, 15)
# XGBoost from the saved final pipeline + params
pipe = joblib.load("model_xgb.joblib"); bp = json.load(open("best_params.json")); t, yp, s = test_m(pipe)
x0 = cross_validate(make_pipe(XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1)), Xtr, ytr, cv=CV, scoring=SC, n_jobs=1)
R["XGBoost"] = dict(cv=bp["cv"], pre_cv={m: [x0[f"test_{m}"].mean(), x0[f"test_{m}"].std()] for m in SC}, test=t, params=bp["best_params"], tune_s=bp["tune_time_s"], n_iter=30, best_iteration=bp["best_iteration"])
np.save("pred_XGBoost.npy", np.c_[yp, s]); save(); print("ALL DONE", flush=True)
