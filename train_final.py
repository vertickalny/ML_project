"""Re-runs the Week 3 XGBoost RandomizedSearchCV (same space, seed, folds) and saves the final pipeline + params."""
import json, time, joblib, numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import make_scorer, f1_score
from airline_pipeline import *
Xtr, Xte, ytr, yte = split()
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SC = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1_1": "f1", "f1_0": make_scorer(f1_score, pos_label=0), "roc": "roc_auc", "pr": "average_precision"}
space = {"clf__learning_rate": loguniform(0.03, 0.3), "clf__max_depth": randint(3, 10), "clf__min_child_weight": randint(1, 10),
         "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5), "clf__reg_lambda": loguniform(0.1, 10), "clf__gamma": uniform(0, 2)}
rs = RandomizedSearchCV(make_pipe(XGBEarlyStop(n_estimators=1000, early_stopping_rounds=30, random_state=SEED, n_jobs=1)), space,
                        n_iter=30, scoring=SC, refit="pr", cv=CV, random_state=SEED, n_jobs=1)
t0 = time.time(); rs.fit(Xtr, ytr); t = time.time() - t0
clf = rs.best_estimator_.named_steps["clf"]
def cl(v): return float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v
best = {k.replace("clf__", ""): cl(v) for k, v in rs.best_params_.items()}
b = rs.best_index_
out = dict(best_params=best, tune_time_s=t, best_iteration=clf.best_iteration_,
           cv={m: [float(rs.cv_results_[f"mean_test_{m}"][b]), float(rs.cv_results_[f"std_test_{m}"][b])] for m in SC})
json.dump(out, open("best_params.json", "w"), indent=1); print(json.dumps(out, indent=1))
joblib.dump(rs.best_estimator_, "model_xgb.joblib", compress=3)
