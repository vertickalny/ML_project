"""Ablation study: remove ONE component of the full pipeline at a time. Same 5-fold StratifiedKFold folds as Weeks 2-3."""
import json, time, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif
from airline_pipeline import *
Xtr, Xte, ytr, yte = split()
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
BP = json.load(open("best_params.json"))["best_params"]
SC = {"roc": "roc_auc", "pr": "average_precision", "acc": "accuracy", "f1": "f1"}
def xgb_tuned(): return XGBEarlyStop(n_estimators=1000, early_stopping_rounds=30, random_state=SEED, n_jobs=1, **BP)
def xgb_default_es(): return XGBEarlyStop(n_estimators=1000, early_stopping_rounds=30, random_state=SEED, n_jobs=1)   # library defaults + early stopping
def xgb_plain_default(): return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1)   # untuned, 100 trees
def xgb_tuned_no_es():
    p = {k: v for k, v in BP.items()}
    return XGBClassifier(n_estimators=1000, tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=1, **p)
F = W2_CFG; B = dict(W2_CFG, conditional_impute=False, delay_mode="both", na_count=False, log_skewed=False)    # Week 2 baseline pipeline (no engineering)
RAW = dict(ratings_mode="raw")
# (name, component removed, cfg, selector, xgb factory)
EXP = [
 ("Full pipeline (Week 2 decisions + tuned XGBoost + early stopping)", "-", F, "default", xgb_tuned),
 ("- Zero_Rating_Count", "feature: count of 0 ratings", dict(F, na_count=False), "default", xgb_tuned),
 ("- log1p transform of delays / distance", "transform", dict(F, log_skewed=False), "default", xgb_tuned),
 ("- conditional imputation (global median instead)", "imputation", dict(F, conditional_impute=False), "default", xgb_tuned),
 ("- delay de-duplication (keep both delay columns)", "redundant-feature removal", dict(F, delay_mode="both"), "default", xgb_tuned),
 ("- all feature engineering (Week 2 baseline pipeline)", "all engineering", B, "default", xgb_tuned),
 ("- feature-selection step (no selector)", "feature selection", F, None, xgb_tuned),
 ("+ aggressive selection SelectKBest k=12 (reference)", "feature selection (added)", F, SelectKBest(f_classif, k=12), xgb_tuned),
 ("- tuned hyper-parameters (library defaults, early stopping kept)", "hyper-parameter tuning", F, "default", xgb_default_es),
 ("- tuning and early stopping (plain XGBClassifier, 100 trees)", "tuning + early stopping", F, "default", xgb_plain_default),
 ("- early stopping only (tuned params, fixed 1000 trees)", "early stopping", F, "default", xgb_tuned_no_es),
 ("Replace raw ratings by PCA, 90% variance (RQ)", "ratings -> PCA(90%)", dict(F, ratings_mode="pca90"), "default", xgb_tuned),
 ("Replace raw ratings by PCA, 3 components (RQ)", "ratings -> PCA(3)", dict(F, ratings_mode="pca3"), "default", xgb_tuned),
 ("Replace comfort ratings by Comfort_Index (RQ)", "4 ratings -> index", dict(F, comfort_mode="replace"), "default", xgb_tuned),
]
LR_EXP = [("Full pipeline", F), ("- Zero_Rating_Count", dict(F, na_count=False)), ("- log1p transform", dict(F, log_skewed=False)),
          ("- all feature engineering", B), ("PCA 90%", dict(F, ratings_mode="pca90"))]
def run(make_est, cfg, sel):
    t0 = time.time()
    pipe = make_pipe(make_est(), cfg, sel)
    r = cross_validate(pipe, Xtr, ytr, cv=CV, scoring=SC, n_jobs=1)
    pipe.fit(Xtr, ytr); s = pipe.predict_proba(Xte)[:, 1]; yp = (s >= .5).astype(int)
    nf = pipe[:-1].transform(Xtr.head(50)).shape[1]
    return dict(n_features=nf, **{f"cv_{m}": r[f"test_{m}"].mean() for m in SC}, **{f"cv_{m}_sd": r[f"test_{m}"].std() for m in SC},
                cv_pr_folds=r["test_pr"].tolist(), cv_roc_folds=r["test_roc"].tolist(),
                test_roc=roc_auc_score(yte, s), test_pr=average_precision_score(yte, s), test_acc=accuracy_score(yte, yp), test_f1=f1_score(yte, yp),
                seconds=time.time() - t0)
rows = []
for name, comp, cfg, sel, est in EXP:
    r = run(est, cfg, sel); rows.append(dict(model="XGBoost", experiment=name, component=comp, **r)); print(name, round(r["cv_pr"], 5), round(r["seconds"]), "s", flush=True)
    json.dump(rows, open("ablation_results.json", "w"), indent=1)
for name, cfg in LR_EXP:
    r = run(lambda: LogisticRegression(max_iter=1000), cfg, "default"); rows.append(dict(model="LogReg", experiment=name, component="", **r)); print("LR", name, round(r["cv_pr"], 5), flush=True)
    json.dump(rows, open("ablation_results.json", "w"), indent=1)
print("done")
