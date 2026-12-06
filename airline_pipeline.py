"""Shared code for Team 16 (Week 2 pipeline + Week 3 XGBoost wrapper). Imported by the ablation script and the Streamlit app."""
import os, numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
SEED = 42
RATING_COLS = ['Inflight wifi service','Departure/Arrival time convenient','Ease of Online booking','Gate location',
               'Food and drink','Online boarding','Seat comfort','Inflight entertainment','On-board service',
               'Leg room service','Baggage handling','Checkin service','Inflight service','Cleanliness']
COMFORT_PARTS = ['Seat comfort','Leg room service','Food and drink','Cleanliness']
DEP, ARR = 'Departure Delay in Minutes', 'Arrival Delay in Minutes'
NOMINAL, ORDINAL = ['Gender','Customer Type','Type of Travel'], 'Class'
TECH_COLS = ["Unnamed: 0", "id"]

def load_data(folder="data"):
    df = pd.concat([pd.read_csv(os.path.join(folder, "train.csv")), pd.read_csv(os.path.join(folder, "test.csv"))], ignore_index=True)
    y = (df["satisfaction"] == "satisfied").astype(int)
    return df.drop(columns="satisfaction"), y

def split(folder="data"):
    X, y = load_data(folder)
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)   # identical split to Weeks 2-3

AGE_EDGES  = [0, 20, 30, 40, 50, 60, 70, 200]
AGE_LABELS = ['<20', '20-29', '30-39', '40-49', '50-59', '60-69', '70+']

class FeatureEngineer(TransformerMixin, BaseEstimator):
    # Conditional imputation + composite indices + log + age bands. Everything learned in fit() uses the training fold only.
    def __init__(self, conditional_impute=False, delay_mode="both", zero_delay_flag=False,
                 comfort_mode="none", na_count=False, log_skewed=False, age_band=False):
        self.conditional_impute = conditional_impute
        self.delay_mode = delay_mode
        self.zero_delay_flag = zero_delay_flag
        self.comfort_mode = comfort_mode
        self.na_count = na_count
        self.log_skewed = log_skewed
        self.age_band = age_band

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.n_features_in_ = X.shape[1]; self.feature_names_in_ = np.array(X.columns, dtype=object)
        if self.conditional_impute:
            edges = np.unique(np.quantile(X[DEP].dropna(), np.linspace(0, 1, 11)))
            self.inner_edges_ = edges[1:-1]
            idx = np.searchsorted(self.inner_edges_, X[DEP].fillna(0).values, side="right")
            known = X[ARR].notna().values
            med = pd.Series(X[ARR].values[known]).groupby(idx[known]).median()
            glob_med = float(np.nanmedian(X[ARR].values))
            self.bin_medians_ = med.reindex(range(len(self.inner_edges_) + 1)).fillna(glob_med).values
        self.out_cols_ = list(self.transform(X.head(5)).columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).drop(columns=TECH_COLS, errors="ignore").copy()
        if self.conditional_impute:
            idx = np.searchsorted(self.inner_edges_, X[DEP].fillna(0).values, side="right")
            X[ARR] = X[ARR].fillna(pd.Series(self.bin_medians_[idx], index=X.index))
        if self.delay_mode in ("total_only", "both_plus_total"):
            X["Total_Delay"] = X[DEP] + X[ARR]
        if self.zero_delay_flag:
            X["Zero_Delay_Flag"] = ((X[DEP] == 0) & (X[ARR].fillna(0) == 0)).astype(int)
        if self.na_count:
            X["Zero_Rating_Count"] = (X[RATING_COLS] == 0).sum(axis=1)
        if self.comfort_mode in ("add", "replace"):
            X["Comfort_Index"] = X[COMFORT_PARTS].replace(0, np.nan).mean(axis=1).fillna(0)
            if self.comfort_mode == "replace":
                X = X.drop(columns=COMFORT_PARTS)
        if self.age_band:
            X["Age_Band"] = pd.cut(X["Age"], AGE_EDGES, labels=AGE_LABELS, right=False).astype(str)
        if self.log_skewed:
            for c in ["Flight Distance", DEP, ARR, "Total_Delay"]:
                if c in X.columns:
                    X[c] = np.log1p(X[c])
        if self.delay_mode == "drop_arrival":     X = X.drop(columns=ARR)
        elif self.delay_mode == "drop_departure": X = X.drop(columns=DEP)
        elif self.delay_mode == "total_only":     X = X.drop(columns=[DEP, ARR])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.out_cols_, dtype=object)

FE_KEYS = ["conditional_impute", "delay_mode", "zero_delay_flag", "comfort_mode", "na_count", "log_skewed", "age_band"]

def build_pipeline(cfg, selector=None, estimator=None):
    delay = {"both": [DEP, ARR], "drop_arrival": [DEP], "drop_departure": [ARR], "total_only": ["Total_Delay"],
             "both_plus_total": [DEP, ARR, "Total_Delay"]}[cfg["delay_mode"]]
    cont = ["Age", "Flight Distance"] + delay
    rat = [c for c in RATING_COLS if not (cfg["comfort_mode"] == "replace" and c in COMFORT_PARTS)]
    idx = (["Comfort_Index"] if cfg["comfort_mode"] in ("add", "replace") else []) + (["Zero_Rating_Count"] if cfg["na_count"] else [])
    flag = ["Zero_Delay_Flag"] if cfg["zero_delay_flag"] else []
    rat_steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    pca_n = {"pca90": 0.90, "pca2": 2, "pca3": 3, "pcafull": None}
    if cfg["ratings_mode"] in pca_n:
        rat_steps.append(("pca", PCA(n_components=pca_n[cfg["ratings_mode"]], svd_solver="full", random_state=SEED)))
    tf = [("cont", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), cont),
          ("rat", Pipeline(rat_steps), rat)]
    if idx:  tf.append(("idx", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), idx))
    tf += [("nom", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), NOMINAL),
           ("ord", Pipeline([("enc", OrdinalEncoder(categories=[["Eco", "Eco Plus", "Business"]],
                                                   handle_unknown="use_encoded_value", unknown_value=-1)),
                             ("sc", StandardScaler())]), [ORDINAL])]
    if cfg["age_band"]: tf.append(("ageband", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Age_Band"]))
    if flag:            tf.append(("flag", "passthrough", flag))
    sel = "passthrough" if selector is None else clone(selector)
    est = estimator if estimator is not None else LogisticRegression(max_iter=1000)
    return Pipeline([("fe", FeatureEngineer(**{k: cfg[k] for k in FE_KEYS})),
                     ("prep", ColumnTransformer(tf, remainder="drop", verbose_feature_names_out=True)),
                     ("select", sel), ("clf", est)])



class XGBEarlyStop(ClassifierMixin, BaseEstimator):
    # XGBClassifier with early stopping on an internal stratified validation split (last step of the Pipeline).
    def __init__(self, n_estimators=1000, learning_rate=0.1, max_depth=6, min_child_weight=1, subsample=1.0,
                 colsample_bytree=1.0, reg_lambda=1.0, gamma=0.0, early_stopping_rounds=30, val_fraction=0.15,
                 random_state=42, n_jobs=1):
        self.n_estimators = n_estimators; self.learning_rate = learning_rate; self.max_depth = max_depth
        self.min_child_weight = min_child_weight; self.subsample = subsample; self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda; self.gamma = gamma; self.early_stopping_rounds = early_stopping_rounds
        self.val_fraction = val_fraction; self.random_state = random_state; self.n_jobs = n_jobs

    def fit(self, X, y):
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=self.val_fraction, stratify=y, random_state=self.random_state)
        self.model_ = XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
                                    min_child_weight=self.min_child_weight, subsample=self.subsample,
                                    colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda, gamma=self.gamma,
                                    tree_method="hist", eval_metric="logloss", early_stopping_rounds=self.early_stopping_rounds,
                                    random_state=self.random_state, n_jobs=self.n_jobs)
        self.model_.fit(Xa, ya, eval_set=[(Xa, ya), (Xv, yv)], verbose=False)
        self.classes_ = np.array([0, 1]); self.best_iteration_ = int(self.model_.best_iteration)
        self.evals_result_ = self.model_.evals_result()
        return self

    def predict_proba(self, X): return self.model_.predict_proba(X)
    def predict(self, X): return self.model_.predict(X)


W2_CFG = dict(conditional_impute=True, delay_mode="drop_departure", zero_delay_flag=False, comfort_mode="none",
              na_count=True, log_skewed=True, age_band=False, ratings_mode="raw")
W2_SELECTOR = SelectKBest(f_classif, k="all")
def make_pipe(estimator, cfg=None, selector="default"):
    return build_pipeline(cfg or W2_CFG, selector=W2_SELECTOR if selector == "default" else selector, estimator=estimator)
