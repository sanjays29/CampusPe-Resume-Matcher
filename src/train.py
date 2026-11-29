"""Train + compare: baseline (TF-IDF cosine), Logistic Regression, Random Forest, SVM.

    python -m src.train            # generates data if missing, trains, saves models/matcher_bundle.joblib

Leakage controls
  * train/test split is by JOB DESCRIPTION (split column) - test JDs and their resumes never appear in training
  * TF-IDF vectorisers are fitted on training documents only
  * hyper-parameters are tuned with GroupKFold (group = jd_id) on the training split only
  * the model is selected by CV score on TRAIN; the test set is scored once, afterwards
  * latent/ground-truth columns of the generator (true_skills, latent_fit, ...) are never used as features
"""
import json
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import DATASET_DIR, EXP_DIR, LABELS, MODELS_DIR, SEED
from .data_generation import generate_dataset
from .evaluation import compute_metrics
from .feature_extraction import FEATURE_NAMES, FeatureExtractor

warnings.filterwarnings("ignore")


def load_or_make_data():
    path = DATASET_DIR / "resume_jd_pairs.csv"
    if not path.exists():
        generate_dataset().to_csv(path, index=False)
    return pd.read_csv(path)


def fit_threshold_baseline(score, y):
    """Two thresholds on cosine similarity (t1 < t2) maximising macro-F1 on TRAIN."""
    qs = np.quantile(score, np.linspace(0.05, 0.95, 40))
    best = (-1, None)
    for i, t1 in enumerate(qs):
        for t2 in qs[i + 1:]:
            pred = np.where(score >= t2, 2, np.where(score >= t1, 1, 0))
            f = f1_score(y, pred, average="macro")
            if f > best[0]:
                best = (f, (float(t1), float(t2)))
    return best[1]


def predict_threshold(score, th):
    return np.where(score >= th[1], 2, np.where(score >= th[0], 1, 0))


def candidate_models():
    return {
        "Logistic Regression": (
            Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
            {"n_estimators": [200], "max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 15], "max_features": ["sqrt", 0.5]}),
        "SVM (RBF)": (
            Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))]),
            {"clf__C": [0.5, 1, 5, 10], "clf__gamma": ["scale", 0.01, 0.05]}),
    }


def main():
    t0 = time.time()
    df = load_or_make_data()
    tr, te = df[df.split == "train"], df[df.split == "test"]
    assert set(tr.jd_id).isdisjoint(set(te.jd_id)), "LEAKAGE: JD appears in both train and test"
    print(f"train pairs={len(tr)} (JDs={tr.jd_id.nunique()})  test pairs={len(te)} (JDs={te.jd_id.nunique()})")

    # ---- features (TF-IDF fitted on TRAIN text only) ----
    fe = FeatureExtractor().fit(list(tr.resume_text.unique()) + list(tr.jd_text.unique()))
    X = fe.transform(df.resume_text, df.jd_text)
    X.to_csv(DATASET_DIR / "features.csv", index=False)
    Xtr, Xte = X.loc[tr.index], X.loc[te.index]
    ytr, yte = tr.label_id.values, te.label_id.values
    groups = tr.jd_id.values
    cv = GroupKFold(n_splits=5)

    results, log_rows = {}, []

    # ---- 0. trivial reference + baseline: TF-IDF cosine thresholds ----
    maj = np.bincount(ytr).argmax()
    results["Majority class (reference)"] = compute_metrics(yte, np.full_like(yte, maj))
    th = fit_threshold_baseline(Xtr.tfidf_word_cos.values, ytr)
    pb_tr, pb_te = predict_threshold(Xtr.tfidf_word_cos.values, th), predict_threshold(Xte.tfidf_word_cos.values, th)
    results["Baseline: TF-IDF cosine + thresholds"] = {**compute_metrics(yte, pb_te),
                                                       "roc_auc_suitable_vs_rest": round(float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score((yte == 2).astype(int), Xte.tfidf_word_cos)), 4)}
    results["Baseline: TF-IDF cosine + thresholds"]["train_f1_macro"] = round(float(f1_score(ytr, pb_tr, average="macro")), 4)
    results["Baseline: TF-IDF cosine + thresholds"]["thresholds"] = th
    print("baseline", results["Baseline: TF-IDF cosine + thresholds"])

    # ---- 1. grid-search each model family (unseen-JD CV) ----
    fitted, cvinfo = {}, {}
    for name, (est, grid) in candidate_models().items():
        s = time.time()
        gs = GridSearchCV(est, grid, scoring="f1_macro", cv=cv, n_jobs=1, refit=True, return_train_score=True)
        gs.fit(Xtr, ytr, groups=groups)
        r = pd.DataFrame(gs.cv_results_)
        for _, row in r.iterrows():
            log_rows.append({"model": name, "params": json.dumps(row["params"], default=str), "cv_f1_macro_mean": round(row.mean_test_score, 4),
                             "cv_f1_macro_std": round(row.std_test_score, 4), "train_f1_macro_mean": round(row.mean_train_score, 4),
                             "overfit_gap": round(row.mean_train_score - row.mean_test_score, 4), "fit_time_s": round(row.mean_fit_time, 2)})
        best = gs.best_estimator_
        fitted[name] = best
        cvinfo[name] = {"best_params": gs.best_params_, "cv_f1_macro": round(gs.best_score_, 4),
                        "cv_std": round(float(r.loc[gs.best_index_, "std_test_score"]), 4)}
        pred, proba = best.predict(Xte), best.predict_proba(Xte)
        results[name] = {**compute_metrics(yte, pred, proba), "train_f1_macro": round(float(f1_score(ytr, best.predict(Xtr), average="macro")), 4),
                         "cv_f1_macro": cvinfo[name]["cv_f1_macro"], "best_params": gs.best_params_}
        print(f"{name}: cv={gs.best_score_:.4f} test_f1={results[name]['f1_macro']} ({time.time()-s:.0f}s) {gs.best_params_}")

    # ---- 2. extra experiment: text-similarity features only (shows value of engineered features) ----
    ts_cols = ["tfidf_word_cos", "tfidf_char_cos"]
    lr_ts = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]).fit(Xtr[ts_cols], ytr)
    results["LR on TF-IDF cosine features only"] = compute_metrics(yte, lr_ts.predict(Xte[ts_cols]), lr_ts.predict_proba(Xte[ts_cols]))

    # ---- 3. model selection on CV (NOT on test) ----
    winner = max(cvinfo, key=lambda k: cvinfo[k]["cv_f1_macro"])
    model = fitted[winner]
    print("SELECTED (highest CV macro-F1 on train):", winner)

    bundle = {"feature_extractor": fe, "model": model, "model_name": winner, "feature_names": FEATURE_NAMES, "labels": LABELS,
              "baseline_thresholds": th, "feature_reference": {k: float(v) for k, v in Xtr.median().items()},
              "meta": {"cv": json.loads(json.dumps(cvinfo[winner], default=float)), "trained_rows": int(len(tr)), "seed": SEED, "python": platform.python_version(),
                       "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    joblib.dump(bundle, MODELS_DIR / "matcher_bundle.joblib", compress=3)
    # recipe used by src/model_io.py to rebuild the model if the pickle is incompatible with the local library versions
    json.dump({"selected": winner, "best_params": json.loads(json.dumps(cvinfo[winner]["best_params"], default=str)),
               "baseline_thresholds": list(th), "meta": bundle["meta"]},
              open(MODELS_DIR / "model_info.json", "w"), indent=1, default=str)

    # ---- 4. persist experiment results ----
    pd.DataFrame(log_rows).sort_values(["model", "cv_f1_macro_mean"], ascending=[True, False]).to_csv(EXP_DIR / "experiment_log_hyperparameter_search.csv", index=False)
    comp = pd.DataFrame(results).T
    comp.to_csv(EXP_DIR / "model_comparison_test.csv")
    json.dump({"results": results, "cv": cvinfo, "selected": winner, "seconds": round(time.time() - t0, 1)},
              open(EXP_DIR / "model_comparison.json", "w"), indent=1, default=str)
    print(comp[[c for c in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro", "roc_auc_suitable_vs_rest", "train_f1_macro", "cv_f1_macro"] if c in comp]].to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
