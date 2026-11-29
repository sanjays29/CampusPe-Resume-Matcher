"""Feature / design experiments, evaluated by GroupKFold CV on the TRAINING split only (unseen JDs per fold).
The test split is not touched here.   python -m src.experiments  ->  reports/experiment_results/experiment_log_feature_experiments.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import feature_extraction as fx
from .config import DATASET_DIR, EXP_DIR, SEED
from .feature_extraction import FEATURE_GROUPS, FEATURE_NAMES, FeatureExtractor
from .preprocessing import _RANGE

warnings.filterwarnings("ignore")


def cv(X, y, g, kind):
    est = (make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000, class_weight="balanced")) if kind == "LR"
           else RandomForestClassifier(200, max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=SEED, n_jobs=-1))
    s = cross_val_score(est, X, y, groups=g, cv=GroupKFold(5), scoring="f1_macro")
    return round(float(s.mean()), 4), round(float(s.std()), 4)


def main():
    df = pd.read_csv(DATASET_DIR / "resume_jd_pairs.csv")
    F = pd.read_csv(DATASET_DIR / "features.csv")
    tr = df[df.split == "train"]
    y, g = tr.label_id.values, tr.jd_id.values
    X = F.loc[tr.index, FEATURE_NAMES]
    rows = []

    def run(name, Xv, note):
        for kind in ("LR", "RF"):
            m, s = cv(Xv, y, g, kind)
            rows.append({"experiment": name, "model": kind, "cv_f1_macro": m, "cv_std": s, "note": note})
        print(name, rows[-2]["cv_f1_macro"], rows[-1]["cv_f1_macro"])

    run("E1 all engineered features (reference)", X, "adopted")
    run("E2 without char-n-gram TF-IDF cosine", X.drop(columns=["tfidf_char_cos"]), "tests redundancy of the 2nd text feature")
    run("E3 without any TF-IDF feature", X.drop(columns=FEATURE_GROUPS["text_similarity"]), "do engineered features alone suffice?")
    run("E4 only TF-IDF cosine features", X[FEATURE_GROUPS["text_similarity"]], "text similarity alone")
    run("E5 without structure features (skill count, length, skills-section flag)", X.drop(columns=FEATURE_GROUPS["structure"] + ["n_resume_skills"]),
        "tests risk of spurious verbosity features")
    # E6: encode MISSING as ZERO (the naive approach we deliberately avoid)
    Z = X.copy()
    m1 = (Z.exp_known == 0) & (Z.req_exp_known == 1)
    Z.loc[m1, "exp_gap"] = -Z.loc[m1, "req_years"]; Z.loc[m1, "exp_ratio"] = 0.0
    m2 = (Z.edu_known == 0) & (Z.req_edu_known == 1)
    Z.loc[m2, "edu_gap"] = -Z.loc[m2, "req_edu"]
    Z = Z.drop(columns=["exp_known", "edu_known"])
    run("E6 naive: missing experience/education treated as 0 (no flags)", Z, "tests 'missing != mismatch' design")
    # E7: skills evidence only outside date-bearing experience header lines (job titles are not skill evidence)
    fe = FeatureExtractor().fit(list(tr.resume_text.unique()) + list(tr.jd_text.unique()))
    orig = fx.analyse_pair

    def patched(resume, jd, today=None):
        a = orig(resume, jd, today)
        b = orig("\n".join(l for l in resume.split("\n") if not _RANGE.search(l)), jd, today)
        for k in ("resume_skills", "mand_hit", "pref_hit", "mand_unseen_hit", "pref_unseen_hit"):
            a[k] = b[k]
        return a
    fx.analyse_pair = patched
    try:
        X7 = fe.transform(tr.resume_text, tr.jd_text)
    finally:
        fx.analyse_pair = orig
    run("E7 ignore experience-header lines (job titles) as skill evidence", X7, "not adopted if gain is within noise")
    out = pd.DataFrame(rows)
    out.to_csv(EXP_DIR / "experiment_log_feature_experiments.csv", index=False)
    return out


if __name__ == "__main__":
    main()
