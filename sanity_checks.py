"""Evidence for the critical-thinking answers:  python -m src.sanity_checks
 1. label-shuffle test      (a real model must collapse to chance)
 2. leaky vs grouped CV     (random pair-level CV leaks JDs between folds)
 3. drift monitoring demo   (PSI on shifted data)"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

from .config import DATASET_DIR, EXP_DIR, SEED
from .feature_extraction import FEATURE_NAMES
from .monitoring import drift_report, health_rates

warnings.filterwarnings("ignore")


def main():
    df = pd.read_csv(DATASET_DIR / "resume_jd_pairs.csv"); F = pd.read_csv(DATASET_DIR / "features.csv")
    tr = df[df.split == "train"]; X = F.loc[tr.index, FEATURE_NAMES]; y = tr.label_id.values; g = tr.jd_id.values
    rf = lambda: RandomForestClassifier(200, max_depth=8, min_samples_leaf=15, max_features=0.5, class_weight="balanced", random_state=SEED, n_jobs=-1)
    out = {}
    out["grouped_cv_f1_macro (unseen JDs)"] = round(float(cross_val_score(rf(), X, y, groups=g, cv=GroupKFold(5), scoring="f1_macro").mean()), 4)
    out["leaky_random_cv_f1_macro (same JD in train+val)"] = round(float(cross_val_score(rf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1_macro").mean()), 4)
    ys = np.random.default_rng(SEED).permutation(y)
    out["label_shuffled_grouped_cv_f1_macro (chance ~0.33)"] = round(float(cross_val_score(rf(), X, ys, groups=g, cv=GroupKFold(5), scoring="f1_macro").mean()), 4)
    # leak demonstration: add a feature that encodes the JD id -> memorisation
    Xleak = X.copy(); Xleak["jd_id_leak"] = g
    out["with_jd_id_as_feature_random_cv_f1_macro"] = round(float(cross_val_score(rf(), Xleak, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1_macro").mean()), 4)
    # drift demo
    te = F.loc[df[df.split == "test"].index, FEATURE_NAMES]
    out["psi_train_vs_test_max"] = float(drift_report(X, te).psi.max())
    shifted = te.copy(); shifted["n_resume_skills"] = (shifted.n_resume_skills * 0.4).round(); shifted["total_mand_cov"] *= 0.6; shifted["exp_known"] = (np.random.default_rng(0).random(len(shifted)) > .5).astype(float)
    rep = drift_report(X, shifted)
    out["psi_simulated_drift_top"] = rep.head(3).to_dict("records")
    out["health_rates_test"] = {k: round(v, 3) for k, v in health_rates(te).items()}
    json.dump(out, open(EXP_DIR / "sanity_checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
