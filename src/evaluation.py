"""Evaluation utilities + the full evaluation/error-analysis run.

Run after training:   python -m src.evaluation
Produces figures in reports/visualizations and tables/JSON in reports/experiment_results.
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, learning_curve

from .config import DATASET_DIR, EXP_DIR, LABELS, MODELS_DIR, SEED, VIS_DIR
from .feature_extraction import FEATURE_GROUPS, FEATURE_NAMES, FeatureExtractor, extract_skills, parse_job_description
from .preprocessing import extract_jd_education, extract_jd_experience, extract_resume_education, extract_resume_experience

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def compute_metrics(y_true, y_pred, proba=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "quadratic_weighted_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
    if proba is not None:
        proba = np.asarray(proba)
        try:
            m["roc_auc_ovr_macro"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
            m["roc_auc_suitable_vs_rest"] = roc_auc_score((np.asarray(y_true) == 2).astype(int), proba[:, 2])
        except ValueError:
            pass
    return {k: round(float(v), 4) for k, v in m.items()}


def plot_confusion(y_true, y_pred, title, path, normalize=False):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2], normalize="true" if normalize else None)
    plt.figure(figsize=(5.2, 4.2))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


# ------------------------------------------------------------------------ main
def load_everything():
    bundle = joblib.load(MODELS_DIR / "matcher_bundle.joblib")
    df = pd.read_csv(DATASET_DIR / "resume_jd_pairs.csv")
    feats = pd.read_csv(DATASET_DIR / "features.csv")
    return bundle, df, feats


def extraction_quality(df: pd.DataFrame) -> dict:
    """How well do the *extractors* recover the hidden ground truth? (validates preprocessing)"""
    te = df[df.split == "test"].sample(600, random_state=SEED)
    # experience
    exp_pred = [extract_resume_experience(t)["years"] for t in te.resume_text]
    mask = np.array([p is not None for p in exp_pred])
    err = np.abs(np.array([p for p in exp_pred if p is not None]) - te.true_years.values[mask])
    # education
    edu_pred = [extract_resume_education(t) for t in te.resume_text]
    emask = np.array([p is not None for p in edu_pred])
    edu_acc = float(np.mean(np.array([p for p in edu_pred if p is not None]) == te.true_edu.values[emask]))
    # JD side
    rows = df.drop_duplicates("jd_id")
    jd_parsed = [(parse_job_description(t), r) for t, r in zip(rows.jd_text, rows.itertuples())]
    req_ok = np.mean([(p["required_experience"] is None and pd.isna(r.jd_req_years)) or
                      (p["required_experience"] is not None and not pd.isna(r.jd_req_years) and p["required_experience"] == r.jd_req_years)
                      for p, r in jd_parsed])
    edu_ok = np.mean([(p["required_education"] is None and pd.isna(r.jd_req_edu)) or
                      (p["required_education"] is not None and not pd.isna(r.jd_req_edu) and p["required_education"] == r.jd_req_edu)
                      for p, r in jd_parsed])
    # resume skills: recall against skills that were truly written (true - hidden is unknown here, so use true skills known to taxonomy)
    from .skills_taxonomy import all_known_skills
    known = set(all_known_skills())
    rec = []
    for t, ts in zip(te.resume_text, te.true_skills):
        truth = set(ts.split("|")) & known
        if truth:
            rec.append(len(truth & extract_skills(t)) / len(truth))
    return {"resume_experience_extracted_rate": float(mask.mean()), "resume_experience_MAE_years": float(err.mean()),
            "resume_experience_within_1y": float((err <= 1).mean()), "resume_education_extracted_rate": float(emask.mean()),
            "resume_education_exact_acc": edu_acc, "jd_required_experience_exact": float(req_ok),
            "jd_required_education_exact": float(edu_ok), "resume_skill_recall_vs_true_profile": float(np.mean(rec)),
            "note": "skill recall < 1 is expected: ~10% of true skills are deliberately NOT written in the resume text, and typos/aliases are injected."}


def root_cause_tags(row) -> list:
    tags = []
    if row.label_flipped:
        tags.append("label_noise (annotator flip)")
    if row.stuffed_count > 0:
        tags.append("keyword_stuffing")
    if row.hidden_skill_count > 0:
        tags.append("hidden_skill (true skill not in text)")
    if row.exaggerated:
        tags.append("exaggerated_experience")
    if not (row.has_stated_exp or row.has_entries):
        tags.append("experience_missing_in_resume")
    if not row.has_edu:
        tags.append("education_missing_in_resume")
    if abs(row.latent_fit - 0.74) < 0.04 or abs(row.latent_fit - 0.47) < 0.04:
        tags.append("near_decision_boundary")
    return tags or ["unexplained / model limitation"]


def run_full_evaluation():
    bundle, df, feats = load_everything()
    fe, model = bundle["feature_extractor"], bundle["model"]
    name = bundle["model_name"]
    tr_idx, te_idx = df.index[df.split == "train"], df.index[df.split == "test"]
    Xtr, Xte = feats.loc[tr_idx, FEATURE_NAMES], feats.loc[te_idx, FEATURE_NAMES]
    ytr, yte = df.loc[tr_idx, "label_id"].values, df.loc[te_idx, "label_id"].values
    out = {"final_model": name}

    # ---- 1. train vs test (over/under-fitting) ---------------------------------
    ptr, pte = model.predict(Xtr), model.predict(Xte)
    out["train_metrics"] = compute_metrics(ytr, ptr, model.predict_proba(Xtr))
    out["test_metrics"] = compute_metrics(yte, pte, model.predict_proba(Xte))
    out["classification_report_test"] = classification_report(yte, pte, target_names=LABELS, output_dict=True, zero_division=0)
    plot_confusion(yte, pte, f"{name}: confusion matrix (test)", VIS_DIR / "confusion_matrix_test.png")
    plot_confusion(yte, pte, f"{name}: normalised (test)", VIS_DIR / "confusion_matrix_test_normalised.png", True)

    # ---- 2. oracle ceiling (label noise) ---------------------------------------
    te = df.loc[te_idx]
    out["label_noise_ceiling_test"] = {
        "accuracy_if_perfectly_predicting_noise_free_label": round(float((te.label_id == te.label_clean_id).mean()), 4),
        "f1_macro_ceiling": round(float(f1_score(te.label_id, te.label_clean_id, average="macro")), 4)}

    # ---- 3. learning curve -------------------------------------------------------
    sizes, trs, vas = learning_curve(clone(model), Xtr, ytr, groups=df.loc[tr_idx, "jd_id"], cv=GroupKFold(5),
                                     train_sizes=np.linspace(0.1, 1.0, 6), scoring="f1_macro", n_jobs=1, random_state=SEED, shuffle=True)
    plt.figure(figsize=(6, 4))
    plt.plot(sizes, trs.mean(1), "o-", label="train macro-F1")
    plt.plot(sizes, vas.mean(1), "o-", label="CV (unseen JDs) macro-F1")
    plt.fill_between(sizes, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), alpha=.2)
    plt.xlabel("training pairs"); plt.ylabel("macro-F1"); plt.title(f"Learning curve - {name}"); plt.legend()
    plt.tight_layout(); plt.savefig(VIS_DIR / "learning_curve.png", dpi=130); plt.close()
    out["learning_curve"] = {"sizes": sizes.tolist(), "train_f1": trs.mean(1).round(4).tolist(), "cv_f1": vas.mean(1).round(4).tolist()}

    # ---- 4. generalisation across job categories ---------------------------------
    rows = []
    for cat, g in te.groupby("jd_category"):
        i = g.index
        rows.append({"jd_category": cat, "n": len(g), **compute_metrics(g.label_id.values, model.predict(feats.loc[i, FEATURE_NAMES]))})
    cat_df = pd.DataFrame(rows).round(3)
    cat_df.to_csv(EXP_DIR / "performance_by_job_category.csv", index=False)
    plt.figure(figsize=(7, 4)); sns.barplot(data=cat_df, y="jd_category", x="f1_macro", color="#2a9d8f")
    plt.xlim(0, 1); plt.title("Test macro-F1 by job category (unseen JDs)"); plt.tight_layout()
    plt.savefig(VIS_DIR / "f1_by_category.png", dpi=130); plt.close()

    # ---- 5. leave-one-category-out (never-seen job domain) -----------------------
    base = clone(model)
    loco = []
    all_idx = df.index
    for cat in sorted(df.jd_category.unique()):
        trn = all_idx[(df.jd_category != cat) & (df.split == "train")]
        tst = all_idx[(df.jd_category == cat) & (df.split == "test")]
        m = clone(base).fit(feats.loc[trn, FEATURE_NAMES], df.loc[trn, "label_id"])
        loco.append({"held_out_category": cat, "n_test": len(tst),
                     **compute_metrics(df.loc[tst, "label_id"].values, m.predict(feats.loc[tst, FEATURE_NAMES]))})
    loco_df = pd.DataFrame(loco).round(3)
    loco_df.to_csv(EXP_DIR / "leave_one_category_out.csv", index=False)
    out["leave_one_category_out_mean_f1"] = round(float(loco_df.f1_macro.mean()), 4)
    out["leave_one_category_out_min_f1"] = round(float(loco_df.f1_macro.min()), 4)

    # ---- 6. subgroup / profile analysis -----------------------------------------
    te = te.assign(pred=pte, correct=(pte == yte))
    te["exp_info"] = np.where(te.has_stated_exp | te.has_entries, "experience present", "experience missing")
    te["years_bucket"] = pd.cut(te.true_years, [-1, 1, 3, 6, 30], labels=["0-1y", "1-3y", "3-6y", "6y+"])
    te["profile_type"] = np.where(te.stuffed_count > 0, "keyword-stuffed", np.where(te.tailored, "same-domain", "other-domain"))
    sub = []
    for col in ["profile_type", "exp_info", "years_bucket", "has_edu", "resume_style", "jd_style"]:
        for val, g in te.groupby(col, observed=True):
            sub.append({"group": col, "value": str(val), "n": len(g), "accuracy": round(g.correct.mean(), 3),
                        "f1_macro": round(f1_score(g.label_id, g.pred, average="macro"), 3)})
    sub_df = pd.DataFrame(sub)
    sub_df.to_csv(EXP_DIR / "performance_by_profile_subgroup.csv", index=False)

    # ---- 7. calibration ---------------------------------------------------------
    proba = model.predict_proba(Xte)
    pt, pp = calibration_curve((yte == 2).astype(int), proba[:, 2], n_bins=8, strategy="quantile")
    plt.figure(figsize=(4.8, 4.2)); plt.plot(pp, pt, "o-", label=name); plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.xlabel("predicted P(Suitable)"); plt.ylabel("observed frequency"); plt.title("Calibration (test)"); plt.legend()
    plt.tight_layout(); plt.savefig(VIS_DIR / "calibration.png", dpi=130); plt.close()
    out["brier_suitable_vs_rest"] = round(float(brier_score_loss((yte == 2).astype(int), proba[:, 2])), 4)
    conf = proba.max(1)
    out["accuracy_when_confidence_ge_0.8"] = round(float((pte[conf >= .8] == yte[conf >= .8]).mean()), 4)
    out["share_of_predictions_with_confidence_ge_0.8"] = round(float((conf >= .8).mean()), 4)
    out["accuracy_when_confidence_lt_0.6"] = round(float((pte[conf < .6] == yte[conf < .6]).mean()), 4) if (conf < .6).any() else None

    # ---- 8. feature importance (permutation, on test) ----------------------------
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(model, Xte, yte, scoring="f1_macro", n_repeats=5, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=FEATURE_NAMES).sort_values(ascending=False)
    imp.to_csv(EXP_DIR / "permutation_importance.csv", header=["importance_f1_drop"])
    plt.figure(figsize=(7, 6)); imp.head(15)[::-1].plot.barh(color="#e76f51")
    plt.xlabel("drop in macro-F1 when feature is shuffled"); plt.title("Top-15 permutation importances (test)")
    plt.tight_layout(); plt.savefig(VIS_DIR / "permutation_importance.png", dpi=130); plt.close()

    # ---- 9. feature-group ablation (CV on train, unseen JDs) ---------------------
    from sklearn.model_selection import cross_val_score
    abl = []
    def cv_score(cols):
        return cross_val_score(clone(model), Xtr[cols], ytr, groups=df.loc[tr_idx, "jd_id"], cv=GroupKFold(5), scoring="f1_macro").mean()
    abl.append({"feature_set": "ALL", "cv_f1_macro": round(cv_score(FEATURE_NAMES), 4)})
    for g, cols in FEATURE_GROUPS.items():
        abl.append({"feature_set": f"only {g}", "cv_f1_macro": round(cv_score(cols), 4)})
        abl.append({"feature_set": f"all minus {g}", "cv_f1_macro": round(cv_score([c for c in FEATURE_NAMES if c not in cols]), 4)})
    abl_df = pd.DataFrame(abl)
    abl_df.to_csv(EXP_DIR / "feature_ablation.csv", index=False)

    # ---- 10. error analysis -------------------------------------------------------
    wrong = te[~te.correct].copy()
    wrong["confidence"] = proba[~te.correct.values].max(1)
    wrong["root_cause_tags"] = wrong.apply(root_cause_tags, axis=1)
    all_tags = pd.Series([t for ts in wrong.root_cause_tags for t in ts]).value_counts()
    out["n_test"], out["n_errors"] = int(len(te)), int(len(wrong))
    out["error_root_cause_counts"] = all_tags.to_dict()
    only_noise = wrong.root_cause_tags.apply(lambda t: t == ["label_noise (annotator flip)"]).sum()
    out["errors_explained_solely_by_label_noise"] = int(only_noise)
    out["errors_with_any_data_cause"] = int((wrong.root_cause_tags.apply(lambda t: t != ["unexplained / model limitation"])).sum())
    # distance of errors: adjacent-class vs two-class errors
    out["errors_two_classes_apart"] = int((np.abs(wrong.label_id - wrong.pred) == 2).sum())
    wrong.sort_values("confidence", ascending=False).drop(columns=["jd_text", "resume_text"]).to_csv(EXP_DIR / "all_test_errors.csv", index=False)
    top = wrong.sort_values("confidence", ascending=False).head(8)
    cases = []
    for r in top.itertuples():
        ft = feats.loc[r.Index, FEATURE_NAMES]
        cases.append({"pair_id": int(r.pair_id), "category": r.jd_category, "true": LABELS[r.label_id], "pred": LABELS[r.pred],
                      "confidence": round(float(r.confidence), 3), "latent_fit": r.latent_fit, "tags": r.root_cause_tags,
                      "mand_cov_seen_by_model": round(float(ft.mand_cov), 2), "true_mand_cov": r.true_mand_cov,
                      "resume_years_seen": float(ft.resume_years) if ft.exp_known else None, "true_years": round(r.true_years, 1),
                      "jd_text": r.jd_text, "resume_text": r.resume_text})
    json.dump(cases, open(EXP_DIR / "error_cases.json", "w"), indent=1, default=str)
    # error rate WITH vs WITHOUT each condition (lift) - counting tags only among errors is misleading
    te_tags = te.apply(root_cause_tags, axis=1)
    lift_rows = []
    for tag in sorted({t for ts in te_tags for t in ts if not t.startswith("unexplained")}):
        has = te_tags.apply(lambda ts: tag in ts).values
        lift_rows.append({"condition": tag, "n_with": int(has.sum()), "error_rate_with": round(float((~te.correct.values[has]).mean()), 3),
                          "n_without": int((~has).sum()), "error_rate_without": round(float((~te.correct.values[~has]).mean()), 3)})
    lift_df = pd.DataFrame(lift_rows)
    lift_df.to_csv(EXP_DIR / "error_rate_by_condition.csv", index=False)
    out["error_rate_by_condition"] = lift_rows

    # information-ceiling diagnostic (uses hidden generator columns ONLY for analysis, never as model features)
    from sklearn.ensemble import RandomForestClassifier
    d = df.loc[tr_idx].copy()
    req = d.jd_req_years.fillna(0)
    d["exp_true_score"] = np.where(req > 0, np.minimum(1, d.true_years / req.replace(0, 1)), 1)
    d["same_domain"] = (d.resume_category == d.jd_category).astype(int)
    rf = RandomForestClassifier(200, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    gk = GroupKFold(5)
    X_plus = Xtr.copy(); X_plus["true_mand_cov"] = d.true_mand_cov.values
    out["information_ceiling_diagnostic_cv_f1_macro"] = {
        "RF on extracted text features (what a text-only model sees)": round(float(cross_val_score(rf, Xtr, ytr, groups=d.jd_id, cv=gk, scoring="f1_macro").mean()), 4),
        "RF on extracted features + TRUE mandatory coverage (hidden/stuffed skills revealed)": round(float(cross_val_score(rf, X_plus, ytr, groups=d.jd_id, cv=gk, scoring="f1_macro").mean()), 4),
        "RF on TRUE profile (true coverage, years, education, domain)": round(float(cross_val_score(rf, d[["true_mand_cov", "exp_true_score", "same_domain", "true_edu"]], ytr, groups=d.jd_id, cv=gk, scoring="f1_macro").mean()), 4),
    }
    out["extraction_quality"] = extraction_quality(df)
    json.dump(out, open(EXP_DIR / "final_evaluation.json", "w"), indent=1, default=str)
    return out, cat_df, loco_df, sub_df, abl_df, imp


if __name__ == "__main__":
    res = run_full_evaluation()
    print(json.dumps(res[0], indent=1, default=str)[:6000])
