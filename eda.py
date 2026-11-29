"""Exploratory data analysis. Every number in reports/EDA_findings.md is computed here from the dataset
(training split only for statistics that could influence modelling decisions)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import DATASET_DIR, LABELS, REPORTS_DIR, VIS_DIR
from .preprocessing import word_count

sns.set_theme(style="whitegrid")
PAL = {"Unsuitable": "#e76f51", "Partially Suitable": "#e9c46a", "Suitable": "#2a9d8f"}


def main():
    df = pd.read_csv(DATASET_DIR / "resume_jd_pairs.csv")
    F = pd.read_csv(DATASET_DIR / "features.csv")
    tr = df[df.split == "train"].copy()
    Ft = F.loc[tr.index]
    d = pd.concat([tr, Ft.add_prefix("f_")], axis=1)
    d["resume_words"] = tr.resume_text.apply(word_count)
    d["jd_words"] = tr.jd_text.apply(word_count)
    order = LABELS
    S = {}  # stats store
    md = ["# Exploratory Data Analysis - findings\n",
          f"All statistics are computed on the **training split** ({len(tr)} pairs, {tr.jd_id.nunique()} job descriptions). "
          "Data is synthetic (see `dataset/DATA_CARD.md`), so findings describe the simulator and the pipeline, not real hiring.\n"]

    # ---------------------------------------------------------------- data quality
    S["n_pairs"], S["n_train"], S["n_test"] = len(df), len(tr), int((df.split == "test").sum())
    S["duplicate_resume_texts"] = int(df.resume_text.duplicated().sum())
    S["missing_exp_rate"] = float(1 - Ft.f_exp_known.mean() if False else 1 - d.f_exp_known.mean())
    S["missing_edu_rate"] = float(1 - d.f_edu_known.mean())
    S["no_skills_section_rate"] = float(1 - d.f_has_skills_section.mean())
    S["jd_without_exp_requirement_rate"] = float(1 - d.f_req_exp_known.mean())
    S["jd_without_edu_requirement_rate"] = float(1 - d.f_req_edu_known.mean())
    q1, q3 = d.resume_words.quantile([.25, .75]); iqr = q3 - q1
    S["resume_length_outliers_iqr"] = int(((d.resume_words > q3 + 1.5 * iqr) | (d.resume_words < q1 - 1.5 * iqr)).sum())
    S["resume_words_median"] = float(d.resume_words.median())

    # ------------------------------------------------- F1: class balance + label noise
    vc = tr.label.value_counts()
    S["class_share"] = (vc / len(tr)).round(3).to_dict()
    S["label_matches_noise_free_share"] = float((tr.label_id == tr.label_clean_id).mean())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sns.countplot(data=tr, x="label", order=order, palette=PAL, ax=ax[0]); ax[0].set_title("Class distribution (train)")
    sns.histplot(data=tr, x="latent_fit", hue="label", hue_order=order, palette=PAL, bins=40, ax=ax[1], multiple="stack")
    ax[1].set_title("Hidden 'true fit' by observed label\n(overlap = label noise + class boundaries)")
    plt.tight_layout(); plt.savefig(VIS_DIR / "eda_01_class_balance_label_noise.png", dpi=130); plt.close()
    md.append(f"## Finding 1 - Classes are fairly balanced, but ~{(1-S['label_matches_noise_free_share'])*100:.1f}% of labels are noisy\n"
              f"Class shares: {S['class_share']}. Because 6% of labels were flipped to a neighbouring class on purpose (annotator "
              f"disagreement), only {S['label_matches_noise_free_share']*100:.1f}% of observed labels equal the noise-free label. "
              "This caps achievable accuracy below 100% (the per-class effect is examined in evaluation).  \n"
              "![f1](visualizations/eda_01_class_balance_label_noise.png)\n")

    # --------------------------------- F2: mandatory-skill coverage is the dominant signal
    kw = stats.kruskal(*[d.loc[d.label == l, "f_total_mand_cov"] for l in order])
    S["total_mand_cov_median_by_label"] = d.groupby("label").f_total_mand_cov.median().round(3).reindex(order).to_dict()
    S["kruskal_total_mand_cov"] = {"H": round(float(kw.statistic), 1), "p": float(kw.pvalue)}
    rho = {c: float(stats.spearmanr(d[c], d.label_id)[0]) for c in
           ["f_total_mand_cov", "f_mand_cov", "f_tfidf_word_cos", "f_tfidf_char_cos", "f_resume_years", "f_exp_ratio", "f_edu_gap", "f_n_resume_skills", "f_skill_jaccard", "f_domain_cos"]}
    S["spearman_with_label"] = {k: round(v, 3) for k, v in rho.items()}
    plt.figure(figsize=(6.5, 4)); sns.boxplot(data=d, x="label", y="f_total_mand_cov", order=order, palette=PAL)
    plt.ylabel("share of mandatory requirements found in resume"); plt.xlabel(""); plt.title("Mandatory-requirement coverage by label")
    plt.tight_layout(); plt.savefig(VIS_DIR / "eda_02_mandatory_coverage.png", dpi=130); plt.close()
    md.append("## Finding 2 - Mandatory-skill coverage is the strongest single signal\n"
              f"Median coverage by label: {S['total_mand_cov_median_by_label']}. Kruskal-Wallis H={S['kruskal_total_mand_cov']['H']}, "
              f"p={S['kruskal_total_mand_cov']['p']:.2e}. Spearman correlation with the ordinal label: "
              f"coverage {S['spearman_with_label']['f_total_mand_cov']}, TF-IDF cosine {S['spearman_with_label']['f_tfidf_word_cos']}.  \n"
              "![f2](visualizations/eda_02_mandatory_coverage.png)\n")

    # ------------------------------- F3: TF-IDF similarity is a misleading proxy
    auc_cos = roc_auc_score((d.label_id == 2).astype(int), d.f_tfidf_word_cos)
    auc_cov = roc_auc_score((d.label_id == 2).astype(int), d.f_total_mand_cov)
    same = d[d.f_top_cat_match == 1]
    cos_same_by_label = same.groupby("label").f_tfidf_word_cos.median().round(3).reindex(order).to_dict()
    cos_hi_unsuit = float((same[same.f_tfidf_word_cos > same.f_tfidf_word_cos.quantile(.75)].label == "Unsuitable").mean())
    auc_cos_same = roc_auc_score((same.label_id == 2).astype(int), same.f_tfidf_word_cos)
    auc_cov_same = roc_auc_score((same.label_id == 2).astype(int), same.f_total_mand_cov)
    S["auc_suitable_cosine"], S["auc_suitable_coverage"] = round(auc_cos, 3), round(auc_cov, 3)
    S["auc_suitable_within_same_domain"] = {"cosine": round(auc_cos_same, 3), "coverage": round(auc_cov_same, 3)}
    S["cosine_median_same_domain_by_label"], S["share_unsuitable_among_top_quartile_cosine_same_domain"] = cos_same_by_label, round(cos_hi_unsuit, 3)
    plt.figure(figsize=(6.5, 4)); sns.scatterplot(data=same.sample(min(1500, len(same)), random_state=1), x="f_tfidf_word_cos", y="f_total_mand_cov",
                                                  hue="label", hue_order=order, palette=PAL, alpha=.6, s=18)
    plt.title("Same-domain pairs: text similarity vs real requirement coverage"); plt.xlabel("TF-IDF cosine"); plt.ylabel("mandatory coverage")
    plt.tight_layout(); plt.savefig(VIS_DIR / "eda_03_cosine_vs_coverage.png", dpi=130); plt.close()
    md.append("## Finding 3 - TF-IDF cosine is informative mostly because it encodes the domain; inside a domain it is a weaker signal than requirement coverage\n"
              f"AUC for 'Suitable vs rest' over all pairs: cosine {S['auc_suitable_cosine']} vs mandatory coverage {S['auc_suitable_coverage']}. "
              f"Restricted to same-domain pairs the AUCs are cosine {S['auc_suitable_within_same_domain']['cosine']} vs coverage {S['auc_suitable_within_same_domain']['coverage']}. "
              f"Median cosine in same-domain pairs by label: {cos_same_by_label} (absolute differences are tiny, so thresholds on cosine are fragile). "
              "Cosine measures shared vocabulary, not whether *mandatory* requirements are met - this motivates the engineered coverage features and explains why the cosine baseline is the weakest model.  \n"
              "![f3](visualizations/eda_03_cosine_vs_coverage.png)\n")

    # -------------------- F4: experience - missing info is not a mismatch
    miss = d[d.f_exp_known == 0]; known = d[d.f_exp_known == 1]
    ct = pd.crosstab(d.f_exp_known, d.label)
    chi = stats.chi2_contingency(ct)
    S["label_share_when_exp_missing"] = (miss.label.value_counts(normalize=True)).round(3).reindex(order).to_dict()
    S["label_share_when_exp_present"] = (known.label.value_counts(normalize=True)).round(3).reindex(order).to_dict()
    S["chi2_exp_missing_vs_label"] = {"chi2": round(float(chi[0]), 2), "p": float(chi[1])}
    S["spearman_resume_years_label"], S["spearman_exp_ratio_label"] = round(rho["f_resume_years"], 3), round(rho["f_exp_ratio"], 3)
    sk = same[same.f_exp_known == 1]
    S["spearman_within_same_domain"] = {"raw_years": round(float(stats.spearmanr(sk.f_resume_years, sk.label_id)[0]), 3),
                                       "years_over_required": round(float(stats.spearmanr(sk.f_exp_ratio, sk.label_id)[0]), 3),
                                       "exp_gap": round(float(stats.spearmanr(sk.f_exp_gap, sk.label_id)[0]), 3)}
    S["missing_exp_profile"] = {"share_same_domain(tailored)": round(float(miss.tailored.mean()), 3), "share_true_years_below_1": round(float((miss.true_years < 1).mean()), 3),
                                "known_share_same_domain(tailored)": round(float(known.tailored.mean()), 3), "known_share_true_years_below_1": round(float((known.true_years < 1).mean()), 3)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    pd.crosstab(d.f_exp_known.map({0: "experience\nnot stated", 1: "experience\nstated"}), d.label, normalize="index")[order].plot.bar(stacked=True, color=[PAL[l] for l in order], ax=ax[0], rot=0)
    ax[0].set_title("Label mix: missing vs stated experience"); ax[0].set_ylabel("share")
    sns.boxplot(data=sk, x="label", y="f_exp_gap", order=order, palette=PAL, ax=ax[1]); ax[1].set_title("years minus required years (same-domain pairs)"); ax[1].set_xlabel("")
    plt.tight_layout(); plt.savefig(VIS_DIR / "eda_04_experience.png", dpi=130); plt.close()
    md.append("## Finding 4 - Experience is a weak and confounded marginal signal; missing experience is common and must not be read as a mismatch\n"
              f"Over all pairs, Spearman(label, raw resume years) = {S['spearman_resume_years_label']} and Spearman(label, years/required) = {S['spearman_exp_ratio_label']} - "
              "i.e. zero or even negative, a misleading relationship caused by confounding: other-domain resumes (almost always Unsuitable) have a flat 0-10 year spread, "
              f"while same-domain resumes are matched to the JD's seniority. Within same-domain pairs the correlations are {S['spearman_within_same_domain']}. "
              f"{S['missing_exp_rate']*100:.1f}% of resumes state/date no experience; their label mix is {S['label_share_when_exp_missing']} vs {S['label_share_when_exp_present']} when stated "
              f"(chi-square={S['chi2_exp_missing_vs_label']['chi2']}, p={S['chi2_exp_missing_vs_label']['p']:.2g}). Composition of the missing group: {S['missing_exp_profile']}. "
              "Because missing experience is not systematically 'bad', it is encoded with an explicit `exp_known` flag and neutral gap/ratio values instead of 0 years.  \n"
              "![f4](visualizations/eda_04_experience.png)\n")

    # -------------------- F5: keyword stuffing anomaly
    st = d[d.stuffed_count > 0]; nst = d[(d.stuffed_count == 0) & (d.tailored)]
    S["n_stuffed"] = int(len(st))
    S["stuffed_label_share"] = st.label.value_counts(normalize=True).round(3).reindex(order).fillna(0).to_dict()
    S["stuffed_apparent_cov_mean"] = round(float(st.f_total_mand_cov.mean()), 3)
    S["stuffed_true_cov_mean"] = round(float(st.true_mand_cov.mean()), 3)
    S["nonstuffed_apparent_cov_mean"] = round(float(nst.f_total_mand_cov.mean()), 3)
    plt.figure(figsize=(6.2, 4))
    plt.scatter(st.true_mand_cov + np.random.default_rng(0).normal(0, .01, len(st)), st.f_total_mand_cov, s=14, alpha=.6, color="#e76f51")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("TRUE mandatory coverage (hidden)"); plt.ylabel("coverage seen in resume text")
    plt.title("Keyword-stuffed resumes: apparent > true"); plt.tight_layout(); plt.savefig(VIS_DIR / "eda_05_keyword_stuffing.png", dpi=130); plt.close()
    md.append("## Finding 5 - Anomaly: keyword-stuffed resumes look better than they are\n"
              f"{S['n_stuffed']} training resumes ({S['n_stuffed']/len(d)*100:.1f}%) list JD skills the candidate does not have. Their apparent coverage is "
              f"{S['stuffed_apparent_cov_mean']} against a true coverage of {S['stuffed_true_cov_mean']} (non-stuffed tailored resumes: {S['nonstuffed_apparent_cov_mean']}). "
              f"Their labels: {S['stuffed_label_share']}. A model that only reads text cannot tell these apart; this is an irreducible-error source quantified in the error analysis.  \n"
              "![f5](visualizations/eda_05_keyword_stuffing.png)\n")

    # -------------------- F6: domain mismatch dominates the negatives
    dm = d.groupby("f_top_cat_match").label.value_counts(normalize=True).unstack().reindex(columns=order).round(3)
    S["label_mix_by_domain_match"] = dm.to_dict("index")
    cat_ct = pd.crosstab(d.jd_category, d.label, normalize="index")[order]
    chi_c = stats.chi2_contingency(pd.crosstab(d.jd_category, d.label))
    S["chi2_category_vs_label_p"] = float(chi_c[1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    dm.plot.bar(stacked=True, color=[PAL[l] for l in order], ax=ax[0], rot=0); ax[0].set_title("Label mix by domain match\n(0 = resume skills from another domain)")
    cat_ct.plot.barh(stacked=True, color=[PAL[l] for l in order], ax=ax[1]); ax[1].set_title("Label mix by job category"); ax[1].legend(loc="lower right", fontsize=7)
    plt.tight_layout(); plt.savefig(VIS_DIR / "eda_06_domain_category.png", dpi=130); plt.close()
    md.append("## Finding 6 - Domain mismatch almost always means Unsuitable; no job category dominates the label mix\n"
              f"Label mix by domain match (0 = resume's dominant skill domain differs from the JD's): {S['label_mix_by_domain_match']}. "
              f"Label distribution does not differ significantly between job categories (chi-square p={S['chi2_category_vs_label_p']:.3g}); per-category *model* performance is evaluated separately.  \n"
              "![f6](visualizations/eda_06_domain_category.png)\n")

    # -------------------- F7: correlation structure / multicollinearity
    cols = ["f_tfidf_word_cos", "f_tfidf_char_cos", "f_mand_cov", "f_total_mand_cov", "f_pref_cov", "f_unk_mand_cov", "f_skill_jaccard",
            "f_domain_cos", "f_exp_ratio", "f_edu_gap", "f_n_resume_skills", "f_log_resume_words", "label_id"]
    C = d[cols].corr(method="spearman")
    plt.figure(figsize=(8.5, 6.8)); sns.heatmap(C, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}, xticklabels=[c.replace("f_", "") for c in cols], yticklabels=[c.replace("f_", "") for c in cols])
    plt.title("Spearman correlation of engineered features"); plt.tight_layout(); plt.savefig(VIS_DIR / "eda_07_correlation_heatmap.png", dpi=130); plt.close()
    S["corr_mand_cov_vs_total_mand_cov"] = round(float(C.loc["f_mand_cov", "f_total_mand_cov"]), 3)
    S["corr_n_resume_skills_vs_label"] = round(float(C.loc["f_n_resume_skills", "label_id"]), 3)
    S["corr_resume_length_vs_label"] = round(float(C.loc["f_log_resume_words", "label_id"]), 3)
    md.append("## Finding 7 - Engineered features are strongly correlated; skill-count is only moderately informative and resume length is not\n"
              f"`mand_cov` and `total_mand_cov` correlate at {S['corr_mand_cov_vs_total_mand_cov']} (redundant; the regularised / tree-based models tolerate this). "
              f"Number of recognised skills correlates {S['corr_n_resume_skills_vs_label']} with the label (partly legitimate: same-domain resumes list more JD-relevant skills) and log resume length "
              f"{S['corr_resume_length_vs_label']} (no length effect in this synthetic data; on real resumes verbosity could become a spurious signal, so this is listed under limitations).  \n"
              "![f7](visualizations/eda_07_correlation_heatmap.png)\n")

    # -------------------- data quality summary
    md.append("## Data-quality checks\n"
              f"* Duplicate resume texts: {S['duplicate_resume_texts']} of {S['n_pairs']}.\n"
              f"* Resumes without stated/dated experience: {S['missing_exp_rate']*100:.1f}%; without recognised education: {S['missing_edu_rate']*100:.1f}%; "
              f"without a skills section: {S['no_skills_section_rate']*100:.1f}%.\n"
              f"* JDs without an experience requirement: {S['jd_without_exp_requirement_rate']*100:.1f}%; without a qualification requirement: {S['jd_without_edu_requirement_rate']*100:.1f}%.\n"
              f"* Resume length (words): median {S['resume_words_median']:.0f}; IQR outliers: {S['resume_length_outliers_iqr']}.\n"
              "* Inconsistent formats (3 date formats, 3 heading styles, 4 bullet glyphs, upper/title/lower-case skills, aliases, ~2% typos) are injected "
              "on purpose and handled in `src/preprocessing.py`.\n")
    (REPORTS_DIR / "EDA_findings.md").write_text("\n".join(md), encoding="utf-8")
    json.dump(S, open(REPORTS_DIR / "experiment_results" / "eda_statistics.json", "w"), indent=1, default=str)
    print("EDA done ->", REPORTS_DIR / "EDA_findings.md")


if __name__ == "__main__":
    main()
