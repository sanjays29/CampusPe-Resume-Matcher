# Exploratory Data Analysis - findings

All statistics are computed on the **training split** (4480 pairs, 320 job descriptions). Data is synthetic (see `dataset/DATA_CARD.md`), so findings describe the simulator and the pipeline, not real hiring.

## Finding 1 - Classes are fairly balanced, but ~6.2% of labels are noisy
Class shares: {'Unsuitable': 0.371, 'Suitable': 0.348, 'Partially Suitable': 0.281}. Because 6% of labels were flipped to a neighbouring class on purpose (annotator disagreement), only 93.8% of observed labels equal the noise-free label. This caps achievable accuracy below 100% (the per-class effect is examined in evaluation).  
![f1](visualizations/eda_01_class_balance_label_noise.png)

## Finding 2 - Mandatory-skill coverage is the strongest single signal
Median coverage by label: {'Unsuitable': 0.143, 'Partially Suitable': 0.5, 'Suitable': 0.75}. Kruskal-Wallis H=2709.8, p=0.00e+00. Spearman correlation with the ordinal label: coverage 0.773, TF-IDF cosine 0.671.  
![f2](visualizations/eda_02_mandatory_coverage.png)

## Finding 3 - TF-IDF cosine is informative mostly because it encodes the domain; inside a domain it is a weaker signal than requirement coverage
AUC for 'Suitable vs rest' over all pairs: cosine 0.815 vs mandatory coverage 0.885. Restricted to same-domain pairs the AUCs are cosine 0.661 vs coverage 0.807. Median cosine in same-domain pairs by label: {'Unsuitable': 0.073, 'Partially Suitable': 0.1, 'Suitable': 0.121} (absolute differences are tiny, so thresholds on cosine are fragile). Cosine measures shared vocabulary, not whether *mandatory* requirements are met - this motivates the engineered coverage features and explains why the cosine baseline is the weakest model.  
![f3](visualizations/eda_03_cosine_vs_coverage.png)

## Finding 4 - Experience is a weak and confounded marginal signal; missing experience is common and must not be read as a mismatch
Over all pairs, Spearman(label, raw resume years) = -0.079 and Spearman(label, years/required) = -0.004 - i.e. zero or even negative, a misleading relationship caused by confounding: other-domain resumes (almost always Unsuitable) have a flat 0-10 year spread, while same-domain resumes are matched to the JD's seniority. Within same-domain pairs the correlations are {'raw_years': 0.049, 'years_over_required': 0.093, 'exp_gap': 0.088}. 9.2% of resumes state/date no experience; their label mix is {'Unsuitable': 0.324, 'Partially Suitable': 0.359, 'Suitable': 0.317} vs {'Unsuitable': 0.375, 'Partially Suitable': 0.273, 'Suitable': 0.352} when stated (chi-square=13.52, p=0.0012). Composition of the missing group: {'share_same_domain(tailored)': 0.737, 'share_true_years_below_1': 0.507, 'known_share_same_domain(tailored)': 0.626, 'known_share_true_years_below_1': 0.15}. Because missing experience is not systematically 'bad', it is encoded with an explicit `exp_known` flag and neutral gap/ratio values instead of 0 years.  
![f4](visualizations/eda_04_experience.png)

## Finding 5 - Anomaly: keyword-stuffed resumes look better than they are
243 training resumes (5.4%) list JD skills the candidate does not have. Their apparent coverage is 0.741 against a true coverage of 0.43 (non-stuffed tailored resumes: 0.617). Their labels: {'Unsuitable': 0.412, 'Partially Suitable': 0.292, 'Suitable': 0.296}. A model that only reads text cannot tell these apart; this is an irreducible-error source quantified in the error analysis.  
![f5](visualizations/eda_05_keyword_stuffing.png)

## Finding 6 - Domain mismatch almost always means Unsuitable; no job category dominates the label mix
Label mix by domain match (0 = resume's dominant skill domain differs from the JD's): {0.0: {'Unsuitable': 0.896, 'Partially Suitable': 0.099, 'Suitable': 0.004}, 1.0: {'Unsuitable': 0.122, 'Partially Suitable': 0.367, 'Suitable': 0.511}}. Label distribution does not differ significantly between job categories (chi-square p=0.89); per-category *model* performance is evaluated separately.  
![f6](visualizations/eda_06_domain_category.png)

## Finding 7 - Engineered features are strongly correlated; skill-count is only moderately informative and resume length is not
`mand_cov` and `total_mand_cov` correlate at 0.987 (redundant; the regularised / tree-based models tolerate this). Number of recognised skills correlates 0.276 with the label (partly legitimate: same-domain resumes list more JD-relevant skills) and log resume length 0.033 (no length effect in this synthetic data; on real resumes verbosity could become a spurious signal, so this is listed under limitations).  
![f7](visualizations/eda_07_correlation_heatmap.png)

## Data-quality checks
* Duplicate resume texts: 0 of 5600.
* Resumes without stated/dated experience: 9.2%; without recognised education: 7.8%; without a skills section: 5.6%.
* JDs without an experience requirement: 13.7%; without a qualification requirement: 19.4%.
* Resume length (words): median 72; IQR outliers: 2.
* Inconsistent formats (3 date formats, 3 heading styles, 4 bullet glyphs, upper/title/lower-case skills, aliases, ~2% typos) are injected on purpose and handled in `src/preprocessing.py`.
