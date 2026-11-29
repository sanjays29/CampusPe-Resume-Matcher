# Critical-thinking answers (with evidence from this repo)

All numbers are produced by the scripts in `src/` and stored in `reports/experiment_results/`.
Caveat for everything below: the data is synthetic (see `dataset/DATA_CARD.md`).

## 1. How would I verify that a model reporting 98% accuracy is reliable?
Treat 98% as a hypothesis to falsify:
1. **Ceiling check.** What is the best possible score given label noise? Here, observed labels agree with the noise-free labels on only **93.6%** of the test pairs, so a model claiming 98% on this data would have to be *learning the noise* - i.e. leakage or memorisation. Our model scores 77.1% accuracy.
2. **Leakage audit.** Split by group (JD), fit all vectorisers on train only, confirm no overlapping texts (asserted in `train.py`, `tests/test_pipeline.py`), and check that no feature is derived from the label (tested).
3. **Label-shuffle test** (`src/sanity_checks.py`): with shuffled labels our grouped-CV macro-F1 falls to **0.336** (chance 0.33), so the pipeline is not leaking labels. I also ran random vs grouped CV: **0.738 vs 0.736** - on *this* feature set JD-level leakage did not inflate scores (features are aggregates, not JD identity), so grouping here is precautionary, not corrective. Reporting that honestly matters: I would not claim leakage that I did not measure.
4. **Baselines and class balance.** Majority-class accuracy is 35.8% and the cosine baseline 61.2%; 98% on an imbalanced set could be the majority class. Always look at per-class precision/recall/F1 (our *Partially Suitable* F1 is only 0.63 even though accuracy is 77%).
5. **Out-of-distribution test.** Hold out whole categories (leave-one-category-out mean macro-F1 0.752, worst 0.686) and test hand-written real-style inputs.
6. **Calibration / confidence** and confidence intervals (1,120 test pairs => ~+-1.3 points of accuracy standard error).

## 2. How would I find the root cause of incorrect predictions?
Don't guess: attach a *cause tag* to every error and compare the error rate **with vs without** each condition (a raw count of tags among errors is misleading - e.g. hidden skills appear in 185 of 256 errors, but they also appear in 62% of all test pairs). From `reports/error_analysis.md`:

| condition | error rate with | without |
|---|---|---|
| annotator label flip | 0.833 | 0.187 |
| keyword stuffing | 0.478 | 0.218 |
| near decision boundary | 0.358 | 0.203 |
| exaggerated experience | 0.316 | 0.226 |
| true skill not written (hidden) | 0.265 | 0.168 |
| experience missing | 0.208 | 0.231 (not a driver) |

Then read individual cases (9 are documented) and run an **information-ceiling diagnostic**: the same RF scores 0.730 macro-F1 on text-derived features, **0.850** if the hidden/stuffed skills were revealed, 0.863 with the full true profile. So most remaining error is information missing from the text rather than a modelling flaw. With real data the same procedure applies, using human-reviewed error categories instead of simulator tags.

## 3. How would I improve performance without collecting more data?
Measured on grouped CV of the training split:
* Engineered requirement-coverage features instead of text similarity: TF-IDF-only features 0.61 macro-F1 -> all features 0.73-0.74 (feature ablation: removing the skill group drops CV F1 from 0.736 to 0.649, whereas removing the domain group costs 0.013 and removing text-similarity, experience, education or structure changes it by < 0.01).
* Hyper-parameter search with grouped CV (`experiment_log_hyperparameter_search.csv`), class weighting, regularisation (LR overfit gap 0.008; RF 0.046, controlled with `min_samples_leaf`).
* Ideas I tested and **rejected**: removing job-title lines as skill evidence (E7: +0.008 LR / +0.005 RF vs a fold-std of ~0.017 - within noise, not adopted); char-n-gram TF-IDF (E2: no gain).
* Operating-point choices instead of modelling: the model is far more accurate when confident (accuracy **0.903** on the 41.5% of pairs with confidence >= 0.8), so abstaining / human review on low-confidence pairs improves reliability without any new data.
* Untested next steps: evidence-strength features (skill corroborated in bullets) against keyword stuffing, ordinal modelling for the middle class, ensembling, semantic skill matching.

## 4. How does the solution handle unseen skills, job roles and candidate profiles?
* **Unseen skills:** the JD parser extracts requirement phrases that are not in the skill dictionary ("MLflow", "Gaussian, ORCA, DFT") and matches them against the resume (exact phrase -> all tokens -> fuzzy single token). They enter the score through `unk_mand_cov` and are listed in `matched_skills` / `missing_mandatory_skills`, with a warning that they were matched by text only. A unit test uses a quantum-chemistry JD that shares nothing with the taxonomy and passes.
* **Unseen roles/categories:** leave-one-category-out retraining (category never seen) gives mean macro-F1 **0.752** (worst: backend 0.686) vs 0.76 overall - the features are role-agnostic (coverage, gaps, flags), not role-specific words.
* **Unseen profiles / missing data:** missing experience/education are neutral with explicit flags and reported as `not_stated_in_resume`, not as mismatches. Empty/too-short inputs return `status: insufficient_information` instead of a guess.
* **Known weakness:** the dictionary cannot see synonyms or implied skills (a resume with scikit-learn but not the words "machine learning" is flagged as missing it; the output adds a `related_evidence_in_resume` hint but the score is unchanged), and the quality of the unseen-phrase parser on real JDs is untested.

## 5. How would I monitor performance and detect degradation after deployment?
`src/monitoring.py` implements PSI drift per feature and health rates. Plan:
1. **Input drift:** weekly PSI of all 29 features vs the training reference (>0.25 alarm). Demo: train vs test max PSI = 0.18 (differences between 80 JDs), whereas a simulated shift (fewer skills, lower coverage, half the experience hidden) gives PSI 7.9 / 2.8 / 0.88 for `n_resume_skills` / `total_mand_cov` / `exp_known`.
2. **Operational health rates:** share of resumes with no recognised skills, missing experience/education, JDs with no detected mandatory skill, share with unseen requirement phrases (currently 46% on test JDs because of the generator's extras), PDF extraction failures, `insufficient_information` rate.
3. **Output drift:** distribution of scores / predicted classes / confidence; share of confidence < 0.6.
4. **Ground truth feedback:** log recruiter decisions (shortlist, reject, override); compute rolling macro-F1 and per-class recall on delayed labels; compare against the offline numbers above (0.76 macro-F1).
5. **Canary set** of fixed resume-JD pairs (the `sample_inputs/` files) run on each deploy; alert if scores move > 5 points. Shadow-deploy retrained models before replacing the current one.

## 6. Three most significant limitations
1. **Synthetic data and self-defined labels.** All metrics are conditional on my simulator; real recruiter agreement is unknown, and I tuned the JD parser while looking at generated JDs. Evidence: the label-noise ceiling and the fact that three very different models land within ~3 macro-F1 points (0.732-0.761) - the data, not the algorithm, determines the result. *Fix:* collect/annotate a few hundred real resume-JD pairs with 2 reviewers, measure inter-annotator agreement, evaluate and fine-tune on it before any use.
2. **Lexical skill matching.** No synonyms or implied skills (scikit-learn => machine learning), job titles count as skill evidence, English only, regex parsing of PDF text layout (multi-column resumes can scramble sections). Evidence: hand-written sample test (`sample_inputs/`), E7 experiment. *Fix:* skill ontology / sentence-embedding similarity for unmatched requirements, section-aware extraction, evaluate skill recall on a hand-labelled real sample.
3. **Text-only information ceiling and the middle class.** Hidden or stuffed skills are invisible to the model: stuffed resumes have 0.478 error rate and the *Partially Suitable* class has F1 0.629 (vs 0.889 for Unsuitable). Correct-but-confident wrong predictions mostly come from label noise. *Fix:* corroboration features, abstention below a confidence threshold, assessments for unevidenced mandatory skills, and probability-based rather than hard labels for borderline candidates.

## Extra honesty note - an experiment that did not support my design
Experiment E6 (`experiment_log_feature_experiments.csv`) encodes missing experience/education as 0 years / lowest degree with no flags. It scores the **same** (LR 0.726, RF 0.728 vs 0.726 / 0.731), so the `exp_known`/`edu_known` design is justified by *correctness and explainability* (an unstated value must not be reported as a confirmed mismatch), not by a metric gain on this data.
