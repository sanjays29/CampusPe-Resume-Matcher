# CampusPe Resume-Matcher - ML-based resume ↔ job-description suitability

Submission for the CampusPe AI/ML Internship technical assignment.
Input: resume text/PDF + job-description text. Output: matching score (0-100), suitability (Suitable / Partially Suitable / Unsuitable), matched skills, missing mandatory requirements, experience and qualification assessment, and an explanation.

> **Read this first (honesty note).** No real labelled data was available (and this build environment had no internet), so the model is trained on a **synthetic, documented dataset** whose labels come from a formula plus noise. Reported metrics measure how well the pipeline recovers that simulator under realistic text distortions - **not** agreement with real recruiters. See `dataset/DATA_CARD.md` and the Limitations section.

## 1. Problem statement
Evaluate candidate-job suitability from skills, experience, qualifications and context, minimise misleading predictions, and keep working on unfamiliar resumes / job descriptions / skills without retraining.

## 2. Technologies
Python, pandas, NumPy, scikit-learn (TF-IDF, Logistic Regression, Random Forest, SVM, GridSearchCV/GroupKFold), SciPy (statistical tests), matplotlib/seaborn, pdfplumber (+pypdf fallback), joblib, Streamlit. No NLTK/spaCy and no paid or LLM APIs (regex + dictionary + TF-IDF only).

## 3. Repository layout
```
app.py                      Streamlit UI
run_all.sh / run_all.py      reproduce everything (sh for Linux/macOS, py for any OS)
requirements.txt            EXACT pinned versions used to build the model (Python 3.12)
requirements-flexible.txt   looser ranges for other Python versions
dataset/                    resume_jd_pairs.csv, features.csv, DATA_CARD.md
src/
  config.py  skills_taxonomy.py  data_generation.py
  preprocessing.py          PDF/text cleaning, sections, experience & education parsing
  feature_extraction.py     skill extraction, JD parsing (mandatory/preferred/unseen), 29 features, TF-IDF
  train.py                  baseline + LR + RF + SVM, grouped CV, model selection, saves bundle
  evaluation.py             metrics, confusion matrices, learning curve, subgroups, LOCO, calibration, ablation
  error_analysis.py  eda.py  experiments.py  sanity_checks.py  monitoring.py
  prediction.py             predict(resume, job_description)
models/matcher_bundle.joblib   trained vectorisers + selected model (~1.1 MB)
models/model_info.json         selected model + best hyper-parameters + library versions (rebuild recipe)
src/model_io.py                version-safe model loading with automatic deterministic rebuild
notebooks/walkthrough.ipynb
sample_inputs/              hand-written resumes/JD for manual testing
tests/test_pipeline.py      23 tests (see section 8)
reports/
  EDA_findings.md  error_analysis.md  critical_thinking.md  visualizations/  experiment_results/
```

## 4. Install and run
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact pinned versions (see below)
streamlit run app.py                                     # UI (uses the committed trained model)
```
**Versions (reproducibility).** The committed model was trained with Python 3.12.3, numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0 - all pinned in `requirements.txt`. Pickled scikit-learn/NumPy models only load under the versions that wrote them, so `src/model_io.py` records the versions inside the bundle and, **if loading fails or the versions differ** (other Python, other library versions, `pip install -r requirements-flexible.txt`), automatically **rebuilds the identical model from `dataset/`** using the stored best hyper-parameters (about 30 s, emits a warning, no grid search). The bundle contains no pandas objects (pandas 2.x vs 3.x pickles are not interchangeable). A rebuilt model is deterministic but, on different library versions, may differ from the committed one in the last decimals.

Retrain / reproduce everything (≈12-15 min CPU, deterministic, seed 42): `bash run_all.sh` (Linux/macOS) or `python run_all.py` (any OS); or step by step:
```bash
python -m src.data_generation   # dataset
python -m src.train             # features, models, model_comparison, saves models/matcher_bundle.joblib + model_info.json
python -m src.eda && python -m src.experiments && python -m src.evaluation && python -m src.error_analysis && python -m src.sanity_checks
python -m unittest discover -s tests -v
```
Test a prediction:
```python
from src.prediction import predict
res = predict(open("sample_inputs/resume_strong_ds.txt").read(), open("sample_inputs/jd_data_scientist.txt").read())
print(res["matching_score"], res["suitability"])
```
CLI: `python -m src.prediction sample_inputs/resume_strong_ds.txt sample_inputs/jd_data_scientist.txt`

## 5. Dataset methodology (summary - full detail in `dataset/DATA_CARD.md`)
5,600 synthetic pairs (400 JDs × 14 resumes, 8 job categories). Hidden true profile → resume text rendered with distortions (10% unwritten skills, 6% keyword stuffing, aliases, typos, missing sections, 3% overstated years) → label from a weighted formula + noise + 6% label flips. **Train/test split by job description** (320/80 JDs); TF-IDF fitted on train only; hidden generator columns are never features.

## 6. Pipeline / model architecture
1. **Preprocess:** normalise unicode/bullets, strip contact info, split sections, PDF → text.
2. **Extract:** dictionary skills with aliases (longest-match, word boundaries); JD sentences classified mandatory vs preferred by section headings/cue words; *unseen* requirement phrases (not in dictionary) extracted generically; experience (stated years or merged date ranges, education dates excluded); education level. Missing values stay `None`.
3. **29 features:** word + char TF-IDF cosine; mandatory / preferred / unseen-requirement coverage, #missing, Jaccard; domain-profile cosine; experience gap & ratio; education gap; `*_known` flags; resume length/skill count. Unknowns are neutral and flagged, never zero.
4. **Models:** (0) majority class, (1) baseline TF-IDF cosine + two tuned thresholds, (2) Logistic Regression, (3) Random Forest, (4) RBF-SVM; hyper-parameters by 5-fold **GroupKFold (group = JD)** on train, metric macro-F1, class-weight balanced. **Selection by CV score on train only**; test split scored once.
5. **Score:** `matching_score = 100 × (P(Suitable) + 0.5 × P(Partially Suitable))`; `suitability` = argmax class. 0 ≈ certainly unsuitable, 50 ≈ borderline/uncertain, 100 ≈ certainly suitable. Explanation = rule-derived facts + "what-if" group effects (replace a feature group by the training median and see the score change).
6. **Missing vs mismatch:** `confirmed_mismatch` only when both sides state a value and the resume is lower. Unstated → `not_stated_in_resume`. Mandatory skills not found → `not_found_in_resume` (absence of evidence), with `related_evidence_in_resume` hints. Empty/too-short input → `status: insufficient_information`, score `null`.

## 7. Results (test split: 1,120 pairs from 80 unseen JDs; all numbers in `reports/experiment_results/`)
| model | accuracy | macro-P | macro-R | macro-F1 | ROC-AUC (OvR macro) | CV macro-F1 (train, grouped) |
|---|---|---|---|---|---|---|
| Majority class | 0.358 | 0.119 | 0.333 | 0.176 | - | - |
| **Baseline** TF-IDF cosine + thresholds | 0.612 | 0.611 | 0.599 | 0.594 | 0.816* | - |
| Logistic Regression | 0.738 | 0.733 | 0.731 | 0.732 | 0.884 | 0.726 ± 0.017 |
| **Random Forest (selected)** | **0.771** | 0.761 | 0.763 | 0.761 | 0.893 | 0.736 ± 0.018 |
| SVM (RBF) | 0.746 | 0.741 | 0.739 | 0.740 | 0.886 | 0.729 ± 0.019 |
\*baseline: Suitable-vs-rest AUC only. RF Suitable-vs-rest AUC 0.911.

* Random Forest was chosen by highest CV macro-F1, but the three ML models are within about one CV standard deviation of each other; I do not claim a significant difference. All three beat the baseline by ≥ 13 macro-F1 points.
* Per-class F1 (RF): Unsuitable 0.889, Suitable 0.766, **Partially Suitable 0.629** (hardest). Confusion matrices: `reports/visualizations/confusion_matrix_test*.png`. Only 14 of 256 errors are two classes apart.
* **Ceiling:** observed labels agree with noise-free labels on 93.6% of test pairs, so ~94% accuracy is the realistic maximum on this data.
* **Over/under-fitting:** train macro-F1 0.778 vs CV 0.736 vs test 0.761 (RF); LR gap 0.008. Learning curve (`learning_curve.png`): CV rises 0.712 → 0.735 with more data while train stays ≈ 0.78, i.e. mild variance, mostly an information limit - an oracle given the hidden true profile reaches 0.863, a text-only model 0.730.
* **Generalisation:** per-category test macro-F1 from 0.673 (backend) to 0.822 (web_frontend); leave-one-category-out mean 0.752 (worst backend 0.686). Profiles: keyword-stuffed resumes accuracy 0.522, same-domain 0.725, other-domain 0.896.
* **Confidence:** accuracy 0.903 on the 41.5% of predictions with confidence ≥ 0.8; 0.583 below 0.6 (Brier, Suitable-vs-rest: 0.115).
* **Feature ablation / experiments** (`feature_ablation.csv`, `experiment_log_*.csv`): skill group is essential (0.736 → 0.649 without it); TF-IDF features alone 0.61. Rejected ideas are logged too (E2, E6, E7), including E6 - treating missing as zero scores the same, so the missing-information design is justified by correctness, not by accuracy.
* **Extraction quality** (vs hidden truth): education parsing 100% exact when found; experience within 1 year in 98% of resumes where found (stated/dated for ≈88%); JD experience/education requirements 100% exact on the synthetic JDs.
* EDA (≥ 5 findings with plots and tests): `reports/EDA_findings.md`. Error analysis (9 real cases): `reports/error_analysis.md`. Critical-thinking answers: `reports/critical_thinking.md`.

## 8. Testing
`python -m unittest discover -s tests -v` defines **23 tests** (22 always execute; the real-Streamlit one or the stub one is skipped depending on whether Streamlit is installed): extractors, JD parsing, unseen skills in an unrelated domain, missing-vs-mismatch semantics, degenerate inputs, determinism, train/test leakage, **model-bundle portability** (no pandas objects pickled; version-mismatch / corrupt-file → automatic rebuild gives identical predictions), **PDF extraction** (real PDFs generated with reportlab, file-path and file-like input, corrupt PDF), and the Streamlit app.
The full log of the final run is in `reports/test_report.md`.

**Streamlit status:** Streamlit could not be installed in the build sandbox (no network), so the real UI has **never been launched by me**. `tests.TestStreamlitApp` (real `streamlit.testing.AppTest`) runs automatically when Streamlit is installed and is *skipped* otherwise; in that case `TestAppLogicWithStubbedStreamlit` runs `app.py` against a **stub** of the streamlit module, which proves the app's own logic and its use of `predict()` work but does not prove real rendering. Please run `streamlit run app.py` once and `python -m unittest discover -s tests -v` (then the real-Streamlit test executes).

## 9. Limitations
1. **Synthetic data / self-defined labels** - real-world accuracy unknown; JD parser was tuned partly against generated JDs (hand-written files in `sample_inputs/` exposed and fixed more issues, e.g. "Strong Python" parsed as a skill).
2. **Lexical matching** - no synonyms/implied skills (scikit-learn ≠ "machine learning"; only a hint is shown), job titles count as skill evidence, English only, PDF multi-column layouts may scramble text, scanned PDFs yield no text (the UI says so).
3. **Text-only information ceiling** - unwritten or stuffed skills are invisible; stuffed-resume error rate 0.478; the middle class is weak. Probabilities should be used, and low-confidence cases reviewed by a human.
4. Not evaluated: demographic fairness (contact info and names are stripped; no protected attributes used, but no bias audit on real data), latency under load (measured ≈ 85 ms per prediction on the sandbox CPU once the model is loaded; no load test).
5. Do not use this model for real hiring decisions.

## 10. AI-tool usage disclosure
This project was designed and implemented with the assistance of an AI assistant (Anthropic's Claude), which wrote the code, ran the experiments in a sandbox and drafted the documents. All numbers in this README come from scripts in this repo (outputs in `reports/experiment_results/`). Claims should be independently re-run by the submitter (`bash run_all.sh`) and understood before the technical interview. No external LLM or paid API is used at runtime.
