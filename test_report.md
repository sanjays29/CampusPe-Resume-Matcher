# Test report

Produced by the final `bash run_all.sh` run (step 8: `python -m unittest discover -s tests -v`). The block below is the
**unmodified console output** of that run.

## Environment
Python 3.12.3 | numpy 2.5.4 | pandas 3.0.6 | scikit-learn 1.9.1 | joblib 1.6.0
(exactly the versions pinned in `requirements.txt`). Streamlit is **not installed** in this environment.

## Summary
* Tests defined: **23**  - passed: **22**  - failed: **0**  - skipped: **1**
* The skipped test is `TestStreamlitApp.test_app_runs_and_shows_results`, which needs real Streamlit
  (`streamlit.testing.v1.AppTest`). It was **not executed**. In its place `TestAppLogicWithStubbedStreamlit` ran `app.py`
  against a stub of the streamlit module (verifies app logic + `predict()` integration, not real rendering).
* Of the original 16 tests, all 16 pass. 7 of them (every test that calls `predict()`) had failed on another
  computer before this fix because the saved model could not be loaded there; see README section 4 and `src/model_io.py`.
* 7 new tests cover model-bundle portability (3), PDF extraction (2) and the Streamlit app (2).

## Console output
```
===== 8 unit tests =====
test_app_script_renders_all_outputs (test_pipeline.TestAppLogicWithStubbedStreamlit.test_app_script_renders_all_outputs) ... ok
test_alias_and_longest_match (test_pipeline.TestExtraction.test_alias_and_longest_match) ... ok
test_education (test_pipeline.TestExtraction.test_education) ... ok
test_experience_stated_dates_and_missing (test_pipeline.TestExtraction.test_experience_stated_dates_and_missing) ... ok
test_jd_experience (test_pipeline.TestExtraction.test_jd_experience) ... ok
test_jd_parsing_mandatory_preferred_unseen (test_pipeline.TestExtraction.test_jd_parsing_mandatory_preferred_unseen) ... ok
test_no_substring_false_positive (test_pipeline.TestExtraction.test_no_substring_false_positive) ... ok
test_sections (test_pipeline.TestExtraction.test_sections) ... ok
test_bundle_has_no_pandas_objects (test_pipeline.TestModelBundle.test_bundle_has_no_pandas_objects)
pandas pickles are not portable between 2.x and 3.x (this caused the StringDtype error). ... ok
test_bundle_records_versions_and_loads_without_rebuild (test_pipeline.TestModelBundle.test_bundle_records_versions_and_loads_without_rebuild) ... ok
test_incompatible_bundle_triggers_deterministic_rebuild (test_pipeline.TestModelBundle.test_incompatible_bundle_triggers_deterministic_rebuild)
Simulate another computer: bundle written by a different scikit-learn version -> auto rebuild. ... [model_io] rebuilding 'Random Forest' with {'max_depth': 8, 'max_features': 0.5, 'min_samples_leaf': 15, 'n_estimators': 200} for sklearn 1.9.1 ...
/home/claude/CampusPe-Resume-Matcher/src/model_io.py:71: UserWarning: Saved model not loadable here (KeyError: 110); rebuilding it from dataset/ (deterministic, ~30 s).
  warnings.warn(f"Saved model not loadable here ({reason}); rebuilding it from dataset/ (deterministic, ~30 s).")
/home/claude/CampusPe-Resume-Matcher/src/model_io.py:38: ResourceWarning: unclosed file <_io.TextIOWrapper name='/home/claude/CampusPe-Resume-Matcher/models/model_info.json' mode='r' encoding='UTF-8'>
  info = json.load(open(INFO_PATH))
ResourceWarning: Enable tracemalloc to get the object allocation traceback
[model_io] rebuilding 'Random Forest' with {'max_depth': 8, 'max_features': 0.5, 'min_samples_leaf': 15, 'n_estimators': 200} for sklearn 1.9.1 ...
ok
test_hidden_columns_not_features (test_pipeline.TestNoLeakage.test_hidden_columns_not_features) ... ok
test_split_by_jd (test_pipeline.TestNoLeakage.test_split_by_jd) ... ok
test_bad_pdf_returns_insufficient_not_crash (test_pipeline.TestPDF.test_bad_pdf_returns_insufficient_not_crash) ... EOF marker not found
EOF marker not found
ok
test_extract_and_predict_from_pdf (test_pipeline.TestPDF.test_extract_and_predict_from_pdf) ... ok
test_confirmed_mismatch (test_pipeline.TestPredict.test_confirmed_mismatch) ... ok
test_contract_and_json (test_pipeline.TestPredict.test_contract_and_json) ... ok
test_degenerate_inputs_do_not_crash (test_pipeline.TestPredict.test_degenerate_inputs_do_not_crash) ... ok
test_deterministic (test_pipeline.TestPredict.test_deterministic) ... ok
test_missing_info_not_confirmed_mismatch (test_pipeline.TestPredict.test_missing_info_not_confirmed_mismatch) ... ok
test_ordering_good_vs_bad (test_pipeline.TestPredict.test_ordering_good_vs_bad) ... ok
test_unseen_skill_in_new_domain (test_pipeline.TestPredict.test_unseen_skill_in_new_domain) ... ok
test_app_runs_and_shows_results (test_pipeline.TestStreamlitApp.test_app_runs_and_shows_results) ... skipped 'streamlit not installed in this environment'

----------------------------------------------------------------------
Ran 23 tests in 47.369s

OK (skipped=1)
----- done in 49s

ALL STEPS COMPLETED
```
