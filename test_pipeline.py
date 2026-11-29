import json
import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import DATASET_DIR, LABELS
from src.feature_extraction import extract_skills, parse_job_description
from src.preprocessing import (extract_jd_education, extract_jd_experience, extract_resume_education,
                               extract_resume_experience, split_sections)
from src.prediction import predict

S = Path(__file__).resolve().parent.parent / "sample_inputs"
JD = (S / "jd_data_scientist.txt").read_text()
TODAY = date(2026, 11, 29)


class TestExtraction(unittest.TestCase):
    def test_alias_and_longest_match(self):
        sk = extract_skills("Worked with sklearn, ReactJS, k8s and React Native; also node.js")
        self.assertTrue({"scikit-learn", "react", "kubernetes", "react native", "node.js"} <= sk)
        self.assertEqual(sum(1 for s in sk if s == "react"), 1)

    def test_no_substring_false_positive(self):
        self.assertNotIn("java", extract_skills("I know JavaScript only"))
        self.assertNotIn("sql", extract_skills("postgresql"))  # postgresql is its own skill

    def test_experience_stated_dates_and_missing(self):
        self.assertEqual(extract_resume_experience("5 years of experience in Java", TODAY)["years"], 5.0)
        r = extract_resume_experience("EXPERIENCE\nAcme | Dev | Jan 2020 - Jan 2022\nEDUCATION\nB.Tech 2016 - 2020", TODAY)
        self.assertEqual((r["years"], r["source"]), (2.0, "dates"))  # education dates not counted
        self.assertIsNone(extract_resume_experience("Python, SQL, pandas", TODAY)["years"])  # missing != 0

    def test_education(self):
        self.assertEqual(extract_resume_education("EDUCATION\nM.Tech in CS"), 3)
        self.assertIsNone(extract_resume_education("Python developer"))
        self.assertEqual(extract_jd_education("Bachelor's or Master's degree required"), 2)

    def test_jd_experience(self):
        self.assertEqual(extract_jd_experience("Minimum 3-5 years of experience"), 3.0)
        self.assertEqual(extract_jd_experience("Freshers welcome"), 0.0)
        self.assertIsNone(extract_jd_experience("Great culture"))

    def test_jd_parsing_mandatory_preferred_unseen(self):
        p = parse_job_description(JD)
        self.assertIn("python", p["mandatory_skills"])
        self.assertIn("spark", p["preferred_skills"])
        self.assertIn("mlflow", p["mandatory_unseen"])  # not in dictionary -> generic phrase
        self.assertNotIn("strong", p["mandatory_unseen"])
        self.assertEqual((p["required_experience"], p["required_education"]), (2.0, 2))

    def test_sections(self):
        self.assertIn("skills", split_sections("Name\nSKILLS\nPython\nEducation\nB.Sc"))


class TestPredict(unittest.TestCase):
    def test_contract_and_json(self):
        r = predict((S / "resume_strong_ds.txt").read_text(), JD)
        json.dumps(r)
        for k in ["matching_score", "suitability", "matched_skills", "missing_mandatory_requirements",
                  "experience_assessment", "qualification_assessment", "explanation"]:
            self.assertIn(k, r)
        self.assertTrue(0 <= r["matching_score"] <= 100)
        self.assertIn(r["suitability"], LABELS)

    def test_ordering_good_vs_bad(self):
        good = predict((S / "resume_strong_ds.txt").read_text(), JD)["matching_score"]
        bad = predict((S / "resume_marketing.txt").read_text(), JD)
        self.assertGreater(good, bad["matching_score"] + 30)
        self.assertEqual(bad["suitability"], "Unsuitable")

    def test_missing_info_not_confirmed_mismatch(self):
        r = predict((S / "resume_fresher_ds_no_exp.txt").read_text(), JD)
        self.assertEqual(r["experience_assessment"]["status"], "not_stated_in_resume")
        self.assertFalse(r["experience_assessment"]["is_confirmed_mismatch"])
        self.assertFalse(any(m["type"] == "experience" for m in r["missing_mandatory_requirements"]))

    def test_confirmed_mismatch(self):
        resume = ("Intern Dev\nSKILLS\nPython, SQL, pandas, scikit-learn, statistics, machine learning, mlflow\n"
                  "EXPERIENCE\nAcme | Intern | Jan 2026 - Jun 2026\nEDUCATION\nDiploma in Computer Science 2022 - 2025")
        r = predict(resume, JD)
        self.assertEqual(r["experience_assessment"]["status"], "below_requirement")
        self.assertEqual(r["qualification_assessment"]["status"], "below_requirement")
        self.assertTrue(any(m["is_confirmed_mismatch"] for m in r["missing_mandatory_requirements"]))

    def test_degenerate_inputs_do_not_crash(self):
        for res, jd in [("", ""), (None, JD), ("word " * 40, ""), ("word " * 40, "word " * 40), ("\x00\x01 " * 50, JD),
                        ("Python " * 500, JD), ("日本語のレジュメ " * 30, JD)]:
            r = predict(res, jd)
            json.dumps(r)
            self.assertIn(r["status"], ("ok", "insufficient_information"))

    def test_unseen_skill_in_new_domain(self):
        jd = "Looking for a Quantum Chemistry Researcher.\nRequired Skills:\n- Experience with Gaussian, ORCA, DFT\n- 3+ years of experience\nPhD preferred"
        res = "Dr. A\nSKILLS\nGaussian, ORCA, DFT, python\nEXPERIENCE\nLab | Researcher | Jan 2018 - Present\nEDUCATION\nPh.D. in Chemistry " + "x " * 10
        r = predict(res, jd)
        self.assertEqual(r["status"], "ok")
        self.assertTrue({"gaussian", "orca", "dft"} <= set(r["matched_skills"]))

    def test_deterministic(self):
        a, b = predict((S / "resume_strong_ds.txt").read_text(), JD), predict((S / "resume_strong_ds.txt").read_text(), JD)
        self.assertEqual(a, b)


class TestNoLeakage(unittest.TestCase):
    def test_split_by_jd(self):
        df = pd.read_csv(DATASET_DIR / "resume_jd_pairs.csv")
        tr, te = df[df.split == "train"], df[df.split == "test"]
        self.assertTrue(set(tr.jd_id).isdisjoint(te.jd_id))
        self.assertTrue(set(tr.resume_text).isdisjoint(te.resume_text))

    def test_hidden_columns_not_features(self):
        from src.feature_extraction import FEATURE_NAMES
        banned = {"true_skills", "latent_fit", "label_clean_id", "true_mand_cov", "true_years", "label_flipped"}
        self.assertFalse(banned & set(FEATURE_NAMES))


# ------------------------------------------------------------------ model loading / portability
import copy
import importlib.util
import io
import pickle
import re
import tempfile
import warnings

import joblib

from src import model_io


class TestModelBundle(unittest.TestCase):
    def test_bundle_has_no_pandas_objects(self):
        """pandas pickles are not portable between 2.x and 3.x (this caused the StringDtype error).
        Check which classes the pickle actually imports (a plain substring search would hit the word 'pandas'
        inside the TF-IDF vocabulary)."""
        b = joblib.load(model_io.BUNDLE_PATH)
        self.assertIsInstance(b["feature_reference"], dict)
        imported = set()

        class Recorder(pickle.Unpickler):
            def find_class(self, module, name):
                imported.add(module)
                return super().find_class(module, name)

        Recorder(io.BytesIO(pickle.dumps(b))).load()
        self.assertTrue(any(m.startswith("sklearn") for m in imported))  # the recorder really sees imports
        self.assertEqual([m for m in imported if m.startswith("pandas")], [])

    def test_bundle_records_versions_and_loads_without_rebuild(self):
        b = model_io.load_bundle(allow_rebuild=False)  # raises if saved model is incompatible with this environment
        for k in ("sklearn", "numpy", "python"):
            self.assertIn(k, b["meta"])
        self.assertTrue(model_io.INFO_PATH.exists())

    def test_incompatible_bundle_triggers_deterministic_rebuild(self):
        """Simulate another computer: bundle written by a different scikit-learn version -> auto rebuild."""
        b = joblib.load(model_io.BUNDLE_PATH)
        ref = predict((S / "resume_strong_ds.txt").read_text(), JD)
        with tempfile.TemporaryDirectory() as d:
            fake = copy.deepcopy(b)
            fake["meta"]["sklearn"] = "0.0.1-other"
            path = Path(d) / "bundle.joblib"
            joblib.dump(fake, path)
            with self.assertRaises(RuntimeError):
                model_io.load_bundle(path, allow_rebuild=False)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                rebuilt = model_io.load_bundle(path)
            self.assertTrue(any("rebuilding" in str(x.message) for x in w))
            self.assertTrue(rebuilt["meta"]["rebuilt_at_runtime"])
            # corrupt file -> also rebuilt
            path.write_bytes(b"not a pickle")
            self.assertEqual(model_io.load_bundle(path)["model_name"], b["model_name"])
        x = pd.DataFrame([{c: 0.5 for c in b["feature_names"]}])
        self.assertEqual(list(rebuilt["model"].predict_proba(x)[0].round(6)), list(b["model"].predict_proba(x)[0].round(6)))
        self.assertIsNotNone(ref["matching_score"])


# ------------------------------------------------------------------ PDF extraction
HAS_REPORTLAB = importlib.util.find_spec("reportlab") is not None


@unittest.skipUnless(HAS_REPORTLAB, "reportlab not installed")
class TestPDF(unittest.TestCase):
    def _make_pdf(self, path, text):
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(path), pagesize=A4)
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 14
            if y < 50:
                c.showPage(); y = 800
        c.save()

    def test_extract_and_predict_from_pdf(self):
        from src.preprocessing import extract_text_from_pdf
        from src.prediction import predict_from_pdf
        text = (S / "resume_strong_ds.txt").read_text()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cv.pdf"
            self._make_pdf(p, text)
            out = extract_text_from_pdf(str(p))
            for word in ("Python", "scikit-learn", "MLflow", "B.Tech"):
                self.assertIn(word, out)
            with open(p, "rb") as fh:  # file-like object, as Streamlit's uploader provides
                self.assertIn("Python", extract_text_from_pdf(fh))
            r = predict_from_pdf(str(p), JD)
            self.assertEqual(r["status"], "ok")
            self.assertGreater(r["matching_score"], 50)

    def test_bad_pdf_returns_insufficient_not_crash(self):
        from src.preprocessing import extract_text_from_pdf
        from src.prediction import predict_from_pdf
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.pdf"
            bad.write_bytes(b"%PDF-1.4 garbage")
            self.assertEqual(extract_text_from_pdf(str(bad)), "")
            self.assertEqual(predict_from_pdf(str(bad), JD)["status"], "insufficient_information")


# ------------------------------------------------------------------ Streamlit app
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed in this environment")
class TestStreamlitApp(unittest.TestCase):
    def test_app_runs_and_shows_results(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120).run()
        self.assertFalse(at.exception)
        at.session_state["resume_text"] = (S / "resume_strong_ds.txt").read_text()
        at.session_state["jd_text"] = JD
        analyze = [b for b in at.button if b.label == "Analyze"][0]
        analyze.click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Matching score" in m.label for m in at.metric))


class _SessionState(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v):
        self[k] = v


@unittest.skipIf(HAS_STREAMLIT, "real Streamlit is installed - TestStreamlitApp covers this")
class TestAppLogicWithStubbedStreamlit(unittest.TestCase):
    """Runs app.py top-to-bottom against a STUB of the streamlit module (real Streamlit cannot be installed in the
    offline build sandbox). It verifies that app.py's own logic works with predict() and renders every required output;
    it does NOT verify real Streamlit rendering - run `streamlit run app.py` for that."""

    def test_app_script_renders_all_outputs(self):
        import runpy
        from unittest import mock
        st = mock.MagicMock(name="streamlit_stub")
        st.session_state = _SessionState(resume_text=(S / "resume_strong_ds.txt").read_text(), jd_text=JD)
        col = mock.MagicMock(name="column")
        st.columns.side_effect = lambda n, *a, **k: [col] * (n if isinstance(n, int) else len(n))
        st.button.side_effect = lambda label, **k: label == "Analyze"
        st.file_uploader.return_value = None
        st.text_area.side_effect = lambda label, key=None, **k: st.session_state.get(key, "")
        with mock.patch.dict(sys.modules, {"streamlit": st}):
            runpy.run_path(str(Path(__file__).resolve().parent.parent / "app.py"), run_name="__main__")
        metrics = {c.args[0]: c.args[1] for c in col.metric.call_args_list}
        self.assertIn("Matching score", metrics)
        self.assertRegex(metrics["Matching score"], r"^\d+ / 100$")
        self.assertIn(metrics["Suitability"], LABELS)
        headers = [c.args[0] for c in col.subheader.call_args_list] + [c.args[0] for c in st.subheader.call_args_list]
        for h in ("Matched skills", "Missing mandatory requirements", "Experience assessment", "Qualification assessment", "Explanation"):
            self.assertTrue(any(h in x for x in headers), h)
        st.error.assert_not_called()


if __name__ == "__main__":
    unittest.main()
