"""Inference: predict(resume, job_description) -> JSON-serialisable dict.

SCORE MEANING
-------------
    probabilities  = model.predict_proba(features)      # P(Unsuitable), P(Partially), P(Suitable)
    matching_score = 100 * ( P(Suitable) + 0.5 * P(Partially Suitable) )     # 0 .. 100
    suitability    = class with the highest probability (argmax)

So the score is the model's *expected suitability*: ~0 = almost certainly unsuitable, ~50 = borderline or
uncertain, ~100 = almost certainly suitable. Score and label come from the same probabilities, but the label is an
argmax, so e.g. a score of 52 can be "Partially Suitable" or "Suitable" depending on how the mass is split.

MISSING INFORMATION vs CONFIRMED MISMATCH
-----------------------------------------
* experience / qualification: "confirmed_mismatch" only if BOTH resume and JD state a value and the resume is lower.
  If the resume does not state it -> "not_stated_in_resume" (unknown, never treated as zero).
  If the JD does not require it  -> "no_requirement_in_job_description".
* skills: a mandatory skill that is not found is reported as "not_found_in_resume" (absence of evidence), because a
  resume may omit skills the candidate has. It is never reported as a confirmed lack of skill.
* If the resume or JD is too short/empty the function returns status="insufficient_information" with
  suitability=None and matching_score=None rather than guessing.
"""
import json
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import LABELS
from .model_io import load_bundle as _load_bundle
from .feature_extraction import FEATURE_GROUPS, FEATURE_NAMES, analyse_pair, features_from_analysis
from .preprocessing import EDU_LEVELS, normalize_text, word_count
from .skills_taxonomy import RELATED

MIN_RESUME_WORDS = 25
MIN_JD_WORDS = 8
SCORE_MEANING = ("matching_score = 100 x (P(Suitable) + 0.5 x P(Partially Suitable)) from the trained model. "
                 "0 = almost certainly unsuitable, 50 = borderline/uncertain, 100 = almost certainly suitable.")
GROUP_LABELS = {"skills": "mandatory/preferred skill coverage", "experience": "experience", "education": "qualification",
                "domain": "domain/role similarity", "text_similarity": "overall text similarity", "structure": "resume structure"}


@lru_cache(maxsize=1)
def load_bundle(path=None):
    return _load_bundle(path)


def _score(proba):
    return float(100.0 * (proba[2] + 0.5 * proba[1]))


def _insufficient(reason, warnings):
    return {"status": "insufficient_information", "matching_score": None, "suitability": None, "confidence": None,
            "matched_skills": [], "missing_mandatory_skills": [], "missing_mandatory_requirements": [],
            "experience_assessment": {"status": "unknown"}, "qualification_assessment": {"status": "unknown"},
            "explanation": reason, "warnings": warnings, "score_meaning": SCORE_MEANING}


def _experience_assessment(an):
    ry, qy, src = an["resume_years"], an["jd"]["required_experience"], an["resume_years_source"]
    base = {"resume_years": ry, "required_years": qy, "resume_years_source": src}
    if qy is None:
        return {**base, "status": "no_requirement_in_job_description", "is_confirmed_mismatch": False,
                "message": "The job description does not state a minimum experience."
                           + (f" The resume shows about {ry:g} year(s)." if ry is not None else "")}
    if ry is None:
        return {**base, "status": "not_stated_in_resume", "is_confirmed_mismatch": False,
                "message": f"The job asks for {qy:g}+ years but the resume does not state or date its experience; "
                           "this is MISSING INFORMATION, not a confirmed gap."}
    if ry >= qy:
        return {**base, "status": "meets_or_exceeds", "is_confirmed_mismatch": False,
                "message": f"Resume shows about {ry:g} year(s) vs {qy:g}+ required."}
    return {**base, "status": "below_requirement", "is_confirmed_mismatch": True,
            "message": f"Resume shows about {ry:g} year(s) vs {qy:g}+ required: a gap of {qy - ry:.1f} year(s)."}


def _qualification_assessment(an):
    rl, ql = an["resume_edu"], an["jd"]["required_education"]
    base = {"resume_level": EDU_LEVELS.get(rl), "required_level": EDU_LEVELS.get(ql)}
    if ql is None:
        return {**base, "status": "no_requirement_in_job_description", "is_confirmed_mismatch": False,
                "message": "The job description does not state a minimum qualification."}
    if rl is None:
        return {**base, "status": "not_stated_in_resume", "is_confirmed_mismatch": False,
                "message": f"The job asks for a {EDU_LEVELS[ql]} level qualification; no education was found in the "
                           "resume (missing information, not a confirmed mismatch)."}
    if rl >= ql:
        return {**base, "status": "meets_or_exceeds", "is_confirmed_mismatch": False,
                "message": f"Resume shows {EDU_LEVELS[rl]} vs {EDU_LEVELS[ql]} required."}
    return {**base, "status": "below_requirement", "is_confirmed_mismatch": True,
            "message": f"Resume shows {EDU_LEVELS[rl]} but {EDU_LEVELS[ql]} is required."}


def _group_effects(bundle, x_row: pd.DataFrame, base_score: float) -> dict:
    """What-if attribution: replace one feature group by the training median and see how the score moves.
    effect > 0  => this group is *raising* the score relative to a typical training pair."""
    ref = bundle["feature_reference"]
    out = {}
    for g, cols in FEATURE_GROUPS.items():
        x2 = x_row.copy()
        x2[cols] = [ref[c] for c in cols]
        s2 = _score(bundle["model"].predict_proba(x2[FEATURE_NAMES])[0])
        out[g] = round(base_score - s2, 1)
    return out


def predict(resume: str, job_description: str, today: date = None) -> dict:
    """Score a resume against a job description. Inputs are plain text. Returns a JSON-serialisable dict."""
    warnings = []
    if not isinstance(resume, str) or not isinstance(job_description, str):
        return _insufficient("Resume and job description must both be text.", ["invalid_input_type"])
    resume_n, jd_n = normalize_text(resume), normalize_text(job_description)
    if word_count(resume_n) < MIN_RESUME_WORDS:
        return _insufficient(f"The resume has fewer than {MIN_RESUME_WORDS} words, so suitability cannot be judged. "
                             "If it came from a PDF it may be a scanned image: paste the text instead.", ["resume_too_short"])
    if word_count(jd_n) < MIN_JD_WORDS:
        return _insufficient(f"The job description has fewer than {MIN_JD_WORDS} words, so requirements cannot be identified.",
                             ["job_description_too_short"])

    bundle = load_bundle()
    an = analyse_pair(resume_n, jd_n, today)
    jd = an["jd"]
    n_req = (len(jd["mandatory_skills"]) + len(jd["mandatory_unseen"]) + len(jd["preferred_skills"])
             + (jd["required_experience"] is not None) + (jd["required_education"] is not None))
    if n_req == 0:
        return _insufficient("No skills, experience or qualification requirements could be identified in the job "
                             "description, so the match cannot be assessed.", ["no_requirements_detected"])

    fe = bundle["feature_extractor"]
    wc, cc = fe.tfidf_cosines([resume_n], [jd_n])
    feats = features_from_analysis(an, float(wc[0]), float(cc[0]))
    x = pd.DataFrame([feats], columns=FEATURE_NAMES)
    proba = bundle["model"].predict_proba(x)[0]
    score = _score(proba)
    label_id = int(np.argmax(proba))
    confidence = float(proba.max())

    # ---- skills -----------------------------------------------------------------
    matched = an["mand_hit"] + an["mand_unseen_hit"]
    missing_skills = [s for s in jd["mandatory_skills"] if s not in an["mand_hit"]] + \
                     [s for s in jd["mandatory_unseen"] if s not in an["mand_unseen_hit"]]
    exp_a, edu_a = _experience_assessment(an), _qualification_assessment(an)
    rskills = set(an["resume_skills"])
    missing_req = []
    for s_ in missing_skills:
        item = {"type": "skill", "requirement": s_, "status": "not_found_in_resume", "is_confirmed_mismatch": False}
        rel = [r for r in RELATED.get(s_, []) if r in rskills]
        if rel:  # hint only - does not change the score
            item["related_evidence_in_resume"] = rel
        missing_req.append(item)
    if exp_a["status"] == "below_requirement":
        missing_req.append({"type": "experience", "requirement": f"{exp_a['required_years']:g}+ years",
                            "status": "confirmed_mismatch", "is_confirmed_mismatch": True})
    if edu_a["status"] == "below_requirement":
        missing_req.append({"type": "qualification", "requirement": edu_a["required_level"],
                            "status": "confirmed_mismatch", "is_confirmed_mismatch": True})

    # ---- warnings / information gaps ----------------------------------------------
    gaps = []
    if exp_a["status"] == "not_stated_in_resume":
        gaps.append("experience not stated in resume")
    if edu_a["status"] == "not_stated_in_resume":
        gaps.append("qualification not stated in resume")
    if not an["resume_skills"]:
        warnings.append("no_recognised_skills_in_resume")
    if not an["has_skills_section"]:
        warnings.append("resume_has_no_skills_section")
    if len(jd["mandatory_skills"]) + len(jd["mandatory_unseen"]) == 0:
        warnings.append("no_mandatory_skills_detected_in_job_description")
    if jd["mandatory_unseen"]:
        warnings.append("some_requirements_not_in_skill_dictionary_matched_by_text_only: " + ", ".join(jd["mandatory_unseen"]))
    if any("related_evidence_in_resume" in m for m in missing_req):
        warnings.append("some_missing_skills_have_related_evidence_in_resume (see missing_mandatory_requirements); review manually")
    if confidence < 0.5:
        warnings.append("low_model_confidence")
    level = "high" if confidence >= 0.7 else ("medium" if confidence >= 0.5 else "low")

    # ---- explanation -----------------------------------------------------------------
    effects = _group_effects(bundle, x, score)
    n_m = len(jd["mandatory_skills"]) + len(jd["mandatory_unseen"])
    parts = [f"The model rates this resume as '{LABELS[label_id]}' (score {score:.0f}/100, confidence {level})."]
    if n_m:
        parts.append(f"{len(matched)} of {n_m} mandatory skills/requirements were found in the resume"
                     + (f"; not found: {', '.join(missing_skills[:6])}." if missing_skills else "."))
    parts += [exp_a["message"], edu_a["message"]]
    ranked = sorted(((g, e) for g, e in effects.items() if g in ("skills", "experience", "education", "domain")),
                    key=lambda t: -abs(t[1]))
    drivers = [f"{GROUP_LABELS[g]} ({e:+.0f} pts)" for g, e in ranked if abs(e) >= 1][:3]
    if drivers:
        parts.append("Biggest score drivers vs a typical pair: " + "; ".join(drivers) + ".")
    if gaps:
        parts.append("Information gaps (not penalised as mismatches by the rules above, but they add uncertainty): "
                     + "; ".join(gaps) + ".")

    result = {
        "status": "ok",
        "matching_score": round(score, 1),
        "suitability": LABELS[label_id],
        "confidence": round(confidence, 3),
        "class_probabilities": {l: round(float(p), 3) for l, p in zip(LABELS, proba)},
        "matched_skills": matched,
        "matched_preferred_skills": an["pref_hit"] + an["pref_unseen_hit"],
        "missing_mandatory_skills": missing_skills,
        "missing_mandatory_requirements": missing_req,
        "experience_assessment": exp_a,
        "qualification_assessment": edu_a,
        "explanation": " ".join(parts),
        "score_factor_effects_points": effects,
        "information_gaps": gaps,
        "warnings": warnings,
        "score_meaning": SCORE_MEANING,
        "model": bundle["model_name"],
    }
    return json.loads(json.dumps(result, default=float))  # guarantees JSON-serialisable plain python types


def predict_from_pdf(pdf_file, job_description: str) -> dict:
    """Convenience wrapper: extract text from a PDF (path or file-like) and call predict()."""
    from .preprocessing import extract_text_from_pdf
    text = extract_text_from_pdf(pdf_file)
    if not text.strip():
        return _insufficient("No text could be extracted from the PDF (it may be a scanned image). Paste the text instead.",
                             ["pdf_text_extraction_failed"])
    return predict(text, job_description)


if __name__ == "__main__":
    import sys
    r = predict(open(sys.argv[1]).read(), open(sys.argv[2]).read())
    print(json.dumps(r, indent=2))
