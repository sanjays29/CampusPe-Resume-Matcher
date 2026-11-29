"""Skill extraction, job-description requirement parsing and numeric feature engineering.

Pipeline for one (resume, JD) pair:
    analyse_pair()  -> human-readable analysis dict (skills, experience, education, information gaps)
    FeatureExtractor.transform_pair() -> numeric feature vector used by the ML models

The only *fitted* component is the TF-IDF vectoriser; it is fitted on TRAINING documents only
(inside train.py) to prevent data leakage.
"""
import difflib
import re
from datetime import date
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import _max_edu_level as _max_edu_level_any
from .preprocessing import (clean_for_vectorizer, extract_jd_education, extract_jd_experience,
                            extract_resume_education, extract_resume_experience, normalize_text,
                            split_sections, strip_contact_info, word_count)
from .skills_taxonomy import ALIASES, CATEGORIES, SOFT_PHRASES, all_known_skills, skill_to_categories

# ----------------------------------------------------------- skill matcher --

_KNOWN = all_known_skills()
_SKILL_CATS = skill_to_categories()
_CAT_NAMES = sorted(CATEGORIES)


def _build_patterns():
    pats = []
    for skill in _KNOWN:
        for alias in [skill] + ALIASES.get(skill, []):
            rx = re.compile(r"(?<![\w+#.])" + re.escape(alias) + r"(?![\w+#]|\.\w)", re.I)
            pats.append((len(alias), alias, skill, rx))
    pats.sort(key=lambda x: -x[0])  # longest alias first so "react native" wins over "react"
    return pats


_PATTERNS = _build_patterns()


def extract_skills(text: str) -> set:
    """Dictionary-based skill extraction with alias normalisation (e.g. sklearn -> scikit-learn)."""
    return set(_extract_skills_cached(text or ""))


@lru_cache(maxsize=4096)
def _extract_skills_cached(text: str):
    text = text.lower()
    used, found = [], set()
    for _, _, skill, rx in _PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() < e and m.end() > s for s, e in used):
                continue
            used.append((m.start(), m.end()))
            found.add(skill)
    return tuple(sorted(found))


# ----------------------------------------------------------- JD parsing -----

_PREF_CUE = re.compile(r"\b(prefer(?:red|ably)?|nice[- ]to[- ]have|good[- ]to[- ]have|bonus|a plus|is a plus|"
                       r"desirable|advantage|optional|added advantage)\b", re.I)
_MAND_CUE = re.compile(r"\b(required|requirements?|must|mandatory|essential|minimum|necessary|should have)\b", re.I)
_LIST_INTRO = re.compile(r"(?:experience (?:with|in|of)|proficien(?:t|cy) (?:in|with)|knowledge of|familiarity with|"
                         r"expertise in|working knowledge of|exposure to|understanding of|hands-on (?:with|in)|"
                         r"skills? in|must have|should have)\s*:?\s+(.+)|"
                         r"(?:required|preferred|nice to have|good to have|tools?|technologies|skills)\s*:\s*(.+)", re.I)
_BAD_CHUNK = re.compile(r"\d|degree|bachelor|master|diploma|years?|experience|ability|responsib|work(?:ing)? "
                        r"|salary|location|join|company|team|apply|candidate|equivalent|welcome|fresher|"
                        r"qualification|graduate|expected|required|passion|mindset|environment|benefit|salary|compensation$|similar role|b\.?tech|b\.?e\b|m\.?tech|mba|bca|mca|b\.?sc|m\.?sc|b\.?com|bba", re.I)
_STRIP_PREFIX = re.compile(r"^(?:and|or|strong|good|solid|hands-on|basic|working|proven|excellent|"
                           r"the|a|an|of|with|in|using)\s+", re.I)


_GENERIC_WORDS = {"strong", "good", "skills", "skill", "knowledge", "experience", "proficiency", "expertise", "excellent",
                  "solid", "basic", "working", "hands-on", "proven", "deep", "advanced", "relevant", "required", "preferred"}


def _remove_known(text: str) -> str:
    """Replace dictionary skills by ',' so multi-word known skills ("compensation and benefits") are not split."""
    t = text.lower()
    for _, _, _, rx in _PATTERNS:
        t = rx.sub(" , ", t)
    return t


def _is_heading(line: str) -> bool:
    s = line.strip()
    return 0 < len(s) <= 45 and len(s.split()) <= 6 and not re.search(r"[.!?]$", s) and not s.startswith("-")


def parse_job_description(jd: str) -> dict:
    """Split JD requirements into mandatory vs preferred; separate known and unseen skills."""
    jd = normalize_text(jd)
    mand_known, pref_known = set(), set()
    mand_unk, pref_unk = [], []
    mode = "mandatory"
    lines = [l.strip() for l in jd.split("\n") if l.strip()]
    for idx, line in enumerate(lines):
        if idx == 0 and len(lines) >= 3 and _is_heading(line) and ":" not in line:
            continue  # first short line is normally the job title ("Machine Learning Engineer"), not a requirement
        if _is_heading(line):
            if _PREF_CUE.search(line):
                mode = "preferred"
            elif _MAND_CUE.search(line) or re.search(r"skills|qualifications|bring|looking for|responsibilit", line, re.I):
                mode = "mandatory"
            elif re.search(r"about|benefits|perks|why join|company|culture|apply", line, re.I):
                mode = "ignore"
            if not re.search(r":", line) and not extract_skills(line):
                continue  # pure heading line
        # each sentence gets its own mode; cue words inside the sentence override the section mode
        for sent in re.split(r"(?<=[.!?])\s+|;\s*(?=[A-Z])", line):
            m = mode
            if _PREF_CUE.search(sent):
                m = "preferred"
            elif _MAND_CUE.search(sent) and mode == "ignore":
                m = "mandatory"
            if m == "ignore":
                continue
            skills = extract_skills(sent)
            (pref_known if m == "preferred" else mand_known).update(skills)
            # ---- unseen requirement phrases (not in dictionary) ----
            frag = None
            mi = _LIST_INTRO.search(sent)
            if mi:
                frag = mi.group(1) or mi.group(2)
            elif sent.startswith("-") and len(sent.split()) <= 8:
                frag = sent.lstrip("- ")
            if not frag or _max_edu_level_any(sent) or re.search(r"\d+\s*\+?\s*(?:years?|yrs?)", sent, re.I):
                continue
            frag = re.sub(r"\(.*?\)", " ", frag).rstrip(".")
            if ":" in frag and len(frag.split(":", 1)[0].split()) <= 3:
                frag = frag.split(":", 1)[1]
            frag = _remove_known(frag)
            for chunk in re.split(r",|;|\band\b|\bor\b|\s/\s|\s&\s", frag):
                c = chunk.strip(" -:.").lower()
                if extract_skills(c):  # known skill (check BEFORE stripping prefixes, e.g. "deep learning")
                    continue
                for _ in range(3):
                    c = _STRIP_PREFIX.sub("", c)
                c = re.split(r"\s+(?:for|to|on|using|when|that|within)\s+", c)[0]  # "mlflow for experiment tracking" -> "mlflow"
                c = re.sub(r"\s+(skills?|experience|knowledge|expertise|proficiency)$", "", c.strip()).strip()
                if c in _GENERIC_WORDS:
                    continue
                if not c or len(c) < 3 or len(c.split()) > 3 or c in SOFT_PHRASES or c.replace("-", " ") in SOFT_PHRASES:
                    continue
                if _BAD_CHUNK.search(c) or extract_skills(c):
                    continue
                if re.fullmatch(r"(required|preferred|skills?|tools?|technologies|nice to have|must have)", c):
                    continue
                (pref_unk if m == "preferred" else mand_unk).append(c)
    pref_known -= mand_known
    mand_unk = list(dict.fromkeys(mand_unk))
    pref_unk = [p for p in dict.fromkeys(pref_unk) if p not in mand_unk]
    return {"mandatory_skills": sorted(mand_known), "preferred_skills": sorted(pref_known),
            "mandatory_unseen": mand_unk, "preferred_unseen": pref_unk,
            "required_experience": extract_jd_experience(jd), "required_education": extract_jd_education(jd)}


def unseen_phrase_in_resume(phrase: str, resume_lower: str, resume_tokens: set) -> bool:
    """Match a phrase the dictionary does not know. exact phrase -> all tokens present -> fuzzy token."""
    if re.search(r"(?<![\w+#])" + re.escape(phrase) + r"(?![\w+#])", resume_lower):
        return True
    toks = re.findall(r"[a-z0-9+#./]+", phrase)
    if not toks:
        return False
    if len(toks) > 1:
        return all(t in resume_tokens for t in toks)
    t = toks[0]
    if t in resume_tokens:
        return True
    if len(t) >= 6:
        return bool(difflib.get_close_matches(t, resume_tokens, n=1, cutoff=0.88))
    return False


# ----------------------------------------------------------- pair analysis --

def analyse_pair(resume: str, jd: str, today: date = None) -> dict:
    """Structured, explainable analysis of a resume against a job description."""
    today = today or date.today()
    resume_n = normalize_text(resume)
    resume_clean = strip_contact_info(resume_n)
    rlower = resume_clean.lower()
    rtokens = set(re.findall(r"[a-z0-9+#./]+", rlower))
    rskills = extract_skills(resume_clean)
    secs = split_sections(resume_n)
    jdp = parse_job_description(jd)

    mand, pref = jdp["mandatory_skills"], jdp["preferred_skills"]
    mand_hit = [s for s in mand if s in rskills]
    pref_hit = [s for s in pref if s in rskills]
    mu, pu = jdp["mandatory_unseen"], jdp["preferred_unseen"]
    mu_hit = [p for p in mu if unseen_phrase_in_resume(p, rlower, rtokens)]
    pu_hit = [p for p in pu if unseen_phrase_in_resume(p, rlower, rtokens)]

    exp = extract_resume_experience(resume_n, today)
    edu = extract_resume_education(resume_n)
    return {
        "resume_skills": sorted(rskills), "jd": jdp,
        "mand_hit": mand_hit, "pref_hit": pref_hit, "mand_unseen_hit": mu_hit, "pref_unseen_hit": pu_hit,
        "resume_years": exp["years"], "resume_years_source": exp["source"],
        "resume_edu": edu, "has_skills_section": "skills" in secs,
        "resume_words": word_count(resume_clean), "jd_words": word_count(jd),
    }


# ----------------------------------------------------------- feature vector -

FEATURE_GROUPS = {
    "text_similarity": ["tfidf_word_cos", "tfidf_char_cos"],
    "skills": ["mand_n", "mand_known", "mand_cov", "pref_n", "pref_cov", "unk_mand_n", "unk_mand_cov",
               "unk_pref_cov", "total_mand_cov", "n_missing_mand", "n_resume_skills", "skill_jaccard"],
    "domain": ["domain_cos", "top_cat_match"],
    "experience": ["exp_known", "req_exp_known", "resume_years", "req_years", "exp_gap", "exp_ratio"],
    "education": ["edu_known", "req_edu_known", "resume_edu", "req_edu", "edu_gap"],
    "structure": ["log_resume_words", "has_skills_section"],
}
FEATURE_NAMES = [f for g in FEATURE_GROUPS.values() for f in g]


def _cat_vector(skills):
    v = np.zeros(len(_CAT_NAMES))
    for s in skills:
        for c in _SKILL_CATS.get(s, ()):
            v[_CAT_NAMES.index(c)] += 1
    return v


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def features_from_analysis(an: dict, word_cos: float, char_cos: float) -> dict:
    jd = an["jd"]
    mand_n, pref_n = len(jd["mandatory_skills"]), len(jd["preferred_skills"])
    umn, upn = len(jd["mandatory_unseen"]), len(jd["preferred_unseen"])
    mand_hit, pref_hit = len(an["mand_hit"]), len(an["pref_hit"])
    # Neutral 0.5 when the JD has no detectable mandatory skills (unknown != fully matched / failed)
    mand_cov = mand_hit / mand_n if mand_n else 0.5
    tot_n = mand_n + umn
    total_cov = (mand_hit + len(an["mand_unseen_hit"])) / tot_n if tot_n else 0.5
    jd_sk = set(jd["mandatory_skills"]) | set(jd["preferred_skills"])
    rs = set(an["resume_skills"])
    jac = len(rs & jd_sk) / len(rs | jd_sk) if (rs | jd_sk) else 0.0
    rvec, jvec = _cat_vector(rs), _cat_vector(jd_sk)
    top_match = float(rvec.sum() > 0 and jvec.sum() > 0 and int(rvec.argmax()) == int(jvec.argmax()))

    ry, qy = an["resume_years"], jd["required_experience"]
    exp_known, req_exp_known = float(ry is not None), float(qy is not None)
    ryv, qyv = (ry or 0.0), (qy or 0.0)
    # when either side is unknown the gap/ratio are neutral (0 / 1) -> "missing info" is not a penalty by itself
    both = ry is not None and qy is not None
    exp_gap = (ryv - qyv) if both else 0.0
    exp_ratio = (min(ryv / qyv, 2.0) if qyv > 0 else 1.0) if both else 1.0

    re_, qe = an["resume_edu"], jd["required_education"]
    edu_both = re_ is not None and qe is not None
    return {
        "tfidf_word_cos": word_cos, "tfidf_char_cos": char_cos,
        "mand_n": mand_n, "mand_known": float(mand_n > 0), "mand_cov": mand_cov, "pref_n": pref_n,
        "pref_cov": pref_hit / pref_n if pref_n else 0.5,
        "unk_mand_n": umn, "unk_mand_cov": len(an["mand_unseen_hit"]) / umn if umn else 1.0,
        "unk_pref_cov": len(an["pref_unseen_hit"]) / upn if upn else 1.0,
        "total_mand_cov": total_cov, "n_missing_mand": (mand_n - mand_hit) + (umn - len(an["mand_unseen_hit"])),
        "n_resume_skills": len(rs), "skill_jaccard": jac,
        "domain_cos": _cos(rvec, jvec), "top_cat_match": top_match,
        "exp_known": exp_known, "req_exp_known": req_exp_known, "resume_years": ryv, "req_years": qyv,
        "exp_gap": exp_gap, "exp_ratio": exp_ratio,
        "edu_known": float(re_ is not None), "req_edu_known": float(qe is not None),
        "resume_edu": float(re_ if re_ is not None else 0), "req_edu": float(qe if qe is not None else 0),
        "edu_gap": float(re_ - qe) if edu_both else 0.0,
        "log_resume_words": float(np.log1p(an["resume_words"])), "has_skills_section": float(an["has_skills_section"]),
    }


class FeatureExtractor:
    """Fits TF-IDF vectorisers on training text only, then builds numeric features per pair."""

    def __init__(self):
        self.word_vec = TfidfVectorizer(preprocessor=clean_for_vectorizer, token_pattern=r"[a-z0-9][a-z0-9+#.]*",
                                        ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
        self.char_vec = TfidfVectorizer(preprocessor=clean_for_vectorizer, analyzer="char_wb", ngram_range=(3, 5),
                                        sublinear_tf=True, min_df=3, max_features=30000)
        self.fitted = False

    def fit(self, texts):
        self.word_vec.fit(texts)
        self.char_vec.fit(texts)
        self.fitted = True
        return self

    def tfidf_cosines(self, resumes, jds):
        """Row-wise cosine similarity between resume i and JD i (TF-IDF rows are L2-normalised)."""
        out = []
        for vec in (self.word_vec, self.char_vec):
            R, J = vec.transform(resumes), vec.transform(jds)
            out.append(np.asarray(R.multiply(J).sum(axis=1)).ravel())
        return out

    def transform(self, resumes, jds, today: date = None):
        wc, cc = self.tfidf_cosines(list(resumes), list(jds))
        rows = []
        for r, j, w, c in zip(resumes, jds, wc, cc):
            rows.append(features_from_analysis(analyse_pair(r, j, today), float(w), float(c)))
        import pandas as pd
        return pd.DataFrame(rows, columns=FEATURE_NAMES)
