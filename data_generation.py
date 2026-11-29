"""Synthetic dataset generator for resume <-> job-description suitability.

WHY SYNTHETIC?  No licensed, labelled (resume, JD, suitability) dataset is available offline and
CampusPe does not provide one. Public resume dumps have no suitability labels and raise privacy /
licence issues. We therefore *simulate* candidates and jobs.

HOW LABELS ARE MADE (important for honesty)
-------------------------------------------
Each candidate has a hidden TRUE profile (true skills, true years, true education). A resume TEXT is
rendered from that profile with realistic distortions:
  * hidden skills      - ~10% of true skills are never written down   (information missing)
  * keyword stuffing   - ~6% of resumes list JD skills they do not really have
  * aliases/typos      - 'sklearn', 'k8s', misspellings
  * missing sections   - experience / education / skills sections randomly absent
  * overstated years   - ~3% of resumes overstate experience
The label is computed from the TRUE profile (not from the text) with a weighted formula + Gaussian
noise, then 6% of labels are flipped to a neighbouring class (annotator disagreement).
=> The ML models only see text and must recover the label under these distortions, so the
   achievable accuracy is capped below 100% (we measure the ceiling in evaluation.py).
=> Metrics on this data measure how well the model recovers THIS simulator's notion of
   suitability. They are NOT estimates of accuracy on real recruiter decisions (see README).
"""
import random
from datetime import date

import numpy as np
import pandas as pd

from .config import DATASET_DIR, LABELS, REF_YEAR, SEED
from .skills_taxonomy import ADJACENT_CATEGORIES, ALIASES, CATEGORIES

FIRST = ["Aarav", "Priya", "Rahul", "Ananya", "Vikram", "Sneha", "Arjun", "Divya", "Kiran", "Meera", "Rohan",
         "Ishita", "Sanjay", "Neha", "Karthik", "Pooja", "Amit", "Lakshmi", "Imran", "Fatima", "John", "Maria",
         "Chen", "Aisha", "David", "Sara", "Omar", "Elena"]
LAST = ["Sharma", "Reddy", "Patel", "Iyer", "Nair", "Gupta", "Khan", "Singh", "Das", "Joshi", "Menon", "Rao",
        "Kumar", "Verma", "Smith", "Garcia", "Wang", "Ali", "Brown", "Ivanov"]
CITIES = ["Bengaluru", "Mysuru", "Hyderabad", "Pune", "Chennai", "Mumbai", "Delhi", "Kochi", "Ahmedabad", "Remote"]
COMPANIES = ["Zenith Labs", "BluePeak Systems", "NovaCore", "Orbit Technologies", "Greenfield Corp", "Lumen Works",
             "Apex Solutions", "Quanta Services", "Skyline Digital", "Ironbridge Group", "Maple Analytics", "Cobalt Inc"]
FLUFF = ["Strong communication skills", "Ability to work in a team", "Good problem-solving skills",
         "Fast-paced environment", "Passion for technology", "Ownership mindset", "Attention to detail"]
UNIVS = ["National Institute of Technology", "State University", "City College of Engineering",
         "Institute of Management", "Metropolitan University", "Technical University"]
TECH_CATS = {"data_science", "web_frontend", "backend", "devops_cloud", "mobile"}


# ------------------------------------------------------------------ helpers -
def _alias(skill, rng, p=0.2):
    al = ALIASES.get(skill)
    if al and rng.random() < p:
        return rng.choice(al)
    return skill


def _typo(s, rng, p=0.02):
    if len(s) >= 6 and rng.random() < p:
        i = rng.integers(1, len(s) - 1)
        return s[:i] + s[i + 1:]
    return s


def _case(s, mode):
    return {0: s, 1: s.title(), 2: s.upper() if len(s) <= 5 else s}[mode]


def _degree(level, cat, field, rng):
    tech = cat in TECH_CATS
    if level == 1:
        return f"Diploma in {field}"
    if level == 2:
        return rng.choice(["B.Tech", "B.E.", "BCA", f"Bachelor of {field}", "B.Sc"] if tech
                          else ["BBA", "B.Com", f"Bachelor of {field}", "B.A.", "B.Sc"]) + (f" in {field}" if rng.random() < .6 else "")
    if level == 3:
        return rng.choice(["M.Tech", "MCA", f"Master of {field}", "M.Sc"] if tech
                          else ["MBA", "M.Com", f"Master of {field}", "M.A."]) + (f" in {field}" if rng.random() < .6 else "")
    return "Ph.D. in " + field


# ---------------------------------------------------------------- job desc --
def make_jd(cat, rng, jd_id):
    d = CATEGORIES[cat]
    title = rng.choice(d["titles"])
    n_m = int(rng.integers(4, 8))
    mand = list(rng.choice(d["core"], size=min(n_m, len(d["core"])), replace=False))
    rest = [s for s in d["core"] + d["adjacent"] if s not in mand]
    pref = list(rng.choice(rest, size=int(rng.integers(2, 5)), replace=False))
    m_extra = list(rng.choice(d["extra"], size=int(rng.integers(1, 3)), replace=False)) if rng.random() < .35 else []
    p_extra = list(rng.choice(d["extra"], size=1)) if rng.random() < .4 else []
    p_extra = [e for e in p_extra if e not in m_extra]
    seniority = rng.choice(["junior", "mid", "senior"], p=[.35, .4, .25])
    req_years = {"junior": int(rng.choice([0, 1])), "mid": int(rng.integers(2, 5)), "senior": int(rng.integers(5, 9))}[seniority]
    if rng.random() < .15:
        req_years = None
    req_edu = rng.choice([None, 1, 2, 3], p=[.2, .05, .55, .2])
    req_edu = None if req_edu is None else int(req_edu)
    field = rng.choice(d["fields"])
    company = rng.choice(COMPANIES)
    fl = list(rng.choice(FLUFF, size=int(rng.integers(0, 3)), replace=False)) if rng.random() < .6 else []
    mand_txt = [_alias(s, rng, .15) for s in mand] + m_extra
    pref_txt = [_alias(s, rng, .15) for s in pref] + p_extra
    exp_line = None if req_years is None else (
        "Freshers welcome" if req_years == 0 else f"{req_years}+ years of experience" + rng.choice([" required", " in a similar role", ""]))
    edu_line = None if req_edu is None else _degree(req_edu, cat, field, rng) + rng.choice([" or equivalent", "", " required"])
    style = int(rng.integers(0, 3))
    L = []
    if style == 0:
        L += [title, "About us", f"{company} builds products used by thousands of customers.", "Required Skills:"]
        L += [f"- {s}" if rng.random() < .5 else f"- Experience with {s}" for s in mand_txt]
        L += [f"- {f}" for f in fl]
        if pref_txt:
            L += ["Nice to have:"] + [f"- {s}" for s in pref_txt]
        if exp_line:
            L.append(f"Experience: {exp_line}.")
        if edu_line:
            L.append(f"Education: {edu_line}.")
    elif style == 1:
        L += [f"{company} is hiring a {title}."]
        L.append("You must have experience with " + ", ".join(mand_txt[:-1]) + f" and {mand_txt[-1]}." if len(mand_txt) > 1
                 else f"You must have experience with {mand_txt[0]}.")
        if pref_txt:
            L.append("Preferred: " + ", ".join(pref_txt) + ".")
        if exp_line:
            L.append(f"The ideal candidate has {exp_line}.")
        if edu_line:
            L.append(f"A {edu_line} is expected.")
        L += [f + "." for f in fl]
    else:
        L += [f"Role: {title}", "Requirements"]
        if exp_line:
            L.append(f"- {exp_line}")
        if edu_line:
            L.append(f"- {edu_line}")
        k = max(1, len(mand_txt) // 2)
        L.append("- Proficiency in " + ", ".join(mand_txt[:k]))
        L += [f"- Hands-on with {s}" for s in mand_txt[k:]]
        L += [f"- {f}" for f in fl]
        if pref_txt:
            L.append("Good to have: " + ", ".join(pref_txt))
        L += ["What we offer", "Competitive salary, flexible hours and learning budget."]
    return {"jd_id": jd_id, "category": cat, "title": title, "text": "\n".join(L), "mand": mand + m_extra,
            "pref": pref + p_extra, "req_years": req_years, "req_edu": req_edu, "style": style}


# ----------------------------------------------------------------- resume ---
def make_resume(jd, rng, tailored):
    cat_j = jd["category"]
    if tailored:
        cat = cat_j
    else:
        cat = rng.choice(ADJACENT_CATEGORIES[cat_j]) if rng.random() < .5 else rng.choice(
            [c for c in CATEGORIES if c != cat_j] + [cat_j] * 2)
    d = CATEGORIES[cat]
    q = float(rng.beta(1.6, 1.4)) if tailored else 0.0
    true = set()
    if tailored:
        for s in jd["mand"]:
            if rng.random() < q:
                true.add(s)
        for s in jd["pref"]:
            if rng.random() < q * .8:
                true.add(s)
    else:
        for s in jd["mand"]:
            if rng.random() < .08:
                true.add(s)
    for s in d["core"]:
        if rng.random() < (.35 if tailored else .5):
            true.add(s)
    for s in d["adjacent"]:
        if rng.random() < .3:
            true.add(s)
    for s in d["extra"]:
        if rng.random() < (.15 if tailored else .1):
            true.add(s)
    if not true:
        true.add(rng.choice(d["core"]))

    # experience
    if tailored and jd["req_years"] is not None:
        years = float(np.clip(jd["req_years"] + rng.normal(0, 2.2), 0, 15))
    elif tailored:
        years = float(rng.exponential(4))
    else:
        years = float(rng.uniform(0, 10))
    years = round(min(years, 20) * 12) / 12
    # education
    level = int(rng.choice([1, 2, 3, 4], p=[.07, .6, .3, .03]))
    if tailored and jd["req_edu"] is not None and rng.random() < .8:
        level = max(level, jd["req_edu"])
    field = rng.choice(d["fields"])

    # ---- distortions between truth and text ----
    true_sorted = sorted(true)  # sets have hash-dependent order -> sort for reproducibility
    hidden = {s for s in true_sorted if rng.random() < .10}
    written = [s for s in true_sorted if s not in hidden]
    stuffed = []
    if rng.random() < .06:
        cand = [s for s in jd["mand"] if s not in true]
        stuffed = list(rng.choice(cand, size=min(len(cand), int(rng.integers(2, 5))), replace=False)) if cand else []
        written += stuffed
    rng.shuffle(written)
    exaggerated = rng.random() < .03
    stated_years = round(years) + (2 if exaggerated else 0)
    case_mode = int(rng.integers(0, 3))
    skill_txt = [_typo(_case(_alias(s, rng), case_mode), rng) for s in written]

    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    style = int(rng.integers(0, 3))
    H = [("SKILLS", "Technical Skills", "Core Competencies")[style], ("EXPERIENCE", "Work Experience", "Employment History")[style],
         ("EDUCATION", "Education", "Academic Background")[style]]
    bul = rng.choice(["•", "-", "*", "▪"])
    L = [name, f"{name.split()[0].lower()}.{rng.integers(10, 99)}@mail.com | +91 {rng.integers(70000, 99999)}{rng.integers(10000, 99999)} | {rng.choice(CITIES)}"]
    title_j = rng.choice(d["titles"])

    # summary (info may be missing)
    has_stated = rng.random() < .65 and bool(true)
    if has_stated or rng.random() < .5:
        L.append("SUMMARY")
        if has_stated and years >= 1:
            L.append(f"{title_j} with {stated_years} years of experience in {field.lower()} and {cat.replace('_', ' ')}.")
        elif years < 1 and rng.random() < .7:
            L.append(f"Fresher seeking an entry-level {title_j} role.")
        else:
            L.append(f"Motivated {title_j} looking for new challenges.")

    has_skill_sec = rng.random() > .05
    if has_skill_sec and skill_txt:
        L.append(H[0])
        if style == 0:
            L.append(", ".join(skill_txt))
        elif style == 1:
            L += [f"{bul} {s}" for s in skill_txt]
        else:
            L.append(" | ".join(skill_txt))

    # experience entries
    has_entries = years >= 0.25 and rng.random() < .85
    if has_entries:
        L.append(H[1])
        n_jobs = 1 if years < 2 else int(rng.integers(1, 4))
        cuts = np.sort(rng.dirichlet(np.ones(n_jobs)) * years)
        durs = list(rng.dirichlet(np.ones(n_jobs)) * years)
        end_m = REF_YEAR * 12 + 11
        recent_gap = int(rng.integers(0, 6)) if rng.random() < .3 else 0
        end_m -= recent_gap
        fmt = int(rng.integers(0, 3))
        pool = list(written) or true_sorted
        for j in range(n_jobs):
            dur_m = max(1, int(round(durs[j] * 12)))
            start_m = end_m - dur_m

            def f(m, present=False):
                if present:
                    return "Present"
                y, mo = divmod(m - 1, 12)
                mo += 1
                return [f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][mo-1]} {y}", f"{mo:02d}/{y}", str(y)][fmt]
            title_role = ("Intern - " if years < 1 else "") + rng.choice(d["titles"])
            L.append(f"{rng.choice(COMPANIES)} | {title_role} | {f(start_m)} - {f(end_m, present=(j == 0 and recent_gap == 0))}")
            for _ in range(int(rng.integers(1, 4))):
                sk = [_alias(s, rng) for s in rng.choice(pool, size=min(len(pool), 2), replace=False)]
                L.append(f"{bul} " + rng.choice(["Worked on projects using {}", "Delivered features with {}", "Improved performance of workflows using {}"]).format(" and ".join(sk)))
            end_m = start_m - int(rng.integers(0, 4))
    elif years < 1 and rng.random() < .8:
        L.append("PROJECTS")
        pool = list(written) or true_sorted
        for _ in range(int(rng.integers(1, 3))):
            sk = [_alias(s, rng) for s in rng.choice(pool, size=min(len(pool), 2), replace=False)]
            L.append(f"{bul} Academic project built with " + " and ".join(sk))

    # education (may be missing)
    has_edu = rng.random() > .08
    if has_edu:
        L.append(H[2])
        end_y = REF_YEAR - int(rng.integers(0, 12))
        L.append(f"{_degree(level, cat, field, rng)}, {rng.choice(UNIVS)}, {end_y - 3} - {end_y}")
    if rng.random() < .3:
        L += ["CERTIFICATIONS", f"{bul} Online course in {rng.choice(d['core'])}"]

    text = "\n".join(L)
    if rng.random() < .1:
        text = text.replace("\n", "\n\n")
    meta = dict(true_skills=sorted(true), true_years=years, true_edu=level, hidden_skill_count=len(hidden),
                stuffed_count=len(stuffed), exaggerated=exaggerated, resume_category=cat, tailored=tailored,
                q=q, has_stated_exp=has_stated, has_entries=has_entries, has_edu=has_edu, resume_style=style)
    return text, meta


# ------------------------------------------------------------------ label ---
def latent_label(jd, meta, rng):
    mand = set(jd["mand"]); pref = set(jd["pref"]); true = set(meta["true_skills"])
    mand_cov = len(mand & true) / len(mand)
    pref_cov = len(pref & true) / len(pref) if pref else 1.0
    req = jd["req_years"]
    exp_s = 1.0 if not req else min(1.0, meta["true_years"] / req)
    re_ = jd["req_edu"]
    edu_s = 1.0 if re_ is None else (1.0 if meta["true_edu"] >= re_ else (0.5 if meta["true_edu"] == re_ - 1 else 0.2))
    cat_r, cat_j = meta["resume_category"], jd["category"]
    dom = 1.0 if cat_r == cat_j else (0.5 if cat_r in ADJACENT_CATEGORIES[cat_j] else 0.0)
    fit = 0.55 * mand_cov + 0.12 * pref_cov + 0.15 * exp_s + 0.08 * edu_s + 0.10 * dom + rng.normal(0, 0.04)
    cid = 2 if fit >= 0.74 else (1 if fit >= 0.47 else 0)
    if mand_cov < 0.34:  # knock-out rule: lacking most mandatory skills can never be "suitable"/"partial"
        cid = 0
    clean = cid
    flipped = rng.random() < .06
    if flipped:
        cid = 1 if cid in (0, 2) else int(rng.choice([0, 2]))
    return fit, clean, cid, flipped, mand_cov, exp_s, edu_s


def generate_dataset(n_jd_per_cat=50, pairs_per_jd=14, seed=SEED, test_frac=0.2):
    rng = np.random.default_rng(seed)
    rows, pid, jid = [], 0, 0
    for cat in CATEGORIES:
        for k in range(n_jd_per_cat):
            jd = make_jd(cat, rng, jid)
            split = "test" if k < int(n_jd_per_cat * test_frac) else "train"  # split by JD => unseen JDs in test
            for _ in range(pairs_per_jd):
                tailored = rng.random() < .65
                text, meta = make_resume(jd, rng, tailored)
                fit, clean, cid, flipped, mc, es, ed = latent_label(jd, meta, rng)
                rows.append({"pair_id": pid, "jd_id": jid, "split": split, "jd_category": cat, "jd_title": jd["title"],
                             "jd_text": jd["text"], "resume_text": text, "label": LABELS[cid], "label_id": cid,
                             "label_clean_id": clean, "label_flipped": flipped, "latent_fit": round(fit, 4),
                             "true_mand_cov": round(mc, 3), "jd_req_years": jd["req_years"], "jd_req_edu": jd["req_edu"],
                             "jd_style": jd["style"], "jd_n_mand": len(jd["mand"]), **meta,
                             "true_skills": "|".join(meta["true_skills"])})
                pid += 1
            jid += 1
    df = pd.DataFrame(rows)
    return df


def main():
    df = generate_dataset()
    path = DATASET_DIR / "resume_jd_pairs.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} pairs ({df.jd_id.nunique()} JDs) -> {path}")
    print(df.label.value_counts())


if __name__ == "__main__":
    main()
