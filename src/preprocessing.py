"""Text extraction, cleaning, section splitting, experience & education parsing.

Key principle: every extractor returns None (or an empty list) when the
information is NOT PRESENT, instead of 0 / "no". Downstream code uses this to
separate *missing information* from *confirmed mismatch*.
"""
import re
import unicodedata
from datetime import date

# ------------------------------------------------------------------ PDF -----

def extract_text_from_pdf(file_or_path) -> str:
    """Extract text from a PDF (path or file-like). Tries pdfplumber, falls back to pypdf.
    Returns "" if nothing can be extracted (e.g. scanned image PDF) - caller must handle it."""
    text = ""
    try:
        import pdfplumber
        with pdfplumber.open(file_or_path) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception:
        text = ""
    if not text.strip():
        try:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            from pypdf import PdfReader
            reader = PdfReader(file_or_path)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            text = ""
    return text


# ------------------------------------------------------------- cleaning -----

_BULLETS = "•●▪■◦○►➢✓–—·*"


def normalize_text(text) -> str:
    """Light normalisation that KEEPS line structure (needed for section detection)."""
    if text is None or not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    for b in _BULLETS:
        text = text.replace(b, "-") if b in "•●▪■◦○►➢✓·" else text
    text = re.sub(r"[ \u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(\+?\d[\d\s().-]{8,}\d)")


def strip_contact_info(text: str) -> str:
    """Remove URLs/emails/phones. Also reduces name/contact-based bias."""
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    return text


def clean_for_vectorizer(text: str) -> str:
    """Lowercase, remove contact info, keep tech tokens like c++, c#, node.js."""
    t = strip_contact_info(normalize_text(text)).lower()
    t = re.sub(r"[^a-z0-9+#./&\-\n ]", " ", t)
    t = re.sub(r"(?<![a-z0-9])[.\-/&]+|[.\-/&]+(?![a-z0-9+#])", " ", t)  # drop dangling punctuation
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text or ""))


# ------------------------------------------------------------- sections -----

SECTION_HEADINGS = {
    "skills": ["skills", "technical skills", "core competencies", "key skills", "skill set", "tools & technologies",
               "technologies", "expertise"],
    "experience": ["experience", "work experience", "employment history", "professional experience",
                   "work history", "internships", "internship experience"],
    "education": ["education", "academic background", "qualifications", "academics", "education & qualifications"],
    "projects": ["projects", "academic projects", "personal projects", "key projects"],
    "summary": ["summary", "profile", "professional summary", "objective", "career objective", "about me"],
    "certifications": ["certifications", "certificates", "courses"],
}
_HEAD_LOOKUP = {h: k for k, v in SECTION_HEADINGS.items() for h in v}


def split_sections(text: str) -> dict:
    """Split resume text into sections by heading lines. Unknown preamble -> 'header'."""
    sections = {"header": []}
    current = "header"
    for line in normalize_text(text).split("\n"):
        key = re.sub(r"[^a-z &]", "", line.strip().lower()).strip()
        if key in _HEAD_LOOKUP and len(line.strip()) <= 40:
            current = _HEAD_LOOKUP[key]
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


# ----------------------------------------------------------- experience -----

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_DATE = r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+\d{4}|\d{1,2}/\d{4}|\d{4})"
_RANGE = re.compile(rf"({_DATE})\s*(?:-|to|–|—|until)\s*({_DATE}|present|current|till date|now|ongoing)", re.I)
_EDU_WORDS = re.compile(r"(?<![a-z])(b\.?tech|m\.?tech|b\.e\.?|m\.e\.?|b\.?sc|m\.?sc|bca|mca|mba|bba|b\.?com|m\.?com|b\.a\.?|m\.a\.?|institute|"
                        r"bachelor|master|diploma|degree|university|college|school|cgpa|gpa|class of|graduat)", re.I)
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10}


def _parse_date(s: str, today: date):
    s = s.strip().lower().rstrip(",.")
    if s in {"present", "current", "till date", "now", "ongoing"}:
        return today.year * 12 + today.month
    m = re.match(r"([a-z]+)\.?,?\s+(\d{4})", s)
    if m and m.group(1)[:3] in _MONTHS:
        return int(m.group(2)) * 12 + _MONTHS[m.group(1)[:3]]
    m = re.match(r"(\d{1,2})/(\d{4})", s)
    if m:
        return int(m.group(2)) * 12 + int(m.group(1))
    m = re.match(r"(\d{4})$", s)
    if m:
        return int(m.group(1)) * 12 + 6
    return None


def _years_from_ranges(text: str, today: date):
    spans = []
    for a, b in _RANGE.findall(text):
        s, e = _parse_date(a, today), _parse_date(b, today)
        if s is None or e is None or e < s:
            continue
        if (e - s) / 12 > 40:
            continue
        spans.append((s, e))
    if not spans:
        return None
    spans.sort()
    merged = [list(spans[0])]
    for s, e in spans[1:]:  # merge overlapping ranges so parallel jobs are not double counted
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return round(sum(e - s for s, e in merged) / 12, 1)


_EXPLICIT = [
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:[a-z]+\s+){0,2}?experience", re.I),
    re.compile(r"experience\s*(?:of|:|-)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:in|as|working)", re.I),
]
_WORD_EXPLICIT = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*\+?\s*(?:years?|yrs?)"
                            r"(?:\s+of)?\s+(?:[a-z]+\s+){0,2}?experience", re.I)


def extract_resume_experience(text: str, today: date = None):
    """Return dict(years: float|None, source: 'stated'|'dates'|'fresher'|None).
    None  == information NOT present in resume (do NOT treat as zero)."""
    today = today or date.today()
    text = normalize_text(text)
    # 1) explicit statement ("5 years of experience")
    cands = []
    for pat in _EXPLICIT:
        cands += [float(x) for x in pat.findall(text)]
    cands += [float(_NUM_WORDS[w.lower()]) for w in _WORD_EXPLICIT.findall(text)]
    cands = [c for c in cands if 0 <= c <= 45]
    if cands:
        return {"years": max(cands), "source": "stated"}
    # 2) date ranges, only in experience section if there is one; else non-education lines
    secs = split_sections(text)
    if "experience" in secs:
        scope = secs["experience"]
    else:
        scope = "\n".join(l for l in text.split("\n") if not _EDU_WORDS.search(l))
    yrs = _years_from_ranges(scope, today)
    if yrs is not None:
        return {"years": yrs, "source": "dates"}
    # 3) explicit fresher wording
    if re.search(r"\b(fresher|fresh graduate|entry[- ]level|recent graduate)\b", text, re.I):
        return {"years": 0.0, "source": "fresher"}
    return {"years": None, "source": None}


def extract_jd_experience(text: str):
    """Required minimum years in JD. None == not specified."""
    text = normalize_text(text)
    if re.search(r"\b(freshers? (?:are )?welcome|no (?:prior )?experience (?:required|needed))\b", text, re.I):
        return 0.0
    vals = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:(?:-|to|–)\s*(\d+(?:\.\d+)?)\s*)?(?:years?|yrs?)", text, re.I):
        ctx = text[max(0, m.start() - 60): m.end() + 60].lower()
        if "experience" in ctx or "exp" in ctx:
            vals.append(float(m.group(1)))  # lower bound of a range = minimum required
    vals = [v for v in vals if v <= 30]
    return min(vals) if vals else None


# ------------------------------------------------------------ education -----

EDU_LEVELS = {0: "high school", 1: "diploma", 2: "bachelor's", 3: "master's", 4: "doctorate"}
_EDU_PATTERNS = [
    (4, re.compile(r"(?<![a-z])(ph\.?\s?d|doctorate|doctoral)(?![a-z])", re.I)),
    (3, re.compile(r"(?<![a-z])(master'?s?|m\.?tech|m\.?sc|m\.e\.?|mba|mca|m\.?com|m\.a\.?|pgdm|post[- ]?graduate)(?![a-z])", re.I)),
    (2, re.compile(r"(?<![a-z])(bachelor'?s?|b\.?tech|b\.e\.?|b\.?sc|bca|bba|b\.?com|b\.a\.?|undergraduate|graduate degree)(?![a-z])", re.I)),
    (1, re.compile(r"(?<![a-z])diploma(?![a-z])", re.I)),
    (0, re.compile(r"(?<![a-z])(high school|12th|hsc|intermediate|higher secondary)(?![a-z])", re.I)),
]


def _max_edu_level(text: str):
    found = [lvl for lvl, pat in _EDU_PATTERNS if pat.search(text)]
    return max(found) if found else None


def extract_resume_education(text: str):
    """Highest education level in the resume: int (0-4) or None if not found."""
    secs = split_sections(text)
    scope = secs.get("education") or text
    lvl = _max_edu_level(scope)
    if lvl is None and scope is not text:
        lvl = _max_edu_level(text)
    return lvl


def extract_jd_education(text: str):
    """Minimum education level demanded by the JD (lowest level mentioned in a non-'preferred' line)."""
    levels = []
    for line in normalize_text(text).split("\n"):
        if re.search(r"prefer|nice to have|bonus|plus\b|good to have|desirable|advantage", line, re.I):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            lvl = _max_edu_level(sent)
            if lvl is None:
                continue
            # "Bachelor's or Master's" -> need the lower one
            lows = [l for l, p in _EDU_PATTERNS if p.search(sent)]
            levels.append(min(lows))
    return min(levels) if levels else None
