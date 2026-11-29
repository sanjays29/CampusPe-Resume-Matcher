"""Streamlit UI:  streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st

from src.prediction import predict
from src.preprocessing import extract_text_from_pdf

st.set_page_config(page_title="Resume-JD Matcher", page_icon="📄", layout="wide")
st.title("📄 Resume ↔ Job Description Matcher")
st.caption("Trained ML model (SVM / LR / RF compared). Trained on synthetic data - see README for limitations.")

SAMPLES = Path(__file__).parent / "sample_inputs"


def _sample(name):
    p = SAMPLES / name
    return p.read_text() if p.exists() else ""


if "resume_text" not in st.session_state:
    st.session_state.resume_text, st.session_state.jd_text = "", ""

with st.sidebar:
    st.subheader("Try a sample")
    if st.button("Strong data-science resume"):
        st.session_state.resume_text, st.session_state.jd_text = _sample("resume_strong_ds.txt"), _sample("jd_data_scientist.txt")
    if st.button("Marketing resume vs DS job"):
        st.session_state.resume_text, st.session_state.jd_text = _sample("resume_marketing.txt"), _sample("jd_data_scientist.txt")
    if st.button("Fresher, experience not stated"):
        st.session_state.resume_text, st.session_state.jd_text = _sample("resume_fresher_ds_no_exp.txt"), _sample("jd_data_scientist.txt")

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    pdf = st.file_uploader("Upload PDF resume (optional)", type=["pdf"])
    if pdf is not None:
        text = extract_text_from_pdf(pdf)
        if text.strip():
            st.session_state.resume_text = text
            st.success(f"Extracted {len(text.split())} words from PDF - you can edit below.")
        else:
            st.error("No text could be extracted (scanned/image PDF?). Please paste the resume text.")
    resume = st.text_area("Resume text", key="resume_text", height=320)
with right:
    st.subheader("Job description")
    jd = st.text_area("Job description text", key="jd_text", height=395)

if st.button("Analyze", type="primary"):
    with st.spinner("Analysing..."):
        res = predict(resume, jd)
    if res["status"] != "ok":
        st.warning("Cannot assess: " + res["explanation"])
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Matching score", f"{res['matching_score']:.0f} / 100")
        c2.metric("Suitability", res["suitability"])
        c3.metric("Model confidence", f"{res['confidence']:.0%}")
        st.progress(int(res["matching_score"]))
        st.caption(res["score_meaning"])
        st.subheader("Explanation")
        st.write(res["explanation"])
        a, b = st.columns(2)
        with a:
            st.subheader("✅ Matched skills")
            st.write(", ".join(res["matched_skills"]) or "None found")
            if res["matched_preferred_skills"]:
                st.caption("Preferred skills matched: " + ", ".join(res["matched_preferred_skills"]))
        with b:
            st.subheader("❌ Missing mandatory requirements")
            if not res["missing_mandatory_requirements"]:
                st.write("None")
            for m in res["missing_mandatory_requirements"]:
                tag = "confirmed mismatch" if m["is_confirmed_mismatch"] else "not found in resume (unconfirmed)"
                extra = f" - related evidence: {', '.join(m['related_evidence_in_resume'])}" if m.get("related_evidence_in_resume") else ""
                st.write(f"- **{m['requirement']}** ({m['type']}, {tag}){extra}")
        e, q = st.columns(2)
        with e:
            st.subheader("Experience assessment")
            st.info(f"**{res['experience_assessment']['status']}** - {res['experience_assessment']['message']}")
        with q:
            st.subheader("Qualification assessment")
            st.info(f"**{res['qualification_assessment']['status']}** - {res['qualification_assessment']['message']}")
        for w in res["warnings"]:
            st.warning(w)
        with st.expander("Raw JSON output"):
            st.code(json.dumps(res, indent=2), language="json")
