"""Streamlit interface for JobFit Agent."""

import os
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = Path(__file__).parents[1] / "examples"

st.set_page_config(page_title="JobFit Agent", page_icon="🎯", layout="wide")
st.title("🎯 JobFit Agent")
st.caption(
    "Paste a resume and a job description. Five AI agents score the fit, find skill gaps, "
    "tailor your resume bullets, prepare interview questions and plan what to learn next."
)


def load_example(name: str) -> str:
    path = EXAMPLES / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


if st.button("Load example"):
    st.session_state.resume = load_example("resume_sample.md")
    st.session_state.jd = load_example("jd_genai_engineer.md")

col1, col2 = st.columns(2)
with col1:
    upload = st.file_uploader("Resume file (optional)", type=["pdf", "docx", "txt", "md"])
    resume_text = st.text_area("...or paste your resume", key="resume", height=320)
with col2:
    jd_text = st.text_area("Job description", key="jd", height=400)

if st.button("Analyse fit", type="primary", use_container_width=True):
    if not jd_text.strip() or not (upload or resume_text.strip()):
        st.warning("Add both a resume and a job description.")
        st.stop()

    with st.spinner("Agents at work... a local model can take a minute."):
        try:
            with httpx.Client(base_url=API_URL, timeout=600) as client:
                if upload:
                    response = client.post(
                        "/analyze/upload",
                        files={"resume": (upload.name, upload.getvalue(), upload.type)},
                        data={"job_description": jd_text},
                    )
                else:
                    response = client.post(
                        "/analyze",
                        json={"resume_text": resume_text, "job_description": jd_text},
                    )
            response.raise_for_status()
            st.session_state.result = response.json()
        except httpx.HTTPStatusError as exc:
            st.error(f"Analysis failed: {exc.response.json().get('detail', exc)}")
        except httpx.HTTPError as exc:
            st.error(f"API not reachable at {API_URL}: {exc}")

result = st.session_state.get("result")
if not result:
    st.stop()

match = result["match"]
st.divider()
st.subheader(result["job_title"] or "Results")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Fit score", f"{match['score']}/100")
m2.metric("Must-have skills", f"{match['must_have_coverage']:.0%}")
m3.metric("Nice-to-have skills", f"{match['nice_to_have_coverage']:.0%}")
m4.metric("Experience", f"{match['experience_fit']:.0%}")

s1, s2 = st.columns(2)
s1.markdown("**✅ Matched skills**")
s1.write(", ".join(match["matched"]) or "None")
s2.markdown("**❌ Missing skills**")
s2.write(", ".join(match["missing_must_have"]) or "No must-have gaps")
if match["missing_nice_to_have"]:
    s2.caption("Nice to have: " + ", ".join(match["missing_nice_to_have"]))

tab1, tab2, tab3, tab4 = st.tabs(
    ["✍️ Tailored bullets", "🎤 Interview prep", "📚 Learning plan", "⏱️ Agent trace"]
)

with tab1:
    for bullet in result["tailored_bullets"]:
        st.markdown(f"- {bullet}")
    if result["rejected_bullets"]:
        with st.expander(f"🛡️ Guardrail removed {len(result['rejected_bullets'])} bullet(s)"):
            for item in result["rejected_bullets"]:
                st.markdown(f"~~{item['bullet']}~~  \n*{item['reason']}*")

with tab2:
    for i, q in enumerate(result["interview_questions"], 1):
        st.markdown(f"**{i}. {q['question']}**")
        st.caption(f"Why they ask: {q['why_asked']}")
        st.info(q["answer_hint"])

with tab3:
    if not result["learning_plan"]:
        st.success("No skill gaps to close for this role.")
    for item in result["learning_plan"]:
        st.markdown(f"**{item['skill']}**: {item['why_it_matters']}")
        st.markdown(f"👉 This week: {item['first_step']}")

with tab4:
    st.caption(f"Total: {result['total_ms']} ms. Analysts and specialists run in parallel.")
    st.bar_chart({step["node"]: step["ms"] for step in result["trace"]}, horizontal=True)
