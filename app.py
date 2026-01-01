import streamlit as st

from llm.groq import get_groq_llm
from rag.vectorstore import build_embeddings
from utils.pdf_loader import load_pdf_text

# You should already have these parsers from earlier steps:
from tools.resume_parser import parse_resume_text
from tools.jd_parser import parse_jd_text

from agent.router import route_and_run


st.set_page_config(page_title="Agentic Resume–Job Fit Analyzer", layout="centered")
st.title("📄 Agentic Resume–Job Fit Analyzer")

with st.sidebar:
    st.header("🔐 API")
    groq_api_key = st.text_input("Groq API Key", type="password")
    routing_mode = st.selectbox("Routing Mode", ["rule", "llm"])

if not groq_api_key:
    st.warning("Please enter your Groq API key.")
    st.stop()

llm = get_groq_llm(groq_api_key)
embeddings_model = build_embeddings()

st.header("1️⃣ Upload Resume (PDF)")
resume_file = st.file_uploader("Upload your resume", type=["pdf"])

st.header("2️⃣ Paste Job Description")
jd_text = st.text_area("Paste the job description", height=220)

st.header("3️⃣ What do you want?")
user_request = st.text_input(
    "Examples: 'Give me quick score', 'Find gaps and recommend', 'ATS keywords', 'Rewrite bullets'"
)

if st.button("Run"):
    if not resume_file or not jd_text.strip():
        st.error("Please upload a resume PDF and paste a job description.")
        st.stop()

    with st.spinner("Reading resume PDF..."):
        resume_text = load_pdf_text(resume_file)

    with st.spinner("Parsing resume + job description..."):
        resume_data = parse_resume_text(llm, resume_text)
        jd_data = parse_jd_text(llm, jd_text)

    with st.spinner("Running agent router..."):
        result = route_and_run(
            llm=llm,
            embeddings_model=embeddings_model,
            resume_text=resume_text,
            jd_text=jd_text,
            resume_data=resume_data,
            jd_data=jd_data,
            user_request=user_request or "score_fit",
            routing_mode=routing_mode,
        )

    st.success(f"Done! Intent: **{result['intent']}**")

    # ---------- Renders ----------
    if result["intent"] in ("score_fit", "gap_analysis"):
        matches = result["matches"]
        score = result["score"]

        st.subheader("📊 Fit Scores")
        st.metric("Overall Fit Score", f"{score['fit_score']} / 100")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Required Skills Score", f"{score['required_score']}%")
        with col2:
            st.metric("Preferred Skills Score", f"{score['preferred_score']}%")

        st.subheader("⚠️ Skill Gaps")

        req_missing = matches.get("required_missing", [])
        pref_missing = matches.get("preferred_missing", [])

        if req_missing:
            st.write("**Missing Required Skills:**")
            st.write(", ".join(req_missing))
        else:
            st.write("✅ All required skills matched.")

        # better wording for preferred
        if not matches.get("preferred_matches") and not pref_missing:
            st.info("ℹ️ No preferred skills listed/detected in the job description.")
        elif pref_missing:
            st.write("**Missing Preferred Skills:**")
            st.write(", ".join(pref_missing))
        else:
            st.write("✅ All preferred skills matched.")

        if score.get("notes"):
            st.subheader("📝 Notes")
            for n in score["notes"]:
                st.info(n)

        if result["intent"] == "gap_analysis":
            st.subheader("💡 Recommendations")
            st.markdown(result["recommendations_md"])

    elif result["intent"] == "rewrite_bullets":
        st.subheader("✍️ Rewritten Resume Content")
        st.markdown(result["rewrite_md"])

    else:  # ats_keywords
        st.subheader("🧾 ATS Keywords & Placement Suggestions")
        st.markdown(result["ats_md"])
