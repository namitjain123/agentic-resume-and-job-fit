import streamlit as st

from llm.groq import get_groq_llm
from utils.pdf_loader import load_pdf_text
from agent.executor import run_resume_fit_agent
from rag.vectorstore import build_embeddings  # same embedding builder you used earlier


# ---------- Page config ----------
st.set_page_config(
    page_title="Agentic Resume–Job Fit Analyzer",
    layout="centered"
)

st.title("📄 Agentic Resume–Job Fit Analyzer")
st.write(
    "Upload your resume and paste a job description to get an explainable "
    "resume–job fit score with actionable recommendations."
)

# ---------- Sidebar: API key ----------
with st.sidebar:
    st.header("🔐 API Configuration")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Used for resume parsing and recommendations."
    )

if not groq_api_key:
    st.warning("Please enter your Groq API key to continue.")
    st.stop()

# ---------- Initialize models ----------
llm = get_groq_llm(groq_api_key)
embeddings_model = build_embeddings()

# ---------- Resume upload ----------
st.header("1️⃣ Upload Resume (PDF)")
resume_file = st.file_uploader(
    "Upload your resume",
    type=["pdf"]
)

# ---------- Job description ----------
st.header("2️⃣ Paste Job Description")
jd_text = st.text_area(
    "Paste the full job description here",
    height=220
)

# ---------- Run agent ----------
st.header("3️⃣ Analyze Resume–Job Fit")

if st.button("Analyze Fit"):
    if not resume_file or not jd_text.strip():
        st.error("Please upload a resume and provide a job description.")
        st.stop()

    # Load resume text
    with st.spinner("Reading resume PDF..."):
        resume_text = load_pdf_text(resume_file)

    # Run agent
    with st.spinner("Running agentic analysis..."):
        result = run_resume_fit_agent(
            llm=llm,
            embeddings_model=embeddings_model,
            resume_text=resume_text,
            jd_text=jd_text
        )

    # ---------- Display results ----------
    st.success("Analysis complete!")

    # Scores
    st.subheader("📊 Fit Scores")
    st.metric("Overall Fit Score", f"{result['fit_score']} / 100")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Required Skills Score", f"{result['required_score']}%")
    with col2:
        st.metric("Preferred Skills Score", f"{result['preferred_score']}%")

    # Missing skills
    st.subheader("⚠️ Skill Gaps")

    req_missing = result["matches"]["required_missing"]
    pref_missing = result["matches"]["preferred_missing"]

    if req_missing:
        st.write("**Missing Required Skills:**")
        st.write(", ".join(req_missing))
    else:
        st.write("✅ All required skills matched.")

    if pref_missing:
        st.write("**Missing Preferred Skills:**")
        st.write(", ".join(pref_missing))
    else:
        st.write("✅ All preferred skills matched.")

    # Notes
    if result["notes"]:
        st.subheader("📝 Notes")
        for note in result["notes"]:
            st.info(note)

    # Recommendations
    st.subheader("💡 Recommendations")
    st.write(result["recommendations"])
