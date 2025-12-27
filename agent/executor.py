from typing import Dict, Any

from tools.resume_parser import parse_resume
from tools.jd_parser import parse_job_description
from tools.skill_matcher import match_skills
from tools.scorer import score_fit


def run_resume_fit_agent(
    llm,
    embeddings_model,
    resume_text: str,
    jd_text: str,
) -> Dict[str, Any]:
    """
    Main agent executor for Resume–Job Fit analysis.

    Steps:
    1. Parse resume
    2. Parse job description
    3. Match skills semantically
    4. Score fit (0–100)
    5. Generate improvement suggestions
    """

    # ---------- Step 1: Parse resume ----------
    resume_data = parse_resume(llm, resume_text)

    # ---------- Step 2: Parse job description ----------
    jd_data = parse_job_description(llm, jd_text)

    # ---------- Step 3: Semantic skill matching ----------
    match_result = match_skills(
        embeddings_model=embeddings_model,
        resume_skills=resume_data.get("skills", []),
        required_skills=jd_data.get("required_skills", []),
        preferred_skills=jd_data.get("preferred_skills", []),
    )

    # ---------- Step 4: Scoring ----------
    score_result = score_fit(match_result)

    # ---------- Step 5: Generate recommendations ----------
    recommendations = _generate_recommendations(
        llm=llm,
        resume_data=resume_data,
        jd_data=jd_data,
        match_result=match_result,
        score_result=score_result,
    )

    return {
        "fit_score": score_result["fit_score"],
        "required_score": score_result["required_score"],
        "preferred_score": score_result["preferred_score"],
        "resume_summary": resume_data,
        "job_summary": jd_data,
        "matches": match_result,
        "notes": score_result["notes"],
        "recommendations": recommendations,
    }


def _generate_recommendations(
    llm,
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    match_result: Dict[str, Any],
    score_result: Dict[str, Any],
) -> str:
    """
    Use LLM to generate actionable improvement suggestions.
    """

    prompt = f"""
You are a career advisor.

Given the following structured analysis, provide 3–5 concise,
actionable recommendations to improve resume–job fit.

Resume summary:
{resume_data}

Job requirements:
{jd_data}

Skill gaps:
Required missing: {match_result.get("required_missing")}
Preferred missing: {match_result.get("preferred_missing")}

Current fit score: {score_result.get("fit_score")}

Rules:
- Be concrete and practical
- Do NOT repeat the score
- Focus on skills, projects, and resume improvements
"""

    response = llm.invoke(prompt)
    return str(response)
