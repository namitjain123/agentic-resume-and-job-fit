# agent/tools.py

from typing import Dict, Any, List

from skills.matcher import match_skills
from skills.scorer import score_fit
from agent.prompts import REWRITE_SYSTEM, ATS_SYSTEM, GAP_SYSTEM
from agent.recommendations import generate_recommendations_markdown  # we'll define below


def tool_score_fit(
    embeddings_model,
    resume_skills: List[str],
    required_skills: List[str],
    preferred_skills: List[str],
) -> Dict[str, Any]:
    """Compute matches + fit score only."""
    matches = match_skills(
        embeddings_model=embeddings_model,
        resume_skills=resume_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills
    )
    score_result = score_fit(matches)
    return {"matches": matches, "score": score_result}


def tool_gap_analysis(
    llm,
    embeddings_model,
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute matches + score + LLM recommendations."""
    matches = match_skills(
        embeddings_model=embeddings_model,
        resume_skills=resume_data.get("skills", []),
        required_skills=jd_data.get("required_skills", []),
        preferred_skills=jd_data.get("preferred_skills", [])
    )
    score_result = score_fit(matches)

    rec_md = generate_recommendations_markdown(
        llm=llm,
        resume_data=resume_data,
        jd_data=jd_data,
        match_result=matches,
        score_result=score_result,
        system_prompt=GAP_SYSTEM,
    )

    return {"matches": matches, "score": score_result, "recommendations_md": rec_md}


def tool_rewrite_bullets(
    llm,
    resume_text: str,
    jd_text: str,
    what_to_rewrite: str = "Rewrite my summary and 3 strongest experience bullets.",
) -> Dict[str, Any]:
    """Use LLM to rewrite key sections."""
    prompt = f"""{REWRITE_SYSTEM}

Job Description:
{jd_text}

Resume:
{resume_text}

Task:
{what_to_rewrite}
"""
    resp = llm.invoke(prompt)
    content = resp.content if hasattr(resp, "content") else str(resp)
    return {"rewrite_md": content}


def tool_ats_keywords(
    llm,
    resume_text: str,
    jd_text: str,
) -> Dict[str, Any]:
    """Extract ATS keywords and suggest where to add them."""
    prompt = f"""{ATS_SYSTEM}

Job Description:
{jd_text}

Resume:
{resume_text}
"""
    resp = llm.invoke(prompt)
    content = resp.content if hasattr(resp, "content") else str(resp)
    return {"ats_md": content}
