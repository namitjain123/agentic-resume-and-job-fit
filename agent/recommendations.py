# agent/recommendations.py

from typing import Dict, Any


def generate_recommendations_markdown(
    llm,
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    match_result: Dict[str, Any],
    score_result: Dict[str, Any],
    system_prompt: str,
) -> str:
    prompt = f"""{system_prompt}

Resume summary (structured):
{resume_data}

Job requirements (structured):
{jd_data}

Skill gaps:
Required missing: {match_result.get("required_missing")}
Preferred missing: {match_result.get("preferred_missing")}

Current fit score: {score_result.get("fit_score")}
"""

    resp = llm.invoke(prompt)
    return resp.content if hasattr(resp, "content") else str(resp)
