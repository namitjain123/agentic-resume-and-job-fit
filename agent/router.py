# agent/router.py

from typing import Dict, Any, Optional

from agent.prompts import INTENT_SYSTEM
from agent.tools import (
    tool_score_fit,
    tool_gap_analysis,
    tool_rewrite_bullets,
    tool_ats_keywords,
)


def _rule_intent(user_request: str) -> str:
    q = (user_request or "").lower()
    if any(k in q for k in ["rewrite", "improve bullets", "rewrite bullets", "edit resume"]):
        return "rewrite_bullets"
    if any(k in q for k in ["ats", "keywords", "optimize", "screening"]):
        return "ats_keywords"
    if any(k in q for k in ["gap", "missing", "what to learn", "improve fit", "recommend"]):
        return "gap_analysis"
    return "score_fit"


def _llm_intent(llm, user_request: str) -> str:
    prompt = f"""{INTENT_SYSTEM}

User request:
{user_request}
"""
    resp = llm.invoke(prompt)
    label = (resp.content if hasattr(resp, "content") else str(resp)).strip()
    if label not in {"score_fit", "gap_analysis", "rewrite_bullets", "ats_keywords"}:
        return "score_fit"
    return label


def route_and_run(
    llm,
    embeddings_model,
    resume_text: str,
    jd_text: str,
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    user_request: str,
    routing_mode: str = "rule",   # "rule" or "llm"
) -> Dict[str, Any]:
    """
    Decide intent then run the right tool(s).
    Returns a unified result dict for the UI.
    """

    if routing_mode == "llm":
        intent = _llm_intent(llm, user_request)
    else:
        intent = _rule_intent(user_request)

    out: Dict[str, Any] = {"intent": intent}

    if intent == "score_fit":
        payload = tool_score_fit(
            embeddings_model=embeddings_model,
            resume_skills=resume_data.get("skills", []),
            required_skills=jd_data.get("required_skills", []),
            preferred_skills=jd_data.get("preferred_skills", []),
        )
        out.update(payload)

    elif intent == "gap_analysis":
        payload = tool_gap_analysis(
            llm=llm,
            embeddings_model=embeddings_model,
            resume_data=resume_data,
            jd_data=jd_data,
        )
        out.update(payload)

    elif intent == "rewrite_bullets":
        payload = tool_rewrite_bullets(
            llm=llm,
            resume_text=resume_text,
            jd_text=jd_text,
            what_to_rewrite="Rewrite the summary + 3 strongest experience bullets to match this job.",
        )
        out.update(payload)

    else:  # ats_keywords
        payload = tool_ats_keywords(
            llm=llm,
            resume_text=resume_text,
            jd_text=jd_text,
        )
        out.update(payload)

    return out
