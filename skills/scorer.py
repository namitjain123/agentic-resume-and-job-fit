from typing import Dict, Any
from config import REQUIRED_WEIGHT, PREFERRED_WEIGHT


def score_fit(match_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert match result into a fit score out of 100.

    - required_score: % required matched
    - preferred_score: % preferred matched
    - fit_score: weighted combination
    """

    required_total = match_result["stats"]["required_skill_count"]
    preferred_total = match_result["stats"]["preferred_skill_count"]

    required_matched = match_result["stats"]["required_matched"]
    preferred_matched = match_result["stats"]["preferred_matched"]

    required_score = 0.0 if required_total == 0 else (required_matched / required_total) * 100.0
    preferred_score = 0.0 if preferred_total == 0 else (preferred_matched / preferred_total) * 100.0

    # If there are no preferred skills in JD, don't penalize; compute only required.
    notes = []
    if preferred_total == 0:
        notes.append("No preferred skills were detected; final score is based only on required skills.")
        fit_score = required_score
    else:
        fit_score = (REQUIRED_WEIGHT * required_score) + (PREFERRED_WEIGHT * preferred_score)

    # Clamp 0–100
    fit_score = max(0.0, min(100.0, fit_score))

    return {
        "fit_score": round(fit_score, 1),
        "required_score": round(required_score, 1),
        "preferred_score": round(preferred_score, 1),
        "notes": notes,
    }
