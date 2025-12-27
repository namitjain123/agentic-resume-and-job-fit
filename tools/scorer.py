from typing import Dict, Any
from config import REQUIRED_WEIGHT, PREFERRED_WEIGHT


def _safe_ratio(numer: int, denom: int) -> float:
    """Return numer/denom safely (0 if denom is 0)."""
    return (numer / denom) if denom > 0 else 0.0


def score_fit(match_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert semantic matching output into a transparent fit score (0–100).

    Input:
      match_result from tools/skill_matcher.match_skills()

    Output:
      {
        "fit_score": 0..100,
        "required_score": 0..100,
        "preferred_score": 0..100,
        "breakdown": {...},
        "notes": [...]
      }
    """

    stats = match_result.get("stats", {})

    required_total = int(stats.get("required_skill_count", 0))
    required_matched = int(stats.get("required_matched", 0))

    preferred_total = int(stats.get("preferred_skill_count", 0))
    preferred_matched = int(stats.get("preferred_matched", 0))

    # 1) Compute raw match ratios
    required_ratio = _safe_ratio(required_matched, required_total)
    preferred_ratio = _safe_ratio(preferred_matched, preferred_total)

    # 2) Convert to percentage scores
    required_score = round(required_ratio * 100, 2)
    preferred_score = round(preferred_ratio * 100, 2)

    # 3) Weighted final score
    # If preferred skills don't exist, normalize weights so required = 100%
    if preferred_total == 0:
        fit_score = required_score
        used_required_weight = 1.0
        used_preferred_weight = 0.0
    else:
        fit_score = round(
            (required_score * REQUIRED_WEIGHT) + (preferred_score * PREFERRED_WEIGHT),
            2
        )
        used_required_weight = REQUIRED_WEIGHT
        used_preferred_weight = PREFERRED_WEIGHT

    # 4) Notes (explainability)
    notes = []
    if required_total == 0:
        notes.append("No required skills were detected in the job description; score may be unreliable.")
    if preferred_total == 0:
        notes.append("No preferred skills were detected; final score is based only on required skills.")
    if required_total > 0 and required_ratio < 0.5:
        notes.append("Less than 50% of required skills matched—this is the biggest improvement area.")
    if preferred_total > 0 and preferred_ratio == 0:
        notes.append("None of the preferred skills matched—adding 1–2 can significantly boost your fit.")

    return {
        "fit_score": fit_score,
        "required_score": required_score,
        "preferred_score": preferred_score,
        "breakdown": {
            "required": {
                "matched": required_matched,
                "total": required_total,
                "weight": used_required_weight,
            },
            "preferred": {
                "matched": preferred_matched,
                "total": preferred_total,
                "weight": used_preferred_weight,
            },
            "threshold": match_result.get("threshold"),
        },
        "notes": notes,
    }
