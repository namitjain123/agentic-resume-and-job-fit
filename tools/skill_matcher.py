from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import SKILL_MATCH_THRESHOLD, MAX_RESUME_SKILLS, MAX_JD_SKILLS


def _dedupe_clean(skills: List[str]) -> List[str]:
    """Lower-cost cleanup: strip spaces, drop empties, keep unique (case-insensitive)."""
    seen = set()
    out = []
    for s in skills or []:
        if not s:
            continue
        cleaned = " ".join(s.strip().split())  # normalize whitespace
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _embed_many(embeddings_model, texts: List[str]) -> np.ndarray:
    """
    embeddings_model is expected to be HuggingFaceEmbeddings (LangChain),
    which supports embed_documents(list[str]).
    """
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)  # 384 is common for MiniLM; shape won't matter if empty
    vecs = embeddings_model.embed_documents(texts)
    return np.array(vecs, dtype=np.float32)


def _best_matches(
    resume_skills: List[str],
    jd_skills: List[str],
    sim_matrix: np.ndarray,
    threshold: float
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    For each JD skill, pick the best matching resume skill if similarity >= threshold.
    Returns:
      - matches: list of {jd_skill, matched_resume_skill, score}
      - missing: list of jd skills with no good match
    """
    matches = []
    missing = []

    for j, jd_skill in enumerate(jd_skills):
        # Best resume skill index for this JD skill ,argmax returns the index of max value, not the value
        best_i = int(np.argmax(sim_matrix[j])) if sim_matrix.shape[1] > 0 else -1
        best_score = float(sim_matrix[j, best_i]) if best_i != -1 else 0.0

        if best_score >= threshold and best_i != -1:
            matches.append({
                "jd_skill": jd_skill,
                "matched_resume_skill": resume_skills[best_i],
                "score": round(best_score, 3)
            })
        else:
            missing.append(jd_skill)

    return matches, missing


def match_skills(
    embeddings_model,
    resume_skills: List[str],
    required_skills: List[str],
    preferred_skills: List[str],
    threshold: float = SKILL_MATCH_THRESHOLD
) -> Dict[str, Any]:
    """
    Semantic skill matching using embeddings + cosine similarity.

    Inputs:
      - embeddings_model: HuggingFaceEmbeddings from rag/vectorstore.py (or built similarly)
      - resume_skills: list[str]
      - required_skills: list[str]
      - preferred_skills: list[str]

    Output:
      - required_matches, required_missing
      - preferred_matches, preferred_missing
      - stats (counts)
    """
    # 1) Cleanup + cap sizes
    resume = _dedupe_clean(resume_skills)[:MAX_RESUME_SKILLS]
    required = _dedupe_clean(required_skills)[:MAX_JD_SKILLS]
    preferred = _dedupe_clean(preferred_skills)[:MAX_JD_SKILLS]

    # 2) Embed (resume once, JD twice)
    resume_vecs = _embed_many(embeddings_model, resume)

    req_vecs = _embed_many(embeddings_model, required)
    pref_vecs = _embed_many(embeddings_model, preferred)

    # 3) Similarity matrices
    # shape: (len(jd_skills), len(resume_skills))
    req_sim = cosine_similarity(req_vecs, resume_vecs) if len(required) and len(resume) else np.zeros((len(required), len(resume)), dtype=np.float32)
    pref_sim = cosine_similarity(pref_vecs, resume_vecs) if len(preferred) and len(resume) else np.zeros((len(preferred), len(resume)), dtype=np.float32)

    # 4) Best matches per JD skill
    required_matches, required_missing = _best_matches(resume, required, req_sim, threshold)
    preferred_matches, preferred_missing = _best_matches(resume, preferred, pref_sim, threshold)

    return {
        "threshold": threshold,
        "required_matches": required_matches,
        "required_missing": required_missing,
        "preferred_matches": preferred_matches,
        "preferred_missing": preferred_missing,
        "stats": {
            "resume_skill_count": len(resume),
            "required_skill_count": len(required),
            "preferred_skill_count": len(preferred),
            "required_matched": len(required_matches),
            "preferred_matched": len(preferred_matches),
        }
    }
