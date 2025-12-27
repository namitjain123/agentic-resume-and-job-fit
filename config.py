# Matching threshold: higher = stricter matching
SKILL_MATCH_THRESHOLD = 0.72

# If a resume has too many skills, cap comparisons to reduce cost
MAX_RESUME_SKILLS = 80
MAX_JD_SKILLS = 60

REQUIRED_WEIGHT = 0.75
PREFERRED_WEIGHT = 0.25

# If JD has 0 preferred skills, we auto-normalize so required becomes 100%
