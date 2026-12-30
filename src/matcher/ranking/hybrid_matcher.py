
"""Config-driven hybrid resume and job ranking."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.matcher.taxonomy.normalizer import extract_skills


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "ranking_config.json"
)

REQUIRED_WEIGHT_KEYS = {
    "mandatory_skill_coverage",
    "preferred_skill_coverage",
    "text_similarity_cosine",
    "experience_alignment",
}


def load_config(config_path=None):
    """Load and validate ranking settings from a JSON file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    weights = config.get("weights")
    guardrail = config.get("guardrail")
    tfidf = config.get("tfidf")

    if not isinstance(weights, dict):
        raise ValueError("Configuration must contain weights.")

    if set(weights) != REQUIRED_WEIGHT_KEYS:
        raise ValueError("Weights must contain exactly the four required components.")

    for name, value in weights.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Weight '{name}' must be numeric.")
        if not 0 <= value <= 1:
            raise ValueError(f"Weight '{name}' must be between 0 and 1.")

    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("Ranking weights must add up to 1.0.")

    if not isinstance(guardrail, dict):
        raise ValueError("Configuration must contain guardrail settings.")

    minimum_coverage = guardrail.get("minimum_coverage")
    maximum_score = guardrail.get("maximum_score")

    if not isinstance(minimum_coverage, (int, float)):
        raise ValueError("Guardrail minimum_coverage must be numeric.")

    if not isinstance(maximum_score, (int, float)):
        raise ValueError("Guardrail maximum_score must be numeric.")

    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be between 0 and 1.")

    if not 0 <= maximum_score <= 100:
        raise ValueError("maximum_score must be between 0 and 100.")

    if not isinstance(tfidf, dict):
        raise ValueError("Configuration must contain tfidf settings.")

    if not isinstance(tfidf.get("sublinear_tf"), bool):
        raise ValueError("tfidf.sublinear_tf must be true or false.")

    ngram_range = tfidf.get("ngram_range")
    if (
        not isinstance(ngram_range, list)
        or len(ngram_range) != 2
        or not all(isinstance(item, int) for item in ngram_range)
        or ngram_range[0] < 1
        or ngram_range[0] > ngram_range[1]
    ):
        raise ValueError("Invalid TF-IDF ngram_range.")

    if tfidf.get("stop_words") not in ("english", None):
        raise ValueError("stop_words must be 'english' or null.")

    return config


def canonicalize_skills(skills):
    """Convert skill names and aliases into canonical skill names."""
    if isinstance(skills, str):
        skills = [skills]

    if not isinstance(skills, (list, tuple, set)):
        raise TypeError("Skills must be a string or a list of strings.")

    canonical_skills = set()

    for skill in skills:
        if not isinstance(skill, str) or not skill.strip():
            continue

        extracted = extract_skills(skill)
        found = extracted.get("canonical_skills", [])

        if found:
            canonical_skills.update(found)
        else:
            canonical_skills.add(skill.strip().casefold())

    return canonical_skills


def calculate_skill_coverage(required, candidate):
    """Return the fraction of required skills found in the candidate."""
    if not required:
        return 1.0

    return len(required.intersection(candidate)) / len(required)


def get_text_similarity(job_text, resume_text, tfidf_config):
    """Calculate TF-IDF cosine similarity between job and resume text."""
    if not job_text.strip() or not resume_text.strip():
        return 0.0

    vectorizer = TfidfVectorizer(
        sublinear_tf=tfidf_config["sublinear_tf"],
        ngram_range=tuple(tfidf_config["ngram_range"]),
        stop_words=tfidf_config["stop_words"],
    )

    try:
        vectors = vectorizer.fit_transform([job_text, resume_text])
        similarity = cosine_similarity(
            vectors[0:1], vectors[1:2]
        )[0][0]

        return float(max(0.0, min(1.0, similarity)))

    except ValueError:
        return 0.0


def get_experience_alignment(candidate_years, required_years):
    """Calculate experience alignment on a scale from 0 to 1."""
    candidate_years = float(candidate_years)
    required_years = float(required_years)

    if candidate_years < 0 or required_years < 0:
        raise ValueError("Experience years cannot be negative.")

    if required_years == 0:
        return 1.0

    return min(candidate_years / required_years, 1.0)


def combine_text(data):
    """Combine available job or resume text fields."""
    fields = (
        "title",
        "description",
        "summary",
        "experience",
        "projects",
        "text",
    )

    parts = []

    for field in fields:
        value = data.get(field, "")

        if isinstance(value, list):
            parts.extend(str(item) for item in value if item)
        elif value:
            parts.append(str(value))

    return " ".join(parts)


def rank_candidate(job, resume, config_path=None):
    """
    Rank one resume against one job.

    Returns the final score, matched and missing required skills,
    component scores, and weighted contributions.
    """
    config = load_config(config_path)
    weights = config["weights"]
    guardrail = config["guardrail"]

    required_skills = canonicalize_skills(
        job.get("mandatory_skills", [])
    )
    preferred_skills = canonicalize_skills(
        job.get("preferred_skills", [])
    )
    candidate_skills = canonicalize_skills(
        resume.get("skills", [])
    )

    matched_skills = sorted(required_skills & candidate_skills)
    missing_skills = sorted(required_skills - candidate_skills)

    mandatory_coverage = calculate_skill_coverage(
        required_skills, candidate_skills
    )
    preferred_coverage = calculate_skill_coverage(
        preferred_skills, candidate_skills
    )

    text_similarity = get_text_similarity(
        combine_text(job),
        combine_text(resume),
        config["tfidf"],
    )

    experience_alignment = get_experience_alignment(
        resume.get("experience_years", 0),
        job.get("required_experience_years", 0),
    )

    components = {
        "mandatory_skill_coverage": mandatory_coverage,
        "preferred_skill_coverage": preferred_coverage,
        "text_similarity_cosine": text_similarity,
        "experience_alignment": experience_alignment,
    }

    component_scores = {
        name: round(value * 100, 2)
        for name, value in components.items()
    }

    contributions = {
        name: round(value * weights[name] * 100, 2)
        for name, value in components.items()
    }

    final_score = sum(contributions.values())

    guardrail_applied = (
        mandatory_coverage < guardrail["minimum_coverage"]
    )

    if guardrail_applied:
        final_score = min(final_score, guardrail["maximum_score"])

    return {
        "score": round(max(0.0, min(final_score, 100.0)), 2),
        "matched_required_skills": matched_skills,
        "missing_required_skills": missing_skills,
        "component_scores": component_scores,
        "component_contributions": contributions,
        "guardrail_applied": guardrail_applied,
    }


class HybridMatcher:
    """Reusable interface for hybrid resume-job ranking."""

    def __init__(self, config_path=None):
        self.config_path = config_path
        self.config = load_config(config_path)

    def rank(self, job, resume):
        """Return the ranking result for one job and one resume."""
        return rank_candidate(job, resume, self.config_path)
