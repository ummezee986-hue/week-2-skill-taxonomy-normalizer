"""Unit tests for the hybrid resume matcher."""

from src.matcher.ranking.hybrid_matcher import rank_candidate


def sample_job():
    return {
        "title": "Junior Python Backend Developer",
        "description": "Build and maintain backend REST APIs.",
        "mandatory_skills": ["Python", "FastAPI", "SQL"],
        "preferred_skills": ["Docker"],
        "required_experience_years": 2,
    }


def sample_resume():
    return {
        "summary": "Junior developer interested in backend development.",
        "skills": [],
        "experience_years": 1,
    }


def test_mandatory_skill_cap():
    """Verify that the score does not exceed 55 when mandatory coverage is below 50%."""
    result = rank_candidate(sample_job(), sample_resume())

    assert result["component_scores"]["mandatory_skill_coverage"] < 50.0
    assert result["guardrail_applied"] is True
    assert result["score"] <= 55.0


def test_component_scores_are_within_bounds():
    """Verify that all component scores are between 0 and 100."""
    result = rank_candidate(sample_job(), sample_resume())

    for score in result["component_scores"].values():
        assert 0.0 <= score <= 100.0


def test_required_skills_are_reported():
    """Verify that matched and missing required skills are returned."""
    result = rank_candidate(sample_job(), sample_resume())

    assert isinstance(result["matched_required_skills"], list)
    assert isinstance(result["missing_required_skills"], list)
    assert result["matched_required_skills"] == []
    assert set(result["missing_required_skills"]) == {
        "python",
        "fastapi",
        "sql",
    }
