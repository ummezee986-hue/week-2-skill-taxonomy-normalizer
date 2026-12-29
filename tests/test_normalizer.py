import pytest

from src.matcher.taxonomy.normalizer import extract_skills


def test_python_aliases():
    result = extract_skills("I know Python3 and py.")
    assert result["canonical_skills"] == ["python"]


def test_nodejs_aliases():
    result = extract_skills("I use Node.js and nodejs.")
    assert result["canonical_skills"] == ["nodejs"]


def test_scikit_learn_aliases():
    result = extract_skills("I work with sklearn.")
    assert result["canonical_skills"] == ["scikit-learn"]


def test_cpp_matching():
    result = extract_skills("I have experience with C++.")
    assert result["canonical_skills"] == ["cpp"]


def test_csharp_matching():
    result = extract_skills("I develop applications using C#.")
    assert result["canonical_skills"] == ["csharp"]


def test_dotnet_matching():
    result = extract_skills("I have worked with .NET.")
    assert result["canonical_skills"] == ["dotnet"]


def test_go_does_not_match_google():
    result = extract_skills("I use Google Sheets.")
    assert "go" not in result["canonical_skills"]


def test_r_does_not_match_react():
    result = extract_skills("I develop applications using React.")
    assert "r" not in result["canonical_skills"]


def test_empty_text():
    result = extract_skills("")
    assert result == {
        "canonical_skills": [],
        "matched_aliases": [],
    }


def test_whitespace_text():
    result = extract_skills("   ")
    assert result["canonical_skills"] == []


def test_duplicate_skills():
    result = extract_skills("Python, Python3, python.")
    assert result["canonical_skills"] == ["python"]


def test_case_insensitive_matching():
    result = extract_skills("PYTHON and NODE.JS")
    assert result["canonical_skills"] == ["nodejs", "python"]


def test_multiple_skill_categories():
    result = extract_skills(
        "Python, React, Docker, PostgreSQL and TensorFlow."
    )
    assert result["canonical_skills"] == [
        "docker",
        "postgresql",
        "python",
        "react",
        "tensorflow",
    ]


def test_canonical_skills_are_sorted():
    result = extract_skills("React, Python, Docker")
    assert result["canonical_skills"] == sorted(
        result["canonical_skills"]
    )


def test_matched_aliases_preserve_original_text():
    result = extract_skills("I know Python3 and Node.js.")
    assert "Python3" in result["matched_aliases"]
    assert "Node.js" in result["matched_aliases"]


def test_invalid_input():
    with pytest.raises(TypeError):
        extract_skills(None)


def test_go_matches_as_standalone_skill():
    result = extract_skills("I have experience with Go.")
    assert "go" in result["canonical_skills"]


def test_r_matches_as_standalone_skill():
    result = extract_skills("I use R for statistical analysis.")
    assert "r" in result["canonical_skills"]
