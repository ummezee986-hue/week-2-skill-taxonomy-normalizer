# Skill Taxonomy & Normalizer

A Python-based project that identifies technical skills from resume and job description text and converts different skill names into consistent canonical skill names.

## Project Overview

The purpose of this project is to make skill matching more accurate and consistent. It uses a predefined taxonomy containing canonical skills and their aliases to recognize different ways of writing the same skill.

For example, `Python3` and `py` are recognized as aliases of `python`.

## Features

- Contains 80 canonical skills across different technical domains.
- Uses skill aliases to recognize alternative names and spellings.
- Extracts skills from text without returning duplicate canonical skills.
- Supports case-insensitive matching.
- Handles punctuation-based skills such as C++, C#, .NET, and Node.js.
- Uses token boundaries to avoid incorrect matches, such as matching Go inside Google or R inside React.
- Returns canonical skills in alphabetical order.
- Preserves the original text of matched aliases.
- Includes automated unit tests using Pytest.
- Uses GitHub Actions to run tests automatically.

## Supported Skill Domains

The taxonomy covers skills related to:

- Programming Languages
- Frontend Development
- Backend Development
- Databases
- Data Science
- Machine Learning
- DevOps and Cloud Technologies

## Project Structure

```text
week-2-skill-taxonomy-normalizer/
│
├── data/
│   └── taxonomy.json
│
├── src/
│   └── matcher/
│       └── taxonomy/
│           └── normalizer.py
│
├── tests/
│   └── test_normalizer.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── requirements.txt
├── pytest.ini
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ummezee986-hue/week-2-skill-taxonomy-normalizer.git
```

Navigate to the project directory:

```bash
cd week-2-skill-taxonomy-normalizer
```

Install the required dependency:

```bash
pip install -r requirements.txt
```

## Usage

Import and use the `extract_skills()` function:

```python
from src.matcher.taxonomy.normalizer import extract_skills

text = "I have experience with Python3, Node.js, and Docker."

result = extract_skills(text)

print(result)
```

Example output:

```python
{
    "canonical_skills": [
        "docker",
        "nodejs",
        "python"
    ],
    "matched_aliases": [
        "Docker",
        "Node.js",
        "Python3"
    ]
}
```

The function returns two fields:

- `canonical_skills`: Unique canonical skill names in alphabetical order.
- `matched_aliases`: Original matched skill names from the input text.

## Running Tests

Run the following command from the project root directory:

```bash
pytest
```

## Test Results

The project includes 18 unit tests covering:

- Skill alias matching
- Punctuation-based skill matching
- Case-insensitive matching
- Duplicate skill handling
- Empty and whitespace input
- False-positive prevention
- Original alias preservation
- Invalid input handling

**Latest GitHub Actions test result: 18 tests passed successfully.**

## GitHub Actions

A GitHub Actions workflow is configured to run the Pytest suite automatically when changes are pushed to the `main` branch or when a pull request targets `main`.

## Project Goal

The goal of this project is to build a reliable and consistent skill normalization system that can support better matching between candidate skills and job requirements.
