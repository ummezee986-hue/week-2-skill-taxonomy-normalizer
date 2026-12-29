import json
import re
from pathlib import Path


def _load_taxonomy() -> dict:
    """Load the skill taxonomy from the project's data directory."""
    current_file = Path(__file__).resolve()

    for parent in current_file.parents:
        taxonomy_path = parent / "data" / "taxonomy.json"

        if taxonomy_path.is_file():
            with taxonomy_path.open("r", encoding="utf-8") as file:
                taxonomy = json.load(file)

            if not isinstance(taxonomy, dict):
                raise ValueError("Taxonomy must be a JSON object.")

            return taxonomy

    raise FileNotFoundError(
        "Could not find data/taxonomy.json in the project."
    )


def extract_skills(text: str) -> dict:
    """
    Extract canonical skills and their original matched aliases.

    Args:
        text: Resume or job description text.

    Returns:
        A dictionary containing:
        - canonical_skills: unique, sorted canonical skill names.
        - matched_aliases: original matched text from the input.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not text.strip():
        return {
            "canonical_skills": [],
            "matched_aliases": [],
        }

    taxonomy = _load_taxonomy()

    canonical_skills = set()
    matched_aliases = {}

    for canonical, aliases in taxonomy.items():
        if not isinstance(canonical, str) or not isinstance(aliases, list):
            raise ValueError(
                "Each taxonomy entry must have a string name "
                "and a list of aliases."
            )

        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError("Every alias must be a non-empty string.")

            # Match complete skill tokens without matching parts of words.
            pattern = (
                r"(?<![A-Za-z0-9_+#.])"
                + re.escape(alias)
                + r"(?![A-Za-z0-9_+#.])"
            )

            matches = re.finditer(pattern, text, flags=re.IGNORECASE)

            for match in matches:
                canonical_skills.add(canonical)

                # Preserve the original spelling and capitalization.
                raw_alias = match.group(0)
                matched_aliases.setdefault(raw_alias.casefold(), raw_alias)

    return {
        "canonical_skills": sorted(canonical_skills),
        "matched_aliases": sorted(
            matched_aliases.values(),
            key=lambda value: (value.casefold(), value),
        ),
    }
