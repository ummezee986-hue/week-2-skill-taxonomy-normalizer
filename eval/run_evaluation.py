
"""Validate the development dataset for hybrid matcher evaluation."""

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEV_FILE = ROOT / "eval" / "dev_eval.jsonl"

REQUIRED_FIELDS = {
    "pair_id",
    "job_id",
    "resume_id",
    "role_family",
    "mandatory_skills",
    "candidate_skills",
    "relevance_score",
}


def load_dataset(path):
    """Load and validate JSONL records."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            missing = REQUIRED_FIELDS - record.keys()

            if missing:
                raise ValueError(
                    f"Line {line_number} is missing fields: "
                    f"{sorted(missing)}"
                )

            if not isinstance(record["mandatory_skills"], list):
                raise ValueError(
                    f"Line {line_number}: mandatory_skills must be a list."
                )

            if not isinstance(record["candidate_skills"], list):
                raise ValueError(
                    f"Line {line_number}: candidate_skills must be a list."
                )

            score = record["relevance_score"]

            if (
                isinstance(score, bool)
                or not isinstance(score, int)
                or score not in range(4)
            ):
                raise ValueError(
                    f"Line {line_number}: relevance_score must be 0, 1, 2, or 3."
                )

            records.append(record)

    if not records:
        raise ValueError("The development dataset is empty.")

    pair_ids = [record["pair_id"] for record in records]

    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Duplicate pair_id values found.")

    return records


def calculate_skill_coverage(record):
    """Calculate mandatory skill coverage for one pair."""
    required = {
        skill.casefold()
        for skill in record["mandatory_skills"]
    }

    candidate = {
        skill.casefold()
        for skill in record["candidate_skills"]
    }

    if not required:
        return 1.0

    return len(required & candidate) / len(required)


def evaluate():
    """Validate records and report available evaluation information."""
    records = load_dataset(DEV_FILE)

    role_counts = Counter(
        record["role_family"] for record in records
    )

    job_counts = Counter(
        record["job_id"] for record in records
    )

    relevance_counts = Counter(
        record["relevance_score"] for record in records
    )

    coverage_scores = [
        calculate_skill_coverage(record)
        for record in records
    ]

    average_coverage = sum(coverage_scores) / len(coverage_scores)

    print("Development Dataset Validation")
    print("--------------------------------")
    print(f"Total records: {len(records)}")
    print(f"Unique pair IDs: {len(set(r['pair_id'] for r in records))}")
    print(f"Unique job IDs: {len(job_counts)}")
    print(f"Average mandatory skill coverage: {average_coverage:.4f}")

    print("\nRecords by role family:")
    for role, count in sorted(role_counts.items()):
        print(f"{role}: {count}")

    print("\nRelevance score distribution:")
    for score in range(4):
        print(f"Score {score}: {relevance_counts.get(score, 0)}")

    ranking_groups = sum(
        1 for count in job_counts.values() if count >= 2
    )

    print("\nRanking evaluation readiness:")
    print(f"Jobs with at least two candidates: {ranking_groups}")

    if ranking_groups == 0:
        print(
            "Precision@5 and NDCG@10 cannot be calculated "
            "validly because no job has multiple candidate resumes."
        )
    else:
        print(
            "Multiple-candidate job groups exist. "
            "Further ranking evaluation checks are required."
        )


if __name__ == "__main__":
    evaluate()
