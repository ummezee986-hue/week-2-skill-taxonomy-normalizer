
"""Exploratory comparison of keyword and hybrid resume rankers.

This is NOT an official per-job benchmark because the development
dataset contains unique job IDs. Records are grouped by role family
and identical mandatory skills for exploratory analysis only.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Add the repository root to Python's import path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.matcher.ranking.hybrid_matcher import rank_candidate


DATA_FILE = ROOT / "eval" / "dev_eval.jsonl"

RELEVANT_THRESHOLD = 2
PRECISION_K = 5
NDCG_K = 10


def load_records():
    """Load and validate development records."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    records = []

    with DATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must be a JSON object."
                )

            required = {
                "pair_id",
                "job_id",
                "resume_id",
                "role_family",
                "mandatory_skills",
                "candidate_skills",
                "relevance_score",
            }

            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number} missing fields: {sorted(missing)}"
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
                    f"Line {line_number}: relevance_score must be 0–3."
                )

            records.append(record)

    if not records:
        raise ValueError("Development dataset is empty.")

    return records


def make_proxy_groups(records):
    """Group similar records for exploratory analysis only."""
    groups = defaultdict(list)

    for record in records:
        required = tuple(sorted(
            skill.casefold()
            for skill in record["mandatory_skills"]
            if isinstance(skill, str)
        ))

        key = (record["role_family"], required)
        groups[key].append(record)

    return {
        key: candidates
        for key, candidates in groups.items()
        if len(candidates) >= 2
    }


def keyword_score(record):
    """Calculate mandatory keyword overlap."""
    required = {
        skill.casefold()
        for skill in record["mandatory_skills"]
        if isinstance(skill, str)
    }

    candidate = {
        skill.casefold()
        for skill in record["candidate_skills"]
        if isinstance(skill, str)
    }

    if not required:
        return 1.0

    return len(required & candidate) / len(required)


def hybrid_score(record):
    """Calculate hybrid score using available dataset fields."""
    job = {
        "mandatory_skills": record["mandatory_skills"],
        "preferred_skills": [],
    }

    resume = {
        "skills": record["candidate_skills"],
    }

    result = rank_candidate(job, resume)

    if isinstance(result, dict):
        return result["score"]

    return result.score


def dcg(relevances, k):
    """Calculate discounted cumulative gain."""
    return sum(
        (2 ** relevance - 1) / math.log2(index + 2)
        for index, relevance in enumerate(relevances[:k])
    )


def calculate_ndcg(ranked_records):
    """Calculate NDCG@10 for a candidate group."""
    actual = [
        record["relevance_score"]
        for record in ranked_records
    ]

    ideal = sorted(actual, reverse=True)
    ideal_dcg = dcg(ideal, NDCG_K)

    if ideal_dcg == 0:
        return 0.0

    return dcg(actual, NDCG_K) / ideal_dcg


def calculate_precision(ranked_records):
    """Calculate Precision@5 when at least five candidates exist."""
    if len(ranked_records) < PRECISION_K:
        return None

    relevant = sum(
        record["relevance_score"] >= RELEVANT_THRESHOLD
        for record in ranked_records[:PRECISION_K]
    )

    return relevant / PRECISION_K


def evaluate_ranker(groups, scoring_function):
    """Calculate mean metrics across eligible proxy groups."""
    precision_values = []
    ndcg_values = []

    for candidates in groups.values():
        ranked = sorted(
            candidates,
            key=lambda record: (
                -scoring_function(record),
                record["resume_id"],
            ),
        )

        precision = calculate_precision(ranked)
        ndcg = calculate_ndcg(ranked)

        if precision is not None:
            precision_values.append(precision)

        ndcg_values.append(ndcg)

    mean_precision = (
        sum(precision_values) / len(precision_values)
        if precision_values else None
    )

    mean_ndcg = (
        sum(ndcg_values) / len(ndcg_values)
        if ndcg_values else None
    )

    return mean_precision, mean_ndcg


def display_metric(value):
    """Format a metric or show that it is unavailable."""
    return f"{value:.4f}" if value is not None else "N/A"


def main():
    records = load_records()
    groups = make_proxy_groups(records)

    precision_groups = sum(
        len(candidates) >= PRECISION_K
        for candidates in groups.values()
    )

    print("Exploratory Ranker Comparison")
    print("=============================")
    print(f"Development records: {len(records)}")
    print(f"Unique job IDs: {len({r['job_id'] for r in records})}")
    print(f"Proxy groups: {len(groups)}")
    print(f"Groups eligible for Precision@5: {precision_groups}")

    if not groups:
        print("\nNo eligible proxy groups were found.")
        return

    baseline = evaluate_ranker(groups, keyword_score)
    hybrid = evaluate_ranker(groups, hybrid_score)

    print("\nExploratory Results")
    print("-------------------")
    print(
        f"{'Ranker':<20}"
        f"{'Precision@5':>15}"
        f"{'NDCG@10':>12}"
    )
    print("-" * 47)

    print(
        f"{'Keyword Baseline':<20}"
        f"{display_metric(baseline[0]):>15}"
        f"{display_metric(baseline[1]):>12}"
    )

    print(
        f"{'Hybrid Matcher':<20}"
        f"{display_metric(hybrid[0]):>15}"
        f"{display_metric(hybrid[1]):>12}"
    )

    print("\nEvaluation limitations:")
    print("- These are exploratory role-family proxy groups, not verified jobs.")
    print("- Each original job_id remains unchanged.")
    print("- Preferred skills, resume text, and experience data are unavailable.")
    print("- Missing matcher inputs use the matcher's documented defaults.")
    print("- Results must not be reported as official Golden Benchmark metrics.")
    print("- A verified shared-job evaluation dataset is still required.")


if __name__ == "__main__":
    main()
