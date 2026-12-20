
"""Summarize existing manual model evaluations.

Original Excel review files are read-only inputs.
Summaries are saved separately in outputs/evaluation/.
"""

import pandas as pd

from config import PROJECT_ROOT
from evaluation_data import get_validation_cases


RATING_ORDER = ("Good", "Partial", "Poor", "Unclear")

MANUAL_REVIEWS_DIR = (
    PROJECT_ROOT / "evaluation" / "manual_reviews"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"


def summarize_manual_review(excel_path, model_name):
    """Validate an existing manual review and summarize its ratings."""

    if not excel_path.is_file():
        raise FileNotFoundError(excel_path)

    review = pd.read_excel(excel_path, keep_default_na=False)

    required_columns = {
        "case_id",
        "overall_visual_assessment",
    }

    missing_columns = required_columns - set(review.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    validation_ids = {
        case["case_id"] for case in get_validation_cases()
    }

    review_ids = review["case_id"].astype(str).str.strip()

    if len(review) != len(validation_ids):
        raise ValueError("Unexpected number of reviewed images.")

    if not review_ids.is_unique:
        raise ValueError("Duplicate case IDs in manual review.")

    if set(review_ids) != validation_ids:
        raise ValueError(
            "Manual review does not match the validation split."
        )

    ratings = (
        review["overall_visual_assessment"]
        .astype(str)
        .str.strip()
    )

    invalid = ~ratings.isin(RATING_ORDER)

    if invalid.any():
        raise ValueError(
            f"Invalid or missing ratings: {int(invalid.sum())}"
        )

    counts = ratings.value_counts()

    summary = {
        "model": model_name,
        "reviewed_images": len(review),
    }

    for rating in RATING_ORDER:
        count = int(counts.get(rating, 0))

        summary[rating.lower()] = count
        summary[f"{rating.lower()}_percent"] = (
            100 * count / len(review)
        )

    return summary


def main():
    excel_path = (
        MANUAL_REVIEWS_DIR / "biomedparse_manual_review.xlsx"
    )

    summary = summarize_manual_review(
        excel_path=excel_path,
        model_name="BiomedParse",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR / "biomedparse_manual_review_summary.csv"
    )

    pd.DataFrame([summary]).to_csv(output_path, index=False)

    print("Manual review summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
