
"""Evaluate confidence labels from the second Gemini experiment.

Confidence is a model-reported category, not a calibrated
probability of correct follicle detection.
"""

import json
from collections import Counter

import pandas as pd

from config import PROJECT_ROOT
from evaluation_data import get_validation_cases
from output_visualization import (
    GEMINI_JSON_PATH,
    case_id_to_gemini_image_name,
)


def main():
    validation_cases = get_validation_cases()

    with open(GEMINI_JSON_PATH, "r", encoding="utf-8") as file:
        annotations = json.load(file)

    confidence_counts = Counter()
    region_records = []

    for case in validation_cases:
        case_id = case["case_id"]
        image_name = case_id_to_gemini_image_name(case_id)

        regions = annotations[image_name]["follicles"]

        for region_id, region in enumerate(regions, start=1):
            confidence = region.get("confidence", "missing")
            confidence_counts[confidence] += 1

            region_records.append({
                "case_id": case_id,
                "category": case["category"],
                "region_id": region_id,
                "confidence": confidence,
            })

    total_regions = sum(confidence_counts.values())

    summary_df = pd.DataFrame([
        {
            "confidence": level,
            "count": confidence_counts[level],
            "percentage": (
                100 * confidence_counts[level] / total_regions
                if total_regions > 0 else 0.0
            ),
        }
        for level in ("high", "medium", "low", "missing")
    ])

    regions_df = pd.DataFrame(region_records)

    output_dir = PROJECT_ROOT / "outputs" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "gemini_confidence_summary.csv"
    regions_path = output_dir / "gemini_confidence_regions.csv"

    summary_df.to_csv(summary_path, index=False)
    regions_df.to_csv(regions_path, index=False)

    print("Validation images:", len(validation_cases))
    print("Total Gemini boxes:", total_regions)
    print(summary_df.to_string(index=False))
    print("Summary saved:", summary_path)
    print("Regions saved:", regions_path)


if __name__ == "__main__":
    main()
