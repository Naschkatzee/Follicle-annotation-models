
"""Evaluate nnU-Net and CR-Semi against BiomedParse pseudo-labels.

The evaluation uses the existing fold-0 validation split.
BiomedParse masks are pseudo-references, not expert ground truth.

Original images, masks, and model predictions are never modified.
"""

import numpy as np
import pandas as pd
from PIL import Image

from config import PROJECT_ROOT
from evaluation_data import get_validation_cases
from evaluation_metrics import (
    measure_mask_regions,
    calculate_count_mae,
    match_regions_by_iou,
    calculate_detection_metrics,
)
from output_visualization import NNUNET_DIR, CRSEMI_DIR


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"

MODEL_DIRECTORIES = {
    "nnunet": NNUNET_DIR,
    "crsemi": CRSEMI_DIR,
}


def load_mask(mask_path):
    """Read a segmentation mask as a binary NumPy array."""
    with Image.open(mask_path) as image:
        return np.asarray(image.convert("L")) > 0


def calculate_pixel_metrics(predicted_mask, reference_mask):
    """Calculate pixel-wise Dice and IoU for binary masks."""

    intersection = np.logical_and(
        predicted_mask, reference_mask
    ).sum()

    predicted_pixels = predicted_mask.sum()
    reference_pixels = reference_mask.sum()

    union = np.logical_or(
        predicted_mask, reference_mask
    ).sum()

    if predicted_pixels + reference_pixels == 0:
        dice = 1.0
    else:
        dice = (
            2.0 * intersection
            / (predicted_pixels + reference_pixels)
        )

    if union == 0:
        iou = 1.0
    else:
        iou = intersection / union

    return {
        "dice": float(dice),
        "iou": float(iou),
    }


def evaluate_model(model_name, prediction_dir, validation_cases):
    """Calculate region-count and bounding-box detection metrics."""

    rows = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    predicted_counts = []
    reference_counts = []

    for case in validation_cases:
        case_id = case["case_id"]

        prediction_path = prediction_dir / f"{case_id}.png"
        reference_path = case["pseudo_label_path"]

        predicted_mask = load_mask(prediction_path)
        reference_mask = load_mask(reference_path)

        if predicted_mask.shape != reference_mask.shape:
            raise ValueError(
                f"Mask size mismatch for {case_id}: "
                f"{predicted_mask.shape} vs {reference_mask.shape}"
            )

        pixel_metrics = calculate_pixel_metrics(
        predicted_mask,
        reference_mask,
        )
        
        predicted_regions = measure_mask_regions(predicted_mask)
        reference_regions = measure_mask_regions(reference_mask)

        matching = match_regions_by_iou(
            predicted_regions,
            reference_regions,
            iou_threshold=0.5,
        )

        predicted_count = len(predicted_regions)
        reference_count = len(reference_regions)

        predicted_counts.append(predicted_count)
        reference_counts.append(reference_count)

        total_tp += matching["tp"]
        total_fp += matching["fp"]
        total_fn += matching["fn"]

        rows.append({
            "case_id": case_id,
            "category": case["category"],
            "predicted_count": predicted_count,
            "biomedparse_count": reference_count,
            "absolute_count_error": abs(
                predicted_count - reference_count
            ),
            "tp": matching["tp"],
            "fp": matching["fp"],
            "fn": matching["fn"],
            "dice": pixel_metrics["dice"],
            "iou": pixel_metrics["iou"],
        })

    precision, recall, f1 = (None, None, None)
    detection = calculate_detection_metrics(
        total_tp,
        total_fp,
        total_fn,
    )

    # The helper returns precision, recall, and F1 as a dictionary.
    precision = detection["precision"]
    recall = detection["recall"]
    f1 = detection["f1"]

    summary = {
        "model": model_name,
        "pseudo_reference": "BiomedParse",
        "validation_cases": len(validation_cases),
        "iou_threshold": 0.5,
        "predicted_regions": sum(predicted_counts),
        "reference_regions": sum(reference_counts),
        "count_mae": calculate_count_mae(
            predicted_counts,
            reference_counts,
        ),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_dice": float(np.mean([row["dice"] for row in rows])),
        "mean_iou": float(np.mean([row["iou"] for row in rows])),
    }

    return rows, summary


def main():
    validation_cases = get_validation_cases()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []

    for model_name, prediction_dir in MODEL_DIRECTORIES.items():
        rows, summary = evaluate_model(
            model_name,
            prediction_dir,
            validation_cases,
        )

        per_case_path = (
            OUTPUT_DIR / f"{model_name}_biomedparse_metrics.csv"
        )

        pd.DataFrame(rows).to_csv(per_case_path, index=False)

        category_summary = (
            pd.DataFrame(rows)
            .groupby("category", as_index=False)
            .agg(
                validation_cases=("case_id", "count"),
                mean_dice=("dice", "mean"),
                mean_iou=("iou", "mean"),
            )
        )

        category_path = (
            OUTPUT_DIR / f"{model_name}_biomedparse_category_metrics.csv"
        )

        category_summary.to_csv(category_path, index=False)

        summaries.append(summary)

        print(f"\n{model_name}:")
        print(f"  Cases: {summary['validation_cases']}")
        print(f"  Predicted regions: {summary['predicted_regions']}")
        print(f"  Count MAE: {summary['count_mae']:.4f}")
        print(f"  Precision: {summary['precision']:.4f}")
        print(f"  Recall: {summary['recall']:.4f}")
        print(f"  F1: {summary['f1']:.4f}")
        print(f"  Mean Dice: {summary['mean_dice']:.4f}")
        print(f"  Mean IoU: {summary['mean_iou']:.4f}")

    summary_path = (
        OUTPUT_DIR / "segmentation_models_summary.csv"
    )

    pd.DataFrame(summaries).to_csv(summary_path, index=False)

    print("\nSaved:", summary_path)


if __name__ == "__main__":
    main()
