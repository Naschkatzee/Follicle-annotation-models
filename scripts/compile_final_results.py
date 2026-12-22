
"""Compile final evaluation results for the current experiment.

Automatic metrics and manual visual ratings are kept separate.
Existing evaluation files and manual review workbooks are never modified.

BiomedParse is used as a pseudo-reference, not expert ground truth.
"""

import pandas as pd

from config import PROJECT_ROOT


EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"


def compile_automatic_results():
    """Combine existing automatic metrics without recalculating them."""

    gemini = pd.read_csv(
        EVALUATION_DIR / "gemini_biomedparse_spatial_summary.csv"
    )

    gemini_counts = pd.read_csv(
        EVALUATION_DIR / "gemini_biomedparse_counts.csv"
    )

    segmentation = pd.read_csv(
        EVALUATION_DIR / "segmentation_models_summary.csv"
    )

    # Gemini count MAE is calculated from existing per-case errors.
    gemini_mae = gemini_counts["absolute_count_error"].mean()

    gemini_row = {
        "model": "Gemini",
        "pseudo_reference": "BiomedParse",
        "validation_cases": int(gemini["validation_cases"].iloc[0]),
        "count_mae": gemini_mae,
        "precision": float(gemini["precision"].iloc[0]),
        "recall": float(gemini["recall"].iloc[0]),
        "f1": float(gemini["f1"].iloc[0]),
        "mean_dice": None,
        "mean_iou": None,
    }

    rows = [gemini_row]

    model_names = {
        "nnunet": "nnU-Net",
        "crsemi": "CR-Semi",
    }

    for _, result in segmentation.iterrows():
        rows.append({
            "model": model_names[result["model"]],
            "pseudo_reference": result["pseudo_reference"],
            "validation_cases": int(result["validation_cases"]),
            "count_mae": result["count_mae"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "mean_dice": result["mean_dice"],
            "mean_iou": result["mean_iou"],
        })

    result = pd.DataFrame(rows)

    if len(result) != 3 or result["model"].nunique() != 3:
        raise ValueError("Expected three unique evaluated models.")

    output_path = EVALUATION_DIR / "final_automatic_results.csv"

    result.to_csv(output_path, index=False)

    return result, output_path


def compile_manual_results():
    """Export the final four-model manual review summary."""

    result = pd.read_csv(
        EVALUATION_DIR / "manual_reviews_summary.csv"
    )

    expected_models = {"Gemini", "BiomedParse", "nnU-Net", "CR-Semi"}

    if set(result["model"]) != expected_models:
        raise ValueError("Unexpected models in manual review summary.")

    if not (result["reviewed_images"] == 61).all():
        raise ValueError("Expected 61 reviewed images per model.")

    columns = [
        "model",
        "reviewed_images",
        "good",
        "good_percent",
        "partial",
        "partial_percent",
        "poor",
        "poor_percent",
        "unclear",
        "unclear_percent",
    ]

    result = result[columns]

    output_path = EVALUATION_DIR / "final_manual_results.csv"

    result.to_csv(output_path, index=False)

    return result, output_path


def main():
    automatic, automatic_path = compile_automatic_results()
    manual, manual_path = compile_manual_results()

    print("\nAUTOMATIC EVALUATION")
    print(automatic.round(4).to_string(index=False))

    print("\nMANUAL VISUAL EVALUATION")
    print(manual.round(2).to_string(index=False))

    print("\nSaved:")
    print(automatic_path)
    print(manual_path)


if __name__ == "__main__":
    main()
