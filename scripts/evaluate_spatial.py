
# Evaluate spatial agreement between Gemini and BiomedParse.
# Evaluation methodology:
# - Gemini bounding boxes are compared with bounding boxes
#   extracted from BiomedParse connected components.
# - Matching is greedy, one-to-one, with an IoU threshold of 0.5.
# - TP, FP, and FN are defined relative to BiomedParse pseudo-labels.
# - BiomedParse is NOT clinician-annotated ground truth.
# - Reported metrics measure cross-model spatial agreement,
#   not clinical detection accuracy.

import numpy as np
import pandas as pd
from PIL import Image

from config import PROJECT_ROOT
from evaluation_data import get_validation_cases
from evaluation_metrics import (
    measure_mask_regions,
    measure_gemini_boxes,
    match_regions_by_iou,
    calculate_detection_metrics,
)
from output_visualization import (
    GEMINI_JSON_PATH,
    load_gemini_annotations,
    case_id_to_gemini_image_name,
)


def main():
    validation_cases = get_validation_cases()
    results = []

    for case in validation_cases:
        case_id = case["case_id"]

        with Image.open(case["image_path"]) as image:
            image_width, image_height = image.size

        with Image.open(case["pseudo_label_path"]) as mask_image:
            mask = np.asarray(mask_image.convert("L"))

        biomedparse_regions = measure_mask_regions(mask)

        gemini_image_name = case_id_to_gemini_image_name(case_id)
        gemini_annotations = load_gemini_annotations(
            GEMINI_JSON_PATH,
            gemini_image_name,
        )
        gemini_regions = measure_gemini_boxes(
            gemini_annotations,
            image_width,
            image_height,
        )

        matching = match_regions_by_iou(
            predicted_regions=gemini_regions,
            reference_regions=biomedparse_regions,
            iou_threshold=0.5,
        )

        results.append({
            "case_id": case_id,
            "category": case["category"],
            "gemini_count": len(gemini_regions),
            "biomedparse_count": len(biomedparse_regions),
            "tp": matching["tp"],
            "fp": matching["fp"],
            "fn": matching["fn"],
        })

    results_df = pd.DataFrame(results)

    output_dir = PROJECT_ROOT / "outputs" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "gemini_biomedparse_spatial.csv"
    results_df.to_csv(output_path, index=False)

    print("Validation cases:", len(results_df))
    print("Total TP:", results_df["tp"].sum())
    print("Total FP:", results_df["fp"].sum())
    print("Total FN:", results_df["fn"].sum())


    metrics = calculate_detection_metrics(
        tp=int(results_df["tp"].sum()),
        fp=int(results_df["fp"].sum()),
        fn=int(results_df["fn"].sum()),
    )

    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-score: {metrics['f1']:.4f}")


    summary_df = pd.DataFrame([{
        "predicted_model": "Gemini",
        "pseudo_reference": "BiomedParse",
        "validation_cases": len(results_df),
        "iou_threshold": 0.5,
        "tp": int(results_df["tp"].sum()),
        "fp": int(results_df["fp"].sum()),
        "fn": int(results_df["fn"].sum()),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }])

    summary_path = (
        output_dir / "gemini_biomedparse_spatial_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("Summary saved:", summary_path)


    print("Saved:", output_path)


if __name__ == "__main__":
    main()
