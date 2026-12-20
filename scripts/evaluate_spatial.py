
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
    match_regions_hungarian,
    calculate_min_centroid_distance,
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


        hungarian_matching = match_regions_hungarian(
            predicted_regions=gemini_regions,
            reference_regions=biomedparse_regions,
            iou_threshold=0.5,
        )

        greedy_pairs = {
            (m["pred_region_id"], m["ref_region_id"])
            for m in matching["matches"]
        }

        hungarian_pairs = {
            (m["pred_region_id"], m["ref_region_id"])
            for m in hungarian_matching["matches"]
        }

        if greedy_pairs != hungarian_pairs:
            print(
                f"Different matched pairs for {case_id}: "
                f"Greedy={sorted(greedy_pairs)}, "
                f"Hungarian={sorted(hungarian_pairs)}"
            )

        min_centroid_distance = calculate_min_centroid_distance(
            predicted_regions=gemini_regions,
            reference_regions=biomedparse_regions,
            image_width=image_width,
            image_height=image_height,
        )


        results.append({
            "case_id": case_id,
            "category": case["category"],
            "gemini_count": len(gemini_regions),
            "biomedparse_count": len(biomedparse_regions),
            "tp": matching["tp"],
            "fp": matching["fp"],
            "fn": matching["fn"],
            "min_centroid_distance": min_centroid_distance,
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


    # Minimum distance between region bounding-box centers.
    # This is a proximity measure, not a localization error
    # against clinician-annotated ground truth.
    distances = results_df["min_centroid_distance"].dropna()

    distance_summary = {
        "cases_with_distance": int(len(distances)),
        "cases_without_distance": int(
            results_df["min_centroid_distance"].isna().sum()
        ),
        "mean_min_centroid_distance": float(distances.mean()),
        "median_min_centroid_distance": float(distances.median()),
        "min_centroid_distance": float(distances.min()),
        "max_centroid_distance": float(distances.max()),
    }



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
        **distance_summary,
    }])

    summary_path = (
        output_dir / "gemini_biomedparse_spatial_summary.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    print("Summary saved:", summary_path)


    print("Saved:", output_path)


if __name__ == "__main__":
    main()
