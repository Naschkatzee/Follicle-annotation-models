import pandas as pd
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation_data import get_validation_cases
from evaluation_metrics import (
    measure_mask_regions,
    measure_gemini_boxes,
    calculate_count_mae,
)
from output_visualization import (
    GEMINI_JSON_PATH,
    load_gemini_annotations,
    case_id_to_gemini_image_name,
)

from config import PROJECT_ROOT

cases = get_validation_cases()

gemini_counts = []
biomedparse_counts = []

for case in cases:
    with Image.open(case["pseudo_label_path"]) as mask_image:
        mask = np.array(mask_image.convert("L"))

    biomedparse_regions = measure_mask_regions(mask)

    with Image.open(case["image_path"]) as image:
        width, height = image.size

    gemini_name = case_id_to_gemini_image_name(case["case_id"])
    gemini_regions = load_gemini_annotations(
        GEMINI_JSON_PATH, gemini_name
    )
    gemini_measurements = measure_gemini_boxes(
        gemini_regions, width, height
    )

    gemini_counts.append(len(gemini_measurements))
    biomedparse_counts.append(len(biomedparse_regions))

mae = calculate_count_mae(gemini_counts, biomedparse_counts)

print("Validation cases:", len(cases))
print("Total Gemini boxes:", sum(gemini_counts))
print("Total BiomedParse regions:", sum(biomedparse_counts))
print(f"Count MAE: {mae:.4f}")


results_df = pd.DataFrame({
    "case_id": [case["case_id"] for case in cases],
    "gemini_count": gemini_counts,
    "biomedparse_count": biomedparse_counts,
})

results_df["absolute_count_error"] = (
    results_df["gemini_count"] -
    results_df["biomedparse_count"]
).abs()

output_dir = PROJECT_ROOT / "outputs" / "evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "gemini_biomedparse_counts.csv"
results_df.to_csv(output_path, index=False)

print("Saved:", output_path)
