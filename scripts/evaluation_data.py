
import json
from config import DATASET_ROOT


def get_validation_cases(fold=0):
    """Return validation images and pseudo-labels for a given fold."""

    split_path = DATASET_ROOT / "splits_final.json"
    images_dir = DATASET_ROOT / "imagesTr"
    labels_dir = DATASET_ROOT / "labelsTr"

    with open(split_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    validation_ids = sorted(splits[fold]["val"])
    cases = []

    for case_id in validation_ids:
        image_path = images_dir / f"{case_id}_0000.png"
        mask_path = labels_dir / f"{case_id}.png"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        cases.append({
            "case_id": case_id,
            "category": case_id.rsplit("_", 1)[0],
            "image_path": image_path,
            "pseudo_label_path": mask_path,
        })

    return cases


if __name__ == "__main__":
    cases = get_validation_cases(fold=0)

    print(f"Validation cases: {len(cases)}")
    print("\nFirst 5 cases:")

    for case in cases[:5]:
        print(case["case_id"], "-", case["category"])

    assert len(cases) == 61
    print("\nValidation cases loaded successfully.")
