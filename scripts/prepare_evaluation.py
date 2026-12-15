
import json
from collections import Counter

from config import (
    PROJECT_ROOT,
    DATASET_ROOT,
    IMAGES_DIR,
    LABELS_DIR,
    SPLIT_PATH,
)

def check_image_mask_pairs():
    """Check that every ultrasound image has a matching mask."""

    images = sorted(IMAGES_DIR.glob("*_0000.png"))
    masks = sorted(LABELS_DIR.glob("*.png"))

    # nnU-Net images have the suffix _0000.
    # Mask filenames use only the case ID.
    image_ids = {
        path.stem.removesuffix("_0000")
        for path in images
    }

    mask_ids = {
        path.stem
        for path in masks
    }

    missing_masks = image_ids - mask_ids
    missing_images = mask_ids - image_ids

    print(f"\nUltrasound images: {len(images)}")
    print(f"BiomedParse masks: {len(masks)}")

    if missing_masks:
        print("Images without masks:", sorted(missing_masks))

    if missing_images:
        print("Masks without images:", sorted(missing_images))

    if missing_masks or missing_images:
        raise ValueError(
            "Image and mask files do not match."
        )

    print("All image-mask pairs match.")


def check_dataset_split():
    """Check the original nnU-Net fold 0 split."""

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    # nnU-Net stores folds as a list of dictionaries.
    fold0 = splits[0]

    train_ids = set(fold0["train"])
    val_ids = set(fold0["val"])

    print("\nFold 0:")
    print(f"Training images: {len(train_ids)}")
    print(f"Validation images: {len(val_ids)}")

    # Check that there are no shared case IDs.
    overlap = train_ids & val_ids

    if overlap:
        raise ValueError(
            f"Train/validation overlap: {sorted(overlap)}"
        )

    # Check that all cases are present.
    image_ids = {
        path.stem.removesuffix("_0000")
        for path in IMAGES_DIR.glob("*_0000.png")
    }

    missing = image_ids - (train_ids | val_ids)
    unknown = (train_ids | val_ids) - image_ids

    if missing or unknown:
        raise ValueError(
            f"Missing cases: {sorted(missing)}\n"
            f"Unknown cases: {sorted(unknown)}"
        )

    if len(train_ids) != 240 or len(val_ids) != 61:
        raise ValueError("Unexpected fold 0 split sizes.")

    print("No train/validation overlap.")
    print("All 301 images are included.")
    print("Fold 0 is valid.")


def check_category_distribution():
    """Show the category distribution in fold 0."""

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        fold0 = json.load(f)[0]

    for split_name, key in [
        ("Training", "train"),
        ("Validation", "val"),
    ]:
        counts = Counter(
            case_id.rsplit("_", 1)[0]
            for case_id in fold0[key]
        )

        print(f"\n{split_name} categories:")

        for category in ["dominant", "normal", "pco"]:
            print(f"  {category}: {counts[category]}")

        print(f"  Total: {sum(counts.values())}")


def main():
    print("Repository:", PROJECT_ROOT)
    print("Dataset:", DATASET_ROOT)

    required_paths = {
        "Images": IMAGES_DIR,
        "Pseudo-labels": LABELS_DIR,
        "Train/validation split": SPLIT_PATH,
    }

    for name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name} not found: {path}"
            )
        print(f"OK: {name}")

    check_image_mask_pairs()
    check_dataset_split()
    check_category_distribution()
    print("\nDataset files are available.")


if __name__ == "__main__":
    main()
