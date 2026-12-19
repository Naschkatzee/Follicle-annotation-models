
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import json
from pathlib import Path
from PIL import Image

from config import PROJECT_ROOT

DATASET_DIR = PROJECT_ROOT / "nnunet_data" / "Dataset001_Follicles"

IMAGES_DIR = DATASET_DIR / "imagesTr"
BIOMEDPARSE_DIR = DATASET_DIR / "labelsTr"

GEMINI_JSON_PATH = (
    PROJECT_ROOT / "outputs" / "gemini" / "gemini_annotation_all.json"
)

NNUNET_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "nnunet"
    / "nnunet_results"
    / "Dataset001_Follicles"
    / "nnUNetTrainer__nnUNetPlans__2d"
    / "fold_0"
    / "validation"
)

CRSEMI_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "crsemi"
    / "validation_predictions"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "visualizations"
    / "validation_comparisons"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_gemini_boxes(ax, image, regions):
    """Draw Gemini bounding boxes on an ultrasound image.

    Gemini box_2d format: [ymin, xmin, ymax, xmax].
    Coordinates are normalized to 0-1000.
    """
    width, height = image.size if hasattr(image, "getbands") else (
        image.shape[1], image.shape[0]
    )

    ax.imshow(image)

    for region in regions:
        ymin, xmin, ymax, xmax = region["box_2d"]

        if not (0 <= xmin < xmax <= 1000 and
                0 <= ymin < ymax <= 1000):
            raise ValueError(
                f"Invalid Gemini bounding box: {region['box_2d']}"
            )

        x = xmin / 1000 * width
        y = ymin / 1000 * height
        box_width = (xmax - xmin) / 1000 * width
        box_height = (ymax - ymin) / 1000 * height

        ax.add_patch(
            Rectangle(
                (x, y),
                box_width,
                box_height,
                linewidth=2,
                edgecolor="lime",
                facecolor="none"
            )
        )





def draw_segmentation_mask(ax, image, mask, alpha=0.6):
    """Overlay a blue segmentation mask on an ultrasound image."""

    image_array = np.asarray(image)
    mask_array = np.asarray(mask)

    if mask_array.ndim != 2:
        raise ValueError("Expected a 2D binary mask.")

    if image_array.shape[:2] != mask_array.shape:
        raise ValueError(
            "Image and mask dimensions do not match: "
            f"{image_array.shape[:2]} vs {mask_array.shape}"
        )

    ax.imshow(image_array)

    binary_mask = mask_array > 0

    if binary_mask.any():
        overlay = np.zeros(
            (*binary_mask.shape, 4),
            dtype=np.float32
        )

        # Semi-transparent blue, similar to the reference.
        overlay[binary_mask] = [
            0.22, 0.45, 0.80, alpha
        ]

        ax.imshow(
            overlay,
            interpolation="nearest"
        )

    ax.axis("off")




def load_gemini_annotations(json_path, image_name):
    """Load saved Gemini follicle annotations for one image."""

    with open(json_path, "r", encoding="utf-8") as file:
        annotations = json.load(file)

    if image_name not in annotations:
        raise KeyError(f"No Gemini annotations for {image_name}")

    return annotations[image_name]["follicles"]

def case_id_to_gemini_image_name(case_id):
    """Convert dataset case_id to original Gemini image filename."""
    category, number = case_id.split("_")
    number = int(number)

    if category == "dominant":
        return f"Dominant_Follicle_{number}.jpg"
    if category == "normal":
        return f"Normal_{number}.jpg"
    if category == "pco":
        return f"PCO_{number}.jpg"

    raise ValueError(f"Unknown category in case_id: {case_id}")

def load_binary_mask(mask_path):
    """Load a mask and convert it to binary {0, 1}."""
    mask = np.array(Image.open(mask_path).convert("L"))
    return (mask > 0).astype(np.uint8)



def save_single_model_figure(
    case,
    gemini_json_path,
    nnunet_dir,
    crsemi_dir,
    output_dir,
    model_name
):
    """Save one model visualization for one validation case."""

    case_id = case["case_id"]
    image = Image.open(case["image_path"]).convert("RGB")

    fig, ax = plt.subplots(figsize=(6, 8))

    if model_name == "original":
        ax.imshow(image)
        ax.set_title("Original ultrasound")

    elif model_name == "gemini":
        gemini_image_name = case_id_to_gemini_image_name(case_id)

        regions = load_gemini_annotations(
            gemini_json_path,
            gemini_image_name
        )

        draw_gemini_boxes(ax, image, regions)
        ax.set_title(f"Gemini ({len(regions)} boxes)")

    elif model_name in ("biomedparse", "nnunet", "crsemi"):

        if model_name == "biomedparse":
            mask_path = case["pseudo_label_path"]
            title = "BiomedParse"

        elif model_name == "nnunet":
            mask_path = nnunet_dir / f"{case_id}.png"
            title = "nnU-Net"

        else:
            mask_path = crsemi_dir / f"{case_id}.png"
            title = "CR-Semi"

        if not Path(mask_path).is_file():
            raise FileNotFoundError(mask_path)

        mask = load_binary_mask(mask_path)

        draw_segmentation_mask(ax, image, mask)
        ax.set_title(f"{title} ({int(mask.sum())} px)")

    else:
        raise ValueError(f"Unknown model: {model_name}")

    ax.axis("off")
    fig.suptitle(case_id, fontsize=14)
    fig.tight_layout()

    model_dir = Path(output_dir) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    output_path = model_dir / f"{case_id}_{model_name}.png"

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path



def save_case_comparison_figure(
    case,
    gemini_json_path,
    nnunet_pred_dir,
    crsemi_pred_dir,
    output_dir
):
    """Save one comparison figure for a validation case."""

    case_id = case["case_id"]

    image_path = Path(case["image_path"])
    biomedparse_mask_path = Path(case["pseudo_label_path"])

    nnunet_mask_path = nnunet_pred_dir / f"{case_id}.png"
    crsemi_mask_path = crsemi_pred_dir / f"{case_id}.png"

    if not nnunet_mask_path.exists():
        raise FileNotFoundError(f"nnU-Net prediction not found: {nnunet_mask_path}")
    if not crsemi_mask_path.exists():
        raise FileNotFoundError(f"CR-Semi prediction not found: {crsemi_mask_path}")

    image = Image.open(image_path).convert("RGB")

    biomedparse_mask = load_binary_mask(biomedparse_mask_path)
    nnunet_mask = load_binary_mask(nnunet_mask_path)
    crsemi_mask = load_binary_mask(crsemi_mask_path)

    gemini_image_name = case_id_to_gemini_image_name(case_id)
    gemini_regions = load_gemini_annotations(
        gemini_json_path,
        gemini_image_name
    )

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))

    # 1. Original image
    axes[0].imshow(image)
    axes[0].set_title("Original ultrasound", fontsize=12)
    axes[0].axis("off")

    # 2. Gemini boxes
    draw_gemini_boxes(axes[1], image, gemini_regions)
    axes[1].set_title(
        f"Gemini ({len(gemini_regions)} boxes)",
        fontsize=12
    )
    axes[1].axis("off")

    # 3. BiomedParse
    draw_segmentation_mask(axes[2], image, biomedparse_mask)
    axes[2].set_title(
        f"BiomedParse ({int(biomedparse_mask.sum())} px)",
        fontsize=12
    )
    axes[2].axis("off")

    # 4. nnU-Net
    draw_segmentation_mask(axes[3], image, nnunet_mask)
    axes[3].set_title(
        f"nnU-Net ({int(nnunet_mask.sum())} px)",
        fontsize=12
    )
    axes[3].axis("off")

    # 5. CR-Semi
    draw_segmentation_mask(axes[4], image, crsemi_mask)
    axes[4].set_title(
        f"CR-Semi ({int(crsemi_mask.sum())} px)",
        fontsize=12
    )
    axes[4].axis("off")

    fig.suptitle(case_id, fontsize=14)

    plt.tight_layout()

    output_path = output_dir / f"{case_id}_comparison.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path

def save_all_validation_comparisons(
    validation_cases,
    gemini_json_path,
    nnunet_pred_dir,
    crsemi_pred_dir,
    output_dir
):
    """Save comparison figures for all validation cases."""

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for idx, case in enumerate(validation_cases, start=1):
        output_path = save_case_comparison_figure(
            case=case,
            gemini_json_path=gemini_json_path,
            nnunet_pred_dir=nnunet_pred_dir,
            crsemi_pred_dir=crsemi_pred_dir,
            output_dir=output_dir
        )
        saved_paths.append(output_path)
        print(f"[{idx}/{len(validation_cases)}] Saved: {output_path.name}")

    print("\nDone.")
    print("Saved figures:", len(saved_paths))
    print("Output directory:", output_dir)

    return saved_paths  



def save_all_single_model_figures(
    validation_cases,
    gemini_json_path,
    nnunet_dir,
    crsemi_dir,
    output_dir
):
    """Save separate visualizations for all validation cases."""

    models = ["gemini", "biomedparse", "nnunet", "crsemi"]

    for model_name in models:
        print(f"\nSaving {model_name} visualizations...")

        for index, case in enumerate(validation_cases, start=1):
            output_path = save_single_model_figure(
                case=case,
                gemini_json_path=gemini_json_path,
                nnunet_dir=nnunet_dir,
                crsemi_dir=crsemi_dir,
                output_dir=output_dir,
                model_name=model_name
            )

            print(
                f"[{index}/{len(validation_cases)}] "
                f"{output_path.name}"
            )

    print("\nAll single-model visualizations saved.")



if __name__ == "__main__":
    from evaluation_data import get_validation_cases

    validation_cases = get_validation_cases()

    print("Validation cases:", len(validation_cases))
    print("Gemini JSON:", GEMINI_JSON_PATH)
    print("nnU-Net predictions:", NNUNET_DIR)
    print("CR-Semi predictions:", CRSEMI_DIR)
    print("Output directory:", OUTPUT_DIR)

    if not GEMINI_JSON_PATH.is_file():
        raise FileNotFoundError(GEMINI_JSON_PATH)

    if not NNUNET_DIR.is_dir():
        raise FileNotFoundError(NNUNET_DIR)

    if not CRSEMI_DIR.is_dir():
        raise FileNotFoundError(CRSEMI_DIR)

    save_all_validation_comparisons(
        validation_cases=validation_cases,
        gemini_json_path=GEMINI_JSON_PATH,
        nnunet_pred_dir=NNUNET_DIR,
        crsemi_pred_dir=CRSEMI_DIR,
        output_dir=OUTPUT_DIR,
    )

    save_all_single_model_figures(
        validation_cases=validation_cases,
        gemini_json_path=GEMINI_JSON_PATH,
        nnunet_dir=NNUNET_DIR,
        crsemi_dir=CRSEMI_DIR,
        output_dir=OUTPUT_DIR.parent,
    )
