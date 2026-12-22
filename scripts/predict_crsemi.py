
"""Generate CR-Semi segmentation masks for validation fold 0."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageOps
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CRSEMI_ROOT = PROJECT_ROOT / "external" / "CR_Semi"

sys.path.insert(0, str(CRSEMI_ROOT))

from trainer.trainer_CRSemi_2D_sameSplit import build_model


CHECKPOINT_PATH = (
    PROJECT_ROOT.parent
    / "results"
    / "crsemi_2d_fold0_rerun"
    / "checkpoint_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "crsemi"
    / "validation_predictions"
)


def load_crsemi_model(checkpoint_path, device):
    """Load the trained CR-Semi model for inference."""

    model = build_model(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint loaded successfully.")
    print("Epoch:", checkpoint["epoch"])
    print("Validation Dice:", checkpoint["val_dice"])

    return model


def predict_crsemi_mask(model, image_path, device):
    """Predict a binary mask and restore original image dimensions."""

    image = Image.open(image_path).convert("L")
    original_width, original_height = image.size

    target_height, target_width = 1024, 768

    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    new_width = int(round(original_width * scale))
    new_height = int(round(original_height * scale))

    resized = image.resize(
        (new_width, new_height),
        resample=Image.BILINEAR
    )

    pad_left = (target_width - new_width) // 2
    pad_top = (target_height - new_height) // 2

    padded = ImageOps.expand(
        resized,
        border=(
            pad_left,
            target_width - new_width - pad_left,
            pad_top,
            target_height - new_height - pad_top
        ),
        fill=0
    )

    image_array = np.asarray(padded, dtype=np.float32) / 255.0

    tensor = (
        torch.from_numpy(image_array)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        backbone_result = model.backbone(tensor)
        coarse = backbone_result["coarse"]

        coarse_up = F.interpolate(
            coarse,
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False
        )

        prediction = torch.argmax(coarse_up, dim=1)[0]

    mask = (prediction.cpu().numpy() * 255).astype(np.uint8)

    # Remove padding.
    mask = mask[
        pad_top:pad_top + new_height,
        pad_left:pad_left + new_width
    ]

    # Restore original image dimensions.
    mask = Image.fromarray(mask).resize(
        (original_width, original_height),
        resample=Image.NEAREST
    )

    return mask


def save_validation_predictions(model, device):
    """Generate and save CR-Semi masks for validation fold 0."""

    dataset_root = (
        PROJECT_ROOT / "nnunet_data" / "Dataset001_Follicles"
    )

    split_path = dataset_root / "splits_final.json"
    images_dir = dataset_root / "imagesTr"

    with open(split_path, "r", encoding="utf-8") as file:
        splits = json.load(file)

    validation_ids = splits[0]["val"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, case_id in enumerate(validation_ids, start=1):
        image_path = images_dir / f"{case_id}_0000.png"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        mask = predict_crsemi_mask(model, image_path, device)

        output_path = OUTPUT_DIR / f"{case_id}.png"
        mask.save(output_path)

        print(
            f"[{index}/{len(validation_ids)}] "
            f"Saved: {output_path.name}"
        )

    print(f"\nFinished. Saved {len(validation_ids)} masks.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = load_crsemi_model(CHECKPOINT_PATH, device)

    save_validation_predictions(model, device)

