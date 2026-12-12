"""
python test_dataset_2d.py
python external\CR_Semi\test_dataset_2d.py
"""

from dataop.dataset_2d import FollicleDataset2D
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    REPO_ROOT
    / "nnunet_data"
    / "Dataset001_Follicles"
)

images_dir = DATASET_ROOT / "imagesTr"
labels_dir = DATASET_ROOT / "labelsTr"

if not images_dir.exists():
    raise FileNotFoundError(
        f"Images directory not found: {images_dir}"
    )

if not labels_dir.exists():
    raise FileNotFoundError(
        f"Labels directory not found: {labels_dir}"
    )

print("Images directory:", images_dir)
print("Labels directory:", labels_dir)

dataset = FollicleDataset2D(
    images_dir=images_dir,
    labels_dir=labels_dir
)

print("Number of cases:", len(dataset))

image, mask, case_id = dataset[0]

print("Case:", case_id)
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Image min/max:", image.min().item(), image.max().item())

print("Mask shape:", mask.shape)
print("Mask dtype:", mask.dtype)
print("Mask unique values:", mask.unique())