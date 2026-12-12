"""
python external\CR_Semi\test_dataloader_2d.py
"""

from torch.utils.data import DataLoader, random_split
from dataop.dataset_2d import FollicleDataset2D
from pathlib import Path
import torch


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


train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator,
)


train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False
)


print("Train cases:", len(train_dataset))
print("Validation cases:", len(val_dataset))


images, masks, case_ids = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch mask shape:", masks.shape)
print("Case IDs:", case_ids)
print("Mask values:", masks.unique())