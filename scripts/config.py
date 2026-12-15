
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = Path(
    os.environ.get(
        "FOLLICLE_DATASET_ROOT",
        str(PROJECT_ROOT / "nnunet_data" / "Dataset001_Follicles")
    )
).expanduser().resolve()

IMAGES_DIR = DATASET_ROOT / "imagesTr"
LABELS_DIR = DATASET_ROOT / "labelsTr"
SPLIT_PATH = DATASET_ROOT / "splits_final.json"
