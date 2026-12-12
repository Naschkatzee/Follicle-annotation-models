"""
python external\CR_Semi\check_image_sizes.py

Target: 768 × 1024
=> original image
→ resize with preserved aspect ratio
→ pad to fixed size
→ tensor
"""

from pathlib import Path
from PIL import Image
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[2]

images_dir = (
    REPO_ROOT
    / "nnunet_data"
    / "Dataset001_Follicles"
    / "imagesTr"
)

if not images_dir.exists():
    raise FileNotFoundError(
        f"Images directory not found: {images_dir}"
    )

print("Images directory:", images_dir)

sizes = []

for path in sorted(images_dir.glob("*_0000.png")):
    with Image.open(path) as img:
        sizes.append(img.size)  # (W, H)

print("Number of images:", len(sizes))
print("Unique sizes:", len(set(sizes)))

counter = Counter(sizes)

print("\nMost common sizes:")
for size, count in counter.most_common(10):
    print(size, count)

widths = [w for w, h in sizes]
heights = [h for w, h in sizes]

print("\nWidth min/max:", min(widths), max(widths))
print("Height min/max:", min(heights), max(heights))