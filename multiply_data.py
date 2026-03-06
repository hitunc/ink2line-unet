"""
Copies data 30 times (no augmentation, exact copy).
Multiplies files in datasets/train/input and target by 30x.

Usage:
    python multiply_data.py
"""

import shutil
from pathlib import Path

DATA_DIR = Path("datasets/train")
COPIES = 30


def multiply():
    for subdir in ["input", "target"]:
        folder = DATA_DIR / subdir
        if not folder.exists():
            print(f"[ERROR] Folder not found: {folder}")
            return

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        originals = [f for f in folder.iterdir() if f.suffix.lower() in extensions]

        if not originals:
            print(f"[ERROR] No images in {folder}!")
            return

        print(f"{subdir}: {len(originals)} original files x {COPIES} copies = {len(originals) * COPIES} total")

        for img_path in originals:
            for i in range(1, COPIES + 1):
                new_name = f"{img_path.stem}_copy{i:02d}{img_path.suffix}"
                shutil.copy2(img_path, folder / new_name)

    print(f"\nDone! Each file copied {COPIES} times.")


if __name__ == "__main__":
    multiply()
