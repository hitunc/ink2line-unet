"""
Data Preparation Helper Script

This script helps you prepare raw photos for training:
1. Resizing and editing photos
2. Checking folder structure
3. Train/Val/Test splitting

Usage:
    # Prepare raw photos (split from a single folder)
    python prepare_data.py --raw_input raw_photos/ --raw_target labeled_photos/ --split

    # Just check
    python prepare_data.py --check
"""

import argparse
import os
import shutil
import random
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def check_dataset(data_dir):
    """Check dataset structure"""
    data_dir = Path(data_dir)
    splits = ["train", "val", "test"]
    total_pairs = 0

    print("=" * 60)
    print("DATASET STATUS")
    print("=" * 60)

    for split in splits:
        input_dir = data_dir / split / "input"
        target_dir = data_dir / split / "target"

        if not input_dir.exists():
            print(f"\n[{split.upper()}] Folder not found: {input_dir}")
            continue

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        input_files = {f.stem for f in input_dir.iterdir() if f.suffix.lower() in extensions}
        target_files = {f.stem for f in target_dir.iterdir() if f.suffix.lower() in extensions} if target_dir.exists() else set()

        matched = input_files & target_files
        unmatched_input = input_files - target_files
        unmatched_target = target_files - input_files

        print(f"\n[{split.upper()}]")
        print(f"  Matched pairs:         {len(matched)}")
        print(f"  Only in input:         {len(unmatched_input)}")
        print(f"  Only in target:        {len(unmatched_target)}")

        if unmatched_input and len(unmatched_input) <= 5:
            print(f"    Unmatched input:   {', '.join(sorted(unmatched_input))}")
        if unmatched_target and len(unmatched_target) <= 5:
            print(f"    Unmatched target:  {', '.join(sorted(unmatched_target))}")

        total_pairs += len(matched)

    print(f"\n{'=' * 60}")
    print(f"TOTAL MATCHED PAIRS: {total_pairs}")

    if total_pairs == 0:
        print("\n[INFO] No data yet. Follow these steps:")
        print("  1. Take ink photos")
        print("  2. Draw clean lines on the photos (Photoshop/GIMP)")
        print("  3. Place originals -> datasets/train/input/ folder")
        print("  4. Place drawn versions -> datasets/train/target/ folder")
        print("  5. Match file names: 001.jpg <-> 001.jpg")

    if total_pairs > 0 and total_pairs < 50:
        print(f"\n[WARNING] {total_pairs} pairs may be insufficient. At least 100-200 pairs recommended.")

    return total_pairs


def resize_images(input_dir, output_dir, size=256):
    """Resize images to a specific size"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in extensions]

    for img_path in tqdm(images, desc="Resizing"):
        img = Image.open(img_path).convert("RGB")
        img = img.resize((size, size), Image.LANCZOS)
        img.save(output_dir / f"{img_path.stem}.png")

    print(f"{len(images)} images saved as {size}x{size} -> {output_dir}")


def split_dataset(raw_input_dir, raw_target_dir, data_dir, train_ratio=0.8, val_ratio=0.1):
    """Split raw data into train/val/test"""
    raw_input = Path(raw_input_dir)
    raw_target = Path(raw_target_dir)
    data_dir = Path(data_dir)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    input_files = {f.stem: f for f in raw_input.iterdir() if f.suffix.lower() in extensions}
    target_files = {f.stem: f for f in raw_target.iterdir() if f.suffix.lower() in extensions}

    common = sorted(set(input_files.keys()) & set(target_files.keys()))

    if not common:
        print("[ERROR] No matching files found!")
        return

    random.shuffle(common)
    n = len(common)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": common[:n_train],
        "val": common[n_train:n_train + n_val],
        "test": common[n_train + n_val:],
    }

    for split_name, stems in splits.items():
        for subdir in ["input", "target"]:
            (data_dir / split_name / subdir).mkdir(parents=True, exist_ok=True)

        for stem in stems:
            shutil.copy2(input_files[stem], data_dir / split_name / "input" / input_files[stem].name)
            shutil.copy2(target_files[stem], data_dir / split_name / "target" / target_files[stem].name)

        print(f"  {split_name}: {len(stems)} pairs")

    print(f"\nTotal: {len(common)} pairs split.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Preparation")
    parser.add_argument("--check", action="store_true", help="Check dataset")
    parser.add_argument("--raw_input", type=str, help="Raw original photos folder")
    parser.add_argument("--raw_target", type=str, help="Raw labeled photos folder")
    parser.add_argument("--data_dir", type=str, default="datasets", help="Target dataset folder")
    parser.add_argument("--split", action="store_true", help="Split into train/val/test")
    parser.add_argument("--resize", type=int, help="Resize (e.g. 256)")
    args = parser.parse_args()

    if args.check or (not args.raw_input and not args.resize):
        check_dataset(args.data_dir)

    elif args.split and args.raw_input and args.raw_target:
        print("Splitting data...")
        split_dataset(args.raw_input, args.raw_target, args.data_dir)
        check_dataset(args.data_dir)

    elif args.resize and args.raw_input:
        resize_images(args.raw_input, args.raw_input + "_resized", args.resize)
