"""
U-Net Dataset Loader
Loads paired dataset:
  - datasets/train/input/   -> Original ink photos (RGB)
  - datasets/train/target/  -> Black-and-white line drawing versions (Grayscale)
File names must match: input/001.jpg <-> target/001.jpg
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2


class InkDataset(Dataset):
    """Ink -> Black-and-White Line paired dataset"""

    def __init__(self, root_dir, split="train", img_size=256, augment=True):
        """
        Args:
            root_dir: Path to the datasets folder
            split: "train", "val" or "test"
            img_size: Image size (resized as square)
            augment: Whether to apply data augmentation (only for train)
        """
        self.input_dir = Path(root_dir) / split / "input"
        self.target_dir = Path(root_dir) / split / "target"
        self.img_size = img_size
        self.augment = augment and split == "train"

        # Find common files (matching in input and target)
        input_files = {f.stem: f for f in self.input_dir.iterdir()
                       if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")}
        target_files = {f.stem: f for f in self.target_dir.iterdir()
                        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")}

        common_stems = sorted(set(input_files.keys()) & set(target_files.keys()))

        if len(common_stems) == 0:
            print(f"[WARNING] No matching files found in '{split}' split!")
            print(f"  Input folder:  {self.input_dir}")
            print(f"  Target folder: {self.target_dir}")

        self.pairs = [(input_files[s], target_files[s]) for s in common_stems]

        # Spatial augmentation (applied jointly to input and target)
        if self.augment:
            self.spatial_transform = A.Compose([
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.3),
            ], additional_targets={"target": "image"})
        else:
            self.spatial_transform = A.Compose([
                A.Resize(img_size, img_size),
            ], additional_targets={"target": "image"})

        # Input normalize (RGB, 3 channels)
        self.input_normalize = A.Compose([
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.3 if self.augment else 0.0),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2(),
        ])

        # Target: only [0, 255] -> [0, 1] conversion (matches Sigmoid output)
        self.target_normalize = A.Compose([
            ToTensorV2(),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        input_path, target_path = self.pairs[idx]

        input_img = np.array(Image.open(input_path).convert("RGB"))
        target_img = np.array(Image.open(target_path).convert("L"))  # Grayscale

        # Spatial transform (same transform applied to both)
        spatial = self.spatial_transform(image=input_img, target=target_img)
        input_img = spatial["image"]
        target_img = spatial["target"]

        # Normalize separately
        input_tensor = self.input_normalize(image=input_img)["image"]    # [3, H, W]
        target_tensor = self.target_normalize(image=target_img)["image"].float() / 255.0  # [1, H, W], [0, 1]

        return {
            "input": input_tensor,    # [3, H, W] tensor, [-1, 1]
            "target": target_tensor,   # [1, H, W] tensor, [0, 1]
            "name": input_path.stem,
        }
