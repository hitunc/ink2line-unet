"""
U-Net Inference (Prediction) Script
Draws clean lines on new ink photos using the trained model.

Usage:
    # Single image
    python inference.py --input photo.jpg --output result.jpg

    # Folder
    python inference.py --input test_folder/ --output results/

    # Test set
    python inference.py --test
"""

import argparse
import os
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models import UNet


def load_model(checkpoint_path, device):
    """Load trained U-Net model"""
    model = UNet(in_channels=3, out_channels=1).to(device)

    if checkpoint_path.endswith(".pth"):
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Full checkpoint or just model state?
        if "model" in state:
            model.load_state_dict(state["model"])
        else:
            model.load_state_dict(state)
    else:
        raise ValueError(f"Unsupported file format: {checkpoint_path}")

    model.eval()
    print(f"Model loaded: {checkpoint_path}")
    return model


def preprocess(image_path, img_size=256):
    """Convert image to model input (same pipeline as dataset.py)"""
    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)
    img_np = np.array(img)
    tensor = transform(image=img_np)["image"].unsqueeze(0)  # [1, 3, H, W]
    return tensor, original_size


def postprocess(tensor, original_size=None):
    """Convert model output to PIL Image (1-channel grayscale output, Sigmoid [0,1])"""
    img = tensor.squeeze(0).cpu().clamp(0, 1)
    img = transforms.ToPILImage()(img)  # 1 channel -> "L" mode
    if original_size:
        img = img.resize(original_size, Image.LANCZOS)
    return img


def predict_single(model, image_path, output_path, device, img_size=256):
    """Run prediction for a single image"""
    input_tensor, original_size = preprocess(image_path, img_size)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        output_tensor = model(input_tensor)

    result = postprocess(output_tensor, original_size)
    result.save(output_path)
    print(f"  {image_path} -> {output_path}")
    return result


def predict_folder(model, input_dir, output_dir, device, img_size=256):
    """Run prediction for all images in a folder"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in extensions)

    if not images:
        print(f"[ERROR] No images found in folder: {input_dir}")
        return

    print(f"{len(images)} images to process...")
    for img_path in images:
        out_path = output_dir / f"{img_path.stem}_predicted{img_path.suffix}"
        predict_single(model, str(img_path), str(out_path), device, img_size)

    print(f"\nDone! Results: {output_dir}")


def predict_test_set(model, data_dir, results_dir, device, img_size=256):
    """Predict test set images and create comparisons"""
    from dataset import InkDataset
    from torch.utils.data import DataLoader

    test_dataset = InkDataset(data_dir, split="test", img_size=img_size, augment=False)

    if len(test_dataset) == 0:
        print("[ERROR] No test data found!")
        return

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(test_dataset)} test images...")

    for batch in test_loader:
        inp = batch["input"].to(device)
        tgt = batch["target"].to(device)
        name = batch["name"][0]

        with torch.no_grad():
            gen = model(inp)

        # Side by side comparison: input | generated | target
        denorm = lambda t: (t + 1) / 2  # input [-1,1] -> [0,1]
        gray_to_rgb = lambda t: t.repeat(1, 3, 1, 1) if t.shape[1] == 1 else t
        # gen and tgt are already [0,1] (Sigmoid output)
        comparison = torch.cat([denorm(inp), gray_to_rgb(gen), gray_to_rgb(tgt)], dim=3)
        save_image(comparison, str(results_dir / f"test_{name}.png"))

        # Generated result only
        result = postprocess(gen)
        result.save(str(results_dir / f"pred_{name}.png"))

    print(f"Done! Results: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="U-Net Inference - Ink -> Clean Line")
    parser.add_argument("--model", type=str, default="checkpoints/model_final.pth", help="Model file path")
    parser.add_argument("--input", type=str, help="Input image or folder path")
    parser.add_argument("--output", type=str, default="results/inference", help="Output path")
    parser.add_argument("--test", action="store_true", help="Use test set")
    parser.add_argument("--data_dir", type=str, default="datasets", help="Dataset folder (with --test)")
    parser.add_argument("--img_size", type=int, default=256, help="Image size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(args.model, device)

    if args.test:
        predict_test_set(model, args.data_dir, args.output, device, args.img_size)
    elif args.input:
        input_path = Path(args.input)
        if input_path.is_dir():
            predict_folder(model, args.input, args.output, device, args.img_size)
        elif input_path.is_file():
            os.makedirs(Path(args.output).parent, exist_ok=True)
            predict_single(model, args.input, args.output, device, args.img_size)
        else:
            print(f"[ERROR] File/folder not found: {args.input}")
    else:
        print("Usage: specify --input <file/folder> or --test")
        parser.print_help()
