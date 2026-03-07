"""
U-Net Training Script
Training model for ink photo to clean line drawing conversion.
Without GAN, only U-Net + Combined Loss (BCE + Dice + clDice).

Usage:
    python train.py --epochs 200 --batch_size 4 --lr 0.0002
"""

import argparse
import os
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from models import build_unet
from models.losses import CombinedLoss
from dataset import InkDataset

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def split_data(raw_dir="data", out_dir="datasets", train_ratio=0.8, val_ratio=0.1, seed=42):
    """Automatically splits data/input + data/target into datasets/train/val/test."""
    raw_input = Path(raw_dir) / "input"
    raw_target = Path(raw_dir) / "target"

    if not raw_input.exists() or not raw_target.exists():
        print(f"[WARNING] {raw_dir}/input or {raw_dir}/target not found, skipping split.")
        return

    # Find matching files
    input_files = {f.stem: f for f in raw_input.iterdir() if f.suffix.lower() in EXTENSIONS}
    target_files = {f.stem: f for f in raw_target.iterdir() if f.suffix.lower() in EXTENSIONS}
    common = sorted(set(input_files.keys()) & set(target_files.keys()))

    if len(common) == 0:
        print("[WARNING] No matching files found!")
        return

    # Shuffle and split
    random.seed(seed)
    random.shuffle(common)

    n = len(common)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": common[:n_train],
        "val": common[n_train:n_train + n_val],
        "test": common[n_train + n_val:],
    }

    # Clean old datasets/ folder and recreate
    out = Path(out_dir)
    for split_name, stems in splits.items():
        for sub in ("input", "target"):
            dst = out / split_name / sub
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)

        for stem in stems:
            shutil.copy2(input_files[stem], out / split_name / "input" / input_files[stem].name)
            shutil.copy2(target_files[stem], out / split_name / "target" / target_files[stem].name)

    print(f"Data split: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")


def denormalize(tensor):
    """Convert [-1, 1] range to [0, 1] range (for visualization)"""
    return (tensor + 1) / 2


def gray_to_rgb(tensor):
    """Expand 1-channel tensor to 3 channels (for visualization)"""
    if tensor.shape[1] == 1:
        return tensor.repeat(1, 3, 1, 1)
    return tensor


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available(
    ) else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Automatic data split (data/ -> datasets/train/val/test/)
    split_data(raw_dir=args.raw_dir, out_dir=args.data_dir, seed=args.seed)

    # Datasets
    train_dataset = InkDataset(
        args.data_dir, split="train", img_size=args.img_size, augment=True)
    val_dataset = InkDataset(args.data_dir, split="val",
                             img_size=args.img_size, augment=False)

    print(f"Training data: {len(train_dataset)} pairs")
    print(f"Validation data: {len(val_dataset)} pairs")

    if len(train_dataset) == 0:
        print("\n[ERROR] No training data found!")
        print("Please place paired images in the following folders:")
        print(f"  Input:  {args.data_dir}/train/input/")
        print(f"  Target: {args.data_dir}/train/target/")
        print("File names must match: e.g. 001.jpg <-> 001.jpg")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False,
                            num_workers=2) if len(val_dataset) > 0 else None

    # Model (U-Net only, no Discriminator)
    model = build_unet().to(device)

    # Loss function (BCE + Dice + clDice)
    criterion = CombinedLoss(w_bce=1.0, w_dice=1.0, w_cldice=0.5)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=50, gamma=0.5)

    # Checkpoint folder
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        loss_sum = 0

        for batch in pbar:
            real_input = batch["input"].to(device)
            real_target = batch["target"].to(device)

            # Forward pass
            output = model(real_input)
            loss = criterion(output, real_target)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = loss_sum / len(train_loader)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch} -> Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")

        scheduler.step()

        # Validation
        if val_loader:
            model.eval()
            val_loss_sum = 0
            with torch.no_grad():
                for batch in val_loader:
                    inp = batch["input"].to(device)
                    tgt = batch["target"].to(device)
                    out = model(inp)
                    val_loss_sum += criterion(out, tgt).item()
            avg_val_loss = val_loss_sum / len(val_loader)
            print(f"  Val Loss: {avg_val_loss:.4f}")

            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(),
                           f"{args.checkpoint_dir}/best_model.pth")
                print(
                    f"  -> Best model saved (val_loss: {best_val_loss:.4f})")

        # Save sample images every N epochs
        if epoch % args.save_interval == 0:
            model.eval()
            with torch.no_grad():
                # Sample from training set
                sample = next(iter(train_loader))
                inp = sample["input"][:4].to(device)
                tgt = sample["target"][:4].to(device)
                gen = model(inp)

                # Yan yana: input | generated | target
                # input [-1,1] -> needs denormalize, gen/tgt already [0,1]
                comparison = torch.cat([
                    denormalize(inp),
                    gray_to_rgb(gen),
                    gray_to_rgb(tgt),
                ], dim=3)  # Concatenate along width

                save_image(
                    comparison, f"{args.results_dir}/epoch_{epoch:04d}.png", nrow=1)

            # Validation samples
            if val_loader:
                sample = next(iter(val_loader))
                inp = sample["input"][:4].to(device)
                tgt = sample["target"][:4].to(device)
                gen = model(inp)
                comparison = torch.cat([
                    denormalize(inp),
                    gray_to_rgb(gen),
                    gray_to_rgb(tgt),
                ], dim=3)
                save_image(
                    comparison, f"{args.results_dir}/val_epoch_{epoch:04d}.png", nrow=1)

        # Save checkpoint
        if epoch % args.save_interval == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
            }, f"{args.checkpoint_dir}/checkpoint_epoch_{epoch:04d}.pth")
            print(
                f"  -> Checkpoint saved: checkpoint_epoch_{epoch:04d}.pth")

    # Save final model
    torch.save(model.state_dict(), f"{args.checkpoint_dir}/model_final.pth")
    print(
        f"\nTraining complete! Final model: {args.checkpoint_dir}/model_final.pth")
    if best_val_loss < float("inf"):
        print(
            f"En iyi val loss: {best_val_loss:.4f} -> {args.checkpoint_dir}/best_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="U-Net Training - Ink -> Clean Line")
    parser.add_argument("--raw_dir", type=str,
                        default="data", help="Raw data folder (contains input/ and target/)")
    parser.add_argument("--data_dir", type=str,
                        default="datasets", help="Split dataset folder")
    parser.add_argument("--checkpoint_dir", type=str,
                        default="checkpoints", help="Checkpoint save folder")
    parser.add_argument("--results_dir", type=str,
                        default="results", help="Result images folder")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--batch_size", type=int,
                        default=4, help="Batch size")
    parser.add_argument("--img_size", type=int,
                        default=256, help="Image size")
    parser.add_argument("--lr", type=float, default=0.0002,
                        help="Learning rate")
    parser.add_argument("--save_interval", type=int,
                        default=1, help="Save every N epochs")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for data splitting")
    args = parser.parse_args()

    train(args)
