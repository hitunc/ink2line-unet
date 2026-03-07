"""
U-Net - Ink Photo to Clean Line Drawing
======================================

This project is a U-Net model that automatically draws
clean lines on ink photos.
(Without GAN, only U-Net + Combined Loss: BCE + Dice + clDice)

Project Structure:
    analysis-8/
    ├── app.py              <- This file (main entry point)
    ├── train.py            <- Training script
    ├── inference.py        <- Prediction script
    ├── dataset.py          <- Dataset loader
    ├── prepare_data.py     <- Data preparation helper
    ├── multiply_data.py    <- Data multiplication
    ├── requirements.txt    <- Required libraries
    ├── models/
    │   ├── __init__.py
    │   └── unet.py         <- U-Net model (encoder-decoder + skip connections)
    ├── datasets/
    │   ├── train/
    │   │   ├── input/      <- Original ink photos
    │   │   └── target/     <- Clean line versions
    │   ├── val/
    │   │   ├── input/
    │   │   └── target/
    │   └── test/
    │       ├── input/
    │       └── target/
    ├── checkpoints/        <- Training checkpoints
    └── results/            <- Generated result images

Usage Steps:
    1. Install libraries:
       pip install -r requirements.txt

    2. Prepare data:
       python prepare_data.py --check

    3. Start training:
       python train.py --epochs 200

    4. Run prediction:
       python inference.py --input photo.jpg --output result.jpg
"""

import sys
import subprocess


def main():
    print("=" * 60)
    print("  U-Net - Ink -> Clean Line Conversion")
    print("  (Without GAN, only U-Net + Combined Loss: BCE + Dice + clDice)")
    print("=" * 60)

    if len(sys.argv) < 2:
        print_help()
        return

    command = sys.argv[1]

    if command == "check":
        # Check dataset
        subprocess.run([sys.executable, "prepare_data.py", "--check"])

    elif command == "train":
        # Start training
        args = sys.argv[2:]
        subprocess.run([sys.executable, "train.py"] + args)

    elif command == "predict":
        # Run prediction
        args = sys.argv[2:]
        subprocess.run([sys.executable, "inference.py"] + args)

    elif command == "prepare":
        # Prepare data
        args = sys.argv[2:]
        subprocess.run([sys.executable, "prepare_data.py"] + args)

    elif command == "multiply":
        # Multiply data
        subprocess.run([sys.executable, "multiply_data.py"])

    elif command == "install":
        # Install libraries
        subprocess.run([sys.executable, "-m", "pip",
                       "install", "-r", "requirements.txt"])

    else:
        print(f"Unknown command: {command}")
        print_help()


def print_help():
    print("""
Commands:
  python app.py install     Install required libraries
  python app.py check       Check dataset status
  python app.py prepare     Prepare data (--raw_input, --raw_target, --split)
  python app.py multiply    Copy data 30x
  python app.py train       Start training (--epochs, --batch_size, --lr)
  python app.py predict     Run prediction (--input, --output, --test)

Quick Start:
  1. pip install -r requirements.txt
  2. Place photos in datasets/train/input/ and target/ folders
  3. python app.py check
  4. python app.py train --epochs 200
  5. python app.py predict --input test-1.png --output test-1_res.jpg
""")


if __name__ == "__main__":
    main()
