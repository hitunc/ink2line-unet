# ink2line-unet

A U-Net based image-to-image translation model that converts ink photographs into clean line drawings. Built with PyTorch, using only U-Net with BCE Loss (no GAN).

## Architecture

- **Model:** U-Net encoder-decoder with skip connections (8 down + 8 up blocks)
- **Input:** RGB ink photograph (256x256)
- **Output:** Grayscale line drawing (256x256)
- **Loss:** Binary Cross-Entropy (BCE)
- **Activation:** Sigmoid (output range [0, 1])

## Project Structure

re

```
ink2line-unet/
├── app.py              # CLI entry point
├── train.py            # Training script
├── inference.py        # Prediction script
├── dataset.py          # Paired dataset loader
├── prepare_data.py     # Data validation & splitting
├── augment_data.py     # 30x data augmentation
├── requirements.txt
├── models/
│   ├── __init__.py
│   └── unet.py         # U-Net model
├── data/
│   ├── input/          # Raw input images (before split)
│   └── target/         # Raw target images (before split)
├── datasets/
│   ├── train/
│   │   ├── input/
│   │   └── target/
│   ├── val/
│   │   ├── input/
│   │   └── target/
│   └── test/
│       ├── input/
│       └── target/
├── checkpoints/        # Saved model weights
└── results/            # Training visualizations
```

## Installation

### Prerequisites

- [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)

### Setup

```bash
# Create conda environment
conda create -n ink2line python=3.10 -y
conda activate ink2line

# Install PyTorch (CUDA)
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Install PyTorch (macOS with MPS)
conda install pytorch torchvision -c pytorch -y

# Install remaining dependencies
pip install albumentations opencv-python tqdm Pillow
```

## Usage

### 1. Prepare Data

Place your paired images in the `data/` folder:

- `data/input/` — original ink photographs
- `data/target/` — corresponding line drawings

File names must match (e.g., `001.png` in both folders).

### 2. Check Dataset

```bash
python prepare_data.py --check
```

### 3. Augment Data (Optional)

Expands the training set by 30x using geometric and color transformations:

```bash
python augment_data.py
```

### 4. Train

```bash
python train.py --epochs 50 --batch_size 4 --lr 0.0002
```

Training automatically splits `data/` into `datasets/train`, `datasets/val`, and `datasets/test` (80/10/10).

**Key arguments:**

| Argument       | Default    | Description               |
| -------------- | ---------- | ------------------------- |
| `--epochs`     | 15         | Number of training epochs |
| `--batch_size` | 4          | Batch size                |
| `--lr`         | 0.0002     | Learning rate             |
| `--img_size`   | 256        | Image resolution          |
| `--raw_dir`    | `data`     | Raw data folder           |
| `--data_dir`   | `datasets` | Split dataset folder      |

### 5. Inference

```bash
# Single image
python inference.py --input photo.jpg --output result.jpg

# Folder of images
python inference.py --input test_folder/ --output results/

# Evaluate on test set
python inference.py --test
```

### CLI Shortcut

You can also use `app.py` as a unified entry point:

```bash
python app.py check       # Check dataset status
python app.py train       # Start training
python app.py predict     # Run inference
python app.py multiply    # Augment data 30x
```

## Training Details

- **Optimizer:** Adam (betas: 0.5, 0.999)
- **Scheduler:** StepLR (step=50, gamma=0.5)
- **Device:** Auto-detects CUDA, MPS (Apple Silicon), or CPU
- **Checkpoints:** Best model saved based on validation loss
- **Visualization:** Side-by-side comparisons (input | prediction | target) saved every epoch
