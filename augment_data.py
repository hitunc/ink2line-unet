"""
Data augmentation script - 30x augmentation for data multiplication.
First cleans old augmented files, then applies 30 different
transformation combinations from originals.
"""

import cv2
import numpy as np
import os
import random

random.seed(42)
np.random.seed(42)

base_dir = os.path.join(os.path.dirname(__file__), 'datasets', 'train')
input_dir = os.path.join(base_dir, 'input')
target_dir = os.path.join(base_dir, 'target')

# Clean old augmented files (keep originals)
for d in [input_dir, target_dir]:
    for f in os.listdir(d):
        if '_aug' in f or '_hflip' in f or '_vflip' in f or '_rot90' in f or '_rot270' in f:
            os.remove(os.path.join(d, f))

print("Old augmented files cleaned.")

# Get original files
input_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith('.png')])
target_files = sorted([f for f in os.listdir(target_dir) if f.lower().endswith('.png')])

assert len(input_files) == len(target_files), f"Input ({len(input_files)}) and target ({len(target_files)}) count mismatch!"
print(f"Original file count: {len(input_files)}")


def random_augment(img_inp, img_tgt, idx):
    """Applies a different random augmentation combination for each idx."""
    h, w = img_inp.shape[:2]

    # Geometric transforms (applied the same to input and target)
    # Random flip
    if random.random() > 0.5:
        img_inp = cv2.flip(img_inp, 1)
        img_tgt = cv2.flip(img_tgt, 1)
    if random.random() > 0.5:
        img_inp = cv2.flip(img_inp, 0)
        img_tgt = cv2.flip(img_tgt, 0)

    # Random rotation (between -30 and +30 degrees)
    angle = random.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img_inp = cv2.warpAffine(img_inp, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    img_tgt = cv2.warpAffine(img_tgt, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Random scaling + crop
    scale = random.uniform(0.8, 1.2)
    new_w, new_h = int(w * scale), int(h * scale)
    img_inp = cv2.resize(img_inp, (new_w, new_h))
    img_tgt = cv2.resize(img_tgt, (new_w, new_h))
    # Center crop
    if new_w > w:
        sx = (new_w - w) // 2
        img_inp = img_inp[:, sx:sx + w]
        img_tgt = img_tgt[:, sx:sx + w]
    if new_h > h:
        sy = (new_h - h) // 2
        img_inp = img_inp[sy:sy + h, :]
        img_tgt = img_tgt[sy:sy + h, :]
    # Pad if smaller
    if img_inp.shape[1] < w or img_inp.shape[0] < h:
        img_inp = cv2.copyMakeBorder(img_inp, 0, max(0, h - img_inp.shape[0]), 0, max(0, w - img_inp.shape[1]), cv2.BORDER_REFLECT)
        img_tgt = cv2.copyMakeBorder(img_tgt, 0, max(0, h - img_tgt.shape[0]), 0, max(0, w - img_tgt.shape[1]), cv2.BORDER_REFLECT)
    img_inp = img_inp[:h, :w]
    img_tgt = img_tgt[:h, :w]

    # Color transforms (only applied to input)
    # Brightness
    brightness = random.randint(-40, 40)
    img_inp = np.clip(img_inp.astype(np.int16) + brightness, 0, 255).astype(np.uint8)

    # Contrast
    contrast = random.uniform(0.7, 1.3)
    img_inp = np.clip((img_inp.astype(np.float32) - 128) * contrast + 128, 0, 255).astype(np.uint8)

    # Gaussian blur (light)
    if random.random() > 0.5:
        ksize = random.choice([3, 5])
        img_inp = cv2.GaussianBlur(img_inp, (ksize, ksize), 0)

    # Gaussian noise
    if random.random() > 0.6:
        noise = np.random.normal(0, random.uniform(5, 15), img_inp.shape).astype(np.int16)
        img_inp = np.clip(img_inp.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img_inp, img_tgt


count = 0
for inp_f, tgt_f in zip(input_files, target_files):
    inp_img = cv2.imread(os.path.join(input_dir, inp_f))
    tgt_img = cv2.imread(os.path.join(target_dir, tgt_f))

    if inp_img is None or tgt_img is None:
        print(f"Skipped: {inp_f}")
        continue

    stem = os.path.splitext(inp_f)[0]

    for i in range(30):
        aug_inp, aug_tgt = random_augment(inp_img.copy(), tgt_img.copy(), i)
        new_name = f"{stem}_aug{i:02d}.png"
        cv2.imwrite(os.path.join(input_dir, new_name), aug_inp)
        cv2.imwrite(os.path.join(target_dir, new_name), aug_tgt)
        count += 1

total_input = len(os.listdir(input_dir))
total_target = len(os.listdir(target_dir))
print(f"\n{count} augmented copies created.")
print(f"Total input:  {total_input} files")
print(f"Total target: {total_target} files")
print(f"Data increase: 16 -> {total_input} ({total_input // 16}x)")
