import cv2
import numpy as np
import os

input_dir = os.path.join(os.path.dirname(__file__), '..', 'analysis-7', 'datasets', 'train', 'target')
output_dir = os.path.join(os.path.dirname(__file__), 'datasets', 'train', 'target')

os.makedirs(output_dir, exist_ok=True)

# RGB(40, 96, 245) blue color range (HSV)
lower_blue = np.array([100, 150, 150])
upper_blue = np.array([125, 255, 255])

for filename in os.listdir(input_dir):
    if not filename.lower().endswith('.png'):
        continue

    img_path = os.path.join(input_dir, filename)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read: {filename}")
        continue

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    out_path = os.path.join(output_dir, filename)
    cv2.imwrite(out_path, mask)
    print(f"Masked: {filename}")

print(f"\nTotal {len(os.listdir(output_dir))} masks created.")
