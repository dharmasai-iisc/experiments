import os
import cv2
import numpy as np

def is_binary_image(img, threshold=30):
    """Check if image is approximately binary (values close to 0 or 255)."""
    unique_vals = np.unique(img)
    return np.all((np.abs(unique_vals - 0) < threshold) | (np.abs(unique_vals - 255) < threshold))

def process_masks(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(".jpg"):
            input_path = os.path.join(input_folder, filename)
            img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

            if img is None:
                print(f"Skipping unreadable file: {filename}")
                continue

            # Convert RGB to grayscale if needed
            # if len(img.shape) == 3:
            #     img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # # Check for near-binary image
            # if not is_binary_image(img):
            #     print(f"Skipping non-binary image: {filename}")
            #     continue

            # Invert the binary mask
            inverted = 255 - img

            # Save to output folder with same filename
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, inverted)
            print(f"Saved inverted: {output_path}")

# Example usage
input_folder = "./motion_masks_modified"
output_folder = "./background_masks_modified"
process_masks(input_folder, output_folder)