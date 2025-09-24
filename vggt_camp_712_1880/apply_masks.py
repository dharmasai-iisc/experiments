import os
import cv2
import numpy as np

def apply_masks(image_folder, mask_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    image_files = sorted([f for f in os.listdir(image_folder) if f.endswith(".jpg")])
    
    for file in image_files:
        image_path = os.path.join(image_folder, file)
        mask_path = os.path.join(mask_folder, file)
        output_path = os.path.join(output_folder, file)
        
        if not os.path.exists(mask_path):
            print(f"Mask not found for {file}, skipping...")
            continue
        
        # Load image and mask
        # image = cv2.imread(image_path)[:, :, ::-1] / 255.0  # Normalize to [0, 1]
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)[:, :, ::-1] / 255.0  # to RGB [0,1]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) # Load mask as grayscale [0, 255] # 255 = keep, 0 = discard
        
        # if image is None or mask is None:
        #     print(f"Error loading {file}, skipping...")
        #     continue
        
        # # Ensure mask is binary (thresholding)
        # _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # # Apply mask
        # masked_image = cv2.bitwise_and(image, image, mask=mask)

        # binarize and feather
        mask_bin = (mask > 127).astype(np.float32)
        kernel = np.ones((5,5), np.uint8)
        mask_dil = cv2.dilate((mask_bin*255).astype(np.uint8), kernel, 1)/255.0
        mask_feather = cv2.GaussianBlur(mask_dil, (0,0), 1.0)

        # paint ignored pixels to 1.0 (white) and blend edge softly
        fill = np.ones_like(image) * np.array([1.0, 0.0, 1.0])  # white; switch to zeros for black
        img_masked = image*mask_feather[...,None] + fill*(1.0-mask_feather[...,None])
        
        # Save result
        cv2.imwrite(output_path, (img_masked[:, :, ::-1]*255).astype(np.uint8))  # Convert back to [0, 255]
        print(f"Processed {file}")

# Define paths
image_folder = "images_unmasked"
mask_folder = "motion_masks"
output_folder = "images"

# Apply masks
apply_masks(image_folder, mask_folder, output_folder)