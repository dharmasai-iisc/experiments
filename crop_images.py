
import os
import cv2

def center_crop(img, target_height, target_width):
    h, w, _ = img.shape
    if target_height > h or target_width > w:
        raise ValueError("Target size must be less than or equal to image size")

    # Calculate cropping margins
    crop_y = h - target_height
    crop_x = w - target_width

    bottom = crop_y // 2
    top = crop_y - bottom  # more are cropped from top if odd


    left = crop_x // 2
    right = crop_x - left  # more are cropped from right if odd

    # # As per your requirement: remove more from RHS and upper side
    # if crop_y % 2 != 0:
    #     top += 1
    # if crop_x % 2 != 0:
    #     left += 1

    cropped = img[top:h-bottom, left:w-right]
    return cropped

def crop_images_in_folder(input_folder, output_folder, target_height, target_width):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.jpg'):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            img = cv2.imread(input_path)
            if img is None:
                print(f"Failed to read: {input_path}")
                continue

            try:
                cropped_img = center_crop(img, target_height, target_width)
                cv2.imwrite(output_path, cropped_img)
                print(f"Cropped and saved: {output_path}")
            except ValueError as e:
                print(f"Skipping {filename}: {e}")

# Example usage
input_dir = "camp_blurred1_1/motion_masks_modified"
output_dir = "vggt_camp_712_1880/motion_masks"
target_h = 712
target_w = 1880

crop_images_in_folder(input_dir, output_dir, target_h, target_w)



