import cv2
import os
from glob import glob

# Directory containing images
image_dir = "./images_712_1880"
fps = 8

# Get all image paths
all_images = glob(os.path.join(image_dir, "*.jpg"))

# Separate left and right images
left_images = sorted([img for img in all_images if "_left" in img])
right_images = sorted([img for img in all_images if "_right" in img])

print(len(left_images), len(right_images))

# Helper function to write video
def write_video(image_list, output_path, fps):
    if not image_list:
        print(f"No images found for {output_path}")
        return
    
    # Read the first image to get the frame size
    frame = cv2.imread(image_list[0])
    height, width, layers = frame.shape
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img_path in image_list:
        frame = cv2.imread(img_path)
        out.write(frame)
    
    out.release()
    print(f"Saved video: {output_path}")

# Write left and right videos
write_video(left_images, "left_video.mp4", fps)
write_video(right_images, "right_video.mp4", fps)