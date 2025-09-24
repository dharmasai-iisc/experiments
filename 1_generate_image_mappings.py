import os
import json
import cv2
import numpy as np

def generate_image_mappings(folder_a, folder_b, output_json_path, threshold=0):
    """
    Compares images in two folders and creates a mapping between visually identical images.

    Args:
        folder_a (str): Path to folder with unique images (e.g., 'images_colmap')
        folder_b (str): Path to folder with possibly repeated images (e.g., 'images_dg_marbles')
        output_json_path (str): Path to output JSON file
        threshold (int): Max allowable difference sum to consider images as identical
    """
    # Read images from both folders into dicts
    def load_images(folder):
        image_dict = {}
        for filename in os.listdir(folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(folder, filename)
                img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # Use grayscale for faster comparison
                if img is not None:
                    image_dict[filename] = img
        return image_dict

    images_a = load_images(folder_a)
    images_b = load_images(folder_b)

    print(images_a.keys())
    print(images_b.keys())

    mapping = {}

    for b_name, b_img in sorted(images_b.items()):
        image_scores = dict({})
        for a_name, a_img in images_a.items():
            if a_img.shape != b_img.shape:
                continue
            diff = np.sum(np.abs(a_img.astype(np.int16) - b_img.astype(np.int16)))
            image_scores[a_name] = diff

        # print(f"Image {b_name} scores: {image_scores}")
        best_match = min(image_scores, key=image_scores.get)
        mapping[b_name] = best_match
        print(f"Best match for {b_name} is {best_match} with score {image_scores[best_match]}")
    # Write the result to JSON
    with open(output_json_path, 'w') as f:
        json.dump(mapping, f, indent=4)

    print(f"Mapping written to {output_json_path}. {len(mapping)} matches found out of {len(images_b)}.")

generate_image_mappings("vggt_camp2/images_712_1880", "vggt_camp2_final/rgb/1x", "vggt_camp2_camera_names.json")