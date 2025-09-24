import numpy as np
import os

def create_mask_from_segmentation_map(segmentation_map_path, target_class, mask_destination_path):
    """
    Create a binary mask from the segmentation map for the specified target class.
    
    Args:
        segmentation_map (np.ndarray): The segmentation map where each pixel value corresponds to a class label.
        target_class (int): The class label for which to create the mask.
        
    Returns:
        np.ndarray: A binary mask where pixels belonging to the target class are 1, and others are 0.
    """
    segmentation_map = np.load(segmentation_map_path)
    mask = (segmentation_map == target_class).astype(np.uint8)
    os.makedirs(os.path.dirname(mask_destination_path), exist_ok=True)
    np.save(mask_destination_path, mask)

def process_segmentation_maps(segmentation_dir, target_class, mask_output_dir):
    """
    Process all segmentation maps in a directory to create binary masks for the target class.
    
    Args:
        segmentation_dir (str): Directory containing segmentation map .npy files.
        target_class (int): The class label for which to create masks.
        mask_output_dir (str): Directory to save the generated binary masks.
    """
    for filename in os.listdir(segmentation_dir):
        if filename.endswith('.npy'):
            segmentation_map_path = os.path.join(segmentation_dir, filename)
            mask_destination_path = os.path.join(mask_output_dir, filename)
            create_mask_from_segmentation_map(segmentation_map_path, target_class, mask_destination_path) 

segmentation_dir = '/media/dharma/dharma_folder/sai_folder/datasets/dynamic_marbles/experiments/vggt_camp2_final_5/segmentation/1x'


foreground_mask_output_dir = '/media/dharma/dharma_folder/sai_folder/datasets/dynamic_marbles/experiments/vggt_camp2_final_5/foreground_mask/1x'
target_class = 0  # Change this to the desired class label
process_segmentation_maps(segmentation_dir, target_class, foreground_mask_output_dir)

background_mask_output_dir = '/media/dharma/dharma_folder/sai_folder/datasets/dynamic_marbles/experiments/vggt_camp2_final_5/background_mask/1x'
target_class = 1  # Change this to the desired class label
process_segmentation_maps(segmentation_dir, target_class, background_mask_output_dir)
