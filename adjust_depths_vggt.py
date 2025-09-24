import os
import numpy as np

def reduce_depths(input_folder, output_folder):
    depths_names = os.listdir(input_folder)

    scale_x = 1880.0/518.0
    scale_y = 712.0/196.0

    scale = (scale_x+scale_y)/2

    for depth_file in depths_names:
        if depth_file.lower().endswith('.npy'):
            dpt_path = os.path.join(input_folder, depth_file)
            dpt = np.load(dpt_path)
            dpt = dpt.astype(np.float32) / scale #

            output_path = os.path.join(output_folder, depth_file)
            os.makedirs(output_folder, exist_ok=True)
            np.save(output_path, dpt)
            print(f"Processed {depth_file} and saved to {output_path}")


input_folder = 'vggt_camp2_final/depth_vggt_upscaled_original/1x'
output_folder = 'vggt_camp2_final/depth/1x'

reduce_depths(input_folder, output_folder)