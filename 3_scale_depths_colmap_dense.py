import numpy as np
import matplotlib.pyplot as plt
import json
import os
import cv2


def read_array(path):
    with open(path, "rb") as fid:
        width, height, channels = np.genfromtxt(
            fid, delimiter="&", max_rows=1, usecols=(0, 1, 2), dtype=int
        )
        fid.seek(0)
        num_delimiter = 0
        byte = fid.read(1)
        while True:
            if byte == b"&":
                num_delimiter += 1
                if num_delimiter >= 3:
                    break
            byte = fid.read(1)
        array = np.fromfile(fid, np.float32)
    array = array.reshape((width, height, channels), order="F")
    return np.transpose(array, (1, 0, 2)).squeeze()

def min_max_scale_np(np_array, min, max):
    array_min = np.min(np_array)
    array_max = np.max(np_array)
    np_array_new = (np_array - array_min)/(array_max - array_min)
    np_array_new = np_array_new*(max - min) + min
    return np_array_new

def get_depth_range(depths_dict):
    all_mins = []
    all_maxs = []
    for depth in depths_dict.values():
        all_mins.append(np.min(depth[depth > 0]))
        all_maxs.append(np.max(depth[depth > 0]))

    print("Depths min:", all_mins)
    print("Depths max:", all_maxs)

    min_depth = min(all_mins)
    max_depth = max(all_maxs)
    return min_depth, max_depth


def scale_depths(colmap_depths_folder, dg_depths_folder, op_folder, json_file = None):
    if not os.path.exists(op_folder):
        os.makedirs(op_folder)

    dg_depths = [i.replace("npy","png") for i in sorted(os.listdir(dg_depths_folder))]
    
    camera_names = json.load(open(json_file, "r"))
    # ========== creating colmap_depths dictionary ==========
    colmap_depths_dict = dict({})
    for dg_file in dg_depths:
        colmap_file = camera_names[dg_file]
        colmap_path = os.path.join(colmap_depths_folder, f"{colmap_file}.geometric.bin")
        depth = read_array(colmap_path)

        # print(dg_file, "depth.shape", depth.shape) # (721,1871)

        depth_resized = cv2.resize(depth, (1880, 720), interpolation=cv2.INTER_LINEAR)

        colmap_depths_dict[dg_file] = depth_resized

    min_depth_colmap, max_depth_colmap = get_depth_range(colmap_depths_dict)
    print("Colmap Depth Range:", min_depth_colmap, max_depth_colmap)

    # ============ creating dg_depths dictionary =============
    dg_depths_dict = dict({})
    for dg_file in dg_depths:
        dg_path = os.path.join(dg_depths_folder, dg_file)
        dg_depths_dict[dg_file] = np.load(dg_path.replace("png", "npy")).squeeze()

    # ============ scaling depths and saving ================
    for dg_file in dg_depths:
        colmap_array = colmap_depths_dict[dg_file]
        dg_array = dg_depths_dict[dg_file]

        if colmap_array.shape != dg_array.shape:
            print(f"Shape mismatch for {camera_names[dg_file]} and {dg_file}. Skipping...", colmap_array.shape, dg_array.shape)
            continue
        
        # image wise median based scaling
        scale_factor =  np.median(colmap_array[colmap_array > 0]) / np.median(dg_array[dg_array > 0])
        scaled_dg_array = dg_array * scale_factor

        # min-max scaling single range for all depths
        # scaled_dg_array = min_max_scale_np(dg_array, min_depth_colmap, max_depth_colmap)

        # min-max scaling per image
        # min_depth_colmap = np.min(colmap_array[colmap_array > 0])
        # max_depth_colmap = np.max(colmap_array[colmap_array > 0])
        # scaled_dg_array = min_max_scale_np(dg_array, min_depth_colmap, max_depth_colmap)

        print(scaled_dg_array.shape, scaled_dg_array.min(), scaled_dg_array.max())

        output_path = os.path.join(op_folder, dg_file.replace("png", "npy"))
        np.save(output_path, scaled_dg_array)

    print("Depth scaling completed.")


colmap_depths_folder = "vggt_camp2/dpt_712_1880" 
dg_depths_folder = "vggt_camp2_dgm/depth/1x"

op_folder = "vggt_camp2_final/depth/1x"

json_file = "vggt_camp2_camera_names.json"

scale_depths(colmap_depths_folder, dg_depths_folder, op_folder, json_file=json_file)