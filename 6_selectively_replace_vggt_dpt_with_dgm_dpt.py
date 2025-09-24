
import os
import numpy as np
import json
import cv2
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt


def adjust_vggt_depth(vggt_depth, dgm_depth, mask, rgb_image): # 0 -> background, 1 -> foreground # all are numpy arrys of shape (H, W) (712,1880) or (720, 1880, 3)
    """
    Adjusts the VGG-T depth map based on the DGM depth map and a mask.
    The adjustment is done only for the foreground pixels (mask == 1).
    """

    mask_good = ~(mask.astype(bool)) # background is good

    # print(mask_good.min(), mask_good.max())
    # plt.imshow(mask_good, cmap='gray', vmin = 0, vmax = 1)
    # plt.show()

    vggt_depth_good = vggt_depth[mask_good]
    dgm_depth_good = dgm_depth[mask_good]

    # Fit monotonic mapping (B → A)
    iso_reg = IsotonicRegression(out_of_bounds='clip')
    dgm_depth_good_mapped = iso_reg.fit_transform(dgm_depth_good, vggt_depth_good) # vggt - A, dgm - B

    # pchip = PchipInterpolator(dgm_depth_good, dgm_depth_good_mapped, extrapolate=True)

    # Apply to all of B
    dgm_depth_aligned = iso_reg.transform(dgm_depth.flatten()).reshape(dgm_depth.shape)
    # dgm_depth_aligned = pchip(dgm_depth.flatten()).reshape(dgm_depth.shape)

    final_depth = vggt_depth.copy()
    final_depth[~mask_good] = dgm_depth_aligned[~mask_good]

    # final_depth_filtered = cv2.ximgproc.jointBilateralFilter(
    # guide=rgb_image,
    # src=final_depth.astype(np.float32),
    # d=9, sigmaColor=0.1, sigmaSpace=5
    # )

    final_depth_filtered = cv2.bilateralFilter(
    final_depth.astype(np.float32),
    d=9,
    sigmaColor=0.1,
    sigmaSpace=5
    )       

    return final_depth_filtered



def run_the_algorithm(vggt_depths_folder, dg_depths_folder, mask_folder, rgb_folder, op_folder, json_file):
    # Load camera names
    camera_names = json.load(open(json_file, "r"))

    for key in camera_names.keys():
        vggt_depth = np.load(os.path.join(vggt_depths_folder, camera_names[key].replace("jpg", "npy"))).squeeze()
        dg_depth = np.load(os.path.join(dg_depths_folder, key.replace("png", "npy"))).squeeze()
        mask = np.load(os.path.join(mask_folder, key.replace("png", "npy"))).squeeze()
        rgb_image = cv2.imread(os.path.join(rgb_folder, key))

        # print("shapes:", vggt_depth.shape, dg_depth.shape, mask.shape, rgb_image.shape)

        vggt_depth_adjusted = adjust_vggt_depth(vggt_depth, dg_depth, mask, rgb_image)

        output_path = os.path.join(op_folder, key.replace("png", "npy"))
        np.save(output_path, vggt_depth_adjusted)


vggt_depths_folder = "vggt_camp2_masked_9_depth_unscaled/712_1880/dpt"
dg_depths_folder = "vggt_camp2_dgm/depth/1x"
mask_folder = "vggt_camp2_final_9/segmentation/1x"
rgb_folder = "vggt_camp2_final_9/rgb/1x"
op_folder = "vggt_camp2_final_9/depth_vggt_dgm_adjusted/1x"
json_file = "vggt_camp2_camera_names.json"


os.makedirs(os.path.join(op_folder), exist_ok=True)
run_the_algorithm(vggt_depths_folder, dg_depths_folder, mask_folder, rgb_folder, op_folder, json_file)
print("Done!")



















