import torch
import math
import os
import sys
import json
import struct
from PIL import Image
import numpy as np
import collections
from typing import NamedTuple

CameraModel = collections.namedtuple(
    "CameraModel", ["model_id", "model_name", "num_params"])

Camera = collections.namedtuple(
    "Camera", ["id", "model", "width", "height", "params"])

BaseImage = collections.namedtuple(
    "Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = collections.namedtuple(
    "Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])
CAMERA_MODELS = {
    CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
    CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
    CameraModel(model_id=7, model_name="FOV", num_params=5),
    CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
    CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
    CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12)
}
CAMERA_MODEL_IDS = dict([(camera_model.model_id, camera_model)
                         for camera_model in CAMERA_MODELS])
CAMERA_MODEL_NAMES = dict([(camera_model.model_name, camera_model)
                           for camera_model in CAMERA_MODELS])

class CameraInfo(NamedTuple):
    camera_model: str
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    focal_length_x: float
    focal_length_y: float

    image_path: str
    image_name: str
    width: int
    height: int
    time: float

    znear:float = 0.01
    zfar:float = 100.0 #62.97598695755005
    radial_distortion : float = 0.0
    scale_value: int = 1


    def __str__(self):
        return f"""
                uid : {self.uid},
                R : {self.R},
                T : {self.T},
                FovY : {self.FovY},
                FovX : {self.FovX},
                image_path : {self.image_path},
                image_name : {self.image_name},
                width : {self.width},
                height : {self.height},
                timestamp : {self.time}
                znear:{self.znear}
                zfar:{self.zfar}
                radial_distortion : {self.radial_distortion}
                scale_value: {self.scale_value}

               """

class Image(BaseImage):
    def qvec2rotmat(self):
        return qvec2rotmat(self.qvec)

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack the next bytes from a binary file.
    :param fid:
    :param num_bytes: Sum of combination of {2, 4, 8}, e.g. 2, 6, 16, 30, etc.
    :param format_char_sequence: List of {c, e, f, d, h, H, i, I, l, L, q, Q}.
    :param endian_character: Any of {@, =, <, >, !}
    :return: Tuple of read and unpacked values.
    """
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)

# def read_extrinsics_binary(path_to_model_file):
#     """
#     see: src/base/reconstruction.cc
#         void Reconstruction::ReadImagesBinary(const std::string& path)
#         void Reconstruction::WriteImagesBinary(const std::string& path)
#     """
#     images = {}
#     with open(path_to_model_file, "rb") as fid:
#         num_reg_images = read_next_bytes(fid, 8, "Q")[0]
#         for _ in range(num_reg_images):
#             binary_image_properties = read_next_bytes(
#                 fid, num_bytes=64, format_char_sequence="idddddddi")
#             image_id = binary_image_properties[0]
#             qvec = np.array(binary_image_properties[1:5])
#             tvec = np.array(binary_image_properties[5:8])
#             camera_id = binary_image_properties[8]
#             image_name = ""
#             current_char = read_next_bytes(fid, 1, "c")[0]
#             while current_char != b"\x00":   # look for the ASCII 0 entry
#                 image_name += current_char.decode("utf-8")
#                 current_char = read_next_bytes(fid, 1, "c")[0]
#             num_points2D = read_next_bytes(fid, num_bytes=8,
#                                            format_char_sequence="Q")[0]
            
#             x_y_id_s = read_next_bytes(fid, num_bytes=24*num_points2D,
#                                        format_char_sequence="ddq"*num_points2D)
            
#             xys = np.column_stack([tuple(map(float, x_y_id_s[0::3])),
#                                    tuple(map(float, x_y_id_s[1::3]))])
#             point3D_ids = np.array(tuple(map(int, x_y_id_s[2::3])))
#             images[image_id] = Image(
#                 id=image_id, qvec=qvec, tvec=tvec,
#                 camera_id=camera_id, name=image_name,
#                 xys=xys, point3D_ids=point3D_ids)
#     return images

def read_extrinsics_binary(path_to_model_file):
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(
                fid, num_bytes=64, format_char_sequence="idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":
                image_name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            num_points2D = read_next_bytes(fid, 8, "Q")[0]

            # # Read raw bytes (24 bytes per point)
            # raw_data = fid.read(24 * num_points2D)
            # triplets = list(struct.iter_unpack("ddq", raw_data))

            # Initialize lists to collect the data
            xys = []
            point3D_ids = []

            # Each point is 24 bytes: 8 + 8 + 8 (double, double, int64)
            for _ in range(num_points2D):
                raw = fid.read(24)
                x, y, id3D = struct.unpack("ddq", raw)
                xys.append([x, y])
                point3D_ids.append(id3D)

            xys = np.array(xys, dtype=np.float64)
            point3D_ids = np.array(point3D_ids, dtype=np.int64)

            images[image_id] = Image(
                id=image_id, qvec=qvec, tvec=tvec,
                camera_id=camera_id, name=image_name,
                xys=xys, point3D_ids=point3D_ids
            )
    return images

def read_extrinsics_text(path):
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
    """
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack([tuple(map(float, elems[0::3])),
                                       tuple(map(float, elems[1::3]))])
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                
                images[image_id] = Image(
                    id=image_id, qvec=qvec, tvec=tvec,
                    camera_id=camera_id, name=image_name,
                    xys=xys, point3D_ids=point3D_ids)
    return images

def read_intrinsics_binary(path_to_model_file):
    """
    see: src/base/reconstruction.cc
        void Reconstruction::WriteCamerasBinary(const std::string& path)
        void Reconstruction::ReadCamerasBinary(const std::string& path)
    """
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(
                fid, num_bytes=24, format_char_sequence="iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODEL_IDS[camera_properties[1]].model_name
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = CAMERA_MODEL_IDS[model_id].num_params
            params = read_next_bytes(fid, num_bytes=8*num_params,
                                     format_char_sequence="d"*num_params)
            cameras[camera_id] = Camera(id=camera_id,
                                        model=model_name,
                                        width=width,
                                        height=height,
                                        params=np.array(params))
        assert len(cameras) == num_cameras
    return cameras


def read_intrinsics_text(path, scale_value = 1):
    """
    Taken from https://github.com/colmap/colmap/blob/dev/scripts/python/read_write_model.py
    """
    cameras = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                camera_id = int(elems[0])
                model = elems[1]
                assert model == "PINHOLE", "While the loader support other types, the rest of the code assumes PINHOLE"
                width = int(round(int(elems[2]) * scale_value))
                height = int(round(int(elems[3]) * scale_value))
                params = np.concatenate([
                                np.array(list(map(float, elems[4:-2]))) * scale_value,
                                np.array([float(width)/2, float(height)/2])
                            ])
                cameras[camera_id] = Camera(id=camera_id, model=model,
                                            width=width, height=height,
                                            params=params)
    return cameras

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])

def cam2world_matrix(R, t):
    """
    Convert world-to-camera rotation+translation to camera-to-world 4x4 matrix.
    
    Args:
        R: (3, 3) numpy array - rotation matrix (world → camera)
        t: (3,) or (3, 1) numpy array - translation vector (world → camera)
    
    Returns:
        (4, 4) numpy array - camera-to-world transform
    """
    R = np.asarray(R)
    t = np.asarray(t).reshape(3, 1)

    # Inverse of [R | t] is [R^T | -R^T t]
    R_inv = R.T
    t_inv = -R_inv @ t

    # Build 4x4 matrix
    cam2world = np.eye(4)
    cam2world[:3, :3] = R_inv
    cam2world[:3, 3] = t_inv.flatten()
    
    return cam2world

def world2cam_matrix(R, t):
    """
    Build a world-to-camera 4x4 matrix from R and t.
    
    Args:
        R: (3, 3) numpy array - rotation matrix (world → camera)
        t: (3,) or (3, 1) numpy array - translation vector (world → camera)
    
    Returns:
        (4, 4) numpy array - world-to-camera transform
    """
    R = np.asarray(R)
    t = np.asarray(t).reshape(3, 1)
    
    world2cam = np.eye(4)
    world2cam[:3, :3] = R
    world2cam[:3, 3] = t.flatten()
    
    return world2cam

def colmap_to_cam2world_opengl(R, t):
    """
    Convert COLMAP R, t (world→camera) to nerfstudio-style camera-to-world 4x4 matrix.
    """
    w2c = np.array([[1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1]]) @ R # (3,3) #np.diag([1,-1,-1])
    position = np.array([[1, 0, 0],
                        [0, 1, 0],
                         [0, 0, 1]]) @  t # (3,1)

    # Step 1: Convert to camera-to-world
    # R_c2w = orientation.T


    # # Step 2: Assemble 4x4 matrix
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = w2c.T
    camera_to_world[:3, 3] = -w2c.T @ position

    # camera_to_world[0:3, 1:3] *= -1 # TODO: this is unnecessary, but deeply buried in many places somewhere!

    # camera_to_world[2, :] *= -1  # invert world z
    # camera_to_world = camera_to_world[[0, 2, 1, 3], :]  # switch y and z

    # camera_to_world = np.array([[1, 0, 0, 0], 
    #                             [0, 0, -1, 0], 
    #                             [0, 1, 0, 0], 
    #                             [0, 0, 0, 1]]) @ camera_to_world # switch y and z and invert z

    H = np.diag([1, -1, -1, 1])
    camera_to_world = H @ camera_to_world @ H

    # camera_to_world = camera_to_world[:3, :]

    return camera_to_world


def readColmapCameras(cam_extrinsics, cam_intrinsics, 
                      colmap_images_folder=None):
    cam_infos = {}
    time_length = len(cam_extrinsics)
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec)) # 
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[0]
            radial_distortion = 0.0
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            radial_distortion = 0.0
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="SIMPLE_RADIAL":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[0]
            radial_distortion = intr.params[3] # this is the radius of distortion actually
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(colmap_images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path)

        znear = 0.01
        zfar = 100.0 #62.97598695755005

        cam_info = CameraInfo(camera_model =intr.model ,uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, 
                              focal_length_x = focal_length_x, focal_length_y=focal_length_y, radial_distortion = radial_distortion,
                              znear = znear, zfar = zfar,
                              width=width, height=height, time=float(idx//2)/5, # assuming 5 fps
                              image_path=image_path, image_name=image_name, 
                              )
        """
        cam_info = CameraInfo(
                    depth = depth, crisp_image = crisp_image,
                    means = xyz,
                    )
        
        """
        cam_infos[image_name] = cam_info
    sys.stdout.write('\n')
    return cam_infos

#=========================================================================================

def get_dgmarbles_cam_infos(camera_names, cam_infos_colmap):
    dg_marbles_cam_infos = {}
    # print(camera_names)
    # print(cam_infos_colmap)
    for dg_image_name in camera_names.keys():
        if camera_names[dg_image_name] in cam_infos_colmap.keys():
            cam_info = cam_infos_colmap[camera_names[dg_image_name]]
            dg_marbles_cam_infos[dg_image_name] = cam_info
        else:...
            # print(f"Warning: {dg_image_name} not found in colmap cameras.")
    return dg_marbles_cam_infos

def create_camera_path_json(colmap_params_path, op_folder = None, colmap_images_folder=None):

    # motion mask : parts in motion are masked and background is preserved.
    # background mask : background will be masked leaving foreground

    highest_timestamp = len(os.listdir(colmap_images_folder))/2 # 31

    # try:
    # cameras_extrinsic_file = os.path.join(colmap_params_path, "sparse/0", "images.bin")
    # cameras_intrinsic_file = os.path.join(colmap_params_path, "sparse/0", "cameras.bin")
    # cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
    # cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    # except:
    cameras_extrinsic_file = os.path.join(colmap_params_path, "sparse/0", "images.txt") # poses_vggt
    cameras_intrinsic_file = os.path.join(colmap_params_path, "sparse/0", "cameras.txt")
    cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
    cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    #make changes here - folder names adjust
    cam_infos_colmap = readColmapCameras(cam_extrinsics=cam_extrinsics, 
                                           cam_intrinsics=cam_intrinsics,
                                           colmap_images_folder = colmap_images_folder
                                           )

    # camera_names = json.loads(camera_names_json)
    trajectory_dict = dict({})

    trajectory_dict['camera_type'] = 'perspective'
    trajectory_dict['render_height'] = 712
    trajectory_dict['render_width'] = 1880
    trajectory_dict['fps'] = 5
    trajectory_dict['crop'] = None
    trajectory_dict['seconds'] = (highest_timestamp - 1)/trajectory_dict['fps']

    # dg_marbles_cam_infos = get_dgmarbles_cam_infos(camera_names, cam_infos_colmap)

    def print_average_fx_and_fy(cam_infos_colmap):
        n = 0
        sum_x = 0
        sum_y = 0
        for image_name in sorted(cam_infos_colmap.keys()):
            sum_x += cam_infos_colmap[image_name].FovX
            sum_y += cam_infos_colmap[image_name].FovY

            sum
            n+=1
        
        print("fx = ", (180/np.pi)*float(sum_x)/n)
        print("fy = ", (180/np.pi)*float(sum_y)/n)

    
    camera_paths = []
    for image_name in sorted(cam_infos_colmap.keys()):
        if "left" in image_name: 
            continue # skip all lefts and keep rights only 
        print(cam_infos_colmap[image_name].focal_length_x, cam_infos_colmap[image_name].focal_length_y, (180/np.pi)*cam_infos_colmap[image_name].FovX, (180/np.pi)*cam_infos_colmap[image_name].FovY)
        camera = {
            "model" : cam_infos_colmap[image_name].camera_model,
            "camera_to_world" : colmap_to_cam2world_opengl(cam_infos_colmap[image_name].R,\
                                                  cam_infos_colmap[image_name].T).flatten().tolist(),
            "fx": cam_infos_colmap[image_name].focal_length_x, 
            "fy": cam_infos_colmap[image_name].focal_length_y,
            'fov': cam_infos_colmap[image_name].FovX,
            "render_time" : float(image_name.split('_')[0])/5,  # assuming 5 fps
        }

        camera_paths.append(camera)

    print_average_fx_and_fy(cam_infos_colmap)

    trajectory_dict['camera_path'] = camera_paths
    
    assert op_folder is not None, "Please provide output folder"
    os.makedirs(os.path.join(op_folder, 'camera_paths'), exist_ok = True)
    cam_path = os.path.join(op_folder, 'camera_paths', "novelview_right.json")
    with open(cam_path, "w") as f:
        json.dump(trajectory_dict, f)

    print(f"trajectory JSON created in {cam_path}")


if __name__ == "__main__":
    # extracts the params of right  cameras from colmap and creates a json file with camera parameters.
    camera_params_path = "vggt_camp2_masked_9_depth_unscaled/712_1880"

    # camera_names_json = "vggt_camp2_camera_names.json"

    colmap_images_folder = "vggt_camp2_masked_9_depth_unscaled/712_1880/images"
    # dgmarbles_images_folder = "vggt_camp2_final/rgb/1x"

    op_folder = "vggt_camp2_final_9"

    create_camera_path_json(camera_params_path, op_folder = op_folder, colmap_images_folder = colmap_images_folder)
        # camera_names_json = camera_names_json, \

        #  \
        # dgmarbles_images_folder = dgmarbles_images_folder, \
    # )



