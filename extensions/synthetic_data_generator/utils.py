# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for perception tasks."""

import os
import cv2
from datetime import datetime
from pathlib import Path
from PIL import Image

import numpy as np

from isaaclab.sensors.camera import Camera
from extensions.assets.grasp_object import GraspObject

import isaaclab.utils.math as math_utils
import torch


def quat_from_look_at(camera_pos: torch.Tensor, look_at_target: torch.Tensor, up_axis: str = "Z") -> torch.Tensor:
    """Compute camera quaternion from camera position and look-at target.
    
    Args:
        camera_pos: Camera position in world frame. Shape: (3,) or (N, 3)
        look_at_target: Target point to look at in world frame. Shape: (3,) or (N, 3)
        up_axis: Up axis for the camera. Defaults to "Z" (Isaac Sim convention).
    
    Returns:
        Quaternion in ROS convention (w, x, y, z). Shape: (4,) or (N, 4)
    """
    # Ensure inputs are tensors with shape (N, 3)
    if camera_pos.dim() == 1:
        camera_pos = camera_pos.unsqueeze(0)
    if look_at_target.dim() == 1:
        look_at_target = look_at_target.unsqueeze(0)
    
    # Create rotation matrix from view (returns OpenGL convention: -Z forward, +Y up)
    R_opengl = math_utils.create_rotation_matrix_from_view(
        eyes=camera_pos,
        targets=look_at_target,
        up_axis=up_axis,
        device=camera_pos.device
    )
    
    # Convert rotation matrix to quaternion (still in OpenGL convention)
    quat_opengl = math_utils.quat_from_matrix(R_opengl)
    
    # Convert from OpenGL convention to ROS convention (+Z forward, +X right, +Y down)
    quat_ros = math_utils.convert_camera_frame_orientation_convention(
        orientation=quat_opengl,
        origin="opengl",
        target="ros"
    )
    
    # Return single quaternion if input was single
    if quat_ros.shape[0] == 1:
        return quat_ros.squeeze(0)
    return quat_ros


# * Camera Parameters
W2C_p = torch.tensor([-0.8, 0.7, 1.5])
look_at_target = torch.tensor([-0.3, 0.0, 0.9])
W2C_quat = quat_from_look_at(W2C_p, look_at_target)

C2W_quat = math_utils.quat_inv(W2C_quat)
C2W_p = -math_utils.quat_apply(C2W_quat, W2C_p)

# High resolution camera setup (1920x1080 Full HD)
# For even higher resolution (4K), use: height=2160, width=3840, fx=fy=2280, cx=1920, cy=1080
intrinsic_matrix_lab = [380, 0, 320, 0, 380, 240, 0, 0, 1] # ideal isaaclab camera setup
# intrinsic_matrix_lab = [1662.77, 0, 960, 0, 1662.77, 540, 0, 0, 1] # Scaled from 640x480: fx=fy scaled by 3x, cx=width/2, cy=height/2

CAMERA_PROPS = {
    "update_period": 0., # 0.033,
    "height": 480,
    "width": 640,
    # "height": 1080,  # Full HD height
    # "width": 1920,   # Full HD width
    "pos": W2C_p,
    "rot": W2C_quat,
    'intrinsic_matrix': intrinsic_matrix_lab,
    'depth_scale': 1000.0,
}


# * Helper Functions
def R_p_to_se3(R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """
    Converts a rotation matrix and a position vector to a SE(3) transformation matrix.
    """
    num_envs = R.shape[0]
    T = torch.eye(4, device=R.device).repeat(num_envs, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = p
    return T


# * Logging Functions
def setup_logging_directories(
    ycb_objects: dict[int, GraspObject], 
    base_log_dir: str = "logs/perception/YCB"
) -> dict[int, dict[str, str]]:
    """Setup logging directories for each environment with multiple objects.
    
    Args:
        ycb_objects: Dictionary mapping object_id (1, 2, 3...) to GraspObject instance.
        base_log_dir: Base directory for logs.
    
    Returns:
        Dictionary mapping env_id to dict with directories and object info.
    """
    # Create base directory
    base_path = Path(base_log_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    
    # Create timestamp directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    timestamp_dir = base_path / timestamp
    timestamp_dir.mkdir(exist_ok=True)
    
    # Get object names per environment for each object
    object_names_per_env = {}
    for obj_id, ycb_object in ycb_objects.items():
        if ycb_object._object_names is None:
            ycb_object._object_names = ycb_object._get_object_names_per_env()
        object_names_per_env[obj_id] = ycb_object._object_names
    
    # Get number of environments from first object
    num_envs = list(ycb_objects.values())[0].num_instances
    
    # Setup directories for each environment
    env_dirs = {}
    
    for env_id in range(num_envs):
        # Collect all object names for this environment
        env_object_names = []
        for obj_id in sorted(ycb_objects.keys()):  # Iterate in sorted order
            if obj_id in object_names_per_env:
                obj_name = object_names_per_env[obj_id][env_id] if env_id < len(object_names_per_env[obj_id]) else f"object_{obj_id}"
            else:
                obj_name = f"object_{obj_id}"
            env_object_names.append(obj_name)
        
        # Create environment directory: env0_object1_object2...
        env_dir_name = f"env{env_id}_{'_'.join(env_object_names)}"
        env_dir = timestamp_dir / env_dir_name
        env_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        rgb_dir = env_dir / "rgb"
        jpg_dir = env_dir / "jpg"
        depth_dir = env_dir / "depth"
        normalized_depth_dir = env_dir / "normalized_depth"
        poses_dir = env_dir / "annotated_poses"
        rgb_dir.mkdir(exist_ok=True)
        jpg_dir.mkdir(exist_ok=True)
        depth_dir.mkdir(exist_ok=True)
        normalized_depth_dir.mkdir(exist_ok=True)
        poses_dir.mkdir(exist_ok=True)
        
        # Create separate object pose directories using actual object names
        object_pose_dirs = {}
        for obj_id in sorted(ycb_objects.keys()):  # Iterate in sorted order
            # Get the actual object name for this environment
            if obj_id in object_names_per_env:
                obj_name = object_names_per_env[obj_id][env_id] if env_id < len(object_names_per_env[obj_id]) else f"object_{obj_id}"
            else:
                obj_name = f"object_{obj_id}"
            obj_pose_dir = poses_dir / obj_name
            obj_pose_dir.mkdir(exist_ok=True)
            object_pose_dirs[obj_id] = str(obj_pose_dir)
        
        # Video path
        video_path = env_dir / "video.mp4"
        
        env_dirs[env_id] = {
            "env_dir": str(env_dir),
            "rgb_dir": str(rgb_dir),
            "jpg_dir": str(jpg_dir),
            "depth_dir": str(depth_dir),
            "normalized_depth_dir": str(normalized_depth_dir),
            "poses_dir": str(poses_dir),
            "object_pose_dirs": object_pose_dirs,  # Dict mapping obj_id to pose directory
            "video_path": str(video_path),
            "object_names": env_object_names,  # List of object names for this env
        }
    
    print(f"[INFO]: Logging directories created at: {timestamp_dir}")
    for env_id, dirs in env_dirs.items():
        print(f"  Env {env_id} ({', '.join(dirs['object_names'])}): {dirs['env_dir']}")
    
    return env_dirs


def save_camera_infos(
    camera: Camera,
    env_dirs: dict[int, dict[str, str]],
):
    """Save camera intrinsic matrices for each environment.
    
    Saves the camera calibration matrix (cam_K.txt) to each environment directory.
    The matrix is a 3x3 intrinsic matrix in the format:
    
    [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
    
    where fx, fy are focal lengths and cx, cy are principal point coordinates.
    
    Args:
        camera: Camera sensor instance.
        env_dirs: Dictionary mapping env_id to directory paths.
    """
    # Get camera intrinsic matrices: shape is (num_envs, 3, 3)
    intrinsic_matrices = camera.data.intrinsic_matrices.cpu().numpy()  # (num_envs, 3, 3)
    
    # Save intrinsic matrix for each environment
    for env_id, dirs in env_dirs.items():
        if env_id >= intrinsic_matrices.shape[0]:
            continue
        
        cam_K_path = os.path.join(dirs["env_dir"], "cam_K.txt")
        cam_K = intrinsic_matrices[env_id]  # (3, 3)
        # Save as space-separated values, one row per line
        np.savetxt(cam_K_path, cam_K, fmt='%.6f')


def save_object_poses(
    camera: Camera,
    ycb_objects: dict[int, GraspObject],
    env_dirs: dict[int, dict[str, str]],
    frame_count: int,
    canonical_T_by_name: dict[str, torch.Tensor] | None = None,
):
    """Save object poses in camera frame for each environment and each object.
    
    Saves a 4x4 homogeneous transformation matrix that describes the object pose
    in the camera frame. The matrix format is:
    
    [[R11, R12, R13, tx],
     [R21, R22, R23, ty],
     [R31, R32, R33, tz],
     [  0,   0,   0,  1]]
    
    where R is the rotation matrix and t is the translation vector.
    
    Args:
        camera: Camera sensor instance.
        ycb_objects: Dictionary mapping object_id (1, 2, 3...) to GraspObject instance.
        env_dirs: Dictionary mapping env_id to directory paths.
        frame_count: Current frame number.
        canonical_T_by_name: Optional mapping from object name to canonical SE(3) transform (4x4).
            If provided, the saved pose rotation is adjusted back to the *original* mesh orientation
            (before canonical normalization). The object position is not changed.
    """
    # Get camera poses in world frame (same for all objects)
    cam_pos_w = camera.data.pos_w  # (num_envs, 3)
    cam_quat_w = camera.data.quat_w_ros  # (num_envs, 4) in (w, x, y, z)
    cam_R_w = math_utils.matrix_from_quat(cam_quat_w)  # (num_envs, 3, 3)
    cam_T_w = R_p_to_se3(cam_R_w, cam_pos_w)  # (num_envs, 4, 4)

    # Save poses for each object
    for obj_id, ycb_object in ycb_objects.items():
        # Get object poses in world frame
        obj_pos_w = ycb_object.data.root_pos_w  # (num_envs, 3)
        obj_quat_w = ycb_object.data.root_quat_w  # (num_envs, 4) in (w, x, y, z)
        obj_R_w = math_utils.matrix_from_quat(obj_quat_w)  # (num_envs, 3, 3)
        
        # Get object names for canonical transform lookup
        if ycb_object._object_names is None:
            ycb_object._object_names = ycb_object._get_object_names_per_env()

        # Save transformation matrices for each environment
        for env_id, dirs in env_dirs.items():
            # Get object name for this environment
            if ycb_object._object_names and env_id < len(ycb_object._object_names):
                object_name = ycb_object._object_names[env_id]
            else:
                object_name = f"object_{obj_id}"

            # Base (canonical) pose in world
            R_w = obj_R_w[env_id]  # (3, 3)
            p_w = obj_pos_w[env_id]  # (3,)

            # If canonical transform is provided, restore original rotation.
            if canonical_T_by_name is not None and object_name in canonical_T_by_name:
                canonical_T = canonical_T_by_name[object_name].to(device=R_w.device, dtype=R_w.dtype)
                canonical_R = canonical_T[:3, :3]  # original -> canonical
                R_w = R_w @ canonical_R          # canonical -> original

            obj_T_w_env = R_p_to_se3(R_w.unsqueeze(0), p_w.unsqueeze(0))  # (1, 4, 4)
            cam_T_w_env = cam_T_w[env_id : env_id + 1]                    # (1, 4, 4)

            obj_T_cam_env = (torch.linalg.inv(cam_T_w_env) @ obj_T_w_env)[0].cpu().numpy()

            # Save to object-specific directory
            pose_dir = dirs["object_pose_dirs"][obj_id]
            pose_path = os.path.join(pose_dir, f"{frame_count:06d}.txt")
            np.savetxt(pose_path, obj_T_cam_env, fmt="%.6f")


def load_ycb_canonical_transforms(
    file_path: str | None = None
) -> dict[str, torch.Tensor]:
    """Load pre-computed canonical transforms from a .npz file.
    
    Args:
        file_path: Path to the .npz file. If None, uses default path:
            {POINT2POSE_SDG_ROOT_DIR}/datasets/ycb_canonical_transforms.npz
    
    Returns:
        Dictionary mapping object_name -> canonical_transform (4x4 torch.Tensor).
    """
    from extensions import POINT2POSE_SDG_ROOT_DIR
    
    if file_path is None:
        file_path = os.path.join(POINT2POSE_SDG_ROOT_DIR, "datasets", "ycb", "ycb_canonical_transforms.npz")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Canonical transforms file not found: {file_path}\n"
            f"Provision the YCB dataset so this .npz is present (see README)."
        )
    
    # Load the .npz file
    loaded = np.load(file_path)
    
    # Convert to dictionary of torch tensors
    canonical_transforms = {}
    for object_name in loaded.files:
        canonical_transforms[object_name] = torch.from_numpy(loaded[object_name])
    
    print(f"[INFO] Loaded {len(canonical_transforms)} canonical transforms from {file_path}")
    return canonical_transforms


def save_camera_images(
    camera: Camera,
    env_dirs: dict[int, dict[str, str]],
    frame_count: int,
):
    """Save RGB and depth images for each environment.
    
    RGB images are saved in both PNG (lossless) and JPG (compressed) formats.
    Depth images are saved as PNG.
    
    Args:
        camera: Camera sensor instance.
        env_dirs: Dictionary mapping env_id to directory paths.
        frame_count: Current frame number.
    """
    if "rgb" not in camera.data.output or "distance_to_image_plane" not in camera.data.output:
        return
    
    # Get camera data: shape is (num_envs, height, width, channels)
    rgb_data = camera.data.output["rgb"]  # (num_envs, H, W, 3) float [0, 1]
    depth_data = camera.data.output["distance_to_image_plane"]  # (num_envs, H, W, 1) float
    
    # Convert to numpy
    rgb_np = rgb_data.cpu().numpy()  # (num_envs, H, W, 3)
    depth_np = depth_data.cpu().numpy()  # (num_envs, H, W, 1)
    
    # Save images for each environment
    for env_id, dirs in env_dirs.items():
        if env_id >= rgb_np.shape[0]:
            continue
        
        # RGB image: Isaac Lab cameras output RGB as uint8 [0, 255]
        rgb_img = rgb_np[env_id]  # (H, W, 3)
        
        # Convert to uint8 if needed (should already be uint8, but handle float case)
        if rgb_img.dtype == np.float32 or rgb_img.dtype == np.float64:
            # Data is in [0, 1] range, convert to [0, 255]
            rgb_img_uint8 = (np.clip(rgb_img, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            # Data is already uint8
            rgb_img_uint8 = rgb_img.astype(np.uint8)
        
        # Save RGB image using PIL (handles RGB natively, no BGR conversion needed)
        # This avoids channel mixing issues with OpenCV's BGR format
        rgb_path = os.path.join(dirs["rgb_dir"], f"{frame_count:06d}.png")
        pil_img = Image.fromarray(rgb_img_uint8, mode='RGB')
        pil_img.save(rgb_path)
        
        # Also save as JPG (compressed format)
        jpg_path = os.path.join(dirs["jpg_dir"], f"{frame_count:06d}.jpg")
        pil_img.save(jpg_path, quality=95)  # 95 quality for high-quality compression
        
        # Depth image: normalize and convert to uint8 for visualization
        depth_img = depth_np[env_id, ..., 0]  # (H, W)
        depth_img = np.nan_to_num(depth_img, nan=0.0, posinf=1e6)

        # Rescale depth image
        depth_scaled = depth_img * CAMERA_PROPS['depth_scale']
        depth_img_uint16 = depth_scaled.astype(np.uint16)
        depth_path = os.path.join(dirs["depth_dir"], f"{frame_count:06d}.png")
        cv2.imwrite(depth_path, depth_img_uint16)

        # Normalize depth to [0, 1] for visualization
        depth_min = depth_img.min()
        depth_max = depth_img.max()
        if depth_max > depth_min:
            depth_normalized = (depth_img - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth_img)
        depth_img_uint8 = (depth_normalized * 255.0).astype(np.uint8)
        depth_path = os.path.join(dirs["normalized_depth_dir"], f"{frame_count:06d}.png")
        cv2.imwrite(depth_path, depth_img_uint8)


def create_videos_from_rgb_images(env_dirs: dict[int, dict[str, str]], fps: int = 30):
    """Create videos from RGB image sequences for each environment.
    
    Args:
        env_dirs: Dictionary mapping env_id to directory paths.
        fps: Frames per second for the video.
    """
    for env_id, dirs in env_dirs.items():
        rgb_dir = dirs["rgb_dir"]
        video_path = dirs["video_path"]
        
        # Get all RGB images sorted by frame number
        rgb_files = sorted([f for f in os.listdir(rgb_dir) if f.endswith(".png")])
        if len(rgb_files) == 0:
            print(f"[WARNING]: No RGB images found in {rgb_dir}, skipping video creation.")
            continue
        
        # Read first image to get dimensions using PIL (RGB format)
        first_img_path = os.path.join(rgb_dir, rgb_files[0])
        try:
            first_img_pil = Image.open(first_img_path)
            width, height = first_img_pil.size
        except Exception as e:
            print(f"[WARNING]: Could not read first image from {first_img_path}: {e}, skipping video creation.")
            continue
        
        # Create video writer (OpenCV expects BGR, so we'll convert from RGB)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        
        if not video_writer.isOpened():
            print(f"[WARNING]: Could not open video writer for {video_path}, skipping video creation.")
            continue
        
        # Write all frames (convert RGB to BGR for OpenCV video writer)
        for rgb_file in rgb_files:
            img_path = os.path.join(rgb_dir, rgb_file)
            try:
                img_pil = Image.open(img_path)
                img_rgb = np.array(img_pil)  # PIL gives RGB
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)  # Convert to BGR for OpenCV
                video_writer.write(img_bgr)
            except Exception as e:
                print(f"[WARNING]: Could not read image {img_path}: {e}")
                continue
        
        video_writer.release()
        object_names_str = ', '.join(dirs.get('object_names', ['unknown']))
        print(f"[INFO]: Video created for env {env_id} ({object_names_str}): {video_path}")

