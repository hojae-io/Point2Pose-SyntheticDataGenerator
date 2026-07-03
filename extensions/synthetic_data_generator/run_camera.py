# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
This script demonstrates loading Isaac Sim with a camera and YCB object for observation.

.. code-block:: bash

    # Usage
    ./isaaclab.sh -p extensions/synthetic_data_generator/run_camera.py --enable_cameras

"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Load Isaac Sim with camera and YCB object.")
parser.add_argument("--num_object", type=int, default=2, help="Number of objects to spawn (1, 2, 3, etc.)")
parser.add_argument("--num_envs", type=int, default=3, help="Number of environments to spawn (default: 2)")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# Set enable_cameras default to True
if not args_cli.enable_cameras:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time
import cv2
from datetime import datetime
from pathlib import Path
from PIL import Image

import torch
import numpy as np

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sim.spawners import UsdFileCfg
from extensions.assets.grasp_object import GraspObject, GraspObjectCfg
from isaaclab.sensors.camera import Camera, CameraCfg
from extensions.synthetic_data_generator.utils import (
    setup_logging_directories,
    save_camera_infos,
    save_object_poses,
    save_camera_images,
    create_videos_from_rgb_images,
    load_ycb_canonical_transforms,
)
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg
from isaaclab.sim.spawners.shapes import CuboidCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from extensions import POINT2POSE_SDG_ROOT_DIR
from extensions.benchmarks.ycb_datasets import YCB_OBJECT_LIST
from extensions.synthetic_data_generator.utils import CAMERA_PROPS

YCB_ORIGINAL_DATASETS_ROOT_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/ycb_original"

YCB_OBJECT_LIST = [
    "002_master_chef_can",
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "007_tuna_fish_can",
    "008_pudding_box",
    "009_gelatin_box",
    "010_potted_meat_can",
    # "011_banana",
    "019_pitcher_base",
    "021_bleach_cleanser",
    "024_bowl",
    "025_mug",
    "035_power_drill",
    "036_wood_block",
    "037_scissors",
    "040_large_marker",
    "051_large_clamp",
    "052_extra_large_clamp",
    # "061_foam_brick",
    "072a_toy_airplane",
]

YCB_ORIGINAL_DATASETS_ROOT_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/YCB_Video_Models/models"

def create_camera_scene_cfg(num_objects: int = 2, num_envs: int = 2, env_spacing: float = 5.0, replicate_physics: bool = False):
    """Create camera scene configuration with specified number of objects.
    
    Args:
        num_objects: Number of YCB objects to spawn (1, 2, 3, etc.)
        Each object will randomly choose from YCB_OBJECT_LIST per environment.
        num_envs: Number of environments to spawn (default: 2)
        env_spacing: Spacing between environments (default: 5.0)
        replicate_physics: Whether to replicate physics across environments (default: False)
    
    Returns:
        CameraSceneCfg instance with multiple objects configured.
    """
    # Create object configs dictionary - each object randomly selects from YCB_OBJECT_LIST
    object_configs = {}
    for i in range(num_objects):
        object_configs[f"ycb_object_{i+1}"] = GraspObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/YCB_{i+1}",
            spawn=sim_utils.MultiUsdFileCfg(
                usd_path=[
                    f"{YCB_ORIGINAL_DATASETS_ROOT_DIR}/{obj_name}/usd/{obj_name}.usd"
                    for obj_name in YCB_OBJECT_LIST
                ],
                random_choice=True,  # Randomly choose from YCB_OBJECT_LIST per environment
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,  # Disable gravity for the object
                ),
            ),
            init_state=GraspObjectCfg.InitialStateCfg(
                pos=(-0.1, 0.0, 1.15),  # Will be updated with trajectory-specific positions
            ),
            debug_vis=False, # True, False
        )
    
    # Create base config class
    @configclass
    class CameraSceneCfg(InteractiveSceneCfg):
        """Configuration for camera and YCB object scene with parallelization support."""

        # Ground plane (global, not cloned)
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Terrains/flat_plane.usd",
            ),
        )

        # Lights (global, not cloned)
        dome_light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
        )

        # Packing table (cloned per environment)
        packing_table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/PackingTable",
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),  # Table at environment origin
                rot=(1.0, 0.0, 0.0, 0.0),  # Identity rotation
            ),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/PackingTable/packing_table.usd",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            ),
        )

        # Camera marker (cloned per environment)
        camera_marker = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/CameraMarker",
            spawn=CuboidCfg(
                size=(0.1, 0.02, 0.03),  # Thin cuboid: width x height x depth (like a camera body)
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,  # Enable rigid body but make it kinematic
                    kinematic_enabled=True,  # Kinematic so it doesn't move
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                visual_material=PreviewSurfaceCfg(
                    diffuse_color=(0.2, 0.2, 0.2),  # Gray color
                    roughness=0.5,
                    metallic=0.2,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=CAMERA_PROPS['pos'],
                rot=CAMERA_PROPS['rot'],
            ),
        )

        # Camera sensor (cloned per environment, child of camera marker)
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/CameraMarker/CameraSensor",
            update_period=CAMERA_PROPS['update_period'],
            height=CAMERA_PROPS['height'],
            width=CAMERA_PROPS['width'],
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=CAMERA_PROPS['intrinsic_matrix'],
                width=CAMERA_PROPS['width'],
                height=CAMERA_PROPS['height'],
                clipping_range=(0.1, 1.0e5),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0, 0, 0),  # Zero offset because it's a child of the marker
                rot=(1.0, 0.0, 0.0, 0.0),  # Identity
                convention="ros",
            ),
        )
    
    # Add object configs to the class
    for key, value in object_configs.items():
        setattr(CameraSceneCfg, key, value)
    
    # Add frame transformers for all YCB objects
    for i in range(num_objects):
        obj_num = i + 1
        frame_transformer_name = f"ycb_object_{obj_num}_frame"
        setattr(
            CameraSceneCfg,
            frame_transformer_name,
            FrameTransformerCfg(
                prim_path=f"{{ENV_REGEX_NS}}/YCB_{obj_num}/base",  # Source frame (rigid body link from URDF)
                debug_vis=False,  # True, False
                target_frames=[
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/YCB_{obj_num}/base",
                        name=f"ycb_object_{obj_num}",
                    ),
                ],
                visualizer_cfg=FRAME_MARKER_CFG.replace(prim_path=f"/Visuals/YCBObject{obj_num}Frame"),
            ),
        )
    
    return CameraSceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=replicate_physics)


def _check_camera_data(camera: Camera, step: int, check_interval: int = 100) -> bool:
    """Check if camera is receiving RGBD images.
    
    Args:
        camera: Camera sensor to check.
        step: Current simulation step.
        check_interval: How often to check (every N steps).
    
    Returns:
        True if camera data is available and valid, False otherwise.
    """
    if step % check_interval != 0:
        return True  # Skip check this step
    
    # Check if camera data is available
    has_rgb = "rgb" in camera.data.output.keys()
    has_depth = "distance_to_image_plane" in camera.data.output.keys()
    
    if not has_rgb or not has_depth:
        print(f"[WARNING] Step {step}: Camera missing data types - RGB: {has_rgb}, Depth: {has_depth}")
        return False
    
    # Check data shapes
    try:
        rgb_shape = camera.data.output["rgb"].shape
        depth_shape = camera.data.output["distance_to_image_plane"].shape
        
        # Expected: (batch_size, height, width, channels)
        # RGB: (1, 480, 640, 3), Depth: (1, 480, 640, 1)
        if len(rgb_shape) != 4 or len(depth_shape) != 4:
            print(f"[WARNING] Step {step}: Unexpected data shapes - RGB: {rgb_shape}, Depth: {depth_shape}")
            return False
        
        # Check if data is not empty
        rgb_valid = rgb_shape[0] > 0 and rgb_shape[1] > 0 and rgb_shape[2] > 0
        depth_valid = depth_shape[0] > 0 and depth_shape[1] > 0 and depth_shape[2] > 0
        
        if not rgb_valid or not depth_valid:
            print(f"[WARNING] Step {step}: Invalid data dimensions - RGB: {rgb_shape}, Depth: {depth_shape}")
            return False
        
        # Print status on first check or if there's an issue
        if step == check_interval:
            print(f"[INFO] Camera RGBD data verified:")
            print(f"  RGB shape: {rgb_shape}, dtype: {camera.data.output['rgb'].dtype}")
            print(f"  Depth shape: {depth_shape}, dtype: {camera.data.output['distance_to_image_plane'].dtype}")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Step {step}: Failed to check camera data: {e}")
        return False


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene, num_objects: int = 1):
    """Run the simulator and move the YCB objects around.
    
    Args:
        sim: Simulation context
        scene: Interactive scene
        num_objects: Number of objects in the scene
    """
    # Extract entities from scene
    camera: Camera = scene["camera"]
    camera.reset()
    
    # Extract all objects
    ycb_objects = {}
    scene_keys = scene.keys()
    for i in range(1, num_objects + 1):
        obj_key = f"ycb_object_{i}"
        if obj_key in scene_keys:
            ycb_objects[i] = scene[obj_key]
        else:
            raise KeyError(f"Object '{obj_key}' not found in scene. Available entities: {scene_keys}")
    
    if not ycb_objects:
        raise ValueError(f"No objects found in scene. Expected {num_objects} objects.")
    
    # Setup logging directories for all objects
    env_dirs = setup_logging_directories(ycb_objects)
    # Load pre-computed canonical transforms
    canonical_T_by_name = load_ycb_canonical_transforms()

    # Scene parameters
    num_envs = scene.num_envs

    # Simulation parameters
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    print("[INFO]: Setup complete. Starting simulation...")
    print(f"[INFO]: Number of environments: {num_envs}")
    print(f"[INFO]: Number of objects: {num_objects}")
    for obj_id, obj in ycb_objects.items():
        print(f"[INFO]: Object {obj_id}: {obj.num_instances} instance(s)")
    print(f"[INFO]: Trajectories: (0) circle, (1) Y back-forth, (2) Z up-down, (3) mixed per object (obj1→0, obj2→1, obj3→2)")
    print(f"[INFO]: Camera will observe the YCB objects")

    # Table parameters
    table_surface_height = 1.0  # Height of table surface (meters above env origin)
    object_height_offset = 0.15  # Small offset above table surface to prevent penetration

    # Distribute envs equally across 4 trajectory types: 0=circle, 1=Y back-forth, 2=Z up-down, 3=mixed (per-object type)
    n_per_type = num_envs // 4
    remainder = num_envs % 4
    n0 = n_per_type + (1 if remainder >= 1 else 0)
    n1 = n_per_type + (1 if remainder >= 2 else 0)
    n2 = n_per_type + (1 if remainder >= 3 else 0)
    n3 = num_envs - n0 - n1 - n2
    trajectory_type = torch.zeros(num_envs, dtype=torch.long, device=sim.device)
    trajectory_type[0:n0] = 0
    trajectory_type[n0 : n0 + n1] = 1
    trajectory_type[n0 + n1 : n0 + n1 + n2] = 2
    trajectory_type[n0 + n1 + n2 :] = 3
    print(f"[INFO]: Env trajectory split: {n0} circle, {n1} Y back-forth, {n2} Z up-down, {n3} mixed (obj1→type0, obj2→type1, obj3→type2)")

    # Movement parameters: circle (type 0), Y oscillation (type 1), Z oscillation (type 2)
    object_trajectories = {}
    base_center = torch.tensor([-0.3, 0.0, table_surface_height + object_height_offset], device=sim.device)
    movement_radius = 0.15
    movement_speed = 1.0
    height_separation = 0.12
    # Type 1: straight +Y/-Y back and forth; separate x per object; alternate start: +Y→-Y vs -Y→+Y
    y_amplitude = 0.5
    y_omega = 1.0
    x_spacing_type1 = 0.25  # per-object x offset so Type 1 objects don't collide
    # For 3 objects, put Type 1 row closer to camera (-x side)
    base_x_type1 = -0.5 if num_objects == 3 else base_center[0].item()
    # Type 2: constant Y, Z up/down; separate x per object; same z height for all
    y_const_type2 = -0.7  # constant Y (negative side)
    z_center_type2 = table_surface_height + object_height_offset - 0.2  # same for all objects
    z_amplitude = 0.3
    z_omega = 1.0
    x_spacing_type2 = 0.25  # per-object x offset for Type 2
    # For 3 objects, put Type 2 (up/down) closer to camera (-x side) as well
    base_x_type2 = -0.5 if num_objects == 3 else base_center[0].item()

    for obj_id in range(1, num_objects + 1):
        angle_offset = 2 * np.pi * (obj_id - 1) / num_objects
        center_offset = torch.tensor([
            0.2 * np.cos(angle_offset),
            0.2 * np.sin(angle_offset),
            0.0
        ], device=sim.device)
        height_offset = (obj_id - 1) * height_separation
        object_center = base_center + center_offset
        object_center[2] += height_offset
        speed_multiplier = 1.0 + 0.5 * (obj_id - 1) / max(1, num_objects - 1)
        object_speed = movement_speed * speed_multiplier
        # Type 1: distinct x; phase so odd obj start +Y→-Y, even obj start -Y→+Y; 3-obj case closer to camera (-x)
        x_type1 = base_x_type1 + (obj_id - 1) * x_spacing_type1
        phase_type1 = np.pi / 2 - (obj_id - 1) * np.pi  # obj 1: +Y, obj 2: -Y, obj 3: +Y, ...
        # Type 2: distinct x; same z center; 3-obj case closer to camera (-x)
        x_type2 = base_x_type2 + (obj_id - 1) * x_spacing_type2

        object_trajectories[obj_id] = {
            "center": object_center,
            "radius": movement_radius,
            "speed": object_speed,
            "initial_angle": 2 * np.pi * (obj_id - 1) / num_objects,
            "y_amplitude": y_amplitude,
            "y_omega": y_omega,
            "x_type1": x_type1,
            "phase_type1": phase_type1,
            "y_const_type2": y_const_type2,
            "x_type2": x_type2,
            "z_center_type2": z_center_type2,
            "z_amplitude": z_amplitude,
            "z_omega": z_omega,
        }
    
    # Rotation parameters - object will rotate around different axes
    rotation_speed_x = 0.3  # Rotation speed around x-axis (rad/s)
    rotation_speed_y = 0.4  # Rotation speed around y-axis (rad/s)
    rotation_speed_z = 1.0  # Rotation speed around z-axis (rad/s)

    # Simulation duration: 5 seconds
    max_sim_time = 10.0
    
    # Set object positions and orientations to match sim_time=0 (per-env trajectory type)
    print("[INFO]: Setting initial object positions...")
    for obj_id, ycb_object in ycb_objects.items():
        traj = object_trajectories[obj_id]
        c = traj["center"]
        pos_rel = torch.zeros((num_envs, 3), device=sim.device)
        # Type 0: circle at t=0
        angle0 = traj["initial_angle"]
        pos_circle = torch.tensor([
            c[0].item() + traj["radius"] * np.cos(angle0),
            c[1].item() + traj["radius"] * np.sin(angle0),
            c[2].item(),
        ], device=sim.device, dtype=torch.float32)
        pos_rel[trajectory_type == 0, :] = pos_circle
        # Type 1: Y back-forth at t=0; x spaced; y from phase (odd +Y, even -Y)
        y0_type1 = c[1].item() + traj["y_amplitude"] * np.sin(traj["phase_type1"])
        pos_y0 = torch.tensor([traj["x_type1"], y0_type1, c[2].item()], device=sim.device, dtype=torch.float32)
        pos_rel[trajectory_type == 1, :] = pos_y0
        # Type 2: fixed Y, Z high at t=0; x spaced; same z height for all
        pos_z0 = torch.tensor([
            traj["x_type2"],
            traj["y_const_type2"],
            traj["z_center_type2"] + traj["z_amplitude"],
        ], device=sim.device, dtype=torch.float32)
        pos_rel[trajectory_type == 2, :] = pos_z0
        # Type 3: mixed per object — obj1→type0, obj2→type1, obj3→type2 (cycle)
        obj_effective_type = (obj_id - 1) % 3
        if obj_effective_type == 0:
            pos_rel[trajectory_type == 3, :] = pos_circle
        elif obj_effective_type == 1:
            pos_rel[trajectory_type == 3, :] = pos_y0
        else:
            pos_rel[trajectory_type == 3, :] = pos_z0
        pos_w = pos_rel + scene.env_origins
        
        # Set initial rotation (using same method as main loop, sim_time=0)
        rot_x_angle = rotation_speed_x * 0.0
        rot_y_angle = rotation_speed_y * 0.0
        rot_z_angle = rotation_speed_z * 0.0
        
        quat_x = math_utils.quat_from_angle_axis(
            torch.tensor([rot_x_angle], device=sim.device),
            torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
        )
        quat_y = math_utils.quat_from_angle_axis(
            torch.tensor([rot_y_angle], device=sim.device),
            torch.tensor([[0.0, 1.0, 0.0]], device=sim.device)
        )
        quat_z = math_utils.quat_from_angle_axis(
            torch.tensor([rot_z_angle], device=sim.device),
            torch.tensor([[0.0, 0.0, 1.0]], device=sim.device)
        )
        
        combined_quat = math_utils.quat_mul(quat_x, math_utils.quat_mul(quat_y, quat_z))
        quat_w = combined_quat.expand(num_envs, -1)
        
        ycb_object.write_root_link_pose_to_sim(
            torch.cat([pos_w, quat_w], dim=1)
        )
        ycb_object.write_root_link_velocity_to_sim(
            torch.zeros((num_envs, 6), device=sim.device)
        )
    
    # Warm-up: Run a few simulation steps to let the scene settle
    print("[INFO]: Running warm-up steps to initialize simulation...")
    # for _ in range(10):
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim_dt)
    
    # Perform initial camera update to get intrinsic matrices
    camera.update(dt=sim_dt)
    
    # Save camera intrinsic matrices (only needs to be done once)
    save_camera_infos(camera, env_dirs)
    print("[INFO]: Camera intrinsic matrices saved to cam_K.txt in each environment directory")
    
    loop_start_time = time.time()

    # Simulate physics
    while simulation_app.is_running() and sim_time < max_sim_time:
        # Move each object: trajectory type per env (0=circle, 1=Y back-forth, 2=Z up-down)
        for obj_id, ycb_object in ycb_objects.items():
            traj = object_trajectories[obj_id]
            c = traj["center"]
            pos_rel = torch.zeros((num_envs, 3), device=sim.device)

            # Type 0: circle on table in XY plane
            angle = traj["initial_angle"] + traj["speed"] * sim_time
            pos_circle = torch.tensor([
                c[0].item() + traj["radius"] * np.cos(angle),
                c[1].item() + traj["radius"] * np.sin(angle),
                c[2].item(),
            ], device=sim.device, dtype=torch.float32)
            pos_rel[trajectory_type == 0, :] = pos_circle

            # Type 1: straight +Y/-Y back and forth; x spaced; phase: odd start +Y→-Y, even -Y→+Y
            y_val = c[1].item() + traj["y_amplitude"] * np.sin(traj["y_omega"] * sim_time + traj["phase_type1"])
            pos_y = torch.tensor([traj["x_type1"], y_val, c[2].item()], device=sim.device, dtype=torch.float32)
            pos_rel[trajectory_type == 1, :] = pos_y

            # Type 2: constant Y, Z up and down; x spaced; same z center
            z_val = traj["z_center_type2"] + traj["z_amplitude"] * np.cos(traj["z_omega"] * sim_time)
            pos_z = torch.tensor([
                traj["x_type2"],
                traj["y_const_type2"],
                z_val,
            ], device=sim.device, dtype=torch.float32)
            pos_rel[trajectory_type == 2, :] = pos_z

            # Type 3: mixed per object — obj1→type0, obj2→type1, obj3→type2 (cycle)
            obj_effective_type = (obj_id - 1) % 3
            if obj_effective_type == 0:
                pos_rel[trajectory_type == 3, :] = pos_circle
            elif obj_effective_type == 1:
                pos_rel[trajectory_type == 3, :] = pos_y
            else:
                pos_rel[trajectory_type == 3, :] = pos_z

            # Convert to world coordinates
            pos_w = pos_rel + scene.env_origins

            # Rotation: Type 0 and 1 normal speed; Type 2 and 3 (up/down or combined) 3x faster
            rot_x = rotation_speed_x * sim_time
            rot_y = rotation_speed_y * sim_time
            rot_z = rotation_speed_z * sim_time
            quat_x = math_utils.quat_from_angle_axis(
                torch.tensor([rot_x], device=sim.device),
                torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
            )
            quat_y = math_utils.quat_from_angle_axis(
                torch.tensor([rot_y], device=sim.device),
                torch.tensor([[0.0, 1.0, 0.0]], device=sim.device)
            )
            quat_z = math_utils.quat_from_angle_axis(
                torch.tensor([rot_z], device=sim.device),
                torch.tensor([[0.0, 0.0, 1.0]], device=sim.device)
            )
            combined_quat = math_utils.quat_mul(quat_x, math_utils.quat_mul(quat_y, quat_z))
            # Type 2: 3x rotation; Type 3: only object acting as type 2 (obj3, obj6, ...) gets 3x
            scale_fast = 4.0
            quat_x2 = math_utils.quat_from_angle_axis(
                torch.tensor([scale_fast * rot_x], device=sim.device),
                torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
            )
            quat_y2 = math_utils.quat_from_angle_axis(
                torch.tensor([scale_fast * rot_y], device=sim.device),
                torch.tensor([[0.0, 1.0, 0.0]], device=sim.device)
            )
            quat_z2 = math_utils.quat_from_angle_axis(
                torch.tensor([scale_fast * rot_z], device=sim.device),
                torch.tensor([[0.0, 0.0, 1.0]], device=sim.device)
            )
            combined_quat_fast = math_utils.quat_mul(quat_x2, math_utils.quat_mul(quat_y2, quat_z2))
            use_fast = (trajectory_type == 2) | (
                (trajectory_type == 3) & (torch.full((num_envs,), (obj_id - 1) % 3 == 2, device=sim.device, dtype=torch.bool))
            )
            quat_w = torch.where(
                use_fast.unsqueeze(1),
                combined_quat_fast.expand(num_envs, -1),
                combined_quat.expand(num_envs, -1),
            )

            # Set the object position and orientation for all environments
            ycb_object.write_root_link_pose_to_sim(
                torch.cat([pos_w, quat_w], dim=1)  # [num_envs, 7]
            )
            ycb_object.write_root_link_velocity_to_sim(
                torch.zeros((num_envs, 6), device=sim.device)  # [num_envs, 6]
            )

        # Write data to sim (batch operation for all entities)
        scene.write_data_to_sim()

        # Perform simulation step
        sim.step()

        # Update object buffers (GraspObject handles bbox visualization automatically)
        scene.update(sim_dt)
        
        # Update camera (reads current state after simulation step)
        camera.update(dt=sim_dt)
        
        # Check camera data (periodically, not every step)
        _check_camera_data(camera, count, check_interval=100)

        # Update sim-time
        sim_time += sim_dt
        count += 1
        
        # Save object poses in camera frame for all objects
        save_object_poses(camera, ycb_objects, env_dirs, count, canonical_T_by_name)
        
        # Save camera images
        save_camera_images(camera, env_dirs, count)

        # Print status periodically
        if count % 100 == 0:
            for obj_id, ycb_object in ycb_objects.items():
                pos = ycb_object.data.root_pos_w[0]
                print(f"Step {count} (t={sim_time:.2f}s): Object {obj_id} position (env 0): [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
            if "rgb" in camera.data.output.keys():
                print(f"  Camera RGB shape: {camera.data.output['rgb'].shape}")
    
    loop_end_time = time.time()
    loop_duration = loop_end_time - loop_start_time
    print(f"[INFO]: Total loop duration: {loop_duration:.2f} seconds")
    # Create videos from RGB images after simulation ends
    print("\n[INFO]: Simulation complete. Creating videos from RGB images...")
    # Use 30 fps as standard video frame rate
    create_videos_from_rgb_images(env_dirs, fps=int(1/sim_dt))
    print("[INFO]: Logging complete!")


def main():
    """Main function."""
    # Initialize simulation context
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)
    
    # Set main camera view (for viewport) - side view to see camera and object
    sim.set_camera_view(eye=[-3.0, -1.0, 1.0], target=[0.0, 0.0, 1.0])
    
    # Design scene configuration
    # Set replicate_physics=False to allow different YCB objects per environment
    # When replicate_physics=True, all environments share the same USD prims, so they get the same randomly selected object
    num_objects = args_cli.num_object
    num_envs = args_cli.num_envs

    scene_cfg: InteractiveSceneCfg = create_camera_scene_cfg(
        num_objects=num_objects, 
        num_envs=num_envs, 
        env_spacing=5.0, 
        replicate_physics=False
    )
    
    # Create interactive scene from configuration
    scene = InteractiveScene(scene_cfg)
    
    # Play simulator
    sim.reset()
    
    # Now we are ready!
    print("[INFO]: Setup complete...")
    
    # Run simulator
    run_simulator(sim, scene, num_objects=num_objects)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    print(f"\033[92m[INFO]: Closing simulation app...\033[0m")
    simulation_app.close()

