# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import omni.usd
from pxr import Sdf

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets.rigid_object import RigidObject
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import normalize, quat_from_angle_axis

from extensions.benchmarks.ycb_datasets import YCB_BBOX_DICT

if TYPE_CHECKING:
    from .grasp_object_cfg import GraspObjectCfg


class GraspObject(RigidObject):
    """Grasp object asset class with optional bounding box visualization.
    
    This class extends RigidObject and adds automatic bounding box visualization
    when debug visualization is enabled via set_debug_vis(True).
    """

    cfg: GraspObjectCfg
    """Configuration instance for the grasp object."""

    def __init__(self, cfg: GraspObjectCfg):
        """Initialize the grasp object.

        Args:
            cfg: A configuration instance.
        """
        super().__init__(cfg)
        
        # Internal state for bbox visualization
        self._scale_factors: torch.Tensor | None = None
        self._bbox_dims: torch.Tensor | None = None
        self._circumradius: torch.Tensor | None = None
        self._object_names: list[str | None] | None = None
        self._marker_id_bbox_line = 0

    @property
    def scale_factors(self) -> torch.Tensor:
        """Scale factors for the grasp object. Shape is (num_instances, 3)."""
        return self._scale_factors

    @property
    def bbox_dims(self) -> torch.Tensor:
        """Bounding box dimensions for the grasp object. Shape is (num_instances, 3)."""
        return self._bbox_dims

    @property
    def circumradius(self) -> torch.Tensor:
        """Circumradius for the grasp object. Shape is (num_instances,)."""
        return self._circumradius

    @property
    def object_names(self) -> list[str | None] | None:
        """YCB object id per env instance (from USD path), if :meth:`_init_bbox_data` ran."""
        return self._object_names

    def _initialize_impl(self):
        """Initialize the grasp object and complete bbox data setup if needed."""
        # Call parent initialization first (this sets up _root_physx_view)
        super()._initialize_impl()
        
        # Initialize scale factors now that _root_physx_view exists
        if self._scale_factors is None:
            self._scale_factors = torch.ones((self.num_instances, 3), device=self.device)
        
        # Complete bbox data initialization if debug_vis is enabled but data not initialized yet
        if (self._bbox_dims is None or self._object_names is None):
            self._init_bbox_data()

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set debug visualization into visualization objects.
        
        Args:
            debug_vis: Whether to enable debug visualization.
        """
        if debug_vis:
            self._visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
        else:
            self._visualizer = None

    def _debug_vis_callback(self, event):
        """Callback for debug visualization.
        
        This function updates the bounding box visualization each frame.
        
        Args:
            event: The post-update event from the simulation.
        """
        if self._visualizer is None or self._bbox_dims is None:
            return
        
        try:
            # Get object pose
            pos_w = self.data.root_link_pos_w  # [num_envs, 3]
            quat_w = self.data.root_link_quat_w  # [num_envs, 4]
            rot_w = math_utils.matrix_from_quat(quat_w)  # [num_envs, 3, 3]
            
            # Compute bounding box vertices for each environment
            vertices_list = []
            valid_env_mask = []
            num_envs = pos_w.shape[0]
            
            for env_id in range(num_envs):
                # Skip if no valid bbox dims for this environment
                has_valid_bbox = not torch.all(self._bbox_dims[env_id] == 0)
                valid_env_mask.append(has_valid_bbox)
                
                if has_valid_bbox:
                    bbox_dims_env = self._bbox_dims[env_id]  # (3,)
                    vertices_env = self._compute_bbox_vertices(
                        pos_w[env_id:env_id+1], 
                        rot_w[env_id:env_id+1], 
                        bbox_dims_env
                    )  # (1, 8, 3)
                    vertices_list.append(vertices_env[0])  # (8, 3)
                else:
                    # Create dummy vertices (will be filtered out later)
                    vertices_list.append(torch.zeros(8, 3, device=self.device))
            
            if not any(valid_env_mask):
                return
            
            vertices = torch.stack(vertices_list, dim=0)  # [num_envs, 8, 3]
            
            # Compute edges
            edge_starts, edge_ends = self._compute_bbox_edges(vertices)  # [num_envs * 12, 3]
            
            # Filter out edges from invalid environments
            valid_edges_mask = []
            for env_id in range(num_envs):
                if valid_env_mask[env_id]:
                    valid_edges_mask.extend([True] * 12)
                else:
                    valid_edges_mask.extend([False] * 12)
            
            valid_edges_mask = torch.tensor(valid_edges_mask, device=self.device, dtype=torch.bool)
            edge_starts = edge_starts[valid_edges_mask]
            edge_ends = edge_ends[valid_edges_mask]
            
            if edge_starts.size(0) == 0:
                return
            
            # Compute connecting lines
            lines_pos, lines_quat, lines_length = self._get_connecting_lines(edge_starts, edge_ends)
            
            # Prepare scales (scale z-axis to line length)
            line_scales = torch.ones(lines_pos.size(0), 3, device=self.device)
            line_scales[:, 2] = lines_length
            
            # Prepare marker indices (all are bbox_line)
            marker_indices = torch.full(
                (lines_pos.size(0),), 
                self._marker_id_bbox_line, 
                dtype=torch.long, 
                device=self.device
            )
            
            # Update visualization
            self._visualizer.visualize(
                translations=lines_pos,
                orientations=lines_quat,
                scales=line_scales,
                marker_indices=marker_indices,
            )
            
        except Exception as e:
            print(f"Warning: Could not update bounding box visualization: {e}")

    def _init_bbox_data(self):
        """Initialize bounding box data (object names and dimensions) per environment."""
        try:
            # Get object names for each environment
            self._object_names = self._get_object_names_per_env()
            
            # Get bounding box dimensions for each environment
            num_envs = self.num_instances
            self._bbox_dims = torch.zeros((num_envs, 3), device=self.device)
            self._circumradius = torch.zeros((num_envs,), device=self.device)
            
            for env_id, object_name in enumerate(self._object_names):
                if object_name is not None and object_name in YCB_BBOX_DICT:
                    bbox_dims = YCB_BBOX_DICT[object_name]
                    self._bbox_dims[env_id] = 0.5 * self._scale_factors[env_id] * \
                                                torch.tensor(bbox_dims, device=self.device)
                elif hasattr(self.cfg.spawn, "size"): # directly spawned cuboid
                    bbox_dims = self.cfg.spawn.size
                    self._bbox_dims[env_id] = 0.5 * self._scale_factors[env_id] * \
                                                torch.tensor(bbox_dims, device=self.device)
                else:
                    if object_name is not None:
                        print(f"Warning: YCB object '{object_name}' not found in YCB_BBOX_DICT for env_{env_id}.")
                    self._bbox_dims[env_id] = torch.zeros(3, device=self.device)
                # Compute circumradius
                self._circumradius[env_id] = torch.linalg.norm(self._bbox_dims[env_id])
            
        except Exception as e:
            print(f"Warning: Could not initialize bounding box data: {e}")
            self._bbox_dims = None
            self._circumradius = None
            self._object_names = None

    def _get_object_names_per_env(self) -> list[str | None]:
        """Get object name for each environment using prim stack.
        
        Returns:
            List of object names, one per environment. Returns None for each env if object is not available.
        """
        try:
            stage = omni.usd.get_context().get_stage()
            prim_paths = sim_utils.find_matching_prim_paths(self.cfg.prim_path)
            
            object_names = []
            num_envs = self.num_instances
            
            with Sdf.ChangeBlock():
                for prim_path in prim_paths:
                    prim = stage.GetPrimAtPath(prim_path)
                    if prim.IsValid():
                        stack = prim.GetPrimStack()
                        if len(stack) > 1:
                            # Get the layer identifier (USD file path)
                            object_file = stack[1].layer.identifier
                            
                            # Extract object name from path like ".../v051_large_clamp/usd/v051_large_clamp.usd"
                            # The object name is the directory name before "usd"
                            path_parts = object_file.split('/')
                            object_name = None
                            for i, part in enumerate(path_parts):
                                if part == 'usd' and i > 0:
                                    # Get the directory before "usd"
                                    object_name = path_parts[i-1]
                                    break
                            
                            # Fallback: extract from filename
                            if not object_name:
                                filename = os.path.basename(object_file)
                                if filename.endswith('.usd'):
                                    object_name = filename.replace('.usd', '')
                            
                            object_names.append(object_name)
                        else:
                            object_names.append(None)
                    else:
                        object_names.append(None)
            
            # Ensure we have the right number of names (should match num_envs)
            if len(object_names) != num_envs:
                print(f"Warning: Found {len(object_names)} objects but expected {num_envs} environments.")
                # Pad with None if needed
                while len(object_names) < num_envs:
                    object_names.append(None)
                # Truncate if too many
                object_names = object_names[:num_envs]
            
            return object_names
            
        except Exception as e:
            print(f"Error getting object names per environment: {e}")
            return [None] * self.num_instances

    def _compute_bbox_vertices(
        self,
        pos: torch.Tensor, 
        rot: torch.Tensor, 
        bbox_dims: torch.Tensor
    ) -> torch.Tensor:
        """Compute the 8 vertices of a bounding box.
        
        Args:
            pos: Center position of the bounding box. Shape is (num_envs, 3).
            rot: Rotation matrix of the bounding box. Shape is (num_envs, 3, 3).
            bbox_dims: Half-dimensions of the bounding box [x, y, z]. Shape is (3,).
        
        Returns:
            vertices: The 8 vertices of the bounding box. Shape is (num_envs, 8, 3).
        """
        num_envs = pos.shape[0]
        
        # Define local vertices (in object frame) - 8 corners of the box
        # bbox_dims is half-size, so we use ±1 to get corners
        local_vertices = torch.tensor([
            [-1, -1, -1],  # 0: bottom-left-back
            [ 1, -1, -1],  # 1: bottom-right-back
            [ 1,  1, -1],  # 2: top-right-back
            [-1,  1, -1],  # 3: top-left-back
            [-1, -1,  1],  # 4: bottom-left-front
            [ 1, -1,  1],  # 5: bottom-right-front
            [ 1,  1,  1],  # 6: top-right-front
            [-1,  1,  1],  # 7: top-left-front
        ], device=self.device, dtype=torch.float32)  # [8, 3]
        
        # Scale by bbox_dims
        local_vertices = local_vertices * bbox_dims.unsqueeze(0)  # [8, 3]
        
        # Transform to world frame: vertices_w = pos + rot @ vertices_l
        vertices = torch.zeros((num_envs, 8, 3), device=self.device)
        for i in range(8):
            vertices[:, i, :] = pos + torch.matmul(rot, local_vertices[i].unsqueeze(0).unsqueeze(-1)).squeeze(-1)
        
        return vertices
    
    def _compute_bbox_edges(self, vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the 12 edges of a bounding box from its 8 vertices.
        
        Args:
            vertices: The 8 vertices of the bounding box. Shape is (num_envs, 8, 3).
        
        Returns:
            edge_starts: Start positions of edges. Shape is (num_envs * 12, 3).
            edge_ends: End positions of edges. Shape is (num_envs * 12, 3).
        """
        num_envs = vertices.shape[0]
        
        # Define edge connections (12 edges of a box)
        # Each edge connects two vertices
        edge_indices = torch.tensor([
            [0, 1], [1, 2], [2, 3], [3, 0],  # Bottom face (4 edges)
            [4, 5], [5, 6], [6, 7], [7, 4],  # Top face (4 edges)
            [0, 4], [1, 5], [2, 6], [3, 7],  # Vertical edges (4 edges)
        ], device=self.device, dtype=torch.long)  # [12, 2]
        
        # Extract edge starts and ends
        edge_starts = vertices[:, edge_indices[:, 0], :]  # [num_envs, 12, 3]
        edge_ends = vertices[:, edge_indices[:, 1], :]    # [num_envs, 12, 3]
        
        # Flatten across environments
        edge_starts = edge_starts.view(num_envs * 12, 3)  # [num_envs * 12, 3]
        edge_ends = edge_ends.view(num_envs * 12, 3)      # [num_envs * 12, 3]
        
        return edge_starts, edge_ends
    
    def _get_connecting_lines(
        self, 
        start_pos: torch.Tensor, 
        end_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute positions, orientations, and lengths of connecting lines.
        
        Args:
            start_pos: Start positions. Shape is (N, 3).
            end_pos: End positions. Shape is (N, 3).
        
        Returns:
            positions: Midpoint positions. Shape is (N, 3).
            orientations: Quaternion orientations. Shape is (N, 4).
            lengths: Line lengths. Shape is (N,).
        """
        direction = end_pos - start_pos
        lengths = torch.norm(direction, dim=-1)
        positions = (start_pos + end_pos) / 2
        
        # Default direction (along z-axis for cylinder)
        default_direction = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(start_pos.size(0), -1)
        
        # Normalize direction vector
        direction_norm = normalize(direction)
        
        # Calculate rotation from default direction to target direction
        rotation_axis = torch.linalg.cross(default_direction, direction_norm)
        rotation_axis_norm = torch.norm(rotation_axis, dim=-1)
        
        # Handle case where vectors are parallel
        mask = rotation_axis_norm > 1e-6
        rotation_axis = torch.where(
            mask.unsqueeze(-1),
            normalize(rotation_axis),
            torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(start_pos.size(0), -1),
        )
        
        # Calculate rotation angle
        cos_angle = torch.sum(default_direction * direction_norm, dim=-1)
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        angle = torch.acos(cos_angle)
        orientations = quat_from_angle_axis(angle, rotation_axis)
        
        return positions, orientations, lengths
