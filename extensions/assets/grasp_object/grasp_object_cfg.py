# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.assets.rigid_object import RigidObjectCfg
import isaaclab.sim as sim_utils

from .grasp_object import GraspObject

BBOX_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/bbox",
    markers={
        "bbox_line": sim_utils.CylinderCfg(
            radius=0.0015,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.0, 1.0, 0.0),
                metallic=0.0,
                roughness=1.0,
            ),
        ),
    },
)

@configclass
class GraspObjectCfg(RigidObjectCfg):
    """Configuration for a graspable object with optional bounding box visualization.
    
    This configuration extends RigidObjectCfg and adds visualization options for debugging.
    When debug_vis=True, the object will automatically visualize its bounding box.
    """

    class_type: type = GraspObject

    visualizer_cfg: VisualizationMarkersCfg = BBOX_MARKER_CFG
    """The configuration object for the visualization markers. Defaults to BBOX_MARKER_CFG.
    
    Note:
        This attribute is only used when debug visualization is enabled.
    """