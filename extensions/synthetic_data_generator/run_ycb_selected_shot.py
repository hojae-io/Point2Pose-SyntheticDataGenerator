# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Load a fixed set of 7 YCB objects, view them from one camera angle, and save a screenshot.

This is a standalone companion to ``run_ycb_object_loader.py`` (which is left
unchanged). It spawns only the selected objects in a row, points a single camera
at them from a fixed angle, lets them settle, then renders and writes one PNG.

.. code-block:: bash

    # headless one-shot render (writes screenshots/ycb_selected_<ts>.png)
    python extensions/synthetic_data_generator/run_ycb_selected_shot.py --enable_cameras --headless
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Render a fixed set of YCB objects from one camera angle.")
parser.add_argument("--settle_steps", type=int, default=250, help="Physics steps to let objects settle before the shot.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# The camera sensor needs cameras enabled.
if not args.enable_cameras:
    args.enable_cameras = True
simulation_app = AppLauncher(args).app

"""Rest follows (after the app is up)."""

import numpy as np
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim.spawners import UsdFileCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

from extensions import POINT2POSE_SDG_ROOT_DIR
from extensions.assets.grasp_object import GraspObjectCfg
from extensions.synthetic_data_generator.utils import quat_from_look_at

import torch

# ---------------------------------------------------------------------------
# The 7 objects to show (dataset uses a "v" prefix: datasets/ycb/<name>/usd/<name>.usd)
# ---------------------------------------------------------------------------
SELECTED_OBJECTS = [
    "v002_master_chef_can",
    "v004_sugar_box",
    "v005_tomato_soup_can",
    "v010_potted_meat_can",
    "v019_pitcher_base",
    "v037_scissors",
    "v072a_toy_airplane",
]

YCB_USD_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/ycb"

# Layout: a 3-row grid, 2 / 3 / 3 objects per row (7 objects fill 2 / 3 / 2),
# centered on the origin. Rows run along +Y (depth), columns along X.
ROW_COUNTS = [2, 3, 3]
COL_SPACING = 0.26   # X spacing within a row
ROW_SPACING = 0.26   # Y spacing between rows
DROP_HEIGHT = 0.12   # spawn a little above the ground and let them settle

# Camera pose: fixed, elevated front angle looking down at the grid center.
# Raised a bit and pulled in slightly vs. a flat front view, for a gentle
# top-down tilt that reveals all three rows.
CAM_POS = (0.0, -1.9, 1.45)
CAM_LOOK_AT = (0.0, 0.0, 0.05)
CAM_WIDTH = 1600
CAM_HEIGHT = 1000


@configclass
class SelectedYCBSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
    )
    # A key light for nicer shading of the shot.
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.877, 0.325, -0.325, 0.0)),
    )
    # Single camera at a fixed angle looking at the row.
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ShotCamera",
        height=CAM_HEIGHT,
        width=CAM_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.05, 1.0e5)),
        offset=CameraCfg.OffsetCfg(
            pos=CAM_POS,
            rot=tuple(quat_from_look_at(torch.tensor(CAM_POS), torch.tensor(CAM_LOOK_AT)).tolist()),
            convention="ros",
        ),
    )


def main():
    cfg = SelectedYCBSceneCfg(num_envs=1, env_spacing=1.0)

    n = len(SELECTED_OBJECTS)
    n_rows = len(ROW_COUNTS)
    idx = 0
    for r, count in enumerate(ROW_COUNTS):
        if idx >= n:
            break
        in_row = min(count, n - idx)  # last row may hold fewer than its nominal count
        y = (r - (n_rows - 1) / 2.0) * ROW_SPACING
        for c in range(in_row):
            name = SELECTED_OBJECTS[idx]
            idx += 1
            x = (c - (in_row - 1) / 2.0) * COL_SPACING  # center each row on its own count
            setattr(
                cfg,
                f"ycb_{name}",
                GraspObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/YCB_{name}",
                    spawn=UsdFileCfg(
                        usd_path=f"{YCB_USD_DIR}/{name}/usd/{name}.usd",
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                    ),
                    init_state=GraspObjectCfg.InitialStateCfg(pos=(x, y, DROP_HEIGHT)),
                ),
            )

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01))
    scene = InteractiveScene(cfg)
    sim.reset()

    print(f"[INFO] Spawned {n} objects: {', '.join(SELECTED_OBJECTS)}", flush=True)

    # Let the objects settle under gravity.
    for _ in range(args.settle_steps):
        sim.step()
        scene.update(sim.get_physics_dt())

    # A few extra rendered steps so the camera holds a fresh, settled frame.
    camera = scene["camera"]
    for _ in range(3):
        sim.step()
        scene.update(sim.get_physics_dt())

    # Capture and save the camera RGB (env 0).
    screenshot_dir = Path(POINT2POSE_SDG_ROOT_DIR) / "screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = screenshot_dir / f"ycb_selected_{ts}.png"

    rgb = camera.data.output["rgb"]
    if rgb is None or rgb.shape[0] == 0:
        print("[WARN] Camera produced no RGB data; nothing saved.", flush=True)
    else:
        img = rgb[0].detach().cpu().numpy()
        if img.shape[-1] == 4:  # drop alpha
            img = img[..., :3]
        Image.fromarray(img.astype(np.uint8)).save(out)
        print(f"[INFO] Screenshot saved: {out}  ({img.shape[1]}x{img.shape[0]})", flush=True)

    # The screenshot is written to disk. Isaac Sim's `simulation_app.close()`
    # reliably *hangs* on headless shutdown, so we deliberately skip it and force
    # an immediate process exit. Killing the process tears down the CUDA context
    # and releases the kit/kvdb lock, leaving the machine clean for the next run.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
