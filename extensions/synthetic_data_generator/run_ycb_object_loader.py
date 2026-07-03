# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Load all YCB objects on a ground plane for visualization (e.g. paper figure)."""

import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import carb
import omni

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim.spawners import UsdFileCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from extensions import POINT2POSE_SDG_ROOT_DIR
from extensions.assets.grasp_object import GraspObjectCfg

# YCB_OBJECT_LIST = [
#     "002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can",
#     "006_mustard_bottle", "007_tuna_fish_can", "008_pudding_box", "009_gelatin_box",
#     "010_potted_meat_can", "019_pitcher_base", "021_bleach_cleanser", "024_bowl",
#     "025_mug", "035_power_drill", "036_wood_block", "037_scissors", "040_large_marker",
#     "051_large_clamp", "052_extra_large_clamp", "072a_toy_airplane",
# ]
# YCB_USD_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/YCB_Video_Models/models"

from extensions.benchmarks.ycb_datasets import YCB_OBJECT_LIST, YCB_SET_EASY, YCB_SET_MEDIUM, YCB_SET_HARD

# USD layout: {POINT2POSE_SDG_ROOT_DIR}/datasets/ycb/<name>/usd/<name>.usd
YCB_USD_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/ycb"

GRID_COLS = 5
SPACING = 0.32  # closer together
Z_HEIGHT = 0.05   # drop onto ground with gravity
GROUP_GAP = 1.0  # extra spacing between category grids (meters)
# Combined easy+medium (square-ish) grid
GRID_COLS_EASY_MEDIUM = 7


@configclass
class YCBLoaderSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.11)),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
    )


def main():
    cfg = YCBLoaderSceneCfg(num_envs=1, env_spacing=1.0)

    # 1) Original whole list grid
    y_cursor = -1.0
    all_rows = (len(YCB_OBJECT_LIST) + GRID_COLS - 1) // GRID_COLS
    for i, name in enumerate(YCB_OBJECT_LIST):
        row, col = i // GRID_COLS, i % GRID_COLS
        x = col * SPACING - (GRID_COLS - 1) * SPACING / 2
        y = y_cursor + row * SPACING
        setattr(
            cfg,
            f"ycb_all_{name}",
            GraspObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/YCB_all_{name}",
                spawn=UsdFileCfg(
                    usd_path=f"{YCB_USD_DIR}/{name}/usd/{name}.usd",
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                ),
                init_state=GraspObjectCfg.InitialStateCfg(pos=(x, y, Z_HEIGHT)),
            ),
        )

    # advance y cursor for grouped grids (leave extra gap after the big grid)
    y_cursor = y_cursor + all_rows * SPACING + GROUP_GAP * 2.0

    # 2) Category grids (easy/medium/hard) separated with GROUP_GAP
    groups = [("easy", YCB_SET_EASY), ("medium", YCB_SET_MEDIUM), ("hard", YCB_SET_HARD)]
    # place groups along +y, each as its own grid
    for group_name, names in groups:
        if len(names) == 0:
            continue
        rows = (len(names) + GRID_COLS - 1) // GRID_COLS
        # group origin in y; add gap after each group
        group_y0 = y_cursor

        for i, name in enumerate(names):
            row, col = i // GRID_COLS, i % GRID_COLS
            x = col * SPACING - (GRID_COLS - 1) * SPACING / 2
            y = group_y0 + row * SPACING
            setattr(
                cfg,
                f"ycb_{group_name}_{name}",
                GraspObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/YCB_{group_name}_{name}",
                    spawn=UsdFileCfg(
                        usd_path=f"{YCB_USD_DIR}/{name}/usd/{name}.usd",
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                    ),
                    init_state=GraspObjectCfg.InitialStateCfg(pos=(x, y, Z_HEIGHT)),
                ),
            )

        # advance y cursor for next group
        y_cursor = group_y0 + rows * SPACING + GROUP_GAP

    # 3) Easy + Medium together (square-ish grid, e.g. 8x8)
    easy_medium = list(YCB_SET_EASY) + list(YCB_SET_MEDIUM)
    # Keep stable order, drop duplicates if any.
    easy_medium = list(dict.fromkeys(easy_medium))
    if len(easy_medium) > 0:
        print("[INFO] EASY + MEDIUM objects (in order):")
        for i, name in enumerate(easy_medium):
            print(f"  {i:02d}: {name}")
    if len(easy_medium) > 0:
        cols = GRID_COLS_EASY_MEDIUM
        rows = (len(easy_medium) + cols - 1) // cols
        group_y0 = y_cursor + GROUP_GAP
        for i, name in enumerate(easy_medium):
            row, col = i // cols, i % cols
            x = col * SPACING - (cols - 1) * SPACING / 2
            y = group_y0 + row * SPACING
            setattr(
                cfg,
                f"ycb_easy_medium_{name}",
                GraspObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/YCB_easy_medium_{name}",
                    spawn=UsdFileCfg(
                        usd_path=f"{YCB_USD_DIR}/{name}/usd/{name}.usd",
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=False, disable_gravity=False
                        ),
                    ),
                    init_state=GraspObjectCfg.InitialStateCfg(pos=(x, y, Z_HEIGHT)),
                ),
            )
        y_cursor = group_y0 + rows * SPACING + GROUP_GAP

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01))
    scene = InteractiveScene(cfg)
    sim.reset()

    # Keyboard: press 'X' to save a viewport screenshot.
    screenshot_dir = Path(POINT2POSE_SDG_ROOT_DIR) / "screenshots"
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    appwindow = omni.appwindow.get_default_app_window()
    input_iface = carb.input.acquire_input_interface()
    keyboard = appwindow.get_keyboard()

    def _take_screenshot() -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = screenshot_dir / f"ycb_loader_{ts}.png"
        try:
            # Prefer viewport utility helpers if available.
            import omni.kit.viewport.utility as vp_utils  # type: ignore

            vw = None
            if hasattr(vp_utils, "get_active_viewport_window"):
                vw = vp_utils.get_active_viewport_window()
            if vw is not None and hasattr(vw, "viewport_api") and hasattr(vp_utils, "capture_viewport_to_file"):
                vp_utils.capture_viewport_to_file(vw.viewport_api, str(out))
            elif hasattr(vp_utils, "get_active_viewport") and hasattr(vp_utils, "capture_viewport_to_file"):
                vp = vp_utils.get_active_viewport()
                vp_utils.capture_viewport_to_file(vp, str(out))
            else:
                raise RuntimeError("No supported viewport capture API found.")
            print(f"[INFO] Screenshot saved: {out}")
        except Exception as e:
            print(f"[WARN] Failed to take screenshot: {e}")

    def _on_keyboard_event(event, *_, **__) -> bool:
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if getattr(event.input, "name", "") == "X":
                _take_screenshot()
        return True

    keyboard_sub = input_iface.subscribe_to_keyboard_events(keyboard, _on_keyboard_event)
    while simulation_app.is_running():
        sim.step()
        scene.update(sim.get_physics_dt())
    input_iface.unsubscribe_from_keyboard_events(keyboard, keyboard_sub)
    simulation_app.close()


if __name__ == "__main__":
    main()
