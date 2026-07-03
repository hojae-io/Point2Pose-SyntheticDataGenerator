from __future__ import annotations

import os
import numpy as np
import trimesh

from extensions import POINT2POSE_SDG_ROOT_DIR

np.set_printoptions(linewidth=1000)

YCB_DATASETS_ROOT_DIR = f"{POINT2POSE_SDG_ROOT_DIR}/datasets/ycb"
YCB_BBOX_DICT = { # only those available (total of 78 objects)
    # object name                  [x, y, z]
    "v002_master_chef_can":        [0.123341, 0.090091, 0.090000],
    "v003_cracker_box":            [0.213698, 0.163296, 0.071951],
    "v004_sugar_box":              [0.176016, 0.092118, 0.045150],
    "v005_tomato_soup_can":        [0.101759, 0.067559, 0.067486],
    "v006_mustard_bottle":         [0.191360, 0.095763, 0.057686],
    "v007_tuna_fish_can":          [0.085345, 0.085334, 0.033441],
    "v008_pudding_box":            [0.112869, 0.089670, 0.038272],
    "v009_gelatin_box":            [0.089405, 0.072725, 0.029782],
    "v010_potted_meat_can":        [0.101538, 0.083455, 0.057293],
    "v011_banana":                 [0.197617, 0.069152, 0.036253],
    "v012_strawberry":             [0.046873, 0.046133, 0.042773],
    "v013_apple":                  [0.074733, 0.074615, 0.071231],
    "v014_lemon":                  [0.060048, 0.058664, 0.052495],
    "v015_peach":                  [0.063742, 0.059108, 0.057372],
    "v016_pear":                   [0.094669, 0.066260, 0.065793],
    "v017_orange":                 [0.072354, 0.071711, 0.071374],
    "v018_plum":                   [0.055663, 0.053219, 0.052667],
    "v019_pitcher_base":           [0.154831, 0.092097, 0.090000],
    "v021_bleach_cleanser":        [0.254010, 0.098434, 0.067683],
    "v022_windex_bottle":          [0.269310, 0.093809, 0.080858],
    "v024_bowl":                   [0.160999, 0.160424, 0.054673],
    "v025_mug":                    [0.105261, 0.093010, 0.081278],
    "v026_sponge":                 [0.122599, 0.087395, 0.020000],
    "v028_skillet_lid":            [0.267917, 0.267646, 0.074893],
    "v029_plate":                  [0.259970, 0.259895, 0.026456],
    "v030_fork":                   [0.254676, 0.033010, 0.020000],
    "v031_spoon":                  [0.195709, 0.041485, 0.020409],
    "v032_knife":                  [0.288095, 0.027050, 0.020000],
    "v033_spatula":                [0.310976, 0.083604, 0.032922],
    "v035_power_drill":            [0.186783, 0.184337, 0.057176],
    "v036_wood_block":             [0.206140, 0.089783, 0.089265],
    "v037_scissors":               [0.256923, 0.113650, 0.020000],
    "v038_padlock":                [0.070268, 0.053870, 0.028842],
    "v040_large_marker":           [0.128641, 0.020026, 0.020000],
    "v042_adjustable_wrench":      [0.297090, 0.085514, 0.020016],
    "v043_phillips_screwdriver":   [0.216207, 0.034132, 0.033376],
    "v044_flat_screwdriver":       [0.216152, 0.034536, 0.033509],
    "v048_hammer":                 [0.335540, 0.126372, 0.032258],
    "v050_medium_clamp":           [0.084634, 0.077233, 0.026009],
    "v051_large_clamp":            [0.164896, 0.121656, 0.036151],
    "v052_extra_large_clamp":      [0.202281, 0.165224, 0.036186],
    "v053_mini_soccer_ball":       [0.093177, 0.092267, 0.090000],
    "v054_softball":               [0.090580, 0.090351, 0.090000],
    "v055_baseball":               [0.072573, 0.072505, 0.071990],
    "v056_tennis_ball":            [0.066581, 0.066571, 0.066470],
    "v057_racquetball":            [0.055817, 0.055690, 0.055547],
    "v058_golf_ball":              [0.042567, 0.042465, 0.042401],
    "v059_chain":                  [0.274695, 0.272511, 0.024530],
    "v061_foam_brick":             [0.077524, 0.051945, 0.051170],
    "v062_dice":                   [0.021152, 0.020251, 0.020000],
    "v063a_marbles":               [0.074708, 0.072385, 0.070945],
    "v063b_marbles":               [0.034800, 0.034731, 0.034421],
    "v065a_cups":                  [0.061372, 0.057133, 0.057003],
    "v065b_cups":                  [0.063845, 0.060612, 0.060549],
    "v065c_cups":                  [0.066547, 0.064994, 0.064752],
    "v065d_cups":                  [0.070473, 0.070164, 0.068893],
    "v065e_cups":                  [0.075113, 0.075108, 0.070660],
    "v065f_cups":                  [0.080794, 0.080357, 0.072101],
    "v065g_cups":                  [0.086812, 0.086693, 0.073831],
    "v065h_cups":                  [0.091482, 0.091123, 0.074894],
    "v065i_cups":                  [0.098186, 0.097925, 0.075449],
    "v065j_cups":                  [0.102727, 0.102263, 0.075425],
    "v070a_colored_wood_blocks":   [0.105255, 0.090520, 0.090000],
    "v070b_colored_wood_blocks":   [0.025854, 0.025830, 0.025751],
    "v071_nine_hole_peg_test":     [0.152487, 0.131478, 0.040472],
    "v072a_toy_airplane":          [0.134540, 0.129298, 0.090000],
    "v072b_toy_airplane":          [0.141258, 0.139697, 0.057464],
    "v072c_toy_airplane":          [0.066647, 0.030539, 0.030516],
    "v072d_toy_airplane":          [0.066499, 0.030619, 0.030601],
    "v072e_toy_airplane":          [0.066100, 0.030648, 0.030602],
    "v073a_lego_duplo":            [0.064001, 0.032257, 0.023947],
    "v073b_lego_duplo":            [0.043217, 0.032308, 0.032216],
    "v073c_lego_duplo":            [0.064119, 0.032346, 0.023600],
    "v073d_lego_duplo":            [0.047939, 0.043266, 0.032539],
    "v073e_lego_duplo":            [0.095950, 0.043011, 0.032370],
    "v073f_lego_duplo":            [0.043346, 0.032485, 0.032313],
    "v073g_lego_duplo":            [0.302702, 0.127169, 0.059715],
    "v077_rubiks_cube":            [0.058782, 0.058131, 0.057925],
}
YCB_OBJECT_LIST = list(YCB_BBOX_DICT.keys())

# Categorize YCB objects by their level of difficulty for curriculum learning
YCB_SET_EASY = [ # enough size / symmetric
    "v002_master_chef_can",
    "v004_sugar_box",
    "v005_tomato_soup_can",
    "v006_mustard_bottle",
    "v007_tuna_fish_can",
    "v008_pudding_box",
    "v009_gelatin_box",
    "v010_potted_meat_can",
    "v013_apple",
    "v016_pear",
    "v017_orange",
    "v025_mug",
    "v052_extra_large_clamp",
    "v054_softball",
    "v055_baseball",
    "v061_foam_brick",
    "v065a_cups",
    "v065b_cups",
    "v065c_cups",
    "v065d_cups",
    "v065e_cups",
    "v065f_cups",
    "v065h_cups",
    "v065i_cups",
    "v072a_toy_airplane",
    "v077_rubiks_cube",
]

YCB_SET_MEDIUM = [ # slightly big / asymmetric
    "v003_cracker_box",
    "v011_banana",
    "v014_lemon",
    "v015_peach",
    "v018_plum",
    "v019_pitcher_base",
    "v021_bleach_cleanser",
    "v022_windex_bottle",
    "v024_bowl",
    "v033_spatula",
    "v035_power_drill",
    "v036_wood_block",
    "v038_padlock",
    "v051_large_clamp",
    "v053_mini_soccer_ball",
    "v056_tennis_ball",
    "v057_racquetball",
    "v063a_marbles",
    "v065g_cups",
    "v065j_cups",
    "v070a_colored_wood_blocks",
    "v071_nine_hole_peg_test",
    "v072b_toy_airplane",
    "v073d_lego_duplo",
    "v073e_lego_duplo",
    "v073g_lego_duplo",
]

YCB_SET_HARD = [ # too small / too thin / too big
    "v012_strawberry",
    "v026_sponge",
    "v028_skillet_lid",
    "v029_plate",
    "v030_fork",
    "v031_spoon",
    "v032_knife",
    "v037_scissors",
    "v040_large_marker",
    "v042_adjustable_wrench",
    "v043_phillips_screwdriver",
    "v044_flat_screwdriver",
    "v048_hammer",
    "v050_medium_clamp",
    "v058_golf_ball",
    "v059_chain",
    "v062_dice",
    "v063b_marbles",
    "v070b_colored_wood_blocks",
    "v072c_toy_airplane",
    "v072d_toy_airplane",
    "v072e_toy_airplane",
    "v073a_lego_duplo",
    "v073b_lego_duplo",
    "v073c_lego_duplo",
    "v073f_lego_duplo",
]

def get_ycb_bounding_box_info():
    """Compute the bounding box information for all YCB objects."""
    ycb_bounding_box_info = {}

    for object_name in YCB_OBJECT_LIST:
        mesh_path = os.path.join(YCB_DATASETS_ROOT_DIR, object_name, "google_16k", "norm_textured.obj")

        if mesh_path is None:
            raise FileNotFoundError(
                f"Mesh file not found for object '{object_name}'. "
            )

        # Load mesh
        mesh = trimesh.load(mesh_path)

        # Use all vertices (slower but more accurate for non-convex objects)
        obb = mesh.bounding_box_oriented # Minimum volume Oriented Bounding Box
    
        # Extract box properties
        extents = obb.primitive.extents  # (3,) array: [width, height, depth]
        transform = obb.primitive.transform  # (4, 4) homogeneous transform matrix

        ycb_bounding_box_info[object_name] = {
            "x": f"{extents[2]:.6f}",
            "y": f"{extents[1]:.6f}",
            "z": f"{extents[0]:.6f}",
        }

    return ycb_bounding_box_info

if __name__ == "__main__":
    bbox_dict = get_ycb_bounding_box_info()
    for object_name, bbox_info in bbox_dict.items():
        # print(f"\"{object_name}\": [{bbox_info['x']}, {bbox_info['y']}, {bbox_info['z']}]")
        formatted_name = f"\"{object_name}\":"
        print(f"    {formatted_name:<30} [{bbox_info['x']}, {bbox_info['y']}, {bbox_info['z']}],")