"""Paths and names for our biped ('badboy'). The model and gait table live in biped/sim, made by cad/export_sim.py
and sim/gait_grid.py, so the training copy can never drift from the CAD."""
from pathlib import Path

BIPED_ROOT = Path(__file__).resolve().parents[4]          # .../biped
SIM = BIPED_ROOT / "sim"
XMLS = {"flat_terrain": SIM / "biped.xml", "flat_terrain_backlash": SIM / "biped_backlash.xml"}
GAIT_TABLE = SIM / "gait_grid.npz"


def task_to_xml(task: str) -> Path:
    return XMLS[task]


JOINTS = ["l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle",
          "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle"]
FEET_GEOMS = ["l_foot_col", "r_foot_col"]
FEET_SITES = ["l_foot_site", "r_foot_site"]
BAD_CONTACT_GEOMS = ["torso_col", "l_thigh_col", "r_thigh_col", "l_shin_col", "r_shin_col"]   # floor touch = fall
ROOT_BODY = "torso"
