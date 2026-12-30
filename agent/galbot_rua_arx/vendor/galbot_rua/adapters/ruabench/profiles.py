"""Official 4-Embodiment Profiles for RUABench (dispatched strictly from `self.embodiment`).

Zero task-ID hardcoding: every physical constraint derives strictly from the official robot
morphology reported by RUABench (`panda_gripper`, `dual_arx5_gripper`, `fr3_sharpa`, `dual_arx5_sharpa`).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RUABenchEmbodimentProfile:
    embodiment: str
    is_bimanual: bool
    is_dexterous: bool
    z_max_m: float
    q_down_wxyz: tuple[float, float, float, float]
    grasp_z_offset_m: float
    default_hover_m: float
    default_contact_force_n: float
    prompt_contract: str


PANDA_GRIPPER_PROFILE = RUABenchEmbodimentProfile(
    embodiment="panda_gripper",
    is_bimanual=False,
    is_dexterous=False,
    z_max_m=1.45,
    q_down_wxyz=(0.0, 1.0, 0.0, 0.0),
    grasp_z_offset_m=0.0,
    default_hover_m=0.14,
    default_contact_force_n=10.0,
    prompt_contract=(
        "EMBODIMENT CONTRACT (`panda_gripper`): Single 7-DoF Panda arm with parallel gripper.\n"
        "- Top-down grasp quat `[0, 1, 0, 0]` (rotate 90 deg `[0, 0.7071, 0.7071, 0]` to pinch moving bowl rims).\n"
        "- Pass `gripper=robo.OPEN` directly in approach `move_pose(...)` instead of standalone `set_gripper(OPEN)`.\n"
        "- Use `robo.pick_and_place()` / `robo.intercept_and_place()` / `robo.clear_obstacle()` cleanly; NEVER call `finish()` until EVERY required item/sub-goal is verified complete."
    ),
)

DUAL_ARX5_GRIPPER_PROFILE = RUABenchEmbodimentProfile(
    embodiment="dual_arx5_gripper",
    is_bimanual=True,
    is_dexterous=False,
    z_max_m=1.14,
    q_down_wxyz=(0.7071, 0.0, 0.7071, 0.0),
    grasp_z_offset_m=0.125,
    default_hover_m=0.09,
    default_contact_force_n=8.0,
    prompt_contract=(
        "EMBODIMENT CONTRACT (`dual_arx5_gripper`): Dual 6-DoF ARX5 arms (`left` owns `y >= -0.02`, `right` owns `y <= +0.02` via `robo.best_arm(xyz)` — never cross arms across centerline!).\n"
        "- TOP-DOWN QUAT: `q_down = [0.7071, 0.0, 0.7071, 0.0]` (`link6` grasp height = `surface_z + 0.125 m`; NEVER below `surface_z + 0.115 m`!).\n"
        "- VERTICAL CEILING: `q_down` ONLY reaches `z <= 1.14 m` (stay `z <= 1.14 m`, NEVER `z >= 1.18 m`; use horizontal `q_fwd = [1, 0, 0, 0]` for elevated handles).\n"
        "- ZERO-COST GRIPPER OPEN: ARX5 grippers already start open (`0.088 m`, or half-open `0.045 m`). NEVER burn a Turn-0 cell calling standalone `set_gripper(OPEN)` or only `back_project`/`show()` — pass `gripper=robo.OPEN` inside `move_pose(...)` and EXECUTE your first physical pick/approach in Turn 0!\n"
        "- FAST WINDOW EXECUTION: On moving conveyor containers/boxes/kits, pick the FIRST static table part in Turn 0 while the container glides into reach, then track & drop into the moving container (use `robo.pick_and_place()` / `robo.intercept_and_place()` with `arm_id=robo.best_arm(xyz)`!)."
    ),
)

FR3_SHARPA_PROFILE = RUABenchEmbodimentProfile(
    embodiment="fr3_sharpa",
    is_bimanual=False,
    is_dexterous=True,
    z_max_m=1.40,
    q_down_wxyz=(0.0, 1.0, 0.0, 0.0),
    grasp_z_offset_m=0.0,
    default_hover_m=0.15,
    default_contact_force_n=3.0,
    prompt_contract=(
        "EMBODIMENT CONTRACT (`fr3_sharpa`): Single 7-DoF FR3 arm + 20-DoF Sharpa dexterous hand.\n"
        "- ALWAYS compute wrist pose via `robo.hand_quat(...)` and align thumb-index pinch center via `robo.hand_geometry()['pinch_offset_from_tool_m']`.\n"
        "- Keep `max_contact_force_n` gentle (**`2.5–4.5 N`**, NEVER `>= 8 N` near tightly-packed neighbors/books/stamps!) and NEVER pass negative `grasp_dz` (`pinch_center_m` is already exact fingertip contact); ALWAYS lift `>= +0.12 m` vertically clear BEFORE lateral transit.\n"
        "- ACT ON TURN 0: Call `robo.pick_and_place(..., grasp_style='pinch', max_contact_force_n=3.0)` or `robo.intercept_and_place(...)` directly in Turn 0 (`_surface_to_tool_xyz` auto-rotates `pinch_offset_from_tool_m` into `q_pick` + tactile verification + reach-entry wait + fast 1x substeps!)."
    ),
)

DUAL_ARX5_SHARPA_PROFILE = RUABenchEmbodimentProfile(
    embodiment="dual_arx5_sharpa",
    is_bimanual=True,
    is_dexterous=True,
    z_max_m=1.14,
    q_down_wxyz=(0.7071, 0.0, 0.7071, 0.0),
    grasp_z_offset_m=0.125,
    default_hover_m=0.10,
    default_contact_force_n=2.4,
    prompt_contract=(
        "EMBODIMENT CONTRACT (`dual_arx5_sharpa`): Dual 6-DoF ARX5 arms + dual 20-DoF Sharpa dexterous hands (`left` owns `y >= -0.02`, `right` owns `y <= +0.02` — never cross arms across centerline!).\n"
        "- Stay strictly `z <= 1.14 m`; compute wrist orientation with `robo.hand_quat(approach_dir=[0,0,-1], jaw_dir=[1,0,0], arm_id=a)` "
        "and align exact thumb-index contact using `robo.hand_geometry(a)['pinch_offset_from_tool_m']`.\n"
        "- FRAGILE-SAFE DESCENT, LIFT & PINCH: Always pre-shape `'pinch_pregrasp'` at hover `+0.10 m` BEFORE descending vertically, NEVER pass negative `grasp_dz` (clamped `>= 0.0` so fragile shells/glass never crush!), grasp fragile items with gentle `grasp_hand('pinch', max_contact_force_n=2.2..2.6)` (NEVER `power` 6.0 N!), "
        "and lift `>= +0.08 m` vertically clear BEFORE lateral transit so tall containers never tip.\n"
        "- ACT ON TURN 0: Prefer `robo.pick_and_place(..., grasp_style='pinch', max_contact_force_n=2.4, arm_id=a)` directly in Turn 0; NEVER waste Turn 0 on 0-motion inspection."
    ),
)


def resolve_ruabench_profile(embodiment: str) -> RUABenchEmbodimentProfile:
    e = str(embodiment or "panda_gripper").strip().lower()
    if "dual" in e and "sharpa" in e:
        return DUAL_ARX5_SHARPA_PROFILE
    if "sharpa" in e or "fr3" in e:
        return FR3_SHARPA_PROFILE
    if "dual" in e or "arx5" in e:
        return DUAL_ARX5_GRIPPER_PROFILE
    return PANDA_GRIPPER_PROFILE


__all__ = [
    "DUAL_ARX5_GRIPPER_PROFILE",
    "DUAL_ARX5_SHARPA_PROFILE",
    "FR3_SHARPA_PROFILE",
    "PANDA_GRIPPER_PROFILE",
    "RUABenchEmbodimentProfile",
    "resolve_ruabench_profile",
]
