"""Losslessly Merged 4-Morphology Hardware Profiles for RoboColiseum II.

Unifies the 4 champion tracks strictly via official hardware morphology (`EmbodimentProfile`)
with ZERO task-name hardcoding:
  - `dex`    (`profile.is_dexterous`)        <- exact `cf79f6d` (Dex-v16 champion)
  - `wbc`    (`profile.has_chassis`)         <- exact `7697d17` (WBC-v23 champion)
  - `fine`   (`profile.kinematics_key == "G2_crsB_90d"`) <- exact `7e5bf40` (Fine-v24 champion)
  - `crsemb` (all other fixed-base grippers) <- exact `3e58739` (Crsemb-v22 champion)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProfileRuntimeConfig:
    group: str  # "fine" | "wbc" | "crsemb" | "dex"
    enable_contact_lag: bool
    contact_lag_mm: float
    contact_lag_zoom_mm: float
    finish_audit_max_rows: int
    blind_critic_max_rows: int
    blind_critic_max_rejects: int
    include_contact_lag_prompt_note: bool
    include_precision_insert_tools_in_prompt: bool
    extra_prompt_guidance: str = ""
    blind_critic_extra_rules: str = ""
    gripper_latch_steps: int = 8
    term_rows: int = 540


def get_profile_runtime_config(profile: Any) -> ProfileRuntimeConfig:
    """Resolve exact orthogonal hardware-morphology runtime config from `EmbodimentProfile`."""
    # 1. Dex Track (`cf79f6d` — 20-DoF Wuji Dexterous Hands)
    if bool(getattr(profile, "is_dexterous", False)):
        return ProfileRuntimeConfig(
            group="dex",
            enable_contact_lag=False,
            contact_lag_mm=9999.0,
            contact_lag_zoom_mm=9999.0,
            finish_audit_max_rows=450,
            blind_critic_max_rows=0,
            blind_critic_max_rejects=0,
            include_contact_lag_prompt_note=False,
            include_precision_insert_tools_in_prompt=False,
            term_rows=390,
            extra_prompt_guidance=(
                "  - **20-DoF Dexterous Hand Precision — Lean First-Principles + PBW Discipline**:\n"
                "    - *Calibrated 3D + 0-Dispatch 5-Finger Preview*: ALL 3 cameras (`head`, `hand_left`, `hand_right`) have exact URDF-FK calibration (`triangulate()`, `ray_to_z()`, `xyz_to_rc()`). Query `robo.finger_tips(arm, pose='wrap'|'pinch'|'flat', opening=..., camera='head')` (0 dispatches, NEVER call `set_hand` just to inspect!) and use `robo.move_finger_tip(arm, 'index'|'thumb', target_xyz, ...)` for exact finger-pad landing.\n"
                "    - *Thick 1-Chunk Stages (Protect Eq. 8 PBW)*: Combine each full sub-task (`hover -> descend -> grasp/thread/fold/place -> hold(4) -> lift`) into **ONE `flush()` (`80–180` rows/dispatch, NEVER 15-row micro-nudges!)** so `dispatches << baseline` (`factor = 1.0`). Check `[HAND_CONTACT]` vs `[HAND_EMPTY]` before lifting; keep `>= 100 mm` separation between dual arms.\n"
                "    - *Level Seating, Preload & Hover-Stabilize*: Keep `palm='down'` level when seating lids/bowls (`open 'flat'`, optional `-5 mm` press, lift clear). For wide two-hand box carries, clamp inward palms with `+1.5–2.5 cm` preload (`contact=True`, `hold(4)`), lift `+20–25 cm`, carry over destination, **`robo.hold(35)` in mid-air BEFORE lowering**, then release clear.\n"
                "    - *Specialized Hardware Primitives*: `robo.rotate_wrist(arm, delta_deg)` for 0-drift single-axis twisting; `ballistic=True, speed=2.8` on `move_path`/`move_tip` for high-acceleration dynamic tosses.\n"
            ),
        )

    # 2. WBC Track (`7697d17` — Whole-Body Mobile G2 with wheels + compliant 5-DoF waist)
    if bool(getattr(profile, "has_chassis", False)):
        return ProfileRuntimeConfig(
            group="wbc",
            enable_contact_lag=False,
            contact_lag_mm=9999.0,
            contact_lag_zoom_mm=9999.0,
            finish_audit_max_rows=650,
            blind_critic_max_rows=650,
            blind_critic_max_rejects=2,
            include_contact_lag_prompt_note=False,
            include_precision_insert_tools_in_prompt=False,
            term_rows=540,
            extra_prompt_guidance=(
                "  - **Whole-Body Mobile Base Safety, Flat-Table Tray Delivery, Shear-Safe Wiping & Synchronized Moving-Target Interception**:\n"
                "    - *Horizontal Cradle-Carry, Flat-Table Tray Delivery & Step Back Before Turning*: Before driving or turning (`|dyaw| > 45 deg`) while holding a heavy/blocky item in a single gripper, **rotate the wrist to a horizontal cradle (`pitch=0, roll=90`, lower finger physically supporting the object from underneath against gravity)** instead of dangling vertically — then tuck held arms close to the torso (`x ~ 0.35–0.45 m`). When carrying a flat tray/platter holding loose items with two arms, **match left & right tip heights (`|zL - zR| < 2 mm`) and keep strictly horizontal (`pitch=0, roll=0`)** across lift and drive — AND **at the destination table/zone, ALWAYS set the tray FLAT down onto the destination table surface and release smoothly** (NEVER call `finish_episode()` while holding a wide tray suspended in mid-air!). When standing `< 0.6 m` in front of a counter, **back up `move_base(dx=-0.30)` FIRST** before turning around; if `[BASE_BLOCKED]` fires, inspect `head` view and steer around the obstacle.\n"
                "    - *Shear-Safe Light-Kiss Wiping, Full-Arc Rotary Pre-Check & Multi-Item Economy*: When wiping/erasing a rigid board or wall, measure held tool thickness and target **`0–2 mm` light-kiss contact** — once your 1-shot empirical touch achieves `changed_px > 0`, **NEVER press deeper along the surface normal** (back off `1–2 mm` immediately if `tip_lag_mm > 5 mm`, wipe smoothly at `speed=0.75`, and stay **`>= 3 cm` clear above any bottom rail/ledge**), and finish with a **full border-to-border perimeter overlap pass** (`2–3 cm` past visual mark boundaries). Before inserting & turning a key/handle/knob by `>= 90 deg`, run 0-dispatch `check_tip_ik()` across the **ENTIRE `0..90 deg` rotation arc FIRST**. For multi-item transport, crouch early (`plan_body_for_reach`/`set_body`) and carry **two items simultaneously (one per gripper)** whenever feasible.\n"
                "    - *Moving-Belt 1-Dispatch Interception*: For targets on a moving conveyor/belt, compare ALL visible candidates BEFORE grasping using relative HSV/chromaticity and `zoom()` onto the illuminated side before committing. Measure belt velocity with `v = robo.track_velocity(prompt, wait_steps=15)['vel_per_step']`, pre-check `robo.intercept_moving_target(..., dry_run=True)`, then execute `robo.intercept_moving_target(arm, pos_xyz, v, pitch=90, approach_dz=0.10, lift_dz=0.16)` in 1 single dispatch; NEVER drop a verified grasped target back onto the belt.\n"
            ),
        )

    # 3. Fine Track (`7e5bf40` — Fixed-Base G2 ctek90d precision manipulation)
    if str(getattr(profile, "kinematics_key", "") or "") == "G2_crsB_90d":
        return ProfileRuntimeConfig(
            group="fine",
            enable_contact_lag=True,
            contact_lag_mm=12.0,
            contact_lag_zoom_mm=15.0,
            finish_audit_max_rows=650,
            blind_critic_max_rows=650,
            blind_critic_max_rejects=2,
            include_contact_lag_prompt_note=True,
            include_precision_insert_tools_in_prompt=True,
            extra_prompt_guidance=(
                "  - **Precision Assembly Stage-Order, Bimanual Budget & Deep Re-Grip Discipline**:\n"
                "    - *Strict Stage Order & Bimanual Second-Arm Budget*: Execute the numbered sub-task stages strictly in order using the specified arm (never skip ahead to close/cover a container before all earlier pick-and-place items are placed, and lift every grasped item cleanly `>= 6–8 cm` before releasing). On bimanual mating/assembly tasks, once Arm 1 lifts Object 1 to a stable mid-air presentation pose (`<= 2` dispatches!), **IMMEDIATELY grasp Object 2 with Arm 2** before doing fine sub-millimeter alignment — NEVER burn `> 150–200` action rows repeatedly micro-adjusting Arm 1 while Stage 2 (`PickUp` with Arm 2) is still pending!\n"
                "    - *Long Slender Deep-Cavity Re-Grip*: When inserting a long slender object (rod, tube, shaft, straw, connector) through an opening into a deep container/cavity, passing the rim is NOT enough — if your jaws reach the rim while a large upper section still protrudes outside, open smoothly, **re-grip higher near the upper end**, and plunge straight down with `contact=True` until the bottom tip seats firmly at the cavity floor (`[CONTACT_LAG]` or deep full seating) before releasing!\n"
            ),
            blind_critic_extra_rules=(
                "5. Deep seating of long slender insertions: if a straw, rod, shaft, plug, or cable is inserted through an opening "
                "into a cup/container/port, check whether it stopped shallow near the rim (e.g. half sticking out above the opening) "
                "instead of seated all the way deep inside — if clearly shallow, REJECT and instruct to re-grip higher and push deeper.\n"
            ),
        )

    # 4. Cross-Embodiment Track (`3e58739` — G2/G1 Omnipicker, ARX-One, AgileX)
    return ProfileRuntimeConfig(
        group="crsemb",
        enable_contact_lag=True,
        contact_lag_mm=16.0,
        contact_lag_zoom_mm=20.0,
        finish_audit_max_rows=900,
        blind_critic_max_rows=900,
        blind_critic_max_rejects=1,
        include_contact_lag_prompt_note=True,
        include_precision_insert_tools_in_prompt=False,
        extra_prompt_guidance=(
            "  - **Cross-Embodiment Articulated-Stage Settle, Rim-Free Hanging & Measured Pouring Discipline**:\n"
            "    - *Articulated-Mechanism Settle Before Next Pick*: Whenever Stage 1 opens/actuates a hinged or spring-loaded mechanism (pedal, lid, door, drawer, lever) before a second arm picks up another object, **hold the actuated pose steady for `robo.hold(50)` (~1.7 s)** so the mechanism fully opens and settles BEFORE beginning the next arm's grasp and lift!\n"
            "    - *Rim-Free Hanging & Decisive Measured Pouring*: When hanging an item by its handle/loop onto a hook/peg, grasp the **rim/body** (NOT the handle!) so the handle loop stays clear to slide cleanly onto the hook before releasing. For measured pouring into a narrow graduated vessel, grasp the source vessel cleanly in `<= 120` rows, **ALWAYS bind the pouring spout/lip with `robo.tool(arm, spout_xyz)`** and center the spout `< 1 cm` inside the receiver mouth (verified in both head & wrist views so **ZERO drops spill outside**!), verify full tilt feasibility with 0-dispatch `robo.check_tilt_pour(arm, None, axis_xyz, angle_deg)`, account for the receiver's thick solid bottom (~10–15 mm below zero), and execute smooth progressive **`robo.tilt_pour(..., return_upright=True, settle_steps=45)`** pours checking meniscus height vs target mark via `zoom()` between pours.\n"
        ),
    )


__all__ = ["ProfileRuntimeConfig", "get_profile_runtime_config"]
