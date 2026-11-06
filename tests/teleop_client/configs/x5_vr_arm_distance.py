"""Test-only: x5_vr.py with the PhysRSI 0.10 m arm-to-arm distance on every key point pair.

x5_vr.py lets the grippers meet for handovers (min_gripper_distance_m 0, links 0.08 m,
2026-11-06); the hardware node's startup auto-HOME path checks every pair at 0.10 m
(node.py HOME_PATH_MIN_ARM_DISTANCE_M), so the closed-loop tests also run against that.
"""

_base_ = ["../../../robodojo/configs/x5_vr.py"]

collection = dict(teleop=dict(safety=dict(clearance=dict(min_arm_distance_m=0.10, min_gripper_distance_m=None))))
