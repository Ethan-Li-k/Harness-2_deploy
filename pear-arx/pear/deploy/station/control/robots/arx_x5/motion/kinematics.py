"""Offline X5 FK/IK on RoboDojo's URDF, in PEAR's shared bimanual frame."""

import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pear.deploy.station.control.motion.kinematics import BaseKinematics, UnreachablePoseError
from pear.deploy.station.control.robots.arx_x5.motion.actions import ModelState
from pear.envs.robodojo.controller import MotionController


class ARXX5Kinematics(BaseKinematics):
    def __init__(self, robot_config):
        self.config = robot_config
        root = ET.parse(robot_config.geometry.urdf).getroot()
        self.origins, self.axes = [], []
        parent = "base_link"
        for index in range(1, 7):
            joint = root.find(f"joint[@name='joint{index}']")
            if joint is None or joint.get("type") != "revolute" or joint.find("parent").get("link") != parent:
                raise ValueError("Expected RoboDojo X5 joint1..joint6 chain")
            parent = joint.find("child").get("link")
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError("Invalid X5 joint axis")
            self.origins.append(transform)
            self.axes.append(axis)
        if parent != "link6":
            raise ValueError("X5 wrist must be link6")

    def pose(self, side, joints):
        pose = np.eye(4)
        # RoboDojo world +/-x maps to shared robot +/-y; both bases face shared +x.
        pose[1, 3] = self.config.geometry.base_spacing_m / 2 * (1 if side == "left" else -1)
        for origin, axis, angle in zip(self.origins, self.axes, joints[:6], strict=True):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            pose = pose @ origin @ rotation
        pose[:3, 3] += pose[:3, :3] @ np.array(self.config.geometry.tool_offset_m)
        pose[:3, :3] = pose[:3, :3] @ MotionController.GRIPPER_FRAME
        return pose

    def quantities(self, joint_positions):
        joints = np.asarray(joint_positions, dtype=float)
        if joints.shape != (14,) or not np.isfinite(joints).all():
            raise ValueError("Expected finite 14-coordinate X5 state")
        result = {}
        for index, side in enumerate(("left", "right")):
            arm = joints[index * 7 : index * 7 + 7]
            pose = self.pose(side, arm)
            values = [*(pose[:3, 3] * 100), *MotionController.matrix_to_rpy(pose[:3, :3])]
            result[side + "_arm"] = dict(zip(MotionController.SCHEMA[side + "_arm"], values, strict=True))
            result[side + "_gripper"] = {"width": float(arm[6] * self.config.geometry.gripper_width_m * 100)}
        return ModelState.model_validate(result)

    def joint_target(self, joint_positions, arm_deltas):
        """Returns the joint goal of ``arm_deltas`` from ``joint_positions``.

        As RoboDojo's controller moves an arm, the tool pose is interpolated to the goal in waypoints of at most
        MotionController.STEP_M / STEP_RAD, and each waypoint is solved locally from the previous solution (at most
        geometry.max_joint_delta_rad per joint), so a large turn follows the arm's own configuration instead of one
        local solve that cannot get there. Where a waypoint has no solution, or the action would turn a joint further
        than geometry.max_action_joint_change_rad, the arm stops at the last waypoint it reaches, as the simulator's arm
        stops short; an action whose first waypoint already has none is rejected whole.
        """
        joints = np.asarray(joint_positions, dtype=float)
        if joints.shape != (14,) or not np.isfinite(joints).all():
            raise ValueError("Expected finite 14-coordinate X5 state")
        goal = joints.copy()
        for side, delta in arm_deltas.items():
            if not any(delta.delta_position_cm) and not any(delta.delta_rpy_rad):
                continue
            start = 0 if side == "left" else 7
            if self.config.arms[side].limits is None:
                raise ValueError("X5 inverse kinematics requires measured joint limits")
            q0 = joints[start : start + 6]
            pose = self.pose(side, q0)
            position = np.array(delta.delta_position_cm) / 100
            rpy0 = MotionController.matrix_to_rpy(pose[:3, :3])
            turn = np.array(delta.delta_rpy_rad, dtype=float)
            steps = max(
                np.linalg.norm(position) / MotionController.STEP_M, np.max(np.abs(turn)) / MotionController.STEP_RAD
            )
            waypoint_n = max(1, math.ceil(steps - 1e-9))
            q, reached = q0, 0
            for number in range(1, waypoint_n + 1):
                target = pose.copy()
                target[:3, 3] += position * number / waypoint_n
                target[:3, :3] = MotionController.rpy_to_matrix(rpy0 + turn * number / waypoint_n)
                solution = self.local_solution(side, q, target)
                if solution is None:
                    break
                if np.max(np.abs(solution - q0)) > self.config.geometry.max_action_joint_change_rad:
                    break
                q, reached = solution, number
            if reached == 0:
                raise UnreachablePoseError(f"{side}: action has no local X5 IK solution; nothing moved")
            goal[start : start + 6] = q
        return goal

    def local_solution(self, side, q, target):
        """Returns the joints nearest ``q`` (within geometry.max_joint_delta_rad and the arm's bounds) that put the tool
        at ``target``, or None when there are none."""
        limits = self.config.arms[side].limits
        radius = self.config.geometry.max_joint_delta_rad
        lower = np.maximum(limits.lower_bounds[:6], q - radius)
        upper = np.minimum(limits.upper_bounds[:6], q + radius)
        if np.any(lower >= upper):
            return None

        def residual(candidate):
            current = self.pose(side, candidate)
            rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
            return np.r_[current[:3, 3] - target[:3, 3], rotation * 0.1]

        solution = least_squares(
            residual, np.clip(q, lower, upper), bounds=(lower, upper), max_nfev=150, ftol=1e-10, xtol=1e-10, gtol=1e-10
        )
        error = residual(solution.x)
        geometry = self.config.geometry
        if (
            not solution.success
            or np.linalg.norm(error[:3]) > geometry.position_residual_m
            or np.linalg.norm(error[3:]) / 0.1 > geometry.rotation_residual_rad
        ):
            return None
        return solution.x
