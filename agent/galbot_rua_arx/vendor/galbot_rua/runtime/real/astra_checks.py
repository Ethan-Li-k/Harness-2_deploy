"""Read-only AstraDev checks. No scene mutation or actuator commands."""

import math


def _result(future, timeout):
    if not future.valid() or not future.wait_for(timeout):
        raise RuntimeError("collision query unavailable")
    r = future.get()
    if not r:
        raise RuntimeError("collision query failed: " + r.message)
    return r.value


def clear(rows, count):
    return (
        len(rows) == count
        and count > 0
        and all(
            row.valid and not row.error_msg and not row.is_collision and not row.info
            for row in rows
        )
    )


class AstraChecks:
    def __init__(self, core, motion):
        self.core = core
        self.motion = motion

    def tool(self, arm):
        link = arm + "_end_effector_mount_link"
        (device,) = [
            t
            for t in self.core.description.list_end_effector_tools()
            if t.mount_frame_id == link
        ]
        interface = device.interfaces.official
        state = self.core.tools.gripper.get_parallel_gripper_state(device.tool_id)
        if not state:
            raise RuntimeError("gripper read failed")
        v = state.value
        stamp = v.header.stamp
        age = type(stamp).now().to_seconds() - stamp.to_seconds()
        effort = v.effort
        chain = self.core.description.get_body().get_chain(arm)
        return dict(
            tool_id=device.tool_id,
            manufacturer=interface.manufacturer,
            model=interface.model,
            has_tool=chain.has_tool(),
            width_m=v.width,
            age_s=age,
            torque_nm=effort,
            valid_torque=bool(
                stamp.is_valid()
                and 0 <= age <= 0.25
                and effort is not None
                and math.isfinite(effort)
            ),
        )

    def current(self, timeout=1.0):
        scene = list(self.motion.get_built_object_list())
        row = _result(self.motion.check_collision_for_current_state(), timeout)
        return dict(
            scene=scene,
            valid=row.valid,
            colliding=row.is_collision,
            clear_in_model=clear([row], 1),
            can_execute=False,
        )

    def sampled_clear(self, states, required_scene, timeout=0.12):
        # Independent swept-volume checks are also required.
        if (
            len(states) < 2
            or not required_scene
            or not (set(required_scene) - {"ground"})
        ):
            return False
        if any(
            s.chassis_pose is None
            or not s.joints
            or any(not j.pos or not all(map(math.isfinite, j.pos)) for j in s.joints)
            for s in states
        ):
            return False
        names = {j.name: len(j.pos) for j in states[0].joints}
        if any(
            len(s.joints) != len(names)
            or names != {j.name: len(j.pos) for j in s.joints}
            for s in states
        ):
            return False

        def scene_ok():
            return set(required_scene) <= set(self.motion.get_built_object_list())

        if not scene_ok():
            return False
        rows = _result(self.motion.check_collision(states), timeout)
        return clear(rows, len(states)) and scene_ok()


class CheckedSupervisor:
    """Mandatory SDK checks in addition to independent hardware protection."""

    def __init__(self, checks, hardware):
        self.checks = checks
        self.hw = hardware

    def monitor(self, snapshot, arm):
        tool = self.checks.tool(arm)
        if not (
            tool["manufacturer"] == "galbot"
            and tool["model"] == "e102"
            and tool["valid_torque"]
            and tool["has_tool"]
            and self.hw is not None
        ):
            return False
        if self.hw.force_limit_active(arm, tool["tool_id"]) is not True:
            return False
        limit = self.hw.verified_torque_ceiling_nm(arm)
        return (
            math.isfinite(limit)
            and 0 < limit
            and abs(tool["torque_nm"]) < limit
            and self.hw.monitor(snapshot, arm) is True
        )

    def calibration(self, snapshot, arm):
        return self.hw.calibration(snapshot, arm)

    def check_sweep(self, snapshot, arm, start, end):
        if not self.monitor(snapshot, arm):
            return False
        if self.hw.check_sweep(snapshot, arm, start, end) is not True:
            return False
        states = self.hw.whole_body_samples(snapshot, arm, start, end)
        return self.checks.sampled_clear(states, self.hw.required_scene(snapshot, arm))

    def check_width(self, snapshot, arm, width):
        return (
            self.monitor(snapshot, arm)
            and self.hw.check_width(snapshot, arm, width) is True
        )

    def grasp_verified(self, snapshot, arm):
        return (
            self.monitor(snapshot, arm)
            and self.hw.grasp_verified(snapshot, arm) is True
        )
