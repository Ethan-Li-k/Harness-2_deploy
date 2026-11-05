from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from teleop_client.vr.retarget import (
    ArmRetargeter,
    EefLowPassFilter,
    GripperMapping,
    VrControllerState,
    VrPose,
    WorkspaceBounds,
)


def test_eef_low_pass_filter_smooths_pose_but_not_gripper() -> None:
    filt = EefLowPassFilter(alpha=0.25)
    first = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    second = np.asarray([1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0])

    np.testing.assert_allclose(filt.apply(first), first)
    smoothed = filt.apply(second)

    np.testing.assert_allclose(smoothed[:3], [0.25, -0.25, 0.125])
    np.testing.assert_allclose(smoothed[3:7], [0.9486833, 0.0, 0.0, 0.3162278], atol=1e-6)
    assert smoothed[7] == 0.0


def test_eef_low_pass_filter_reset_drops_previous_pose() -> None:
    filt = EefLowPassFilter(alpha=0.5)
    first = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    moved = first.copy()
    moved[0] = 1.0
    filt.apply(first)
    filt.apply(moved)
    filt.reset()

    np.testing.assert_allclose(filt.apply(moved), moved)


def _controller(position=(0.0, 0.0, 0.0), *, grip_engaged=True, trigger=0.0, valid=True):
    return VrControllerState(
        hand="left",
        valid=valid,
        grip_engaged=grip_engaged,
        pose=(
            VrPose(
                np.asarray(position, dtype=np.float32),
                np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            )
            if valid
            else None
        ),
        trigger=trigger,
    )


def _retarget(*, rotation=None, workspace=None, eef_filter_alpha=1.0):
    return ArmRetargeter(
        base_from_xr_rotation=np.eye(3) if rotation is None else rotation,
        position_scale=0.5,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        workspace=workspace,
        eef_filter_alpha=eef_filter_alpha,
    )


def _toggle_retarget():
    return ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=0.5,
        gripper=GripperMapping(mode="toggle", threshold=0.5),
    )


def _measured():
    return np.asarray([0.4, 0.1, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0])


def test_first_frame_latches_without_jump_and_maps_relative_motion() -> None:
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    retarget = _retarget(rotation=rotation)
    first = retarget.update(_controller(), _measured())
    moved = retarget.update(_controller((0.2, 0.0, 0.0)), _measured())

    assert first.latched
    np.testing.assert_allclose(first.target_eef, _measured())
    np.testing.assert_allclose(moved.target_eef[:3], [0.4, 0.2, 0.3], atol=1e-6)


def test_trigger_still_controls_gripper_without_grip_input() -> None:
    retarget = _retarget()
    first = retarget.update(_controller(trigger=0.0), _measured())
    moved = retarget.update(_controller((0.2, 0.0, 0.0), trigger=1.0), _measured())

    assert first.target_eef[7] == 1.0
    assert moved.target_eef[7] == 0.0
    np.testing.assert_allclose(moved.target_eef[:3], [0.5, 0.1, 0.3], atol=1e-6)


def test_linear_gripper_mapping_uses_pico_trigger_value() -> None:
    mapping = GripperMapping(mode="linear", open_value=1.0, close_value=0.0)

    assert mapping.map(0.0) == 1.0
    assert mapping.map(0.25) == 0.75
    assert mapping.map(1.0) == 0.0


def test_trigger_toggles_gripper_in_arx_x5_mode() -> None:
    retarget = _toggle_retarget()
    initial = retarget.update(_controller(trigger=0.0), _measured())
    pressed = retarget.update(_controller(trigger=1.0), _measured())
    held = retarget.update(_controller(trigger=1.0), _measured())
    released = retarget.update(_controller(trigger=0.0), _measured())
    pressed_again = retarget.update(_controller(trigger=1.0), _measured())

    assert initial.target_eef[7] == 1.0
    assert pressed.target_eef[7] == 0.0
    assert held.target_eef[7] == 0.0
    assert released.target_eef[7] == 0.0
    assert pressed_again.target_eef[7] == 1.0


def test_workspace_rejection_is_local_to_retarget_layer() -> None:
    retarget = _retarget(
        workspace=WorkspaceBounds(
            minimum=np.asarray([0.0, 0.0, 0.0]),
            maximum=np.asarray([0.45, 1.0, 1.0]),
        )
    )
    retarget.update(_controller(), _measured())

    try:
        retarget.update(_controller((0.2, 0.0, 0.0)), _measured())
    except ValueError as error:
        assert "outside workspace" in str(error)
    else:
        raise AssertionError("workspace violation was accepted")


def test_tracking_loss_drops_one_tick_without_reanchoring() -> None:
    retarget = _retarget()
    retarget.update(_controller(), _measured())

    try:
        retarget.update(_controller(valid=False), _measured())
    except ValueError as error:
        assert "not tracked" in str(error)
    else:
        raise AssertionError("untracked controller was accepted")

    recovered = retarget.update(_controller((0.2, 0.0, 0.0)), _measured())
    np.testing.assert_allclose(recovered.target_eef[:3], [0.5, 0.1, 0.3], atol=1e-6)


def test_grip_off_holds_target_and_reengagement_anchors_at_measured_pose() -> None:
    """A new long press starts from where the arm is, not from a stale target."""
    retarget = _retarget()
    retarget.update(_controller((0.0, 0.0, 0.0)), _measured())
    moved = retarget.update(_controller((0.2, 0.0, 0.0)), _measured())
    np.testing.assert_allclose(moved.target_eef[:3], [0.5, 0.1, 0.3])

    disengaged = retarget.update(
        _controller((0.8, 0.0, 0.0), grip_engaged=False),
        _measured(),
    )
    assert not disengaged.active
    np.testing.assert_allclose(disengaged.target_eef[:3], [0.5, 0.1, 0.3])

    lagging = _measured()
    lagging[0] = 0.47  # the arm stopped short of the old target
    reengaged = retarget.update(_controller((1.0, 0.0, 0.0)), lagging)
    assert reengaged.active
    assert reengaged.latched
    np.testing.assert_allclose(reengaged.target_eef[:3], [0.47, 0.1, 0.3], atol=1e-6)

    continued = retarget.update(_controller((1.2, 0.0, 0.0)), lagging)
    np.testing.assert_allclose(continued.target_eef[:3], [0.57, 0.1, 0.3], atol=1e-6)


def test_rebase_drops_the_unreachable_excess_and_reverses_at_once() -> None:
    retarget = _retarget()
    retarget.update(_controller((0.0, 0.0, 0.0)), _measured())
    retarget.update(_controller((0.6, 0.0, 0.0)), _measured())  # target x 0.7, out of reach
    reached = _measured()
    reached[0] = 0.45
    rebased = retarget.update(_controller((0.6, 0.0, 0.0)), reached, rebase=True)
    assert rebased.latched and rebased.active
    np.testing.assert_allclose(rebased.target_eef[:3], [0.45, 0.1, 0.3], atol=1e-6)
    back = retarget.update(_controller((0.4, 0.0, 0.0)), reached)
    np.testing.assert_allclose(back.target_eef[:3], [0.35, 0.1, 0.3], atol=1e-6)


def test_rebase_is_ignored_while_the_grip_is_released() -> None:
    retarget = _retarget()
    retarget.update(_controller((0.0, 0.0, 0.0)), _measured())
    retarget.update(_controller((0.2, 0.0, 0.0)), _measured())
    released = retarget.update(
        _controller((0.2, 0.0, 0.0), grip_engaged=False), _measured(), rebase=True
    )
    assert not released.active and not released.latched
    np.testing.assert_allclose(released.target_eef[:3], [0.5, 0.1, 0.3], atol=1e-6)


def test_reengagement_starts_exactly_at_the_measured_pose_despite_the_filter() -> None:
    retarget = _retarget(eef_filter_alpha=0.5)
    retarget.update(_controller(), _measured())
    retarget.update(_controller((0.4, 0.0, 0.0)), _measured())
    retarget.update(_controller(grip_engaged=False), _measured())
    elsewhere = _measured()
    elsewhere[:3] = [0.3, 0.2, 0.25]
    reengaged = retarget.update(_controller((0.9, 0.0, 0.0)), elsewhere)
    np.testing.assert_allclose(reengaged.target_eef, elsewhere, atol=1e-6)


def test_reset_clears_accumulated_delta_and_home() -> None:
    retarget = _retarget()
    retarget.update(_controller(), _measured())
    retarget.update(_controller((0.4, 0.0, 0.0)), _measured())
    retarget.reset()

    first = retarget.update(_controller((0.4, 0.0, 0.0)), _measured())
    assert first.latched
    np.testing.assert_allclose(first.target_eef[:3], _measured()[:3])


def test_arm_retargeter_filters_incremental_target() -> None:
    retarget = _retarget(eef_filter_alpha=0.5)
    retarget.update(_controller(), _measured())
    moved = retarget.update(_controller((0.2, 0.0, 0.0)), _measured())

    np.testing.assert_allclose(moved.target_eef[:3], [0.45, 0.1, 0.3])


def _turned(degrees):
    return VrControllerState(
        hand="left",
        valid=True,
        grip_engaged=True,
        pose=VrPose(
            np.zeros(3, dtype=np.float32),
            Rotation.from_euler("z", degrees, degrees=True).as_quat().astype(np.float32),
        ),
    )


def test_grip_reengagement_ratchets_orientation_from_the_measured_pose() -> None:
    retarget = _retarget()
    retarget.update(_controller(), _measured())
    first_turn = retarget.update(_turned(90), _measured())
    assert first_turn.target_eef[3] == pytest.approx(0.7071068, abs=1e-5)

    # The arm followed: its measured orientation is now the 90 deg target.
    followed = _measured()
    followed[3:7] = first_turn.target_eef[3:7]
    retarget.update(_controller(grip_engaged=False), followed)
    retarget.update(_turned(180), followed)  # re-engage with the hand turned further
    continued = retarget.update(_turned(270), followed)
    assert abs(float(continued.target_eef[3])) == pytest.approx(0.0, abs=1e-5)
    assert abs(float(continued.target_eef[6])) == pytest.approx(1.0, abs=1e-5)


def _clamp_retarget(rotation=None):
    return ArmRetargeter(
        base_from_xr_rotation=np.eye(3) if rotation is None else rotation,
        position_scale=0.5,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        workspace=WorkspaceBounds(
            minimum=np.asarray([0.0, 0.0, 0.0]), maximum=np.asarray([0.45, 1.0, 1.0])
        ),
        workspace_mode="clamp",
    )


def test_clamp_mode_stops_on_box_face_and_reverses_at_once() -> None:
    rotation = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    retarget = _clamp_retarget(rotation)
    retarget.update(_controller(), _measured())
    # Hand +y in XR -> base -x; 0.5 scale: 1.0 m of hand would put x at -0.1.
    pushed = retarget.update(_controller((0.0, 1.0, 0.0)), _measured())
    np.testing.assert_allclose(pushed.target_eef[:3], [0.0, 0.1, 0.3], atol=1e-6)
    # The 0.9 m of hand motion beyond the face is dropped: 0.1 m back moves 0.05 m.
    back = retarget.update(_controller((0.0, 0.9, 0.0)), _measured())
    np.testing.assert_allclose(back.target_eef[:3], [0.05, 0.1, 0.3], atol=1e-6)


def test_clamp_mode_still_rejects_an_anchor_outside_the_box() -> None:
    retarget = _clamp_retarget()
    outside = _measured()
    outside[0] = 0.6
    with pytest.raises(ValueError, match="anchor outside workspace"):
        retarget.update(_controller(), outside)


def test_clamp_mode_anchors_on_the_box_within_tolerance_and_retries_after_refusal() -> None:
    retarget = ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=0.5,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        workspace=WorkspaceBounds(
            minimum=np.asarray([0.0, 0.0, 0.0]), maximum=np.asarray([0.45, 1.0, 1.0])
        ),
        workspace_mode="clamp",
        anchor_tolerance_m=0.03,
    )
    far = _measured()
    far[0] = 0.5  # 5 cm outside: refused, nothing latched
    with pytest.raises(ValueError, match="anchor outside workspace by 0.050 m"):
        retarget.update(_controller(), far)
    near = _measured()
    near[0] = 0.47  # 2 cm outside: starts on the face
    anchored = retarget.update(_controller(), near)
    assert anchored.latched
    np.testing.assert_allclose(anchored.target_eef[:3], [0.45, 0.1, 0.3], atol=1e-6)
    inward = retarget.update(_controller((-0.1, 0.0, 0.0)), near)
    np.testing.assert_allclose(inward.target_eef[:3], [0.40, 0.1, 0.3], atol=1e-6)


def test_reject_mode_ignores_the_anchor_tolerance() -> None:
    retarget = ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=0.5,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        workspace=WorkspaceBounds(
            minimum=np.asarray([0.0, 0.0, 0.0]), maximum=np.asarray([0.45, 1.0, 1.0])
        ),
        anchor_tolerance_m=0.03,
    )
    near = _measured()
    near[0] = 0.46
    with pytest.raises(ValueError, match="anchor outside workspace"):
        retarget.update(_controller(), near)


def test_unknown_workspace_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="workspace_mode"):
        ArmRetargeter(
            base_from_xr_rotation=np.eye(3),
            position_scale=0.5,
            gripper=GripperMapping(mode="binary", threshold=0.5),
            workspace_mode="wrap",
        )


_FLOOR = dict(
    length_m=0.13,
    axis=(1.0, 0.0, 0.0),
    finger_axis=(0.0, 1.0, 0.0),
    half_span_m=0.07,
    min_z_m=0.0,
    origin_min_z_m=0.05,
)


def test_tool_floor_depends_on_where_the_gripper_points() -> None:
    from teleop_client.base import ToolFloor

    floor = ToolFloor(**_FLOOR)
    level = np.eye(3)  # gripper along base +x, fingers along y (horizontal)
    down = Rotation.from_euler("y", 90, degrees=True).as_matrix()  # +x -> -z
    rolled = Rotation.from_euler("x", 90, degrees=True).as_matrix()  # fingers vertical
    assert floor.min_origin_z(level) == pytest.approx(0.05)
    assert floor.min_origin_z(down) == pytest.approx(0.13)
    assert floor.min_origin_z(rolled) == pytest.approx(0.07)
    assert floor.min_origin_z(Rotation.from_euler("y", -90, degrees=True).as_matrix()) == pytest.approx(0.05)
    qx, qy, qz, qw = Rotation.from_matrix(down).as_quat()
    assert floor.clearance(np.asarray([0, 0, 0.20]), np.asarray([qw, qx, qy, qz])) == pytest.approx(0.07)
    with pytest.raises(ValueError, match="perpendicular"):
        ToolFloor(**{**_FLOOR, "finger_axis": (1.0, 0.0, 0.0)})
    with pytest.raises(ValueError, match="tool_floor is invalid"):
        ToolFloor.from_config({**_FLOOR, "length_m": None}, "tool_floor")


def test_tool_floor_stops_the_target_on_the_table_and_lifting_responds_at_once() -> None:
    from teleop_client.base import ToolFloor

    retarget = ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=1.0,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        tool_floor=ToolFloor(**_FLOOR),
    )
    measured = np.asarray([0.3, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0, 1.0])  # level gripper
    retarget.update(_controller(), measured)
    pushed = retarget.update(_controller((0.0, 0.0, -0.40)), measured)
    assert pushed.target_eef[2] == pytest.approx(0.05)  # level: link6 down to 5 cm
    lifted = retarget.update(_controller((0.0, 0.0, -0.37)), measured)
    assert lifted.target_eef[2] == pytest.approx(0.08, abs=1e-6)  # excess dropped
    # Pointing the gripper down at the same hand height lifts link6 to 13 cm.
    down = Rotation.from_euler("y", 90, degrees=True).as_quat().astype(np.float32)
    turned = retarget.update(
        VrControllerState(
            hand="left", valid=True, grip_engaged=True,
            pose=VrPose(np.asarray([0.0, 0.0, -0.37], dtype=np.float32), down),
        ),
        measured,
    )
    assert turned.target_eef[2] == pytest.approx(0.13, abs=1e-6)


def test_the_filtered_target_never_dips_below_the_tool_floor() -> None:
    """Codex round 6: with alpha 0.6, turning a level gripper down at the table blended a
    position from the level floor with a near-vertical orientation."""
    from teleop_client.base import ToolFloor

    floor = ToolFloor(**_FLOOR)
    retarget = ArmRetargeter(
        base_from_xr_rotation=np.eye(3),
        position_scale=1.0,
        gripper=GripperMapping(mode="binary", threshold=0.5),
        tool_floor=floor,
        eef_filter_alpha=0.6,
    )
    measured = np.asarray([0.3, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0])  # level, on its floor
    retarget.update(_controller(), measured)
    for degrees in range(5, 95, 5):
        quat = Rotation.from_euler("y", degrees, degrees=True).as_quat().astype(np.float32)
        out = retarget.update(
            VrControllerState(hand="left", valid=True, grip_engaged=True,
                              pose=VrPose(np.zeros(3, dtype=np.float32), quat)),
            measured,
        ).target_eef
        w, x, y, z = (float(v) for v in out[3:7])
        assert out[2] >= floor.min_origin_z(Rotation.from_quat([x, y, z, w]).as_matrix()) - 1e-6
