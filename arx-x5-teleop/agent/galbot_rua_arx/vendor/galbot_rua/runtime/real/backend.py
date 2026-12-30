"""Host-side backend for one observation, usable through the RUA Backend protocol."""

from io import BytesIO

import numpy as np
from PIL import Image

from .._backend import ToolError
from .._robot import RobotBase
from ..robodojo import RobodojoRobot
from .vision import triangulate
from .gui import CHANNELS
from .motion import both, preview, width_plan


class GalbotRealBackend:
    def __init__(self, snapshot, frames=None, *, sam=None, scales=None, offsets=None):
        if snapshot["robot"]["robotId"] != "G1":
            raise ValueError("expected G1")
        self.snapshot = snapshot
        self.frames = frames or {}
        self.scales = scales or {}
        self.offsets = offsets or {}
        self.sam = sam
        self.cancelled = False

    @classmethod
    def observe(cls, reader, captures=None, **options):
        snapshot = reader.snapshot()
        frames = {
            key: reader.capture(key, aid, snapshot)
            for key, aid in (captures or {}).items()
        }
        return cls(snapshot, frames, **options)


    def state(self):
        s = self.snapshot
        return dict(
            dry_run=True,
            revision=s["revision"],
            lifecycle=s["lifecycle"],
            faults=[v.get("faultId") for v in s["motionResourceSafety"]],
            lease_present=s["controlLease"] is not None,
            stop_latched=s["remoteStopLatch"] is not None,
            joints=s["jointState"],
            flange_poses=s["armCartesianPoses"],
            grippers=s["endEffectorStatuses"],
            cameras={
                key: dict(
                    rgb_shape=list(f.rgb.shape),
                    capture_ns=f.time_ns,
                    depth_ns=f.depth_time_ns,
                    base_from_optical=f.base_from_optical.tolist(),
                    K=f.calibration["K"],
                    D=f.calibration["D"],
                    distortion=f.calibration["distortionModel"],
                    frame_id=f.calibration["frameId"],
                    scale_m=self.scales.get(key),
                )
                for key, f in self.frames.items()
            },
        )

    def _segment(self, camera, text_prompt, min_score=0.2, *, locate=False):
        if self.sam is None:
            raise ValueError("SAM3 not configured")
        frame = self.frames[camera]
        obj = self.sam.segment(frame.rgb, text_prompt=text_prompt, min_score=min_score)
        result = dict(found=False, camera=camera)
        if not obj.found:
            return result
        mask = np.asarray(obj.mask, dtype=bool)
        if mask.shape != frame.rgb.shape[:2] or not mask.any():
            raise ValueError("invalid segmentation mask")
        r, c = np.nonzero(mask)
        result.update(
            found=True,
            score=float(obj.score) if obj.score is not None else None,
            area_px=len(r),
            mask_moments=[len(r), int(r.sum()), int(c.sum())],
            centroid_rc=[int(r.mean()), int(c.mean())],
            box_px=None if obj.box is None else list(map(float, obj.box)),
        )
        if locate:
            result.update(frame.locate_mask(mask, self.scales.get(camera)))
            result["geometry_error"] = "visible surface estimate only, not a grasp pose"
        return result

    def execute_tool(self, name, input_dict):
        if self.cancelled:
            raise ToolError(name, "cancelled")
        args = dict(input_dict)
        try:
            if name == "observe" and not args:
                return self.state()
            if name in ("segment", "locate"):
                return self._segment(**args, locate=name == "locate")
            if name == "locate_mask":
                key = args["camera"]
                return self.frames[key].locate_mask(
                    np.asarray(args["mask"], dtype=bool), self.scales.get(key)
                )
            if name == "triangulate":
                a, b = args.pop("cameras")
                try:
                    res = triangulate(self.frames[a], self.frames[b], **args)
                    res["ok"] = True
                    return res
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
            if name == "back_project":
                camera = args.pop("camera")
                return self.frames[camera].point(**args, scale=self.scales.get(camera))
            if name in ("move_pose", "preview_move"):
                return preview(self.snapshot, self.offsets, **args)
            if name == "move_both_pose":
                return both(self.snapshot, self.offsets, **args)
            if name == "grip":
                return width_plan(self.snapshot, **args)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            raise ToolError(name, str(exc)) from exc
        raise ToolError(name, "unsupported in G1 dry run")

    def artifact(self, name, step=-1):
        if self.cancelled or step not in (-1, 0):
            raise ToolError("artifact", "observation unavailable")
        for key, frame in self.frames.items():
            if name in (key + ".png", key + ".depth.png"):
                data = frame.rgb if name == key + ".png" else frame.depth
                if data is not None:
                    buf = BytesIO()
                    Image.fromarray(data).save(buf, format="PNG")
                    return buf.getvalue()
        raise ToolError("artifact", "missing camera or modality")

    def solved(self):
        return False

    def env_steps(self):
        return None

    def cancel(self):
        self.cancelled = True


class G1Robot(RobotBase):
    """G1 tool signatures shared by capture previews and host-supervised steps."""

    NAME = "galbot_g1"
    CAMERAS = tuple(CHANNELS)
    IMAGE_ARTIFACTS = {(k, "high"): k + ".png" for k in CHANNELS}
    OPEN, KEEP, CLOSE = -1, 0, 1
    LEFT, RIGHT = "left", "right"
    segment = RobodojoRobot.segment
    locate = RobodojoRobot.locate
    back_project = RobodojoRobot.back_project

    def state(self):
        return self._readonly("observe", {})

    def triangulate(self, cameras, rc_a, rc_b, max_skew_ms=5000.0, max_gap_m=0.06):
        return self._readonly(
            "triangulate",
            dict(
                cameras=list(cameras),
                rc_a=list(rc_a),
                rc_b=list(rc_b),
                max_skew_ms=float(max_skew_ms),
                max_gap_m=float(max_gap_m),
            ),
        )

    def _motion(self, name, args):
        return self._stateful(name, args, dict)

    def move_to(self, xyz, arm="right", **kwargs):
        if "control_point" in kwargs and "point" not in kwargs:
            kwargs["point"] = kwargs.pop("control_point")
        if "orientation" in kwargs and "quat_xyzw" not in kwargs:
            kwargs["quat_xyzw"] = kwargs.pop("orientation")
        return self._motion("move_pose", dict(arm=arm, xyz=list(xyz), **kwargs))

    def move_both(self, left_xyz=None, right_xyz=None, **kwargs):
        return self._motion(
            "move_both_pose", dict(left_xyz=left_xyz, right_xyz=right_xyz, **kwargs)
        )

    def set_gripper(self, arm, gripper, opening=None):
        return self._motion("grip", dict(arm=arm, gripper=gripper, opening=opening))

    def move_base(self, dx=0.0, dy=0.0, dyaw_deg=0.0):
        return self._motion(
            "move_base",
            dict(dx=float(dx), dy=float(dy), dyaw_deg=float(dyaw_deg)),
        )


class G1DryRunRobot(G1Robot):
    """Used by the isolated capture worker, which has no actuator transport."""

    NAME = "galbot_g1_dry_run"

    def _motion(self, name, args):
        return self._readonly(name, args)
