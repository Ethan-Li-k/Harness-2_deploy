from dataclasses import dataclass, field
from pathlib import Path

from pear.deploy.station.control.joint.config import ConfigSection, HomeConfig, Limits, RobotConfig
from pear.deploy.station.control.robots.arx_x5.layout import LAYOUT


@dataclass
class ARXX5HomeConfig(HomeConfig):
    left_pose: list[float] = field(default_factory=lambda: [0.0] * 6 + [1.0])
    right_pose: list[float] = field(default_factory=lambda: [0.0] * 6 + [1.0])
    joint_tolerance: list[float] = field(default_factory=lambda: [0.02] * 6)

    def __post_init__(self):
        super().__post_init__()
        self.check_length("left_pose", 7)
        self.check_length("right_pose", 7)
        self.check_length("joint_tolerance", 6)
        self.check_range("joint_tolerance", above=0, at_most=0.035)

    def arm_pose(self, side):
        return getattr(self, side + "_pose")


ARM_TYPES = (0, 2)  # the ARX SDK's arm types: 0 the X5 (2023, single-rail gripper), 2 the X5 (2025)
CAMERA_KINDS = ("realsense", "orbbec")


@dataclass
class ArmConfig(ConfigSection):
    can_port: str = ""  # the SocketCAN interface of this arm, which the SDK controller opens
    # Raw SDK gripper reading (get_joint_positions()[6]) at closed/open, and set_gripper_pos commands at closed/open.
    # They are deliberately separate: vendor versions scale them differently.
    gripper_readings: list[float] | None = None
    gripper_commands: list[float] | None = None
    joint_offsets: list[float] = field(default_factory=lambda: [0.0] * 6)
    limits: Limits | None = None

    def __post_init__(self):
        super().__post_init__()
        self.check_length("joint_offsets", 6)
        for name in ("gripper_readings", "gripper_commands"):
            self.check_length(name, 2)
            value = getattr(self, name)
            if value is not None and value[0] == value[1]:
                raise ValueError(f"{name}: closed and open must differ")


@dataclass
class ControllerConfig(ConfigSection):
    """The ARX SDK controller process (sdk_controller.py), which owns both arms' CAN and keeps holding the last target
    while no station is connected; the station's driver talks to it over a local Unix socket."""

    socket: str = ""  # the controller's Unix socket path
    sdk_root: str = ""  # the ARX5_beta checkout holding the compiled bimanual package; empty: already importable
    arm_type: int = 0  # ARX SDK type of both arms; 0 the X5 (2023), 2 the X5 (2025)
    hold_duration_s: float = 1.0  # how slowly the controller first holds the live joints after connecting
    gripper_duration_s: float = 0.0  # set_gripper_pos duration; 0: one control period, as joint targets
    max_feedback_age_s: float = 0.1  # the oldest motor feedback the controller reports as healthy

    def __post_init__(self):
        super().__post_init__()
        if self.arm_type not in ARM_TYPES:
            raise ValueError(f"controller.arm_type must be one of {ARM_TYPES}")
        self.check_range("hold_duration_s", at_least=0.5)
        self.check_range("gripper_duration_s", at_least=0)
        self.check_range("max_feedback_age_s", above=0, at_most=1)


@dataclass
class CameraConfig(ConfigSection):
    kind: str = ""  # realsense or orbbec
    serial: str = ""  # the device serial number; empty until the station names its camera
    rotate_180: bool = False  # an upside-down mount: frames are turned before anything reads them
    # the colour mode captured, resized to 640x480 when it differs (some D405s give no 640x480 colour frames)
    capture_resolution: list[int] = field(default_factory=lambda: [640, 480])
    fps: int = 30

    def __post_init__(self):
        super().__post_init__()
        if self.kind not in CAMERA_KINDS:
            raise ValueError(f"camera kind must be one of {CAMERA_KINDS}")
        self.check_length("capture_resolution", 2)
        self.check_range("capture_resolution", above=0)
        self.check_range("fps", above=0)


@dataclass
class Geometry(ConfigSection):
    urdf: str = ""
    base_spacing_m: float = 0.6
    tool_offset_m: list[float] = field(default_factory=lambda: [0.155, 0.0, 0.0])
    gripper_width_m: float = 0.088
    position_residual_m: float = 0.0005
    rotation_residual_rad: float = 0.005
    max_joint_delta_rad: float = 0.3  # per IK waypoint (2 cm / 10 deg of the tool): no jump to another configuration
    max_action_joint_change_rad: float = 1.6  # per action and joint, summed over its waypoints; the arm stops there

    def __post_init__(self):
        super().__post_init__()
        self.check_length("tool_offset_m", 3)
        for name in (
            "base_spacing_m",
            "gripper_width_m",
            "position_residual_m",
            "rotation_residual_rad",
            "max_joint_delta_rad",
            "max_action_joint_change_rad",
        ):
            self.check_range(name, above=0)


@dataclass
class ARXX5Config(RobotConfig):
    LAYOUT = LAYOUT
    RELATIVE_PATH_KEYS = ("geometry.urdf",)
    arms: dict[str, ArmConfig] = field(default_factory=dict)
    geometry: Geometry = field(default_factory=Geometry)
    home: ARXX5HomeConfig | None = None
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)  # role -> camera device
    commissioned: bool = False

    def __post_init__(self):
        super().__post_init__()
        if set(self.arms) != set(LAYOUT.arms):
            raise ValueError("Exactly left and right X5 arms are required")
        ports = [arm.can_port for arm in self.arms.values()]
        if any(not port for port in ports) or len(set(ports)) != 2:
            raise ValueError("Two distinct arm CAN interfaces (robot.arms.*.can_port) are required")
        if not self.controller.socket:
            raise ValueError("robot.controller.socket must name the SDK controller's Unix socket")
        if set(self.cameras) != {"head", "left_wrist", "right_wrist"}:
            raise ValueError("RoboDojo requires head, left_wrist and right_wrist cameras")

    @classmethod
    def is_unset(cls, value):
        """Whether a station left a text empty or as the template's placeholder."""
        return not value or cls.placeholder_key(value, "x") is not None

    def camera_blockers(self):
        """Returns why the cameras cannot open: serials not yet named, or named twice."""
        serials = {role: camera.serial for role, camera in self.cameras.items() if not self.is_unset(camera.serial)}
        blockers = [f"cameras.{role}.serial is not set" for role in self.cameras if role not in serials]
        if len(set(serials.values())) != len(serials):
            blockers.append("Each camera role needs its own serial")
        return blockers

    def arm_limits(self):
        return {side: arm.limits for side, arm in self.arms.items() if arm.limits is not None}

    def feeds_velocity(self, arm):
        return False  # the SDK controller streams positions only; its own trajectory generator interpolates

    def motion_blockers(self):
        blockers = []
        if not self.commissioned:
            blockers.append("Set robot.commissioned only after verifying X5 zeros, limits, TCP and camera alignment")
        if not Path(self.geometry.urdf).is_file():
            blockers.append("geometry.urdf must name the actual RoboDojo Assets/Robots/x5/X5A.urdf")
        for side, arm in self.arms.items():
            for name in ("limits", "gripper_readings", "gripper_commands"):
                if getattr(arm, name) is None:
                    blockers.append(f"{side}: missing measured {name}")
            if arm.limits is not None and self.home is not None:
                if any(
                    not lo <= q <= hi
                    for q, lo, hi in zip(
                        self.home.arm_pose(side), arm.limits.lower_bounds, arm.limits.upper_bounds, strict=True
                    )
                ):
                    blockers.append(f"{side}: Home is outside configured limits")
        return blockers
