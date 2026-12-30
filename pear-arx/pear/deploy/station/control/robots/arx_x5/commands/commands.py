from pear.deploy.station.control.commands import RobotCommand, RobotCommands, Smoke


class Check(RobotCommand):
    NAME = "check"
    HELP = "Check configuration and offline X5 kinematics; opens no hardware"

    def run(self):
        from pathlib import Path

        from pear.deploy.station.control.robot import ActionMode
        from pear.deploy.station.control.robots.arx_x5.motion.kinematics import ARXX5Kinematics

        robot = self.new_robot(ActionMode.JOINT)
        config = robot.robot_config
        report = {
            "motion_blockers": config.motion_blockers(),
            "camera_blockers": config.camera_blockers(),
            "cameras": {role: f"{camera.kind} {camera.serial}" for role, camera in config.cameras.items()},
            "can_ports": {side: arm.can_port for side, arm in config.arms.items()},
            "controller_socket": config.controller.socket,
        }
        if config.home is not None and Path(config.geometry.urdf).is_file():
            kinematics = ARXX5Kinematics(config)
            report["home_state"] = kinematics.quantities(config.home.left_pose + config.home.right_pose).model_dump()
        return report


class Snapshot(RobotCommand):
    NAME = "snapshot"
    HELP = "Save the three live camera images (vendor SDKs); sends no robot commands"

    def run(self):
        import time
        from pathlib import Path

        from PIL import Image

        from pear.deploy.station.control.robot import ActionMode

        robot = self.new_robot(ActionMode.JOINT)
        camera = robot.open_cameras()
        try:
            deadline = time.monotonic() + 5
            while True:
                frames, errors = camera.read_preview()
                if not errors:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(str(errors))
                time.sleep(0.05)
            destination = Path(self.load_config().run_dir) / "snapshots" / str(time.time_ns())
            destination.mkdir(parents=True)
            for role, frame in frames.items():
                Image.fromarray(frame["rgb"]).save(destination / f"{role}.png")
            return {"directory": str(destination)}
        finally:
            camera.close()


class X5Smoke(Smoke):
    HELP = "Move one X5 joint 1 a small distance and back"
    MAX_DELTA_RAD = 0.05
    DEFAULT_DELTA_RAD = 0.02
    NOTICE = "Moving {side} joint 1 by {delta} rad and back; the SDK controller keeps holding afterward."

    @classmethod
    def add_arguments(cls, parser):
        super().add_arguments(parser)
        parser.add_argument("--side", choices=("left", "right"), required=True)
        parser.add_argument("--yes", action="store_true", help="Confirm real motion")

    def moved_joint(self, layout):
        return self.args.side, 0


class ARXX5Commands(RobotCommands):
    ROBOT_CLASS_PATH = "pear.deploy.station.control.robots.arx_x5.robot.ARXX5Robot"
    HELP = "ARX X5 dual arm with RoboDojo conventions through the ARX Python SDK controller"
    CONFIRMATION_REFUSAL = "{command} moves the real arms; add --yes after checking the workspace"
    COMMAND_CLASSES = (Check, Snapshot, X5Smoke)
