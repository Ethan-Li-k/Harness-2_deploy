"""The ARX X5 SDK controller: owns both arms through the ARX Python SDK (``bimanual``) and serves one station at a time.

It takes the place of the vendor ROS 2 nodes. Connecting the SDK enables the motors in PROTECT (damping), which does
not resist gravity, so the controller re-issues each arm's live joints as a position hold right away; from then on the
SDK's own 200 Hz loop keeps every arm at the last target it was given, also while no station is connected and when a
station exits. A station's driver (hardware.ARXX5Driver) reads and commands the arms over a Unix socket.

Run it in its own terminal with the station's configuration, and keep it running:

    python -m pear.deploy.station.control.robots.arx_x5.sdk_controller --config station.yaml

The first Ctrl+C only warns; a second one within 10 s, or SIGTERM, damps the arms and releases the SDK: the arms then
sink, so support them (or have them at rest) first.
"""

import argparse
import os
import signal
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np

# The ARX SDK-V2 documented ranges (degrees for J1-J6; SDK units for the gripper), by SDK arm type.
JOINT_LIMITS_DEG = np.array([[-150, 180], [0, 210], [0, 180], [-90, 90], [-90, 90], [-120, 120]], dtype=float)
GRIPPER_LIMITS = {0: (0.0, 5.0), 2: (-3.4, 0.1)}
# Readings rest a little past the documented ranges (J2/J3 lie on their 0 stop and read slightly negative), and the
# station's first hold re-issues exactly what it reads, so targets may lie this far outside; farther is refused.
LIMIT_TOLERANCE_RAD = float(np.deg2rad(3.0))
GRIPPER_TOLERANCE = 0.2
TEMPERATURE_WARN_C = 65.0
TEMPERATURE_STOP_C = 70.0  # a motor this hot latches its arm: no new targets until the controller restarts
GRIPPER_COMMAND_EPSILON = 1e-4  # a gripper target closer than this to the last one is not sent again
SECOND_INTERRUPT_S = 10.0


def load_sdk(sdk_root):
    """Returns the ARX SDK's SingleArm, with ``sdk_root`` (an ARX5_beta checkout) importable first."""
    if sdk_root:
        root = Path(sdk_root).expanduser().resolve()
        if not (root / "bimanual").is_dir():
            raise FileNotFoundError(f"No bimanual package under the ARX SDK root {root}")
        sys.path.insert(0, str(root))
    from bimanual import SingleArm

    return SingleArm


class SDKArm:
    """One arm's SDK object, read and commanded under the controller's lock."""

    def __init__(self, side, arm, arm_type, gripper_duration_s):
        self.side, self.arm, self.arm_type = side, arm, arm_type
        self.gripper_duration_s = gripper_duration_s
        self.last_gripper = None
        self.latched = None  # why this arm takes no targets until the controller restarts

    def motors(self):
        """The six joint motors and the gripper motor, whose cached feedback carries time.time() stamps."""
        controller = self.arm._ctrl
        motors = list(controller.motors)
        if len(motors) != 6 or controller.gripper is None:
            raise RuntimeError(f"{self.side}: the SDK must provide six joint motors and a gripper motor")
        return [*motors, controller.gripper]

    def reading(self):
        """Returns the arm's raw positions and velocities (7 each, gripper last, SDK units), the time.time() stamp of
        its oldest motor feedback, and every problem that must stop the station."""
        position = np.asarray(self.arm.get_joint_positions(), dtype=float).reshape(-1)
        velocity = np.asarray(self.arm.get_joint_velocities(), dtype=float).reshape(-1)
        if velocity.shape == (6,):
            velocity = np.append(velocity, float(self.arm.get_gripper_vel()))
        feedback = [motor.feedback for motor in self.motors()]
        stamps = [float(item.ts) for item in feedback]
        temperatures = [float(item.temperature) for item in feedback]
        problems = []
        if self.arm.fault is not None:
            problems.append(f"SDK fault {self.arm.fault}")
        offline = self.arm.offline_joints
        if offline is not None and (not hasattr(offline, "__len__") or len(offline)):
            problems.append(f"offline joints {offline}")
        for name, item in zip(("J1", "J2", "J3", "J4", "J5", "J6", "gripper"), feedback, strict=True):
            if int(item.error):
                problems.append(f"{name} motor error {int(item.error)}")
        hottest = max(temperatures)
        if hottest >= TEMPERATURE_STOP_C and self.latched is None:
            self.latched = f"motor temperature {hottest:.1f} C >= {TEMPERATURE_STOP_C:.0f} C"
            print(f"[controller] {self.side}: {self.latched}; latched until restart", file=sys.stderr, flush=True)
        if self.latched is not None:
            problems.append(self.latched)
        status = self.arm.get_status()
        return {
            "position": position.tolist(),
            "velocity": velocity.tolist(),
            "stamp": min(stamps),
            "now": time.time(),
            "problems": problems,
            "overlimit": bool(status.get("overlimit")) if isinstance(status, dict) else False,
            "max_temperature_c": hottest,
        }

    def check_target(self, target):
        """Raises unless ``target`` is seven finite raw values within the SDK's documented ranges."""
        values = np.asarray(target, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError(f"{self.side}: expected seven finite raw targets")
        lower = np.deg2rad(JOINT_LIMITS_DEG[:, 0]) - LIMIT_TOLERANCE_RAD
        upper = np.deg2rad(JOINT_LIMITS_DEG[:, 1]) + LIMIT_TOLERANCE_RAD
        if np.any(values[:6] < lower) or np.any(values[:6] > upper):
            raise ValueError(f"{self.side}: joint target outside the SDK's documented range: {values[:6].tolist()}")
        closed, opened = GRIPPER_LIMITS[self.arm_type]
        if not closed - GRIPPER_TOLERANCE <= values[6] <= opened + GRIPPER_TOLERANCE:
            raise ValueError(f"{self.side}: gripper target {values[6]} outside [{closed}, {opened}]")
        return values

    def command(self, values, duration):
        if not self.arm.set_joint_positions(values[:6].tolist(), duration=duration):
            raise RuntimeError(f"{self.side}: the SDK rejected the joint target")
        gripper = float(values[6])
        if self.last_gripper is None or abs(gripper - self.last_gripper) > GRIPPER_COMMAND_EPSILON:
            if not self.arm.set_gripper_pos(gripper, duration=self.gripper_duration_s or duration):
                raise RuntimeError(f"{self.side}: the SDK rejected the gripper target")
            self.last_gripper = gripper

    def hold_live(self, duration):
        """Re-issues the live joints as a position hold (the gripper is left as it is)."""
        position = np.asarray(self.arm.get_joint_positions(), dtype=float).reshape(-1)[:6]
        if position.shape != (6,) or not np.isfinite(position).all():
            raise RuntimeError(f"{self.side}: invalid live joints {position}")
        if not self.arm.set_joint_positions(position.tolist(), duration=duration):
            raise RuntimeError(f"{self.side}: the SDK rejected the position hold")


class Controller:
    """Both arms and the one station connection that may read and command them."""

    def __init__(self, arms, socket_path):
        self.arms = arms  # side -> SDKArm
        self.socket_path = str(socket_path)
        self.lock = threading.Lock()  # one SDK call sequence at a time; the SDK's thread safety is not documented
        self.client = None  # the serving thread of the connected station
        self.stopping = threading.Event()
        self.listener = None

    def bind(self):
        """Listens on the socket; done before the arms are connected, so a bad socket path fails with the arms off."""
        path = Path(self.socket_path)
        if len(os.fsencode(path)) > 100:
            raise ValueError(f"Unix socket path too long (over 100 bytes): {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()  # a socket left by a controller that did not exit cleanly
        previous = os.umask(0o077)  # the socket is only for this user
        try:
            self.listener = Listener(self.socket_path, family="AF_UNIX")
        finally:
            os.umask(previous)

    def read(self):
        with self.lock:
            return {side: arm.reading() for side, arm in self.arms.items()}

    def send(self, targets, duration):
        if set(targets) != set(self.arms):
            raise ValueError("Targets for both arms are required")
        if not 0.005 <= float(duration) <= 1.0:
            raise ValueError("Target duration must be within [0.005, 1] s")
        with self.lock:
            checked = {side: self.arms[side].check_target(target) for side, target in targets.items()}
            # Refuse both arms while either is unhealthy: the station treats the reading as a fault and holds.
            for side, arm in self.arms.items():
                if problems := arm.reading()["problems"]:
                    raise RuntimeError(f"{side}: {'; '.join(problems)}")
            for side, values in checked.items():
                self.arms[side].command(values, float(duration))

    def handle(self, request):
        operation = request.get("op")
        if operation == "read":
            return {"ok": True, "arms": self.read()}
        if operation == "send":
            self.send(request["targets"], request["duration"])
            return {"ok": True}
        if operation == "ping":
            return {"ok": True, "arms": sorted(self.arms)}
        raise ValueError(f"Unknown request {operation!r}")

    def serve_client(self, connection):
        try:
            while not self.stopping.is_set():
                if not connection.poll(0.2):
                    continue
                request = connection.recv()
                try:
                    reply = self.handle(request)
                except Exception as error:
                    reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                connection.send(reply)
        except (EOFError, OSError):
            pass
        finally:
            connection.close()
            print("[controller] station disconnected; the arms hold their last target", file=sys.stderr, flush=True)

    def serve(self):
        path = Path(self.socket_path)
        if self.listener is None:
            self.bind()
        print(f"[controller] listening on {self.socket_path}", file=sys.stderr, flush=True)
        try:
            while not self.stopping.is_set():
                connection = self.listener.accept()
                if self.stopping.is_set():
                    connection.close()
                    break
                if self.client is not None and self.client.is_alive():
                    connection.send({"ok": False, "error": "Another station or smoke test is already connected"})
                    connection.close()
                    continue
                print("[controller] station connected", file=sys.stderr, flush=True)
                self.client = threading.Thread(target=self.serve_client, args=(connection,), daemon=True)
                self.client.start()
        finally:
            self.listener.close()
            if path.exists():
                path.unlink()

    def stop(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        # closing a listening socket does not wake a thread blocked in accept(): connect once to wake it
        try:
            Client(self.socket_path, family="AF_UNIX").close()
        except OSError:
            pass


def connect_arms(config, single_arm_class):
    """Connects both arms (which enables them in PROTECT/damping) and holds each at its live joints at once."""
    controller_config = config.controller
    arms = {}
    try:
        for side in ("left", "right"):
            port = config.arms[side].can_port
            print(f"[controller] connecting {side} arm on {port} (type {controller_config.arm_type})", file=sys.stderr)
            arm = SDKArm(
                side,
                single_arm_class({"can_port": port, "type": controller_config.arm_type}),
                controller_config.arm_type,
                controller_config.gripper_duration_s,
            )
            arms[side] = arm
            reading = arm.reading()
            if reading["problems"]:
                raise RuntimeError(f"{side}: {'; '.join(reading['problems'])}")
            arm.hold_live(controller_config.hold_duration_s)
            joints = np.round(np.rad2deg(reading["position"][:6]), 1).tolist()
            print(f"[controller] {side} holds at {joints} deg, gripper {reading['position'][6]:.3f}", file=sys.stderr)
        return arms
    except BaseException:
        release(arms)
        raise


def release(arms):
    """Damps and closes every connected arm: the arms sink afterwards unless supported."""
    for side, arm in arms.items():
        try:
            arm.arm.damp(2.0)
        except Exception as error:
            print(f"[controller] {side}: damp failed: {error}", file=sys.stderr)
        try:
            arm.arm.close()
        except Exception as error:
            print(f"[controller] {side}: close failed: {error}", file=sys.stderr)


def print_reading(socket_path):
    """Prints the running controller's raw reading of both arms: joints in degrees, gripper in SDK units."""
    import json

    from pear.deploy.station.control.robots.arx_x5.hardware import ControllerConnection

    connection = ControllerConnection(socket_path)
    try:
        arms = connection.request({"op": "read"})["arms"]
    finally:
        connection.close()
    for reading in arms.values():
        reading["joints_deg"] = np.round(np.rad2deg(reading["position"][:6]), 2).tolist()
        reading["gripper"] = round(reading["position"][6], 4)
        reading["feedback_age_s"] = round(reading.pop("now") - reading.pop("stamp"), 4)
        del reading["position"]
        reading["velocity"] = np.round(reading["velocity"], 4).tolist()
    print(json.dumps(arms, indent=2))


def load_robot_config(config_path, overrides):
    from pear.deploy.station.control.robot import BaseRobot
    from pear.deploy.station.control.robots.arx_x5.robot import ARXX5Robot

    station = BaseRobot.load_config(Path(config_path), overrides)
    return ARXX5Robot(station).robot_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the station.yaml the station runs with")
    parser.add_argument(
        "--read", action="store_true", help="print one reading of both arms from the running controller, and exit"
    )
    parser.add_argument("overrides", nargs="*", help="key=value overrides of the station configuration")
    args = parser.parse_args(argv)

    config = load_robot_config(args.config, args.overrides)
    if args.read:
        print_reading(config.controller.socket)
        return
    single_arm_class = load_sdk(config.controller.sdk_root)
    controller = Controller({}, config.controller.socket)
    controller.bind()
    try:
        arms = connect_arms(config, single_arm_class)
    except BaseException:
        controller.listener.close()
        Path(controller.socket_path).unlink(missing_ok=True)
        raise
    controller.arms = arms
    last_interrupt = [0.0]

    def interrupt(*_):
        now = time.monotonic()
        if now - last_interrupt[0] <= SECOND_INTERRUPT_S:
            print("\n[controller] stopping: damping and releasing both arms", file=sys.stderr, flush=True)
            controller.stop()
            return
        last_interrupt[0] = now
        print(
            "\n[controller] Ctrl+C: the arms still hold. Releasing damps them and they SINK: support them first, "
            f"then press Ctrl+C again within {SECOND_INTERRUPT_S:.0f} s.",
            file=sys.stderr,
            flush=True,
        )

    def terminate(*_):
        controller.stop()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, terminate)
    def serve():
        try:
            controller.serve()
        except Exception as error:
            # Without a socket no station can command the arms, but they keep holding: releasing would drop them.
            print(f"[controller] socket server failed: {error!r}; the arms keep holding. Support them, then press "
                  "Ctrl+C twice to release.", file=sys.stderr, flush=True)

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    warned_at = 0.0
    try:
        while not controller.stopping.wait(1.0):
            with controller.lock:  # also latches an overheated arm while no station reads it
                hottest = {side: arm.reading()["max_temperature_c"] for side, arm in arms.items()}
            if max(hottest.values()) >= TEMPERATURE_WARN_C and time.monotonic() - warned_at > 10:
                warned_at = time.monotonic()
                print(f"[controller] motor temperatures (max, C): {hottest}", file=sys.stderr, flush=True)
    finally:
        controller.stop()
        with controller.lock:
            release(arms)


if __name__ == "__main__":
    main()
