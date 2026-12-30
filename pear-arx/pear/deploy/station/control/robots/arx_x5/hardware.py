"""The X5 arms through the ARX SDK controller (sdk_controller.py), and the RGB cameras through their vendor SDKs.

The controller process owns CAN, motor enabling and power-off, and keeps holding the last target while no station is
connected. This driver only reads the arms and streams joint targets to it over its Unix socket; it never starts the
controller or changes the hardware's configuration.
"""

import threading
import time
from multiprocessing.connection import Client

import numpy as np

from pear.deploy.station.control.cameras import CameraSource
from pear.deploy.station.control.joint.arm_state import ArmState
from pear.deploy.station.control.joint.driver import JointDriver

IMAGE_SIZE = (640, 480)  # RoboDojo's camera resolution, width x height


class ControllerConnection:
    """The station's one connection to the SDK controller: a request and its reply at a time."""

    TIMEOUT_S = 1.0

    def __init__(self, socket_path):
        try:
            self.connection = Client(str(socket_path), family="AF_UNIX")
        except (FileNotFoundError, ConnectionRefusedError) as error:
            raise RuntimeError(
                f"No ARX SDK controller listens on {socket_path}; start examples/deploy/arx_x5/run_controllers.sh"
            ) from error
        self.lock = threading.Lock()
        try:
            self.request({"op": "ping"})
        except BaseException:
            self.connection.close()
            raise

    def request(self, message):
        with self.lock:
            if self.connection.closed:
                raise RuntimeError("The connection to the ARX SDK controller is closed; reopen the station")
            self.connection.send(message)
            if not self.connection.poll(self.TIMEOUT_S):
                # a late reply would answer the next request: this connection is not used again
                self.connection.close()
                raise TimeoutError("The ARX SDK controller did not answer")
            reply = self.connection.recv()
        if not reply.get("ok"):
            raise RuntimeError(f"ARX SDK controller: {reply.get('error')}")
        return reply

    def close(self):
        with self.lock:
            self.connection.close()


class ARXX5Driver(JointDriver):
    def __init__(self, control_config, robot_config, connection=None):
        robot_config.require_commissioned()
        self.config, self.control_config = robot_config, control_config
        self.connection = connection or ControllerConnection(robot_config.controller.socket)
        self.states = {}
        try:
            deadline = time.monotonic() + 5
            while True:
                try:
                    self.read()
                    break
                except RuntimeError:
                    if time.monotonic() > deadline:
                        raise
                time.sleep(0.02)
        except BaseException:
            self.connection.close()
            raise

    @staticmethod
    def decode_state(arm, position, velocity, stamp, sampled):
        position = np.array(position, dtype=float)
        velocity = np.array(velocity, dtype=float)
        if position.shape != (7,) or velocity.shape != (7,) or not np.isfinite([position, velocity]).all():
            raise ValueError("Invalid X5 SDK joint vectors")
        closed, opened = arm.gripper_readings
        position[:6] += arm.joint_offsets
        position[6] = (position[6] - closed) / (opened - closed)
        velocity[6] /= opened - closed
        return ArmState(tuple(position), tuple(velocity), sampled, stamp)

    def receive(self, side, reading):
        """Stores one arm's reading from the controller; a reading whose feedback is no newer is ignored, so it never
        refreshes the feedback's freshness."""
        if reading["problems"]:
            raise RuntimeError(f"{side}: X5 hardware fault: {'; '.join(reading['problems'])}")
        stamp = int(round(reading["stamp"] * 1e9))  # the oldest motor feedback, time.time() in the controller
        age = reading["now"] - reading["stamp"]
        if stamp <= 0 or not -0.01 <= age <= self.control_config.state_timeout_s:
            raise RuntimeError(f"{side}: stale X5 motor feedback ({age:.3f} s old)")
        previous = self.states.get(side)
        if previous is not None and stamp <= previous.sample_id:
            return
        sampled = time.monotonic() - max(0.0, age)
        self.states[side] = self.decode_state(
            self.config.arms[side], reading["position"], reading["velocity"], stamp, sampled
        )

    def read(self):
        readings = self.connection.request({"op": "read"})["arms"]
        if set(readings) != {"left", "right"}:
            raise RuntimeError("Missing X5 arm feedback")
        for side, reading in readings.items():
            self.receive(side, reading)
        states = dict(self.states)
        for side, state in states.items():
            if not ArmState.is_fresh(time.monotonic() - state.sampled_monotonic_s, self.control_config.state_timeout_s):
                raise RuntimeError(f"{side}: stale X5 feedback")
        return states

    def read_for_recovery(self):
        # After an SDK fault the arm is in the SDK's own protection: restart the controller, then reopen the station.
        raise RuntimeError("X5 fault recovery: check the arms, then restart the SDK controller and the station")

    def encode_target(self, arm, target):
        values = np.asarray(target, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Expected seven finite X5 target coordinates")
        limits = arm.limits
        # the first hold re-issues the feedback, which may rest just past a bound against a mechanical stop
        allowance = self.config.feedback_position_tolerance
        if np.any(values < np.asarray(limits.lower_bounds) - allowance) or np.any(
            values > np.asarray(limits.upper_bounds) + allowance
        ):
            raise ValueError("X5 target outside commissioned bounds")
        closed, opened = arm.gripper_commands
        return [*(values[:6] - arm.joint_offsets), closed + values[6] * (opened - closed)]

    def send(self, targets, velocities=None):
        if set(targets) != {"left", "right"}:
            raise ValueError("Both X5 targets are required")
        # Validate both sides before either is sent; the controller checks both again before commanding either.
        raw = {side: [float(v) for v in self.encode_target(self.config.arms[side], t)] for side, t in targets.items()}
        self.connection.request({"op": "send", "targets": raw, "duration": self.control_config.control_period_s})

    def close(self):
        # The station control loop stops/holds first; the controller keeps holding the last target.
        self.connection.close()


class CameraStream:
    """One camera's colour stream, grabbed by a thread of its own; the latest frame is kept."""

    WARMUP_FRAMES = 15  # skipped while auto exposure settles

    def __init__(self, role, camera):
        self.role, self.camera = role, camera
        self.frame, self.error = None, None
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        width, height = camera.capture_resolution
        self.stop, self.grab = (self.open_realsense if camera.kind == "realsense" else self.open_orbbec)(
            camera.serial, width, height, camera.fps
        )
        self.thread = threading.Thread(target=self.run, name=f"camera-{role}", daemon=True)
        self.thread.start()

    @staticmethod
    def open_realsense(serial, width, height, fps):
        import pyrealsense2 as rs

        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        pipeline = rs.pipeline()
        pipeline.start(config)

        def grab():
            frame = pipeline.wait_for_frames(1000).get_color_frame()
            if not frame:
                return None, None
            return np.asanyarray(frame.get_data()).copy(), int(frame.get_frame_number())

        return pipeline.stop, grab

    @staticmethod
    def open_orbbec(serial, width, height, fps):
        from pyorbbecsdk import Config, Context, OBFormat, OBLogLevel, OBSensorType, Pipeline

        context = Context()
        context.set_logger_level(OBLogLevel.ERROR)
        devices = context.query_devices()
        device = next(
            (
                devices.get_device_by_index(i)
                for i in range(devices.get_count())
                if devices.get_device_by_index(i).get_device_info().get_serial_number() == serial
            ),
            None,
        )
        if device is None:
            raise RuntimeError(f"No Orbbec camera with serial {serial}")
        pipeline, config = Pipeline(device), Config()
        profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        config.enable_stream(profiles.get_video_stream_profile(width, height, OBFormat.RGB, fps))
        pipeline.start(config)

        def grab():
            frames = pipeline.wait_for_frames(1000)
            frame = frames.get_color_frame() if frames is not None else None
            if frame is None:
                return None, None
            rgb = np.frombuffer(frame.get_data(), np.uint8).reshape(frame.get_height(), frame.get_width(), 3)
            return rgb.copy(), int(frame.get_index())

        def stop():
            pipeline.stop()
            del context_holder[:]

        context_holder = [context, device]  # keep the SDK context alive as long as its pipeline
        return stop, grab

    @staticmethod
    def to_station_image(rgb, rotate_180):
        """Returns a frame as RoboDojo's 640x480 RGB, resized (full view) from another capture mode."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected an RGB frame, not {rgb.shape}")
        if rgb.shape[:2] != IMAGE_SIZE[::-1]:
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
        if rotate_180:
            rgb = rgb[::-1, ::-1]
        return np.ascontiguousarray(rgb)

    def run(self):
        skipped = 0
        while not self.stopping.is_set():
            try:
                rgb, number = self.grab()
                if rgb is None:
                    continue
                if skipped < self.WARMUP_FRAMES:
                    skipped += 1
                    continue
                frame = {
                    "rgb": self.to_station_image(rgb, self.camera.rotate_180),
                    "received_monotonic_s": time.monotonic(),
                    "frame_number": number,
                }
                with self.lock:
                    self.frame, self.error = frame, None
            except Exception as error:
                with self.lock:
                    self.error = f"{type(error).__name__}: {error}"
                self.stopping.wait(0.2)

    def latest(self):
        with self.lock:
            return self.frame, self.error

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
        self.stop()


class LiveCameras(CameraSource):
    def __init__(self, robot_config):
        if blockers := robot_config.camera_blockers():
            raise RuntimeError("Camera configuration incomplete: " + "; ".join(blockers))
        self.streams = {}
        try:
            for role, camera in robot_config.cameras.items():
                self.streams[role] = CameraStream(role, camera)
        except BaseException:
            self.close()
            raise

    def read_preview(self):
        frames, errors = {}, {}
        now = time.monotonic()
        for role, stream in self.streams.items():
            frame, error = stream.latest()
            if frame is not None and now - frame["received_monotonic_s"] <= self.MAX_AGE_S:
                frames[role] = frame
            else:
                errors[role] = error or "No fresh camera image"
        return frames, errors

    def close(self):
        for stream in self.streams.values():
            stream.close()
