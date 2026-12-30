"""Colour-camera cache for the ARX X5 hardware node (RealSense + Orbbec).

Robodojo cameras come from ``robots.zoo.arx_x5.station.CAMERAS``: an Orbbec Gemini
335L for ``cam_high`` and two RealSense wrist cameras (left D435, right D435i since
2026-11-05; D405s before, hence the ``D405`` names below). Images are published as BGR.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from robots.zoo.arx_x5 import station

logger = logging.getLogger(__name__)

ARX_X5_CAMERA_KEYS: tuple[str, ...] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
# "auto" keeps the camera's own auto exposure/white balance (no d405_profile.yaml).
ARX_X5_LIGHTING_PROFILES: tuple[str, ...] = ("auto", "day", "night")
DEFAULT_ARX_X5_D405_CAMERAS: dict[str, str] = {
    key: serial for key, (kind, serial, _) in station.CAMERAS.items() if kind == "realsense"
}
DEFAULT_ARX_X5_ORBBEC_CAMERAS: dict[str, str] = {
    key: serial for key, (kind, serial, _) in station.CAMERAS.items() if kind == "orbbec"
}
ROTATE_180_CAMERAS: frozenset[str] = frozenset(
    key for key, (_, _, rotate) in station.CAMERAS.items() if rotate
)
# The old Robodojo D405s delivered no colour frames in 640x480; 848x480 worked
# (2026-10-30). The D435/D435i deliver both (checked 2026-11-05); 848x480 is kept so
# the published image keeps the same full, resized view.
DEFAULT_D405_NATIVE_RESOLUTION: tuple[int, int] = (848, 480)
DEFAULT_ARX_X5_D405_PROFILE_PATH = Path(__file__).with_name("d405_profile.yaml")


@dataclasses.dataclass(frozen=True)
class RealSenseColorProfile:
    enable_auto_exposure: bool
    exposure: float
    gain: float
    enable_auto_white_balance: bool
    white_balance: float
    bgr_gains: tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class RealSenseCameraSpec:
    image_key: str
    serial: str | None = None
    device_index: int | None = None
    resolution: tuple[int, int] = (640, 480)
    fps: int = 30
    timeout_ms: int = 1000
    retry_interval_s: float = 5.0
    color_profile: RealSenseColorProfile | None = None
    # Capture mode when it differs from the published resolution (resized, full view).
    native_resolution: tuple[int, int] | None = None
    rotate_180: bool = False


@dataclasses.dataclass(frozen=True)
class OrbbecCameraSpec:
    image_key: str
    serial: str
    resolution: tuple[int, int] = (640, 480)
    fps: int = 30
    timeout_ms: int = 1000
    retry_interval_s: float = 5.0
    rotate_180: bool = False


def load_realsense_color_profiles(
    path: Path = DEFAULT_ARX_X5_D405_PROFILE_PATH,
    profile: str = "night",
) -> dict[str, RealSenseColorProfile]:
    if profile == "auto":
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"RealSense profile must be a mapping: {path}")

    if profile not in ARX_X5_LIGHTING_PROFILES:
        raise ValueError(
            f"Unknown RealSense lighting profile {profile!r}; "
            f"expected one of {ARX_X5_LIGHTING_PROFILES}"
        )

    # Accept the original camera-key-only file as a night profile so older
    # deployments can still be rolled back without rewriting their config.
    legacy_format = set(raw) == set(ARX_X5_CAMERA_KEYS)
    file_profiles = tuple(name for name in ARX_X5_LIGHTING_PROFILES if name != "auto")
    if legacy_format:
        if profile != "night":
            raise ValueError(
                f"RealSense profile file {path} only contains the legacy night profile"
            )
        selected = raw
    else:
        unknown = set(raw) - set(file_profiles)
        missing = set(file_profiles) - set(raw)
        if unknown or missing:
            raise ValueError(
                f"RealSense lighting profiles mismatch: missing={sorted(missing)} "
                f"unknown={sorted(unknown)}"
            )
        selected = raw[profile]
    if not isinstance(selected, dict):
        raise ValueError(f"RealSense profile {profile!r} must be a mapping")
    unknown = set(selected) - set(ARX_X5_CAMERA_KEYS)
    missing = set(ARX_X5_CAMERA_KEYS) - set(selected)
    if unknown or missing:
        raise ValueError(
            f"RealSense profile {profile!r} camera keys mismatch: "
            f"missing={sorted(missing)} unknown={sorted(unknown)}"
        )

    profiles: dict[str, RealSenseColorProfile] = {}
    for image_key in ARX_X5_CAMERA_KEYS:
        values = selected[image_key]
        if not isinstance(values, dict):
            raise ValueError(f"RealSense profile {image_key!r} must be a mapping")
        bgr_gains = tuple(float(value) for value in values["bgr_gains"])
        if len(bgr_gains) != 3 or any(value <= 0 for value in bgr_gains):
            raise ValueError(f"RealSense profile {image_key!r} bgr_gains must be 3 positive values")
        profiles[image_key] = RealSenseColorProfile(
            enable_auto_exposure=bool(values["enable_auto_exposure"]),
            exposure=float(values["exposure"]),
            gain=float(values["gain"]),
            enable_auto_white_balance=bool(values["enable_auto_white_balance"]),
            white_balance=float(values["white_balance"]),
            bgr_gains=bgr_gains,
        )
    return profiles


def parse_resolution(value: str) -> tuple[int, int]:
    width_text, height_text = value.strip().lower().split("x", maxsplit=1)
    width, height = int(width_text), int(height_text)
    if width <= 0 or height <= 0:
        raise ValueError("RealSense resolution dimensions must be positive")
    return width, height


def parse_realsense_camera_specs(
    specs: list[str],
    *,
    resolution: tuple[int, int],
    fps: int,
    timeout_ms: int,
    profile: str = "night",
    native_resolution: tuple[int, int] | None = None,
) -> tuple[RealSenseCameraSpec, ...]:
    color_profiles = load_realsense_color_profiles(profile=profile)
    cameras: list[RealSenseCameraSpec] = []
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"Expected RealSense camera spec KEY=SERIAL_OR_INDEX, got {raw!r}")
        image_key, selector = (part.strip() for part in raw.split("=", 1))
        if image_key not in ARX_X5_CAMERA_KEYS:
            raise ValueError(
                f"Unknown ARX X5 camera key {image_key!r}; expected one of {ARX_X5_CAMERA_KEYS}"
            )
        if not selector:
            raise ValueError(f"Missing RealSense selector in {raw!r}")
        serial: str | None = selector
        device_index: int | None = None
        if selector.startswith("index:"):
            serial = None
            device_index = int(selector.removeprefix("index:"))
        cameras.append(
            RealSenseCameraSpec(
                image_key=image_key,
                serial=serial,
                device_index=device_index,
                resolution=resolution,
                fps=fps,
                timeout_ms=timeout_ms,
                color_profile=color_profiles.get(image_key),
                native_resolution=native_resolution,
                rotate_180=image_key in ROTATE_180_CAMERAS,
            )
        )
    return tuple(cameras)


def parse_orbbec_camera_specs(
    specs: list[str],
    *,
    resolution: tuple[int, int],
    fps: int,
    timeout_ms: int,
) -> tuple[OrbbecCameraSpec, ...]:
    cameras: list[OrbbecCameraSpec] = []
    for raw in specs:
        image_key, _, serial = (part.strip() for part in raw.partition("="))
        if image_key not in ARX_X5_CAMERA_KEYS or not serial:
            raise ValueError(f"Expected Orbbec camera spec KEY=SERIAL with a known key, got {raw!r}")
        cameras.append(
            OrbbecCameraSpec(
                image_key=image_key,
                serial=serial,
                resolution=resolution,
                fps=fps,
                timeout_ms=timeout_ms,
                rotate_180=image_key in ROTATE_180_CAMERAS,
            )
        )
    return tuple(cameras)


def default_realsense_camera_specs(
    *,
    resolution: tuple[int, int],
    fps: int,
    timeout_ms: int,
    profile: str = "night",
    native_resolution: tuple[int, int] | None = None,
) -> tuple[RealSenseCameraSpec, ...]:
    color_profiles = load_realsense_color_profiles(profile=profile)
    return tuple(
        RealSenseCameraSpec(
            image_key=image_key,
            serial=serial,
            resolution=resolution,
            fps=fps,
            timeout_ms=timeout_ms,
            color_profile=color_profiles.get(image_key),
            native_resolution=native_resolution,
            rotate_180=image_key in ROTATE_180_CAMERAS,
        )
        for image_key, serial in DEFAULT_ARX_X5_D405_CAMERAS.items()
    )


def default_robodojo_camera_specs(
    *,
    resolution: tuple[int, int],
    fps: int,
    timeout_ms: int,
    profile: str = "auto",
    native_resolution: tuple[int, int] | None = DEFAULT_D405_NATIVE_RESOLUTION,
) -> tuple[RealSenseCameraSpec | OrbbecCameraSpec, ...]:
    """Station cameras in ARX_X5_CAMERA_KEYS order: Orbbec cam_high + D405 wrists."""
    realsense = default_realsense_camera_specs(
        resolution=resolution,
        fps=fps,
        timeout_ms=timeout_ms,
        profile=profile,
        native_resolution=native_resolution,
    )
    orbbec = parse_orbbec_camera_specs(
        [f"{key}={serial}" for key, serial in DEFAULT_ARX_X5_ORBBEC_CAMERAS.items()],
        resolution=resolution,
        fps=fps,
        timeout_ms=timeout_ms,
    )
    by_key = {spec.image_key: spec for spec in (*realsense, *orbbec)}
    return tuple(by_key[key] for key in ARX_X5_CAMERA_KEYS if key in by_key)


def merge_realsense_camera_specs(
    defaults: tuple[Any, ...],
    overrides: tuple[Any, ...],
    *,
    disabled_cameras: tuple[str, ...] = (),
) -> tuple[Any, ...]:
    merged = {spec.image_key: spec for spec in defaults}
    merged.update({spec.image_key: spec for spec in overrides})
    disabled = set(disabled_cameras)
    return tuple(spec for key, spec in merged.items() if key not in disabled)


def list_realsense_devices() -> tuple[dict[str, str], ...]:
    import pyrealsense2 as rs

    devices = rs.context().query_devices()
    return tuple(
        {
            "index": str(index),
            "name": device.get_info(rs.camera_info.name),
            "serial": device.get_info(rs.camera_info.serial_number),
        }
        for index, device in enumerate(devices)
    )


def _finish_image(image: np.ndarray, resolution: tuple[int, int], rotate_180: bool) -> np.ndarray:
    width, height = resolution
    if image.shape[1] != width or image.shape[0] != height:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if rotate_180:
        image = cv2.rotate(image, cv2.ROTATE_180)
    return np.ascontiguousarray(image)


class _CameraWorker:
    """One background capture thread with a latest-frame cache and retry loop."""

    kind = "camera"

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._latest: np.ndarray | None = None
        self._frame_seq = 0
        self._state = "starting"
        self._last_frame_time: float | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"{self.kind}-{spec.image_key}",
            daemon=True,
        )
        self._thread.start()

    def snapshot_versioned(self) -> tuple[int, np.ndarray] | None:
        with self._lock:
            if self._latest is None:
                return None
            return self._frame_seq, self._latest.copy()

    def status(self) -> str:
        with self._lock:
            state = self._state
            last_frame_time = self._last_frame_time
        if last_frame_time is None:
            return state
        return f"{state}(age={time.monotonic() - last_frame_time:.1f}s)"

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def _store(self, image: np.ndarray) -> None:
        with self._lock:
            self._latest = image
            self._frame_seq += 1
            self._last_frame_time = time.monotonic()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._run_camera_loop()
            except Exception as exc:
                self._set_state("retrying")
                logger.warning(
                    "%s camera %s stopped; retrying in %.1f s: %s",
                    self.kind,
                    self.spec.image_key,
                    self.spec.retry_interval_s,
                    exc,
                )
                self._stop.wait(self.spec.retry_interval_s)

    def _run_camera_loop(self) -> None:
        raise NotImplementedError


class _RealSenseCameraWorker(_CameraWorker):
    kind = "RealSense"

    def __init__(self, spec: RealSenseCameraSpec) -> None:
        self._bgr_lut = self._build_bgr_lut(spec.color_profile)
        super().__init__(spec)

    @staticmethod
    def _build_bgr_lut(color_profile: RealSenseColorProfile | None) -> np.ndarray | None:
        if color_profile is None:
            return None
        gains = np.asarray(color_profile.bgr_gains, dtype=np.float32)
        values = np.arange(256, dtype=np.float32)[:, np.newaxis] * gains[np.newaxis, :]
        return np.clip(values, 0, 255).astype(np.uint8).reshape(256, 1, 3)

    def _resolve_serial(self, rs: Any) -> str:
        if self.spec.serial is not None:
            return self.spec.serial
        assert self.spec.device_index is not None
        devices = rs.context().query_devices()
        if self.spec.device_index < 0 or self.spec.device_index >= len(devices):
            raise RuntimeError(f"RealSense camera index {self.spec.device_index} is out of range")
        return devices[self.spec.device_index].get_info(rs.camera_info.serial_number)

    def _run_camera_loop(self) -> None:
        import pyrealsense2 as rs

        self._set_state("connecting")
        serial = self._resolve_serial(rs)
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        width, height = self.spec.native_resolution or self.spec.resolution
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, self.spec.fps)
        pipeline_profile = pipeline.start(config)
        self._apply_color_profile(rs, pipeline_profile)
        self._set_state("online")
        logger.info(
            "Started RealSense camera %s serial=%s capture=%dx%d publish=%dx%d rotate_180=%s",
            self.spec.image_key,
            serial,
            width,
            height,
            *self.spec.resolution,
            self.spec.rotate_180,
        )
        try:
            while not self._stop.is_set():
                frames = pipeline.wait_for_frames(self.spec.timeout_ms)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                image = np.asanyarray(color_frame.get_data()).copy()
                if self._bgr_lut is not None:
                    image = cv2.LUT(image, self._bgr_lut)
                self._store(_finish_image(image, self.spec.resolution, self.spec.rotate_180))
        finally:
            pipeline.stop()

    def _apply_color_profile(self, rs: Any, pipeline_profile: Any) -> None:
        color_profile = self.spec.color_profile
        if color_profile is None:
            return

        sensor = next(
            (
                candidate
                for candidate in pipeline_profile.get_device().query_sensors()
                if candidate.supports(rs.option.exposure)
            ),
            None,
        )
        if sensor is None:
            raise RuntimeError(f"RealSense camera {self.spec.image_key} has no exposure sensor")

        options = (
            (rs.option.enable_auto_exposure, float(color_profile.enable_auto_exposure)),
            (rs.option.exposure, color_profile.exposure),
            (rs.option.gain, color_profile.gain),
            (
                rs.option.enable_auto_white_balance,
                float(color_profile.enable_auto_white_balance),
            ),
            (rs.option.white_balance, color_profile.white_balance),
        )
        for option, value in options:
            if sensor.supports(option):
                sensor.set_option(option, value)

        logger.info(
            "Loaded D405 profile %s: auto_exposure=%s exposure=%.0f gain=%.0f "
            "auto_white_balance=%s white_balance=%.0f bgr_gains=%s",
            self.spec.image_key,
            color_profile.enable_auto_exposure,
            color_profile.exposure,
            color_profile.gain,
            color_profile.enable_auto_white_balance,
            color_profile.white_balance,
            color_profile.bgr_gains,
        )


class _OrbbecCameraWorker(_CameraWorker):
    """RGB-only Orbbec capture (pyorbbecsdk2), same approach as Robodojo physrsi_real."""

    kind = "Orbbec"

    def _run_camera_loop(self) -> None:
        from pyorbbecsdk import Config, Context, OBFormat, OBLogLevel, OBSensorType, Pipeline

        self._set_state("connecting")
        context = Context()
        context.set_logger_level(OBLogLevel.ERROR)
        devices = context.query_devices()
        device = next(
            (
                devices.get_device_by_index(index)
                for index in range(devices.get_count())
                if devices.get_device_by_index(index).get_device_info().get_serial_number()
                == self.spec.serial
            ),
            None,
        )
        if device is None:
            raise RuntimeError(f"Orbbec camera {self.spec.serial} not found")
        pipeline, config = Pipeline(device), Config()
        width, height = self.spec.resolution
        profile = pipeline.get_stream_profile_list(
            OBSensorType.COLOR_SENSOR
        ).get_video_stream_profile(width, height, OBFormat.RGB, self.spec.fps)
        config.enable_stream(profile)
        pipeline.start(config)
        self._set_state("online")
        logger.info(
            "Started Orbbec camera %s serial=%s %dx%d rotate_180=%s",
            self.spec.image_key,
            self.spec.serial,
            width,
            height,
            self.spec.rotate_180,
        )
        try:
            while not self._stop.is_set():
                frames = pipeline.wait_for_frames(self.spec.timeout_ms)
                color = frames.get_color_frame() if frames is not None else None
                if color is None:
                    continue
                rgb = np.frombuffer(color.get_data(), np.uint8).reshape(
                    color.get_height(), color.get_width(), 3
                )
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self._store(_finish_image(bgr, self.spec.resolution, self.spec.rotate_180))
        finally:
            pipeline.stop()


def _make_worker(spec: Any) -> _CameraWorker:
    if isinstance(spec, OrbbecCameraSpec):
        return _OrbbecCameraWorker(spec)
    return _RealSenseCameraWorker(spec)


class RealSenseCameraCache:
    """Latest-frame cache over RealSense and Orbbec workers (name kept for callers)."""

    def __init__(self, camera_specs: tuple[Any, ...]) -> None:
        self._workers = [_make_worker(spec) for spec in camera_specs]
        logger.info("Started %d camera worker(s)", len(self._workers))

    def snapshot(self) -> dict[str, np.ndarray]:
        return self.snapshot_versioned()[1]

    def snapshot_versioned(self) -> tuple[dict[str, int], dict[str, np.ndarray]]:
        seqs: dict[str, int] = {}
        images: dict[str, np.ndarray] = {}
        for worker in self._workers:
            versioned = worker.snapshot_versioned()
            if versioned is not None:
                seqs[worker.spec.image_key], images[worker.spec.image_key] = versioned
        return seqs, images

    def hardware_status(self) -> dict[str, str]:
        return {worker.spec.image_key: worker.status() for worker in self._workers}

    def close(self) -> None:
        for worker in self._workers:
            worker.stop()


CameraCache = RealSenseCameraCache
