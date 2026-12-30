"""Unified 3D Code Execution & Direct-EEF Substrate (Paper Section 2)."""
from __future__ import annotations

from .base_adapter import BaseBenchAdapter, LiveHostAdapter, MotionCancelled, SyntheticTabletopAdapter
from .capabilities import (
    CapabilitySpec,
    SensorModalityBoundaryError,
    enforce_rgbd_allowed,
    is_rgbd_allowed,
    libero_capability,
    real_galbot_capability,
    robocasa_capability,
    robocoliseum_capability,
    robodojo_capability,
    robotwin_capability,
    ruabench_capability,
)
from .geometry import (
    classify_rgb_color_tag,
    encode_rgb_jpeg_b64,
    encode_rgb_png_bytes,
    extract_local_scene_3d_opengl,
    pick_not_none,
    project_mask_opengl,
    project_mask_to_xyz,
    quat_angle_rad,
    quat_wxyz_to_rotmat,
    triangulate_two_rays,
)
from .repl import BaseBenchLiveAdapter, PersistentRoboRepl, extract_rpc_base_url
from .sam3_client import LocateResult, RemoteSam3Client, SamMaskResult

__all__ = [
    "BaseBenchAdapter",
    "BaseBenchLiveAdapter",
    "CapabilitySpec",
    "LiveHostAdapter",
    "LocateResult",
    "MotionCancelled",
    "PersistentRoboRepl",
    "RemoteSam3Client",
    "SamMaskResult",
    "SensorModalityBoundaryError",
    "SyntheticTabletopAdapter",
    "classify_rgb_color_tag",
    "encode_rgb_jpeg_b64",
    "encode_rgb_png_bytes",
    "enforce_rgbd_allowed",
    "extract_local_scene_3d_opengl",
    "extract_rpc_base_url",
    "is_rgbd_allowed",
    "libero_capability",
    "pick_not_none",
    "project_mask_opengl",
    "project_mask_to_xyz",
    "quat_angle_rad",
    "quat_wxyz_to_rotmat",
    "real_galbot_capability",
    "robocasa_capability",
    "robocoliseum_capability",
    "robodojo_capability",
    "robotwin_capability",
    "ruabench_capability",
    "triangulate_two_rays",
]
