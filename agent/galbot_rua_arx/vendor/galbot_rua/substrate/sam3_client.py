"""Unified Unix-socket client for local SAM 3.1 segmentation daemon (sim & real robots)."""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import socket
import struct
import threading
from typing import Any, Sequence

import numpy as np

_SAM3_MAX_BYTES = 32 * 1024 * 1024


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        part = conn.recv(n - len(out))
        if not part:
            raise EOFError("short SAM3 frame")
        out.extend(part)
    return bytes(out)


def _recv_msg(conn: socket.socket) -> dict[str, Any]:
    n = struct.unpack("!I", _recv_exact(conn, 4))[0]
    if not 0 < n <= _SAM3_MAX_BYTES:
        raise ValueError(f"invalid SAM3 frame length: {n}")
    return json.loads(_recv_exact(conn, n))


def _send_msg(conn: socket.socket, value: dict[str, Any]) -> None:
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    if len(raw) > _SAM3_MAX_BYTES:
        raise ValueError("SAM3 frame exceeds bound")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


@dataclass
class SamMaskResult:
    found: bool
    score: float | None = None
    box: list[float] | None = None
    mask: np.ndarray | None = None
    reason: str | None = None


@dataclass
class LocateResult:
    """Unified 0-step SAM 3.1 + calibrated 3D localization result."""

    found: bool
    prompt: str
    camera: str
    xyz: tuple[float, float, float] | None = None
    top_z: float | None = None
    min_xyz: tuple[float, float, float] | None = None
    max_xyz: tuple[float, float, float] | None = None
    pixel_rc: tuple[int, int] | None = None
    score: float | None = None
    box: list[float] | None = None
    n_valid_pixels: int = 0
    error: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.xyz, tuple):
            self.xyz = list(self.xyz)  # type: ignore[assignment]
        if isinstance(self.min_xyz, tuple):
            self.min_xyz = list(self.min_xyz)  # type: ignore[assignment]
        if isinstance(self.max_xyz, tuple):
            self.max_xyz = list(self.max_xyz)  # type: ignore[assignment]

    @property
    def center(self) -> list[float] | tuple[float, float, float] | None:
        return self.xyz

    def __getitem__(self, key: str) -> Any:
        if key == "center":
            return self.xyz
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key == "center" or hasattr(self, key))

    def keys(self) -> tuple[str, ...]:
        return (
            "found", "prompt", "camera", "xyz", "top_z", "min_xyz", "max_xyz",
            "pixel_rc", "score", "box", "n_valid_pixels", "error",
        )

    def items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self.keys()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "prompt": self.prompt,
            "camera": self.camera,
            "xyz": [round(v, 4) for v in self.xyz] if self.xyz is not None else None,
            "top_z": round(self.top_z, 4) if self.top_z is not None else None,
            "min_xyz": [round(v, 4) for v in self.min_xyz] if self.min_xyz is not None else None,
            "max_xyz": [round(v, 4) for v in self.max_xyz] if self.max_xyz is not None else None,
            "pixel_rc": list(self.pixel_rc) if self.pixel_rc is not None else None,
            "score": round(float(self.score), 3) if self.score is not None else None,
            "n_valid_pixels": int(self.n_valid_pixels),
            "error": self.error,
        }

    def __repr__(self) -> str:
        if not self.found:
            return f"LocateResult(found=False, prompt={self.prompt!r}, camera={self.camera!r}, error={self.error!r})"
        xyz_s = [round(v, 4) for v in self.xyz] if self.xyz else None
        return (
            f"LocateResult(found=True, prompt={self.prompt!r}, camera={self.camera!r}, "
            f"xyz={xyz_s}, top_z={round(self.top_z, 4) if self.top_z is not None else None}, "
            f"score={round(float(self.score), 3) if self.score is not None else None}, n={self.n_valid_pixels})"
        )


class RemoteSam3Client:
    """Lossless Unix-socket client for per-node shared SAM 3.1 daemon with LRU frame+prompt cache."""

    def __init__(
        self,
        socket_path: str | None,
        *,
        task: str = "galbot_rua",
        case_id: str = "ep0",
        timeout_s: float = 120.0,
    ) -> None:
        self.socket_path = str(socket_path or "").strip()
        self.task = str(task)
        self.case_id = str(case_id)
        self.timeout_s = float(timeout_s)
        self._cache: OrderedDict[tuple[str, str | None, tuple[int, int] | None, float], SamMaskResult] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_hits = 0
        self.rpc_calls = 0

    @property
    def available(self) -> bool:
        return bool(self.socket_path) and Path(self.socket_path).exists()

    def segment(
        self,
        image: np.ndarray,
        *,
        text_prompt: str | None = None,
        point: Sequence[int] | None = None,
        min_score: float = 0.2,
    ) -> SamMaskResult:
        if not self.available:
            return SamMaskResult(found=False, reason=f"SAM3 socket unavailable: {self.socket_path!r}")
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            return SamMaskResult(found=False, reason=f"RGB image required, got shape {pixels.shape}")
        pt_payload = [int(point[0]), int(point[1])] if point is not None else None
        pt_key = (int(point[0]), int(point[1])) if point is not None else None
        prompt_key = text_prompt.strip().lower() if isinstance(text_prompt, str) else None
        img_digest = hashlib.blake2b(pixels.tobytes(), digest_size=16).hexdigest()
        cache_key = (img_digest, prompt_key, pt_key, round(float(min_score), 3))
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                self.cache_hits += 1
                return cached
        request = {
            "task": self.task,
            "case_id": self.case_id,
            "shape": list(pixels.shape),
            "rgb": base64.b64encode(pixels.tobytes()).decode("ascii"),
            "text_prompt": text_prompt,
            "point": pt_payload,
            "min_score": float(min_score),
        }
        try:
            self.rpc_calls += 1
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(self.timeout_s)
                conn.connect(self.socket_path)
                _send_msg(conn, request)
                result = _recv_msg(conn)
        except Exception as exc:
            return SamMaskResult(found=False, reason=f"SAM3 RPC error: {exc}")

        if result.get("error"):
            return SamMaskResult(found=False, reason=f"SAM3 server error: {result['error']}")
        mask = None
        if result.get("mask") is not None and result.get("mask_shape"):
            shape = tuple(int(v) for v in result["mask_shape"])
            raw = base64.b64decode(result["mask"], validate=True)
            mask = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: int(np.prod(shape))].reshape(shape).astype(bool)
        res = SamMaskResult(
            found=bool(result.get("found")),
            score=(float(result["score"]) if result.get("score") is not None else None),
            box=list(result["box"]) if isinstance(result.get("box"), (list, tuple)) else None,
            mask=mask,
            reason=str(result["reason"]) if result.get("reason") else None,
        )
        with self._cache_lock:
            self._cache[cache_key] = res
            while len(self._cache) > 64:
                self._cache.popitem(last=False)
        return res


__all__ = ["LocateResult", "RemoteSam3Client", "SamMaskResult"]
