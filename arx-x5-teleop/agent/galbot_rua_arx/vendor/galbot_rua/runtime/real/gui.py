"""Read-only HTTP access to Galbot Control. No generic command endpoint."""

import hashlib
import json
import re
from http.client import HTTPConnection
from urllib.parse import urlsplit

CHANNELS = {
    "cam_head": "head_left_camera",
    "cam_head_right": "head_right_camera",
    "cam_left_wrist": "left_arm_camera",
    "cam_right_wrist": "right_arm_camera",
}


class GuiReader:
    def __init__(self, origin, *, connect=HTTPConnection):
        parsed = urlsplit(origin)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("expected GUI origin, e.g. http://robot:18080")
        self.connect = lambda: connect(parsed.hostname, parsed.port or 80, timeout=6)

    def _read(self, path):
        # No redirects, proxies, credentials, leases or POST requests.
        if not re.fullmatch(
            r"snapshot|artifacts/artifact-[a-f0-9]{32}/(?:manifest\.json|state/capture_context\.json|"
            r"calibration/[a-z_]+\.(?:rgb|depth)\.json|channels/[a-z_]+/(?:rgb\.bgr8|depth\.raw))",
            path,
        ):
            raise ValueError("not a read-only resource")
        conn = self.connect()
        try:
            conn.request("GET", "/api/v1/" + path)
            res = conn.getresponse()
            if res.status != 200:
                raise IOError(f"{path}: HTTP {res.status}")
            limit = 32 * 1024 * 1024
            data = res.read(limit + 1)
            if len(data) > limit:
                raise ValueError("oversize response")
            return data
        finally:
            conn.close()

    def snapshot(self):
        return json.loads(self._read("snapshot"))

    def capture(self, camera, artifact_id, snapshot):
        """Fetch an existing capture by ID. Never creates a file on the robot."""
        channel = CHANNELS[camera]
        prefix = f"artifacts/{artifact_id}/"
        manifest = json.loads(self._read(prefix + "manifest.json"))
        if (
            manifest["artifactId"] != artifact_id
            or manifest["kind"] != "camera.capture"
        ):
            raise ValueError("unexpected artifact")
        files = {item["path"]: item for item in manifest["files"]}

        def checked(path):
            entry = files[path]
            raw = self._read(prefix + path)
            if (
                len(raw) != entry["sizeBytes"]
                or hashlib.sha256(raw).hexdigest() != entry["sha256"]
            ):
                raise ValueError("capture integrity failure: " + path)
            return raw

        from .vision import Frame

        return Frame.decode(channel, manifest["metadata"], snapshot, checked)
