"""KPNet through the kp_server HTTP API. Instances (lzk5090, reached through ssh tunnels on franka):
  left    real-kp-26530         left wrist (the validated one)
  right   real-kp-right-26532   right wrist, T023 (kp_right.sh): right calibration, flipped-image charger keypoints
  mirror  real-kp-mirror-26531  T020 mirror world (virtual left wrist = real right wrist mirrored), fallback only"""
from __future__ import annotations

from pipeline.components import KeypointLocator


class KpServerHttp(KeypointLocator):
    """components.kpnet: impl kp_server_http, url_left, url_right, url_mirror, frames (fresh wrist frames per measurement;
    the server medians the charger pose over the frames after /reset_hold, as astra_run's measure_plug_offset does).
    build() gives the spec; bind(key) picks the instance."""

    def __init__(self, spec):
        self.urls = {"left": spec.take("url_left", "http://127.0.0.1:26530"),
                     "right": spec.take("url_right", "http://127.0.0.1:26532"),
                     "mirror": spec.take("url_mirror", "http://127.0.0.1:26531")}
        self.frames = int(spec.take("frames", 6))
        spec.done()
        self.url, self.key, self._vis = None, None, None

    def bind(self, key: str) -> "KpServerHttp":
        import copy
        from kp_insert import Vision
        out = copy.copy(self)
        out.key, out.url = key, self.urls[key]
        out._vis = Vision(out.url)
        return out

    def ready(self) -> dict:
        return self._vis.get()

    def set_strip(self, T):
        import json
        self._vis.post("/reset", b"")
        self._vis.post("/set_strip", json.dumps(dict(T=T)).encode(), "application/json")

    def measure(self, frames):
        self._vis.post("/reset_hold", b"")
        r = {}
        raw = []
        for rgb, q6 in frames:
            r = self._vis.frame("/measure", rgb, q6)
            raw.append({k: v for k, v in r.items() if k not in ("uv", "vis")})
        return dict(r, _frames=raw)
