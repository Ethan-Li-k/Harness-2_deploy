"""Local RTX 4090 SAM3 subprocess client supporting both text_prompt and point=[row, col]."""
from __future__ import annotations

import base64
import json
import os
import select
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from galbot_rua.runtime.hosts.sam3_local import Segmented

BASE = Path(__file__).resolve().parents[1]
RSI_ENV = BASE / ".rsi"
VENDOR_DIR = Path(__file__).resolve().parent / "vendor"


def _worker_main(checkpoint: str) -> None:
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    from galbot_rua.runtime.hosts.sam3_local import LocalSam3

    sam = LocalSam3(checkpoint)
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            raw = base64.b64decode(req["png_b64"])
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = sam.segment(
                rgb,
                text_prompt=req.get("text_prompt"),
                point=req.get("point"),
                min_score=float(req.get("min_score", 0.2)),
            )
            if not res.found or res.mask is None:
                resp = {"ok": True, "found": False, "score": res.score, "reason": res.reason}
            else:
                mask = np.asarray(res.mask, dtype=np.uint8)
                packed = np.packbits(mask.ravel())
                comp = zlib.compress(packed.tobytes(), level=1)
                resp = {
                    "ok": True,
                    "found": True,
                    "score": res.score,
                    "box": res.box,
                    "shape": [int(mask.shape[0]), int(mask.shape[1])],
                    "mask_zb64": base64.b64encode(comp).decode("ascii"),
                }
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(resp, separators=(",", ":")), flush=True)


class LocalSam3Subprocess:
    """Runs LocalSam3 inside agent/.rsi/venv on local RTX 4090 (compatible with NativeToolkit)."""

    def __init__(self, checkpoint: Path | None = None, startup_timeout_s: float = 90.0) -> None:
        ckpt = Path(checkpoint or (RSI_ENV / "assets/sam3.pt")).resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint missing: {ckpt}")
        py_bin = RSI_ENV / "venv/bin/python"
        if not py_bin.is_file():
            raise FileNotFoundError(f"RSI venv python missing: {py_bin}")
        env = dict(
            os.environ,
            LD_LIBRARY_PATH=f"{RSI_ENV / 'lib'}:{os.getenv('LD_LIBRARY_PATH', '')}",
            PYTHONPATH=f"{VENDOR_DIR}:{os.getenv('PYTHONPATH', '')}",
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self._lock = threading.Lock()
        self._p = subprocess.Popen(
            [str(py_bin), "-u", __file__, "--worker", str(ckpt)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            line = self._readline(startup_timeout_s)
            if line != "READY":
                err = self._p.stderr.read() if self._p.stderr else ""
                raise RuntimeError(f"SAM3 worker failed to start: got {line!r} stderr={err[-600:]}")
        except BaseException:
            self.close()
            raise

    def _readline(self, timeout_s: float) -> str:
        assert self._p.stdout is not None
        ready, _, _ = select.select([self._p.stdout], [], [], timeout_s)
        if not ready:
            raise TimeoutError(f"SAM3 worker timed out after {timeout_s}s")
        line = self._p.stdout.readline()
        if not line:
            err = self._p.stderr.read() if self._p.stderr else ""
            raise RuntimeError(f"SAM3 worker exited unexpectedly: {err[-600:]}")
        return line.strip()

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented:
        rgb = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode image for SAM3")
        req = {
            "png_b64": base64.b64encode(bytes(enc)).decode("ascii"),
            "text_prompt": text_prompt,
            "point": [int(point[0]), int(point[1])] if point is not None else None,
            "min_score": float(min_score),
        }
        with self._lock:
            assert self._p.stdin is not None
            self._p.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self._p.stdin.flush()
            resp = json.loads(self._readline(30.0))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "SAM3 worker error")
        if not resp.get("found"):
            return Segmented(False, score=resp.get("score"), reason=resp.get("reason"))
        h, w = int(resp["shape"][0]), int(resp["shape"][1])
        raw_bits = zlib.decompress(base64.b64decode(resp["mask_zb64"]))
        bits = np.unpackbits(np.frombuffer(raw_bits, dtype=np.uint8))[: h * w]
        mask = bits.reshape((h, w)).astype(bool)
        return Segmented(True, score=resp.get("score"), box=resp.get("box"), mask=mask)

    def close(self) -> None:
        if self._p.poll() is None:
            try:
                if self._p.stdin:
                    self._p.stdin.close()
            except Exception:
                pass
            self._p.terminate()
            try:
                self._p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self._p.kill()
                self._p.wait()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker_main(sys.argv[2])
