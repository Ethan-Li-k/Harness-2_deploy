"""Local SAM 3.1 worker and client. Forward the private socket using OpenSSH."""

import argparse
import base64
import io
import json
import math
import os
import socket
import socketserver
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..hosts.sam3_local import Segmented

LIMIT = 24 * 1024 * 1024
DEFAULT_SOCKET = "/run/galbot-rua-sam31.sock"


def _send(conn, data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > LIMIT:
        raise ValueError("request too large")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def _read(conn, n):
    chunks = bytearray()
    while len(chunks) < n:
        block = conn.recv(n - len(chunks))
        if not block:
            raise EOFError("incomplete SAM frame")
        chunks.extend(block)
    return chunks


def _receive(conn):
    (size,) = struct.unpack("!I", _read(conn, 4))
    if not 0 < size <= LIMIT:
        raise ValueError("invalid message length")
    return json.loads(_read(conn, size))


def _encode(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode()


def _decode(data, mode):
    with Image.open(
        io.BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]
    ) as im:
        if im.mode != mode or max(im.size) > 4096:
            raise ValueError("unexpected image mode or dimensions")
        return np.array(im)


class RemoteSam:
    def __init__(self, path=DEFAULT_SOCKET, timeout=60):
        self.path = str(path)
        self.timeout = timeout

    def _call(self, request):
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(self.timeout)
            conn.connect(self.path)
            _send(conn, request)
            response = _receive(conn)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def health(self):
        return self._call({"op": "health"})

    def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
        pixels = np.asarray(image)
        if (
            pixels.ndim != 3
            or pixels.shape[2] != 3
            or pixels.dtype != np.uint8
            or max(pixels.shape) > 4096
        ):
            raise ValueError("uint8 RGB required")
        response = self._call(
            dict(
                op="segment",
                rgb=_encode(pixels),
                text=text_prompt,
                point=point,
                threshold=min_score,
            )
        )
        mask = _decode(response["mask"], "1") if response.get("mask") else None
        if response["found"] and (
            mask is None or mask.shape != pixels.shape[:2] or not mask.any()
        ):
            raise ValueError("invalid mask")
        return Segmented(
            found=response["found"],
            mask=mask,
            score=response.get("score"),
            box=response.get("box"),
            reason=response.get("reason"),
        )


def infer(model, req):
    if req.get("op") != "segment":
        raise ValueError("unsupported operation")
    score = float(req["threshold"])
    text, point = req["text"], req["point"]
    if not 0 <= score <= 1 or (text is None) == (point is None):
        raise ValueError("expected exactly one prompt")
    if text is not None and (
        not isinstance(text, str) or not text.strip() or len(text) > 512
    ):
        raise ValueError("invalid prompt")
    rgb = _decode(req["rgb"], "RGB")
    if point is not None and (
        not isinstance(point, list)
        or len(point) != 2
        or any(type(x) is not int or not 0 <= x < n for x, n in zip(point, rgb.shape))
    ):
        raise ValueError("invalid point")
    obj = model.segment(rgb, text_prompt=text, point=point, min_score=score)
    return dict(
        found=obj.found,
        score=obj.score if obj.score is not None and math.isfinite(obj.score) else None,
        box=obj.box,
        reason=obj.reason,
        mask=_encode(np.asarray(obj.mask, bool)) if obj.found else None,
    )


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        try:
            req = _receive(self.request)
            if req == {"op": "health"}:
                reply = dict(
                    model="sam3.1", pid=os.getpid(), completed=self.server.completed
                )
            else:
                start = time.monotonic()
                reply = infer(self.server.model, req)
                self.server.completed += 1
                print(
                    json.dumps(
                        dict(
                            completed=self.server.completed,
                            found=reply["found"],
                            seconds=time.monotonic() - start,
                        )
                    ),
                    flush=True,
                )
            _send(self.request, reply)
        except Exception as exc:
            print("request failed", type(exc).__name__, flush=True)
            try:
                _send(self.request, dict(error=type(exc).__name__))
            except OSError:
                pass


def serve(path, model):
    with socketserver.UnixStreamServer(str(path), Handler) as server:
        os.chmod(path, 0o600)
        server.model = model
        server.completed = 0
        print("ready", path, os.getpid(), flush=True)
        try:
            server.serve_forever()
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    from ..hosts.sam3_local import shared

    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default=DEFAULT_SOCKET)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if Path(args.socket).exists():
        raise SystemExit("socket already exists")
    serve(args.socket, shared(args.checkpoint))
