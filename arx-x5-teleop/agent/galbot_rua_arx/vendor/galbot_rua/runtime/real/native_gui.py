"""Galbot Control GUI v1 transport shared by read-only Web and host executor."""

import json
import uuid
from http.client import HTTPConnection
from urllib.parse import urlsplit


class Inhibit(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Inhibit(reason)


class Gateway:
    """Use the existing gateway contract. No automatic retry, takeover or fault reset."""

    routes = frozenset(
        (
            "control-lease/acquire",
            "control-lease/renew",
            "control-lease/release",
            "arm-cartesian-servo/start",
            "arm-cartesian-servo/stop",
            "end-effectors/command",
        )
    )

    def __init__(self, origin, credential):
        u = urlsplit(origin)
        require(
            u.scheme == "http"
            and u.hostname
            and not u.username
            and u.path in ("", "/")
            and not u.query
            and not u.fragment,
            "invalid origin",
        )
        self.host, self.port, self._secret = u.hostname, u.port or 80, credential

    def _request(self, route, payload=None):
        connection = HTTPConnection(self.host, self.port, timeout=1)
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False)
            connection.request(
                "GET" if body is None else "POST",
                "/api/v1/" + route,
                body,
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            require(response.status == 200, "gateway HTTP " + str(response.status))
            return json.loads(response.read(2**20))
        finally:
            connection.close()

    def snapshot(self):
        return self._request("snapshot")

    def renew(self, identity):
        self.post("control-lease/renew", **identity)

    def post(self, route, **data):
        require(
            route in self.routes and self._secret,
            "unsupported request or missing credential",
        )
        command = uuid.uuid4().hex
        result = self._request(
            route, dict(data, commandId=command, credential=self._secret, timeoutMs=800)
        )
        require(
            result.get("operationId") == command and result.get("accepted") is True,
            "unconfirmed " + route,
        )
