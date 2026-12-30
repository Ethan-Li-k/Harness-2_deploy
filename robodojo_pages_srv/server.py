#!/usr/bin/env python3
"""robodojo pages server (T028 / T033, win/claude/bcd30546): the same static files as `python3 -m http.server 8095` in
~/robodojo_pages, plus a read-only pass-through of the camera viewer (robodojo/cam_view.py on 127.0.0.1:8090):
    /cam/state                 -> http://127.0.0.1:8090/state   (frame age per camera, for the pages)
    /cam/snap/<cam>.jpg        -> http://127.0.0.1:8090/snap/<cam>.jpg
    /cam/stream/<cam>          -> http://127.0.0.1:8090/stream/<cam>   (MJPEG, streamed through)
so a page on :8095 can read the frame age (same origin). It never talks to the arms, the node or the cameras.
usage: cd ~/robodojo_pages && python3 ~/robodojo_pages_srv/server.py [--port 8095] [--cam http://127.0.0.1:8090]"""
import argparse
import http.client
import os
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8095)
ap.add_argument("--bind", default="0.0.0.0")
ap.add_argument("--cam", default="http://127.0.0.1:8090")
ap.add_argument("--dir", default=os.getcwd())
A = ap.parse_args()
CAM = urllib.parse.urlparse(A.cam)
ALLOWED = ("/state", "/snap/", "/stream/")


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=A.dir, **kw)

    def log_message(self, fmt, *args):          # quiet: the stream would log every reconnect
        return

    def log_error(self, fmt, *args):            # errors still go to the log file
        import sys
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):
        if not self.path.startswith("/cam/"):
            return super().do_GET()
        sub = self.path[len("/cam"):].split("?")[0]
        if not sub.startswith(ALLOWED):
            return self.send_error(404, "not proxied")
        try:
            c = http.client.HTTPConnection(CAM.hostname, CAM.port or 80, timeout=5)
            c.request("GET", sub)
            r = c.getresponse()
        except OSError as e:
            return self.send_error(502, f"camera viewer not reachable: {e}")
        try:
            self.send_response(r.status)
            for k in ("Content-Type", "Content-Length"):
                if r.getheader(k):
                    self.send_header(k, r.getheader(k))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if sub.startswith("/stream/"):
                # (http.client hands the socket to the response for a close-delimited body: c.sock is None here;
                # the 5 s connection timeout covers the reads, cam_view sends at least one frame per second)
                while True:
                    b = r.read1(65536)
                    if not b:
                        break
                    self.wfile.write(b)
                    self.wfile.flush()
            else:
                self.wfile.write(r.read())
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            c.close()


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer((A.bind, A.port), H).serve_forever()
