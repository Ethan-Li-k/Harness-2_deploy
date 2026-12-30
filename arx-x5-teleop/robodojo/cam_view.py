"""三台相机实时画面（只读，T017，2026-11-11，omen/claude/fbbff244）。

正在录像（cam_record.py）时，顶部显示红色"● 录制中 分:秒"。
只订阅硬件节点的观测流（没有动作端口，不会让机械臂动），起一个网页：三台相机并排，顶部一行显示两臂离 HOME 的角度、
夹爪开度、硬件故障、每路画面的延迟。real_run.sh 启动时会自动在后台打开它（--no-cams 不开）；也可以单独运行：

    ~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py              # 然后浏览器打开 http://127.0.0.1:8090
    ~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py --host 0.0.0.0   # 同一局域网的其他电脑也能看
    ~/anaconda3/envs/eva-teleop/bin/python robodojo/cam_view.py --window     # 不用浏览器，开一个窗口（需要桌面和带界面的 cv2）

为了不给 franka 加负担：每秒最多解码 --fps 次（默认 10），每次只从最新的消息往回解码到三路画面都有为止，
接收队列最多 8 条；同一帧只压缩一次 JPEG，多个浏览器标签共用。
EVA 前端不能和测试脚本同时用（EVA 会抢着给机械臂发指令），所以单独做了这个只读查看器。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from student_rollout import ARM_NAMES, CAMS, GRIPS, home_pose  # noqa: E402

REC_STATUS = HERE / "run" / "recording.json"   # cam_record.py 录制中时存在


def recording() -> float | None:
    """正在录制: 已录秒数；否则 None"""
    try:
        r = json.loads(REC_STATUS.read_text())
        os.kill(int(r["pid"]), 0)
        return time.time() - float(r["t"])
    except (OSError, ValueError, KeyError):
        return None


LABEL = {"cam_high": "head (cam_high)", "cam_left_wrist": "left wrist", "cam_right_wrist": "right wrist"}


class LightLink:
    """只读订阅硬件节点观测流。图像保持节点发来的 BGR。"""

    def __init__(self, endpoint: str, fps: float):
        import zmq
        from transport.zmq import unpack_observation
        self._unpack, self._period = unpack_observation, 1.0 / fps
        self._sub = zmq.Context.instance().socket(zmq.SUB)
        self._sub.setsockopt(zmq.RCVHWM, 8)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sub.connect(endpoint)
        self._lock = threading.Lock()
        self.q, self.fault = None, ""
        self.images: dict[str, np.ndarray] = {}
        self.image_t: dict[str, float] = {}
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import zmq
        while not self._stop.is_set():
            t0 = time.monotonic()
            raws = []
            while len(raws) < 16:
                try:
                    raws.append(self._sub.recv(zmq.NOBLOCK))
                except zmq.Again:
                    break
            need, got_state = set(CAMS), False
            for raw in reversed(raws):                       # 最新的先解码，三路画面都有了就停
                try:
                    obs = self._unpack(raw)
                except Exception:  # noqa: BLE001
                    continue
                with self._lock:
                    if not got_state:
                        self.q = np.concatenate([np.asarray(obs.state[n], np.float64).reshape(-1)[:7] for n in ARM_NAMES])
                        self.fault, got_state = obs.hardware_fault, True
                    for key, img in obs.images.items():
                        name = key.split(".")[-1]
                        if name in need:
                            self.images[name] = np.array(img)
                            self.image_t[name] = obs.t
                            need.discard(name)
                if not need:
                    break
            del raws
            time.sleep(max(0.0, self._period - (time.monotonic() - t0)))

    def snapshot(self):
        with self._lock:
            return (None if self.q is None else self.q.copy()), self.fault, dict(self.images), dict(self.image_t)

    def close(self):
        self._stop.set()
        self._sub.close(linger=0)


PAGE = """<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>三台相机</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{margin:0;background:#111;color:#ddd;font:14px/1.4 system-ui,sans-serif}
 #st{padding:6px 10px;background:#222;position:sticky;top:0;white-space:nowrap;overflow:auto}
 #st b{color:#fff} .bad{color:#f66} .ok{color:#7d7}
 .row{display:flex;flex-wrap:wrap;gap:6px;padding:6px}
 .cell{flex:1 1 32%;min-width:300px}
 .cell img{width:100%;display:block;background:#000;aspect-ratio:4/3}
 .cap{padding:2px 4px;color:#aaa}
</style></head><body>
<div id="st">连接中 ...</div>
<div class="row">CELLS</div>
<script>
async function tick(){
  try{
    const s = await (await fetch('/state', {cache:'no-store'})).json();
    if(!s.ok){document.getElementById('st').innerHTML='<span class="bad">没有收到硬件节点数据（节点没启动？）</span>';return;}
    const age = Object.entries(s.age_ms).map(([k,v])=>{
      const c = (v===null||v>1000)?'bad':'ok';
      return `${k.replace('cam_','')} <span class="${c}">${v===null?'无画面':v+' ms'}</span>`;}).join(' · ');
    document.getElementById('st').innerHTML =
      `左臂离 HOME <b>${s.left_err}</b>° · 右臂 <b>${s.right_err}</b>° · 夹爪 左 <b>${s.grip_l}</b> / 右 <b>${s.grip_r}</b> · `+
      `故障 <span class="${s.fault?'bad':'ok'}">${s.fault||'无'}</span> · 画面延迟 ${age}` +
      (s.rec_s==null ? '' : ` · <span class="bad">● 录制中 ${Math.floor(s.rec_s/60)}:${String(Math.floor(s.rec_s%60)).padStart(2,'0')}</span>`);
  }catch(e){document.getElementById('st').innerHTML='<span class="bad">查看器没响应（cam_view.py 停了？）</span>';}
}
setInterval(tick, 500); tick();
// 断线后自动重连各路画面
setInterval(()=>{document.querySelectorAll('img').forEach(i=>{if(!i.complete||i.naturalWidth===0){i.src=i.dataset.src+'?'+Date.now();}})}, 3000);
</script></body></html>"""


class Frames:
    """最新画面 -> JPEG（同一帧只压缩一次，多个浏览器标签共用）。"""

    def __init__(self, link: LightLink, quality: int):
        self.link, self.quality = link, quality
        self.cache: dict[str, tuple[float | None, bytes]] = {}
        self.lock = threading.Lock()
        self.home = home_pose()

    def jpeg(self, cam: str) -> tuple[float | None, bytes]:
        _, _, images, image_t = self.link.snapshot()
        t = image_t.get(cam)
        with self.lock:
            hit = self.cache.get(cam)
            if hit is not None and hit[0] == t:
                return hit
        img = images.get(cam)
        if img is None:
            bgr = np.full((480, 640, 3), 40, np.uint8)
            cv2.putText(bgr, f"{cam}: no frame yet", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        else:
            bgr = np.ascontiguousarray(img)
            txt = f"{LABEL.get(cam, cam)}  {(time.monotonic() - t) * 1000:.0f} ms"
            cv2.putText(bgr, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(bgr, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        hit = (t, buf.tobytes() if ok else b"")
        with self.lock:
            self.cache[cam] = hit
        return hit

    def state(self) -> dict:
        q, fault, _, image_t = self.link.snapshot()
        if q is None:
            return dict(ok=False)
        err = lambda idx: round(float(np.degrees(np.abs(q[idx] - self.home[idx]).max())), 1)
        now = time.monotonic()
        return dict(ok=True, left_err=err(np.arange(0, 6)), right_err=err(np.arange(7, 13)),
                    grip_l=round(float(q[GRIPS[0]]), 2), grip_r=round(float(q[GRIPS[1]]), 2), fault=fault or "",
                    age_ms={c: (round((now - image_t[c]) * 1000) if c in image_t else None) for c in CAMS},
                    rec_s=recording())


def make_handler(frames: Frames, fps: float):
    cells = "".join(f'<div class="cell"><img src="/stream/{c}" data-src="/stream/{c}" alt="{c}">'
                    f'<div class="cap">{LABEL.get(c, c)}</div></div>' for c in CAMS)
    page = PAGE.replace("CELLS", cells).encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):   # 不刷屏
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, "text/html; charset=utf-8", page)
            if path == "/state":
                return self._send(200, "application/json", json.dumps(frames.state()).encode())
            if path.startswith("/snap/"):
                cam = path[len("/snap/"):].removesuffix(".jpg")
                if cam not in CAMS:
                    return self._send(404, "text/plain", b"no such camera")
                return self._send(200, "image/jpeg", frames.jpeg(cam)[1])
            if path.startswith("/stream/"):
                cam = path[len("/stream/"):]
                if cam not in CAMS:
                    return self._send(404, "text/plain", b"no such camera")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_t, last_send = object(), 0.0
                try:
                    while True:
                        t, data = frames.jpeg(cam)
                        if data and (t != last_t or time.monotonic() - last_send > 1.0):   # 画面不变时每秒也补一帧
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                            self.wfile.flush()
                            last_t, last_send = t, time.monotonic()
                        time.sleep(1.0 / fps)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            return self._send(404, "text/plain", b"not found")

    return H


def window(frames: Frames, fps: float):
    name = "cameras (q = close)"
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    except cv2.error as e:
        sys.exit(f"开不了窗口（这个 cv2 没有图形界面或没有桌面）: {e}\n改用网页: 去掉 --window")
    while True:
        tiles = []
        for c in CAMS:
            _, data = frames.jpeg(c)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            tiles.append(cv2.resize(img, (640, 480)) if img is not None else np.zeros((480, 640, 3), np.uint8))
        cv2.imshow(name, np.hstack(tiles))
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
            break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 局域网里的其他电脑也能打开")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fps", type=float, default=10.0, help="每秒最多解码 / 推送几次")
    ap.add_argument("--quality", type=int, default=75, help="JPEG 质量")
    ap.add_argument("--window", action="store_true", help="开一个本地窗口，不起网页")
    a = ap.parse_args()
    link = LightLink(a.obs_endpoint, a.fps)          # 只读：没有动作端口
    frames = Frames(link, a.quality)
    try:
        if a.window:
            window(frames, a.fps)
            return 0
        srv = ThreadingHTTPServer((a.host, a.port), make_handler(frames, a.fps))
        srv.daemon_threads = True
        print(f"相机画面: http://127.0.0.1:{a.port}" + ("（局域网可访问）" if a.host == "0.0.0.0" else ""), flush=True)
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
