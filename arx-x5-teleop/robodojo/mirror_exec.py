"""T020 在镜像世界里运行现有脚本（2026-11-12，win/claude/1fb48433）。kp_insert.py / force_home.py 本身不改。

    python robodojo/mirror_exec.py lock            # 不动臂：镜像世界里锁定插排（= 真实右腕看插排），要求每帧都看到 4 片插座
    python robodojo/mirror_exec.py kp [kp_insert 参数]   # 动臂：kp_insert 在镜像世界里运行（= 真实右手对准、插入）
    python robodojo/mirror_exec.py home [force_home 参数] # 动臂：镜像世界里回 HOME（= 真实两臂到"镜像 HOME"，离真实 HOME <= 5.2 度）

和直接跑这些脚本的区别只有：
  * 观测 / 指令走 mirror_shim（tcp://127.0.0.1:5565 / 5566），KPNet 走镜像实例（http://127.0.0.1:26531，虚拟标定）；
  * 插排锁定文件 run/kp_strip_mirror.json（不碰正常模式的 run/kp_strip.json），kp_insert 记录写到 data/mirror/data/kp_insert/。
为什么锁定要 4 片：插排两端不对称（开关那头长），镜像后只看到 3 片时检测器有一半可能把插座编号整体错一片（42 mm），
4 片都看到时没有歧义（sh2 eval/t020_mirror/mirror_offline.py，今晚 3 段录像的 HOME 帧）。

目标插座（插排平移到右侧、方向不变）：
  镜像世界里 KPNet 的目标片（插排系 x = +21 mm）对应真实的"左数第二片"；真实的"右数第二片"（和原来同一个物理插座）
  在镜像世界里是 x = -21 mm 那片。socket_shift_mm() 按锁定的插排轴算出把目标挪过去的偏置（沿插排长轴精确 42 mm）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

OBS, ACT = "tcp://127.0.0.1:5565", "tcp://127.0.0.1:5566"
REAL_OBS, REAL_ACT = "tcp://127.0.0.1:5555", "tcp://127.0.0.1:5556"
KP_URL = "http://127.0.0.1:26531"
STRIP = HERE / "run" / "kp_strip_mirror.json"
DATA = HERE / "data" / "mirror"
GANG_X_MM = {"right2": -21.0, "left2": 21.0}      # 真实目标插座 -> 镜像世界里的插排系 x
KPNET_TARGET_X_MM = 21.0                         # measure_real.TARGET_X


def gang_station(T, x_mm: float) -> tuple[float, float]:
    """镜像世界插排位姿 T 上插排系 (x_mm, 0, 0) 的点 -> 真实世界 (x, y)。"""
    T = np.asarray(T, float)
    p = T[:3, 3] + T[:3, 0] * x_mm / 1000.0
    return float(p[0]), float(-p[1])


def socket_shift_mm(target: str, strip_file: Path = STRIP) -> list[float]:
    """镜像世界的目标偏置（毫米，镜像工位系），把 KPNet 的目标片挪到 target 那片。"""
    if target not in GANG_X_MM:
        raise ValueError(f"target_socket 只能是 {sorted(GANG_X_MM)}，现在是 {target!r}")
    T = np.asarray(json.loads(strip_file.read_text())["T"], float)
    d = (GANG_X_MM[target] - KPNET_TARGET_X_MM) * T[:3, 0]
    return [float(v) for v in d]


def lock(seconds: float = 15.0, frames: int = 10, gangs: int = 4) -> int:
    import kp_insert as ki
    from student_rollout import NodeLink
    vis = ki.Vision(KP_URL)
    info = vis.get()
    print(f"KPNet 镜像实例: {info['calib']}")
    if "MIRROR" not in str(info.get("calib", "")):
        print("这个 KPNet 实例用的不是镜像标定，不锁定（bash robodojo/mirror_kp.sh up）。")
        return 2
    node = NodeLink(OBS, None)
    try:
        node.wait_ready()
        vis.post("/reset", b"")
        t_end = time.monotonic() + seconds
        good, r = 0, {}
        while time.monotonic() < t_end:
            q, fault, images = node.wait_fresh(time.monotonic(), 0.5)
            r = vis.frame("/acquire", images["cam_left_wrist"], q[ki.L])
            n_g = r.get("n_gangs")
            if r.get("frame_ok") and n_g != gangs:
                # 这一帧已经被服务收进去了：清掉重新攒，保证锁定只用看到 4 片的帧
                vis.post("/reset", b""); good = 0
                print(f"  插排: 这一帧只看到 {n_g} 片，重新开始攒", flush=True)
                continue
            good += 1 if r.get("frame_ok") else 0
            print(f"  插排: frame {'ok' if r.get('frame_ok') else '--'} gangs {n_g} | locked {r.get('locked')} n {r.get('n_frames')}"
                  f" spread {r.get('spread_mm')} mm", flush=True)
            if r.get("locked") and (r.get("n_frames") or 0) >= frames and good >= frames:
                break
        s = vis.post("/get_strip", b"")
        if s["T"] is None or good < frames or (s.get("info") or {}).get("src") != "detector":
            print(f"插排没有锁定：真实右腕（两臂在 HOME）要连续 {frames} 帧都看到全部 {gangs} 片插座。"
                  "把插排挪到右腕视野中间、别让东西挡住，再试。")
            return 1
        STRIP.parent.mkdir(parents=True, exist_ok=True)
        STRIP.write_text(json.dumps(dict(t=time.time(), mirror=True, **s)))
        print(f"插排已锁定（镜像世界）-> {STRIP}: {s['info']}")
        for name, tgt in (("右数第二片", "right2"), ("左数第二片", "left2")):
            x, y = gang_station(s["T"], GANG_X_MM[tgt])
            print(f"  真实世界里{name}中心约在 x {x:.3f} / y {y:+.3f} m")
        return 0
    finally:
        node.close()


def kp(argv: list[str]) -> int:
    import kp_insert as ki
    ki.STRIP_FILE = STRIP
    ki.HERE = DATA                    # 只影响 kp_insert 的记录目录：data/mirror/data/kp_insert/<时间>/
    (DATA / "data" / "kp_insert").mkdir(parents=True, exist_ok=True)
    args = ["--obs-endpoint", OBS, "--action-endpoint", ACT, "--url", KP_URL,
            "--eva-config", str(HERE / "configs" / "x5_vr.py"), *argv]
    return ki.main(args)


def home(argv: list[str]) -> int:
    """force_home.py 原样运行，只把它写死的节点端口换成中转的：镜像世界的 HOME = 真实两臂的"镜像 HOME"。
    学生在镜像世界里就是从标准 HOME 起步（和原来右抓时一样）。中转会把低于 0 的 J2/J3 夹到官方限位 0。"""
    import runpy
    import student_rollout as sr
    orig = sr.NodeLink.__init__

    def init(self, obs_endpoint, action_endpoint=None):
        orig(self, OBS if obs_endpoint == REAL_OBS else obs_endpoint,
             ACT if action_endpoint == REAL_ACT else action_endpoint)
    sr.NodeLink.__init__ = init
    sys.argv = [str(HERE / "force_home.py"), *argv]
    try:
        runpy.run_path(str(HERE / "force_home.py"), run_name="__main__")
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code)
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "lock":
        sys.exit(lock())
    if cmd == "kp":
        sys.exit(kp(sys.argv[2:]))
    if cmd == "home":
        sys.exit(home(sys.argv[2:]))
    print(__doc__); sys.exit(2)
