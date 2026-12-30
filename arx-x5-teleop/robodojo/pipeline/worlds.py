"""Where the stages act, and with which hand the charger is inserted.

Default (T023): everything runs in the REAL world, in either direction:
  R2L  charger right, strip left:  right hand grasps, left hand inserts, left wrist KPNet (26530), parameters from
       configs/real_run.yaml (kp_insert.target_shift_mm, auto_run.home_order)
  L2R  charger left, strip right:  left hand grasps, right hand inserts, right wrist KPNet (26532, kp_right.sh), the
       mirror-matching parameters from configs/mirror_run.yaml (target_shift_real_mm, target_socket, home_order);
       strip lock from the right wrist at HOME -> run/kp_strip_right.json
Fallback (pipeline.l2r_mode: mirror_world): T020's mirror world for L2R (mirror_shim between node and scripts, KPNet
mirror instance 26531, run/kp_strip_mirror.json); kept only for the scripted kp_insert, which inserts with the left arm.

A "target" is (world, inserting arm): the stages get the world by name and the arm as 0 (left) / 1 (right) of that world.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROBODOJO = Path(__file__).resolve().parent.parent
NEAR_DEG = 1.0      # closer than this to a world's HOME: no homing move needed
GANG_X_MM = {"right2": 21.0, "left2": -21.0}    # target gang centre in the (real, unmirrored) strip frame
KPNET_TARGET_X_MM = 21.0                        # measure_real.TARGET_X


@dataclass
class World:
    name: str
    obs: str
    act: str
    calib: Path

    # ---- per inserting arm
    def strip_file(self, arm: int) -> Path:
        if self.name == "mirror":
            return ROBODOJO / "run" / "kp_strip_mirror.json"
        return ROBODOJO / "run" / ("kp_strip.json" if arm == 0 else "kp_strip_right.json")

    def kp_key(self, arm: int) -> str:
        """Which KPNet instance (components.kpnet url_<key>)."""
        return "mirror" if self.name == "mirror" else ("left", "right")[arm]

    def strip_T(self, arm: int) -> list:
        return json.loads(self.strip_file(arm).read_text())["T"]

    def lock_strip(self, arm: int, kp_url: str) -> bool:
        """Lock the strip pose from the inserting arm's wrist camera, arms at HOME. No motion."""
        if self.name == "mirror":
            import mirror_run
            return bool(mirror_run.relock())
        if arm == 0:
            import auto_run                      # kp_insert --lock-strip on 26530, the validated way
            return bool(auto_run.relock())
        return lock_strip_inprocess(1, kp_url, self.strip_file(1), self.obs)

    def target_shift_mm(self, arm: int) -> np.ndarray:
        """Correction of the insertion target (mm, this world's station frame), the same one kp_insert applies.
        real, left: real_run.yaml kp_insert.target_shift_mm. real, right: mirror_run.yaml target_shift_real_mm (it is
        written in the real station frame) + the gang change of target_socket along the locked strip axis.
        mirror world: target_shift_real_mm mirrored + the T020 gang change (mirrored strip)."""
        import mirror_run
        if self.name == "real" and arm == 0:
            import astra_run
            return np.asarray(astra_run.target_shift_mm(), float)
        mc = mirror_run.mcfg()
        if self.name == "mirror":
            import mirror_exec
            sock = mirror_exec.socket_shift_mm(mc["target_socket"], self.strip_file(arm))
            return np.asarray(mirror_run.virtual_shift(mc["target_shift_real_mm"]), float) + np.asarray(sock, float)
        T = np.asarray(self.strip_T(arm), float)
        gang = (GANG_X_MM[mc["target_socket"]] - KPNET_TARGET_X_MM) * T[:3, 0]
        return np.asarray(mc["target_shift_real_mm"], float) + gang

    def home_error_deg(self, rb: dict) -> float:
        """Largest joint distance (deg) of the real arms from this world's HOME (rb = real_run.robot())."""
        import mirror_run
        return float(mirror_run.home_errors(rb)["real" if self.name == "real" else "mirror"])

    def go_home_small(self) -> bool:
        """Both (empty) arms to this world's HOME. MOVES. Skipped when already within NEAR_DEG."""
        import real_run as rr
        rb = rr.robot()
        if rb and rb.get("node") and self.home_error_deg(rb) <= NEAR_DEG:
            return True
        if self.name == "real":
            import sameside_run
            return sameside_run.real_home() == 0
        import mirror_run
        return bool(mirror_run.align_mirror_home())

    def go_home_end(self, arm: int, grippers: str = "open") -> int:
        """End of a run on the real arms: grippers open, both arms to the real HOME, the inserting hand first.
        Inserting with the real left hand: configs/real_run.yaml auto_run.home_order; with the real right hand (real L2R
        or the mirror world): configs/mirror_run.yaml home_order. MOVES."""
        real_left = self.name == "real" and arm == 0
        if real_left:
            import auto_run
            return auto_run.go_home(grippers)
        import mirror_run
        return mirror_run.go_home(grippers)


def lock_strip_inprocess(arm: int, kp_url: str, strip_file: Path, obs: str, seconds: float = 8.0, frames: int = 10) -> bool:
    """kp_insert --lock-strip for any wrist: frames of that wrist + that arm's joints to the KPNet instance of that wrist
    (/acquire, slot detector >= 2 gangs), until it is locked on >= ``frames`` frames; then the lock file. No motion."""
    import kp_insert
    import student_rollout as sr
    cam = ("cam_left_wrist", "cam_right_wrist")[arm]
    vis = kp_insert.Vision(kp_url)
    info = vis.get()
    want = ("left", "right")[arm]
    if info.get("arm", "left") != want:
        print(f"KPNet {kp_url} 是 {info.get('arm', 'left')} 腕实例，不是 {want}：不锁定")
        return False
    node = sr.NodeLink(obs, None)
    try:
        node.wait_ready()
        vis.post("/reset", b"")
        t_end, r = time.monotonic() + seconds, {}
        while time.monotonic() < t_end:
            q, fault, images = node.wait_fresh(time.monotonic(), 0.5)
            r = vis.frame("/acquire", images[cam], q[sr.ARM_JOINTS[arm]])
            print(f"  插排（{cam}）: frame {'ok' if r.get('frame_ok') else '--'} gangs {r.get('n_gangs')} | locked "
                  f"{r.get('locked')} n {r.get('n_frames')} spread {r.get('spread_mm')} mm", flush=True)
            if r.get("locked") and (r.get("n_frames") or 0) >= frames:
                break
        s = vis.post("/get_strip", b"")
        if s.get("T") is None or (s.get("info") or {}).get("n_frames", 0) < frames:
            print(f"插排没有锁定：{cam}（两臂在 HOME）要在 {seconds:.0f} s 内连续看到至少两片插座 {frames} 帧。")
            return False
        strip_file.parent.mkdir(parents=True, exist_ok=True)
        strip_file.write_text(json.dumps(dict(t=time.time(), arm=want, **s)))
        T = np.asarray(s["T"], float)
        print(f"插排已锁定（{cam}）-> {strip_file}: {s['info']}；右数第二片中心约在 x {T[0, 3] + 0.021 * T[0, 0]:.3f}"
              f" / y {T[1, 3] + 0.021 * T[1, 0]:+.3f} m")
        return True
    finally:
        node.close()


def make(name: str) -> World:
    if name == "real":
        return World("real", "tcp://127.0.0.1:5555", "tcp://127.0.0.1:5556", ROBODOJO / "calib" / "calibration_v3.1.json")
    if name == "mirror":
        return World("mirror", "tcp://127.0.0.1:5565", "tcp://127.0.0.1:5566", ROBODOJO / "calib" / "calibration_mirror.json")
    raise ValueError(f"unknown world {name!r}")
