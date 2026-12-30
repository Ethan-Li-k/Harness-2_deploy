"""T2 tools (T039). Every call runs in the runner's main thread (the HTTP service only queues requests), so the World,
the gate and the operator keys are used from one thread, exactly as in a normal zs trial.

Motion tools (student_stage, move_tip, gripper, home) go through World -> gate (zs/world.py _send); they are refused
after the round's deadline, after a safety / operator stop, or while the round is ended. Read-only tools always work.
Every call is recorded: trial event "t2_tool" (args, result summary, seconds) + t2/calls.jsonl (full result).
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .. import common as C
from ..world import OperatorStop, Refused, SafetyStop
from . import skillpack as SP

MOTION = {"student_stage", "move_tip", "gripper", "home", "insert"}
ARMS = {"left": 0, "right": 1, "0": 0, "1": 1}

TOOL_DOC = {
    "observe": "观测：三路图像存成 jpg（返回路径，用 Read 看）、关节（原始 / 仿真零位，度）、夹爪开度、两臂指尖和 link6 位姿（工位系，米），返回 obs_id 供 pixel_ray / table_point / triangulate 使用。参数：无",
    "calib": "相机标定（v3.1）：三路相机内参 K、畸变、腕部 T_link6_cam、头部 T_station_cam、桌面高度、指尖偏移；obs_id 给定时附上该次观测时各相机在工位系的位姿。参数：[--obs_id N]",
    "pixel_ray": "像素 → 工位系射线（去畸变）。参数：--obs_id N --cam cam_high|cam_left_wrist|cam_right_wrist --u U --v V",
    "table_point": "像素射线与水平面 z = 桌面 + h 的交点（单目测桌上物体的位置）。参数：--obs_id N --cam C --u U --v V [--h 0.0]",
    "triangulate": "多视角三角测量：--rays '[[obs_id, cam, u, v], ...]'（≥2 条，不同视角），返回最小二乘点和各射线的残差",
    "kp_measure": "T1 KPNet + PnP 测量（持物手腕部相机）：插头到最近插孔的 dx/dy/dz（mm）、dyaw、可见点数、重投影残差、充电器 / 插排位姿。参数：--arm left|right [--frames 3]",
    "kp_points": "T1 KPNet 原始关键点（15 个：充电器 8 + 插排 7），仿真相机像素和真机像素、可见性。参数：--arm left|right",
    "student_stage": "【动臂】仿真 pi05 学生执行一个阶段 S1 抓起 / S2 搬运 / S3 交接，内部停止规则或到步数上限时交回；可指定启用的 skill 限制脚本。参数：--stage S1|S2|S3 [--max_steps 130] [--skills '[\"name\", ...]'|all|none]",
    "strip_lock": "T1 插排锁定（只读，两臂在 HOME 时插入手腕部看插排，KPNet 服务端累积 ≥8 帧锁定插排位姿；之后 kp_measure / insert 用锁定的插排）。参数：--arm left|right",
    "insert": "【动臂】T1 的 S4–S6 控制器（KPNet 闭环：接近插孔上方 35 mm → 精对准 10 mm → 每次下降 2 mm 插入 → 松手抬起），从当前位姿开始，持物手 = --arm。可调：--stop_after approach|align|insert|release、--target_shift_mm '[dx,dy,dz]'（站点系毫米，插入目标整体平移）、--tilt straight|kpnet、--hover_hi_mm、--hover_lo_mm、--align_tol_mm、--align_tol_deg、--insert_depth_mm、--seated_mm、--desc_mm、--contact_mm、--retries",
    "move_tip": "【动臂】指尖在工位系小步平移 + 绕竖直轴转（姿态其余不变），每次 ≤3 cm、≤10°，经 IK 和安全闸门。参数：--arm left|right --dx --dy --dz [--dyaw_deg]",
    "gripper": "【动臂】夹爪 open / close / 0..1（1 = 张开）。参数：--arm left|right --state open|close|0.4",
    "home": "【动臂】两臂回 HOME（先把低于 12 cm 的指尖竖直抬起）。参数：[--open_grippers true]",
    "note": "记一条笔记（进入记录和下一轮的输入）。参数：--text '...'",
    "time_left": "本轮剩余秒数、已用机械臂时间、工具调用次数。参数：无",
    "skill_list": "列出训练期 skill 包里的 skill、检查结果、合并后的参数。参数：无",
    "skill_read": "读一个 skill 的文件。参数：--name N",
    "skill_check": "检查 drafts 里的一个 skill 目录（不写入）。参数：--src drafts/<name>",
    "skill_write": "把 drafts/<name>/ 里的 SKILL.md / params.yaml / constraint.py 检查后写入训练期 skill 包（同名覆盖）。参数：--src drafts/<name>",
    "skill_delete": "从训练期 skill 包删除一个 skill。参数：--name N",
    "end_round": "结束本轮：--summary_file drafts/round_summary.md（或 --text），总结会作为下一轮的输入。之后所有动臂工具拒绝",
    "help": "列出工具",
}


def _f(x, nd=4):
    return np.round(np.asarray(x, np.float64), nd).tolist()


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "y")


class RoundOver(Exception):
    pass


class Toolbox:
    def __init__(self, world, gate, trial, keys, cfg: dict, t2_dir: Path, ws: Path, deadline: float, calib_path=None,
                 components: dict | None = None):
        self.world, self.gate, self.trial, self.keys, self.cfg = world, gate, trial, keys, cfg
        self.t2_dir, self.ws, self.deadline = Path(t2_dir), Path(ws), float(deadline)
        self.pack_dir = self.t2_dir / cfg["pack_dir"]
        self.pack_dir.mkdir(parents=True, exist_ok=True)
        (self.ws / "drafts").mkdir(parents=True, exist_ok=True)
        (self.ws / "img").mkdir(parents=True, exist_ok=True)
        self.calib = json.loads(Path(calib_path).read_text()) if calib_path and Path(calib_path).is_file() else None
        self.components = components or {}
        self.obs: dict[int, dict] = {}
        self.n_obs = 0
        self.n_calls = {}
        self.robot_s = 0.0
        self.stopped: str | None = None         # safety / operator stop -> no more motion this round
        self.ended = False
        self.summary_text = ""
        self.notes: list[str] = []
        self.calls_log = C.JsonlWriter(self.ws / "calls.jsonl")

    # ------------------------------------------------------------------ dispatch
    def time_left(self) -> float:
        return self.deadline - time.monotonic()

    def call(self, cmd: str, args: dict) -> dict:
        t0 = time.monotonic()
        self.n_calls[cmd] = self.n_calls.get(cmd, 0) + 1
        fn = getattr(self, "t_" + cmd, None) if cmd in TOOL_DOC else None
        if fn is None:
            res = {"ok": False, "error": f"没有这个工具 {cmd!r}；tool.py help 列出全部"}
        elif cmd in MOTION and (why := self._motion_blocked()):
            res = {"ok": False, "error": why, "refused_motion": True}
        else:
            try:
                if cmd in MOTION:
                    self.world.t_start = time.monotonic()     # safety.yaml max_trial_s bounds each continuous motion
                    try:
                        res = fn(**args)
                    finally:
                        self.robot_s += time.monotonic() - t0
                else:
                    res = fn(**args)
            except Refused as e:
                res = {"ok": False, "error": f"安全闸门拒绝（两臂保持）：{e}", "gate_refused": True,
                       "refusals_in_a_row": self.gate.refusals_in_a_row}
                if self.gate.too_many_refusals():
                    k = self.keys.ask(f"闸门已连续拒绝 {self.gate.refusals_in_a_row} 次：c 让 Opus 继续本轮 / q 结束本轮（两臂保持）", "cq") \
                        if self.keys is not None else "q"
                    self.trial.event("t2_refusal_streak", answer=k)
                    if k == "q":
                        self._stop("操作员在连续拒绝后结束本轮")
                    self.gate.refusals_in_a_row = 0
            except OperatorStop as e:
                self._stop(f"操作员停止：{e}")
                res = {"ok": False, "error": f"操作员停止了本轮动作：{e}。本轮不再允许动臂，请写总结并 end_round"}
            except SafetyStop as e:
                self._stop(f"安全停止：{e}")
                res = {"ok": False, "error": f"安全停止（两臂保持）：{e}。本轮不再允许动臂，请写总结并 end_round"}
            except TypeError as e:
                res = {"ok": False, "error": f"参数不对：{e}；tool.py help 看用法"}
            except Exception as e:  # noqa: BLE001
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        res.setdefault("ok", True)
        res["time_left_s"] = round(max(0.0, self.time_left()), 1)
        if 0 < self.time_left() < float(self.cfg.get("wrap_up_s", 120)) and not self.ended:
            res["reminder"] = "本轮快结束了：请把结论写进 skill（skill_write），写 drafts/round_summary.md 并 end_round"
        dt = round(time.monotonic() - t0, 2)
        self.calls_log.write(t=time.time(), cmd=cmd, args=args, seconds=dt, result=res)
        short = {k: v for k, v in res.items() if k in ("ok", "error", "ended_by", "steps", "verdict", "tip_station", "offset_mm")}
        self.trial.event("t2_tool", cmd=cmd, args=args, seconds=dt, **short)
        return res

    def _motion_blocked(self) -> str | None:
        if self.ended:
            return "本轮已经 end_round，不能再动臂"
        if self.stopped:
            return f"本轮已停止动臂：{self.stopped}"
        if self.time_left() <= 0:
            return "本轮时间已到，两臂保持，不能再动臂；请写总结并 end_round"
        return None

    def _stop(self, why: str):
        self.stopped = why
        self.trial.event("t2_motion_stopped", why=why)

    # ------------------------------------------------------------------ helpers
    def _arm(self, arm) -> int:
        a = ARMS.get(str(arm).lower())
        if a is None:
            raise ValueError(f"arm 只能是 left / right：{arm!r}")
        return a

    def _snap(self):
        q, t, fault, images, _ = self.world.link.snapshot()
        return q, t, fault, images

    def _cam_pose(self, q14, cam: str) -> np.ndarray:
        if self.calib is None:
            raise RuntimeError("没有标定文件")
        if cam == "cam_high":
            return np.array(self.calib["cam_high"]["v2_after_20261111"]["T_station_cam"], float)
        arm = 0 if cam == "cam_left_wrist" else 1
        return self.gate.fk.link6(q14, arm) @ np.array(self.calib["wrist_cameras"][cam]["T_link6_cam"], float)

    def _cam_K(self, cam):
        c = self.calib["cam_high"] if cam == "cam_high" else self.calib["wrist_cameras"][cam]
        return np.array(c["K"], float), np.array(c["dist"], float)

    def _ray(self, obs_id, cam, u, v):
        o = self.obs.get(int(obs_id))
        if o is None:
            raise ValueError(f"没有 obs_id {obs_id}（先 observe）")
        if cam not in C.CAMS:
            raise ValueError(f"cam 只能是 {C.CAMS}")
        import cv2
        K, D = self._cam_K(cam)
        n = cv2.undistortPoints(np.array([[[float(u), float(v)]]], np.float64), K, D).reshape(2)
        d_cam = np.array([n[0], n[1], 1.0])
        T = self._cam_pose(o["q"], cam)
        d = T[:3, :3] @ d_cam
        return T[:3, 3], d / np.linalg.norm(d)

    # ------------------------------------------------------------------ read-only tools
    def t_help(self):
        return {"tools": TOOL_DOC}

    def t_time_left(self):
        return {"robot_s": round(self.robot_s, 1), "calls": self.n_calls, "stopped": self.stopped, "ended": self.ended}

    def t_observe(self):
        q, t, fault, images = self._snap()
        self.n_obs += 1
        oid = self.n_obs
        paths = {}
        for cam in C.CAMS:
            if cam in images:
                p = self.trial.image(f"t2_obs{oid:03d}_{cam}", images[cam])
                dst = self.ws / "img" / p.name
                shutil.copyfile(p, dst)
                paths[cam] = str(dst)
        self.obs[oid] = {"q": q.copy(), "t": t}
        fk = self.gate.fk
        arms = {}
        for a, name in ((0, "left"), (1, "right")):
            T = fk.link6(q, a)
            arms[name] = {"q_raw_deg": _f(np.degrees(q[C.ARM_JOINTS[a]]), 2),
                          "q_sim_deg": _f(np.degrees(C.to_sim(q)[C.ARM_JOINTS[a]]), 2),
                          "gripper": round(float(q[C.GRIPS[a]]), 3), "tip_station": _f(fk.tip(q, a)),
                          "link6_T_station": _f(T, 5)}
        m = self.gate.clearance(q)
        return {"obs_id": oid, "images": paths, "arms": arms, "fault": fault,
                "obs_age_ms": round((time.monotonic() - t) * 1000, 1),
                "clearance_mm": {"floor": [round(v * 1000, 1) for v in m["floor"]], "gap": round(m["gap"] * 1000, 1)},
                "table_z_station_m": C.TABLE_Z_M}

    def t_calib(self, obs_id=None):
        if self.calib is None:
            return {"ok": False, "error": "没有标定文件"}
        out = {"version": self.calib.get("version"), "table_z_station_m": self.calib.get("table_z_station_m"),
               "tip_offset_m": self.calib.get("tip_offset_m"), "image_size": [640, 480], "cams": {}}
        for cam in C.CAMS:
            K, D = self._cam_K(cam)
            e = {"K": _f(K, 3), "dist": _f(D, 5)}
            if cam == "cam_high":
                e["T_station_cam"] = _f(self.calib["cam_high"]["v2_after_20261111"]["T_station_cam"], 5)
            else:
                e["T_link6_cam"] = _f(self.calib["wrist_cameras"][cam]["T_link6_cam"], 5)
            if obs_id is not None:
                e["T_station_cam_at_obs"] = _f(self._cam_pose(self.obs[int(obs_id)]["q"], cam), 5)
            out["cams"][cam] = e
        return out

    def t_pixel_ray(self, obs_id, cam, u, v):
        o, d = self._ray(obs_id, cam, u, v)
        return {"origin_station": _f(o), "dir_station": _f(d, 5)}

    def t_table_point(self, obs_id, cam, u, v, h=0.0):
        o, d = self._ray(obs_id, cam, u, v)
        z = C.TABLE_Z_M + float(h)
        if abs(d[2]) < 1e-6 or (z - o[2]) / d[2] <= 0:
            return {"ok": False, "error": "射线不和该平面相交（朝上或平行）"}
        s = (z - o[2]) / d[2]
        return {"point_station": _f(o + s * d), "range_m": round(float(s), 4)}

    def t_triangulate(self, rays):
        rays = json.loads(rays) if isinstance(rays, str) else rays
        if len(rays) < 2:
            return {"ok": False, "error": "至少两条射线"}
        O, D = zip(*(self._ray(*r) for r in rays))
        A, b = np.zeros((3, 3)), np.zeros(3)
        for o, d in zip(O, D):
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ o
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        res = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - o))) for o, d in zip(O, D)]
        ang = max(math.degrees(math.acos(np.clip(abs(D[i] @ D[j]), -1, 1))) for i in range(len(D)) for j in range(i + 1, len(D)))
        return {"point_station": _f(x), "ray_residual_mm": [round(r * 1000, 2) for r in res],
                "max_angle_between_rays_deg": round(ang, 1)}

    def _kp(self):
        kp = self.components.get("kp")
        if kp is None:
            try:
                from ..plug.kpclient import KpClient
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"T1 KPNet 客户端还没部署（zs.plug.kpclient）：{e}")
            kp = self.components["kp"] = KpClient(self.cfg["kp_url"])
        return kp

    def t_kp_measure(self, arm, frames=3):
        a = self._arm(arm)
        kp = self._kp()
        cam = C.WRISTS[a]
        outs = []
        for i in range(max(1, min(int(frames), 10))):
            q, _, _, images = self._snap()
            outs.append(kp.measure(images[cam], q[C.ARM_JOINTS[a]]))
            if i == 0:
                self.trial.image(f"t2_kp_{self.n_calls.get('kp_measure', 0):03d}_{cam}", images[cam])
            time.sleep(0.05)
        last = dict(outs[-1])
        good = [o for o in outs if o.get("ok")]
        if good and all("offset_mm" in o for o in good):
            arr = np.array([[o["offset_mm"][k] for k in ("dx", "dy", "dz")] for o in good])
            last["offset_mm_median"] = dict(zip(("dx", "dy", "dz"), _f(np.median(arr, 0), 2)))
            last["offset_mm_spread"] = round(float(np.abs(arr - np.median(arr, 0)).max()), 2)
        last["frames_ok"] = f"{len(good)}/{len(outs)}"
        last.pop("uv_real", None)
        return last

    def t_strip_lock(self, arm="left"):
        a = self._arm(arm)
        from ..plug.insert import lock_strip
        s = lock_strip(self.world.link, self._kp(), a, self.trial)
        return {"locked": s.get("T") is not None, "T_station": s.get("T"), "info": s.get("info")}

    _INSERT_KEYS = {"stop_after": str, "tilt": str, "hover_hi_mm": float, "hover_lo_mm": float, "align_tol_mm": float,
                    "align_tol_deg": float, "insert_depth_mm": float, "seated_mm": float, "desc_mm": float,
                    "contact_mm": float, "retries": int}

    def t_insert(self, arm="left", target_shift_mm=None, **kw):
        a = self._arm(arm)
        from ..plug.insert import run_insert_stage
        params = {"max_cycles": 300}
        for k, v in kw.items():
            if k not in self._INSERT_KEYS:
                return {"ok": False, "error": f"insert 没有参数 {k}（可调：{sorted(self._INSERT_KEYS)}）"}
            params[k] = self._INSERT_KEYS[k](v)
        if target_shift_mm is not None:
            sh = json.loads(target_shift_mm) if isinstance(target_shift_mm, str) else target_shift_mm
            sh = [float(x) for x in sh]
            if len(sh) != 3 or max(abs(x) for x in sh) > 30:
                return {"ok": False, "error": "target_shift_mm 是 3 个数，每个 |值| ≤ 30 mm"}
            params["target_shift_mm"] = sh
        self.trial.event("t2_insert", arm=a, params=params)
        res = run_insert_stage(self.world, self._kp(), a, params)
        q = self.world.link.snapshot()[0]
        res["tips_station_after"] = {"left": _f(self.gate.fk.tip(q, 0)), "right": _f(self.gate.fk.tip(q, 1))}
        res["grippers_after"] = {"left": round(float(q[6]), 3), "right": round(float(q[13]), 3)}
        return res

    def t_kp_points(self, arm):
        a = self._arm(arm)
        q, _, _, images = self._snap()
        return self._kp().kp(images[C.WRISTS[a]], q[C.ARM_JOINTS[a]])

    # ------------------------------------------------------------------ motion tools
    def _pack(self):
        return SP.load(self.pack_dir, frozen=False, on_event=self.trial.event, max_bytes=10 ** 9)

    def t_student_stage(self, stage, max_steps=None, skills="all"):
        stage = str(stage).upper()
        if stage not in ("S1", "S2", "S3"):
            raise ValueError("stage 只能是 S1 / S2 / S3")
        n = int(max_steps or self.cfg["student_max_steps"])
        n = max(1, min(n, int(self.cfg["student_max_steps"])))
        run_stage = self.components.get("student_stage")
        client = self.components.get("student")
        if run_stage is None:
            try:
                from ..plug.stages import run_student_stage as run_stage
                from ..plug.student import StudentClient
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": f"T1 学生工具还没部署（zs.plug.stages / zs.plug.student）：{e}"}
            client = self.components["student"] = client or StudentClient(self.cfg["student_url"])
            self.components["student_stage"] = run_stage
        pack = self._pack()
        if skills in ("none", None, "", "[]"):
            only = set()
        elif skills == "all":
            only = None
        else:
            only = set(json.loads(skills) if isinstance(skills, str) else skills)
            missing = only - set(pack.names())
            if missing:
                return {"ok": False, "error": f"skill 不存在或没通过检查：{sorted(missing)}；skill_list 查看"}
        used = pack.names() if only is None else sorted(only)
        filt = None if only == set() or not used else (lambda st, ch, ctx: pack.filter_chunk(st, ch, ctx, only=only))
        self.trial.event("t2_student_stage", stage=stage, max_steps=n, skills=used)
        res = dict(run_stage(self.world, client, stage, n, chunk_filter=filt) or {})
        res["skills_used"] = used
        if pack.disabled:
            res["skills_disabled"] = pack.disabled
        q = self.world.link.snapshot()[0]
        res["tips_station_after"] = {"left": _f(self.gate.fk.tip(q, 0)), "right": _f(self.gate.fk.tip(q, 1))}
        res["grippers_after"] = {"left": round(float(q[6]), 3), "right": round(float(q[13]), 3)}
        return res

    def t_move_tip(self, arm, dx=0.0, dy=0.0, dz=0.0, dyaw_deg=0.0):
        a = self._arm(arm)
        d = np.array([float(dx), float(dy), float(dz)])
        lim, ylim = float(self.cfg["move_tip_max_m"]), float(self.cfg["move_tip_max_yaw_deg"])
        if np.linalg.norm(d) > lim + 1e-9:
            return {"ok": False, "error": f"一次平移 {np.linalg.norm(d) * 100:.1f} cm > 上限 {lim * 100:.0f} cm，请分几步"}
        if abs(float(dyaw_deg)) > ylim + 1e-9:
            return {"ok": False, "error": f"一次转角 {abs(float(dyaw_deg)):.1f}° > 上限 {ylim:.0f}°"}
        fk = self.gate.fk
        q = self.world.last.copy()
        T = fk.link6(q, a)
        tip = fk.tip(q, a)
        th = math.radians(float(dyaw_deg))
        Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        G = np.eye(4)
        G[:3, :3] = Rz @ T[:3, :3]
        G[:3, 3] = Rz @ (T[:3, 3] - tip) + tip + d
        q2, ep, er = fk.solve_link6(q, a, G, margin_rad=np.radians(2.0), iters=30)
        if ep > 0.002 or er > 0.02:
            return {"ok": False, "error": f"IK 达不到（位置差 {ep * 1000:.1f} mm，姿态差 {math.degrees(er):.1f}°），可能接近关节限位"}
        reached = self.world.move_raw(q2, mode="run", timeout_s=float(self.cfg["move_timeout_s"]))
        qm = self.world.link.snapshot()[0]
        return {"reached": bool(reached), "tip_station": _f(fk.tip(qm, a)), "tip_target": _f(tip + d),
                "q_raw_deg": _f(np.degrees(qm[C.ARM_JOINTS[a]]), 2)}

    def t_gripper(self, arm, state):
        a = self._arm(arm)
        v = {"open": 1.0, "close": 0.0}.get(str(state).lower())
        v = float(state) if v is None else v
        if not 0.0 <= v <= 1.0:
            return {"ok": False, "error": "夹爪指令在 0..1（1 = 张开）"}
        target = self.world.last.copy()
        target[C.GRIPS[a]] = v
        t0 = time.monotonic()
        for i in range(1, int(C.PUBLISH_HZ * 1.2) + 1):
            self.world._send(target)              # noqa: SLF001  (same package: every tick through the gate)
            time.sleep(max(0.0, t0 + i / C.PUBLISH_HZ - time.monotonic()))
        q = self.world.link.snapshot()[0]
        return {"gripper_measured": round(float(q[C.GRIPS[a]]), 3), "commanded": v}

    def t_home(self, open_grippers=False):
        try:
            from ..plug.task import go_home      # margin 0 on the way HOME (HOME is inside the j2 / j3 margin band)
        except ImportError:
            go_home = lambda w, open_grippers: w.go_home(open_grippers=open_grippers)  # noqa: E731
        ok = go_home(self.world, open_grippers=_bool(open_grippers))
        q = self.world.link.snapshot()[0]
        return {"home_ok": bool(ok), "home_dev_deg": round(float(np.degrees(np.abs((q - C.home_raw())[np.r_[0:6, 7:13]]).max())), 2)}

    # ------------------------------------------------------------------ notes / skills / round
    def t_note(self, text):
        self.notes.append(str(text))
        with open(self.ws / "notes.md", "a", encoding="utf-8") as f:
            f.write(f"- [{time.strftime('%H:%M:%S')}] {text}\n")
        return {"notes": len(self.notes)}

    def _src(self, src) -> Path:
        p = (self.ws / str(src)).resolve()
        drafts = (self.ws / "drafts").resolve()
        if drafts not in p.parents or not p.is_dir():
            raise ValueError(f"--src 必须是 drafts/ 下的目录：{src}")
        return p

    def t_skill_list(self):
        pack = self._pack()
        return {"pack_dir": str(self.pack_dir), "skills": pack.names(), "params": pack.params, "problems": pack.problems,
                "bytes": sum(p.stat().st_size for p in self.pack_dir.rglob("*") if p.is_file()),
                "max_bytes": self.cfg["max_pack_bytes"]}

    def t_skill_read(self, name):
        d = self.pack_dir / str(name)
        if not SP.NAME_RE.match(str(name)) or not d.is_dir():
            return {"ok": False, "error": f"没有 skill {name}"}
        return {"files": {p.name: p.read_text(encoding="utf-8") for p in sorted(d.iterdir()) if p.name in SP.FILES}}

    def t_skill_check(self, src):
        p = self._src(src)
        errs = SP.check_skill(p, SP.load_overrides(self.pack_dir))
        return {"ok": not errs, "findings": errs}

    def t_skill_write(self, src):
        p = self._src(src)
        errs = SP.check_skill(p, SP.load_overrides(self.pack_dir))
        if (p / "constraint.py").is_file() and not errs:
            try:
                SP._compile_filter((p / "constraint.py").read_text(encoding="utf-8"), p.name)  # noqa: SLF001
            except Exception as e:  # noqa: BLE001
                errs.append(f"constraint.py 加载失败：{e!r}")
        if errs:
            return {"ok": False, "error": "检查没通过，没写入", "findings": errs}
        dst = self.pack_dir / p.name
        tmp = self.pack_dir / f".{p.name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for f in SP.FILES:
            if (p / f).is_file():
                shutil.copyfile(p / f, tmp / f)
        total = sum(f.stat().st_size for f in self.pack_dir.rglob("*") if f.is_file() and dst not in f.parents and tmp not in f.parents) + \
            sum(f.stat().st_size for f in tmp.iterdir())
        if total > int(self.cfg["max_pack_bytes"]):
            shutil.rmtree(tmp)
            return {"ok": False, "error": f"写入后 skill 包 {total} 字节 > 上限 {self.cfg['max_pack_bytes']}，请精简"}
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)
        self.trial.event("t2_skill_write", skill=p.name, files=sorted(f.name for f in dst.iterdir()))
        return {"written": p.name, "pack_bytes": total}

    def t_skill_delete(self, name):
        d = self.pack_dir / str(name)
        if not SP.NAME_RE.match(str(name)) or not d.is_dir():
            return {"ok": False, "error": f"没有 skill {name}"}
        shutil.rmtree(d)
        self.trial.event("t2_skill_delete", skill=str(name))
        return {"deleted": str(name)}

    def t_end_round(self, summary_file=None, text=None):
        if summary_file:
            p = (self.ws / str(summary_file)).resolve()
            if (self.ws.resolve() not in p.parents) or not p.is_file():
                return {"ok": False, "error": f"找不到 {summary_file}（要在本轮工作目录内）"}
            self.summary_text = p.read_text(encoding="utf-8")
        elif text:
            self.summary_text = str(text)
        else:
            return {"ok": False, "error": "给 --summary_file 或 --text"}
        self.ended = True
        self.trial.event("t2_end_round", chars=len(self.summary_text))
        return {"ended": True}
