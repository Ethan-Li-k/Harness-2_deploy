"""Build ~/exact_deploy/exact_b0ee_rollout.py = exact_b0_rollout.py + the B0-EE action path (decision_log 11-13 23:xx)."""
import hashlib, sys
from pathlib import Path
D = Path.home() / "exact_deploy"
src = (D / "exact_b0_rollout.py").read_text()
sha = hashlib.sha256(src.encode()).hexdigest()[:12]
EE = r'''
# ----------------------------------------------------------------------------- EXACT-EE: B0-EE action path

class EEGuardError(RuntimeError):
    """IK failed or its solution does not track the policy's EE targets / jumps: the run ends (arms hold), as a result."""


class EEStudentClient(StudentClient):
    """EXACT-EE: the B0-EE server (tools/p1/real/b0ee_real_server.py) behind the B0 client's infer(jpegs, state14) -> [H, 14] call.
    state14 (raw zero, measured grippers; the anchor) -> teleop FK -> state28 [L xyz|quat wxyz (w >= 0)|meas grip, R ..., L j0..j5,
    R j0..j5] (build_samples_real_p2_ee.py layout; held-out data has no w < 0) -> server -> absolute EE chunk [H, 16] (link6, each
    arm's base frame) -> teleop DualArmChunkSolver.solve_chunk(seed = state14: frame 0 anchored to the anchor joints) -> raw joint
    chunk [H, 14] (gripper = the EE chunk's absolute command). Guards on the first --exec rows: IK exception, FK(IK) position
    residual > --ik-pos-tol m or rotation residual > --ik-rot-tol-deg, any joint step (incl. anchor -> row 0) > --ik-jump-rad.
    The solver is a dedicated instance (robot.build_kinematics as Kin, dt = --ik-dt = the 40 ms row spacing). Every call is saved
    to <run>/ee/NNNN.npz (state14, state28, ee, joints, residuals, timings)."""

    def __init__(self, a, run):
        super().__init__(a.url)
        self.a, self.run, self.solver, self.n = a, run, None, 0
        (run.dir / "ee").mkdir(exist_ok=True)

    def ready(self) -> dict:
        info = super().ready()
        if info.get("action") != "eef":
            raise RuntimeError(f"{self.url} is not the B0-EE server ({info.get('policy')}); start b0ee_server_up.sh")
        return info

    def build(self):
        import robots  # noqa: F401
        from core.registry import ROBOT_REGISTRY
        from robots.zoo.arx_x5 import station
        if getattr(self.a, "no_joint_zero_correction", False):
            station.JOINT_ZERO_CORRECTION = False  # this process's EE solver only (Kin was built before)
        self.solver = ROBOT_REGISTRY.build("arx_x5").build_kinematics(
            dt=self.a.ik_dt, initial_qpos_groups=[[*station.home_qpos(g), 0.0] for g in ARM_NAMES])
        return self.solver

    def state28(self, q14: np.ndarray) -> np.ndarray:
        fk = np.asarray(self.solver.fk_chunk(np.asarray(q14, np.float64)[None]), np.float64)[0]
        s = np.zeros(28)
        for arm, o in ((0, 0), (1, 8)):
            s[o:o + 3] = fk[o:o + 3]
            qq = fk[o + 3:o + 7] / np.linalg.norm(fk[o + 3:o + 7])
            s[o + 3:o + 7] = qq if qq[0] >= 0 else -qq
            s[o + 7] = q14[GRIPS[arm]]
        s[16:22], s[22:28] = q14[0:6], q14[7:13]
        return s

    def post_ee(self, jpegs: dict, s28: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        np.savez(buf, state=np.asarray(s28, np.float32), **jpegs)
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST", headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            ee = np.asarray(np.load(io.BytesIO(r.read()), allow_pickle=False), np.float64)
        if ee.ndim != 2 or ee.shape[1] != 16 or not np.all(np.isfinite(ee)):
            raise ValueError(f"bad B0-EE chunk {ee.shape}")
        return ee

    def residuals(self, joints: np.ndarray, ee: np.ndarray, q14: np.ndarray):
        fk = np.asarray(self.solver.fk_chunk(joints), np.float64)
        pos = np.stack([np.linalg.norm(fk[:, o:o + 3] - ee[:, o:o + 3], axis=1) for o in (0, 8)], 1)            # [H, 2] m
        rot = np.stack([2 * np.arccos(np.clip(np.abs((fk[:, o + 3:o + 7] / np.linalg.norm(fk[:, o + 3:o + 7], axis=1, keepdims=True)
                                                      * ee[:, o + 3:o + 7] / np.linalg.norm(ee[:, o + 3:o + 7], axis=1, keepdims=True)).sum(1)), 0, 1))
                        for o in (0, 8)], 1)                                                                     # [H, 2] rad
        arm = np.r_[ARM_JOINTS[0], ARM_JOINTS[1]]
        jump = np.abs(np.diff(np.r_[np.asarray(q14, np.float64)[None], joints], axis=0))[:, arm].max(1)       # [H] rad
        return pos, rot, jump

    def solve(self, ee: np.ndarray, q14: np.ndarray):
        try:
            joints = np.asarray(self.solver.solve_chunk(ee, seed_qpos=np.asarray(q14, np.float64)), np.float64)
        except Exception as e:  # IkError or a solver failure
            raise EEGuardError(f"IK failed: {type(e).__name__}: {e}") from e
        if joints.shape != (len(ee), 14) or not np.all(np.isfinite(joints)):
            raise EEGuardError(f"IK returned {joints.shape} / non-finite")
        return joints

    def infer(self, jpegs: dict, state: np.ndarray) -> np.ndarray:
        if self.solver is None:
            self.build()
        q14 = np.asarray(state, np.float64)
        t0 = time.monotonic()
        s28 = self.state28(q14)
        t1 = time.monotonic()
        ee = self.post_ee(jpegs, s28)
        t2 = time.monotonic()
        why, joints = None, None
        try:
            joints = self.solve(ee, q14)
        except EEGuardError as e:
            why = str(e)
        t3 = time.monotonic()
        rec = dict(state14=q14, state28=s28, ee=ee, ms=np.array([t1 - t0, t2 - t1, t3 - t2]) * 1e3)
        if joints is not None:
            pos, rot, jump = self.residuals(joints, ee, q14)
            rec.update(joints=joints, pos_res=pos, rot_res=rot, jump=jump)
            k = max(1, int(self.a.exec))
            bad = []
            if pos[:k].max() > self.a.ik_pos_tol:
                bad.append(f"pos residual {pos[:k].max() * 1000:.1f} mm > {self.a.ik_pos_tol * 1000:.0f}")
            if np.degrees(rot[:k].max()) > self.a.ik_rot_tol_deg:
                bad.append(f"rot residual {np.degrees(rot[:k].max()):.1f} deg > {self.a.ik_rot_tol_deg:g}")
            if jump[:k].max() > self.a.ik_jump_rad:
                bad.append(f"joint step {jump[:k].max():.3f} rad > {self.a.ik_jump_rad:g}")
            why = "; ".join(bad) or None
        np.savez(self.run.dir / "ee" / f"{self.n:04d}.npz", **rec, guard=np.array(why or ""))
        self.run.event("ee_call", n=self.n, ms=rec["ms"], guard=why,
                       pos_res_max_mm=None if joints is None else float(rec["pos_res"][:self.a.exec].max() * 1000),
                       rot_res_max_deg=None if joints is None else float(np.degrees(rec["rot_res"][:self.a.exec].max())),
                       jump_max_rad=None if joints is None else float(rec["jump"][:self.a.exec].max()))
        self.n += 1
        if why:
            raise EEGuardError(why)
        return joints

    def prepare(self, q: np.ndarray) -> None:
        """Build + JIT-compile FK / IK before anything moves; IK of the FK of the current pose must return it."""
        t0 = time.monotonic()
        self.build()
        q14 = np.asarray(q, np.float64)
        fk = np.asarray(self.solver.fk_chunk(np.tile(q14, (50, 1))), np.float64)
        j = self.solve(fk, q14)
        t1 = time.monotonic()
        j = self.solve(fk, q14)
        t2 = time.monotonic()
        pos, rot, jump = self.residuals(j, fk, q14)
        print(f"EE solver ready (dt {self.a.ik_dt}, compile {t1 - t0:.1f} s, one 50-row IK {1e3 * (t2 - t1):.0f} ms):"
              f" FK->IK of the current pose: pos {pos.max() * 1000:.2f} mm, rot {np.degrees(rot.max()):.2f} deg,"
              f" max joint change {jump.max():.4f} rad", flush=True)
        self.run.event("ee_prepare", compile_s=t1 - t0, ik_ms=1e3 * (t2 - t1), pos_mm=float(pos.max() * 1000),
                       rot_deg=float(np.degrees(rot.max())), jump=float(jump.max()))
        if pos.max() > 0.002 or jump.max() > 0.02:
            raise RuntimeError("EE solver self-check failed (FK->IK of the current pose does not return it): not moving")

'''
reps = [
    ('"""EXACT P-REAL B0 real-robot rollout client -- a COPY',
     '"""EXACT P-REAL B0-EE real-robot rollout client = ~/exact_deploy/exact_b0_rollout.py (sha256 ' + sha + ', the B0 client incl. the\n'
     '11-13 direct-HOME fix) with ONLY these changes (marked "EXACT-EE:"): EEStudentClient (state28 by the teleop FK -> B0-EE server ->\n'
     'absolute EE chunk -> teleop DualArmChunkSolver IK seeded with the anchor joints -> raw joint chunk; residual / jump guards end the\n'
     'run as a result "ik_guard: ..." so the verdict + return prompt still follow), --ik-* options, run records runs/b0ee_rollout.\n'
     'Loop, state anchor, chunk handling of the joint rows, safety layer, keys, return: unchanged from the B0 client.\n'
     '--- B0 client docstring follows ---\n'
     'EXACT P-REAL B0 real-robot rollout client -- a COPY'),
    ('EXACT_OUT = Path("~/exact_deploy/runs/b0_rollout").expanduser()  # EXACT: our run records\n',
     'EXACT_OUT = Path("~/exact_deploy/runs/b0ee_rollout").expanduser()  # EXACT-EE: our B0-EE run records\n'),
    ('\nclass Kin:\n', EE + '\nclass Kin:\n'),
    ('    ap.add_argument("--url", default="http://127.0.0.1:26560/")  # EXACT\n',
     '    ap.add_argument("--url", default="http://127.0.0.1:26560/")  # EXACT\n'
     '    ap.add_argument("--ik-dt", type=float, default=0.04, help="EXACT-EE: IK velocity-cost dt (s) = the 40 ms chunk row spacing")\n'
     '    ap.add_argument("--ik-pos-tol", type=float, default=0.01, help="EXACT-EE: max FK(IK) position residual (m), exec rows")\n'
     '    ap.add_argument("--ik-rot-tol-deg", type=float, default=5.0, help="EXACT-EE: max FK(IK) rotation residual (deg), exec rows")\n'
     '    ap.add_argument("--ik-jump-rad", type=float, default=0.2, help="EXACT-EE: max joint change between IK rows (rad), exec rows")\n'
     '    ap.add_argument("--no-joint-zero-correction", action="store_true",\n'
     '                    help="EXACT-EE: EE solver without station.JOINT_ZERO_CORRECTION (only if the offline FK check says so)")\n'),
    ('    student = StudentClient(a.url)\n', '    student = EEStudentClient(a, run)  # EXACT-EE\n'),
    ('        kin.violations(q, q, q)  # compile the clearance FK before anything moves\n',
     '        kin.violations(q, q, q)  # compile the clearance FK before anything moves\n'
     '        student.prepare(q)  # EXACT-EE: build + compile the EE solver, self-check, before anything moves\n'),
    ('        chunk = student.infer(imgs, state)\n        latency = time.monotonic() - t0\n',
     '        try:\n'
     '            chunk = student.infer(imgs, state)\n'
     '        except EEGuardError as e:  # EXACT-EE: end the run as a result (arms hold), verdict + return prompt follow\n'
     '            result = f"ik_guard: {e}"\n'
     '            print(f"IK guard: {e}. The arms hold where they are.", flush=True)\n'
     '            break\n'
     '        latency = time.monotonic() - t0\n'),
    ('        chunk = student.infer(imgs, state)\n        lat = time.monotonic() - t0\n',
     '        try:\n'
     '            chunk = student.infer(imgs, state)\n'
     '        except EEGuardError as e:  # EXACT-EE\n'
     '            print(f"[{n}] IK guard: {e}", flush=True)\n'
     '            time.sleep(0.5)\n'
     '            continue\n'
     '        lat = time.monotonic() - t0\n'),
]
for a_, b_ in reps:
    c = src.count(a_)
    assert c == 1, (a_[:60], c)
    src = src.replace(a_, b_)
out = D / "exact_b0ee_rollout.py"
assert not out.exists(), "exists"
out.write_text(src)
print("wrote", out, hashlib.sha256(src.encode()).hexdigest()[:12])
