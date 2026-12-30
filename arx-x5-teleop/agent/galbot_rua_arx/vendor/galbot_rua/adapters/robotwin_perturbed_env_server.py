"""Environment-side dynamic object perturbation RPC server for RoboTwin 2.0 Exp 5 (ZERO policy leak).

Wraps frozen RPent `RoboTwinEnvFacade` in an isolated OS process (`--env-endpoint`) without
modifying frozen RPent source files. Reads `ROBOTWIN_PERTURB_JSON` and `ROBOTWIN_PERTURB_EVIDENCE_DIR`
(or `--perturb-json` / `--evidence-dir`) ONLY inside the isolated SAPIEN server process.
Shifts the closest unheld tabletop rigid dynamic object by `shift_m` (default 0.08m) along a
collision-free lateral trajectory during open-gripper approach, zeroes linear/angular velocities,
steps SAPIEN physics to settle cleanly, and records `perturb_pre_head.png`, `perturb_post_head.png`,
and `perturbation_event.json` ONLY to the private evidence directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


_STATIC_SUBSTRS = (
    "table",
    "ground",
    "wall",
    "floor",
    "robot",
    "aloha",
    "piper",
    "panda",
    "ur5",
    "arm",
    "gripper",
    "camera",
    "light",
    "box",
    "tray",
    "plate",
    "bin",
    "basket",
    "rack",
    "stand",
    "holder",
    "mat",
    "pad",
    "coaster",
    "cabinet",
    "drawer",
    "scale",
    "laptop",
    "toaster",
    "microwave",
    "shelf",
    "peg",
    "board",
    "slot",
    "dustbin",
    "container",
    "base",
)


def _save_png(rgb: Any, path: Path) -> bool:
    try:
        import cv2

        arr = np.asarray(rgb)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if float(arr.max()) <= 1.05 else 1.0), 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR))
            return True
    except Exception:
        pass
    return False


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1[:4]]
    w2, x2, y2, z2 = [float(v) for v in q2[:4]]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


class _RoboTwinPerturbController:
    """In-process SAPIEN dynamic perturbation controller (isolated from policy)."""

    def __init__(self, cfg: dict[str, Any], evidence_dir: Path | None) -> None:
        self.cfg = dict(cfg or {})
        self.evidence_dir = evidence_dir
        self.regime = str(self.cfg.get("regime") or "B_major_80mm")
        self.shift_m = float(self.cfg.get("shift_m", 0.08))
        self.tilt_deg = float(self.cfg.get("tilt_deg", 0.0))
        self.min_step = int(self.cfg.get("min_step", 8))
        self.fallback_step = int(self.cfg.get("fallback_step", 65))
        self.bx = tuple(float(v) for v in (self.cfg.get("table_bounds_x") or (-0.28, 0.28)))
        self.by = tuple(float(v) for v in (self.cfg.get("table_bounds_y") or (-0.22, 0.24)))
        self.fired = False
        self._prev_obj_dist: dict[tuple[str, str], float] = {}

    def reset(self, evidence_dir: Path | None = None) -> None:
        self.fired = False
        self._prev_obj_dist.clear()
        if evidence_dir is not None:
            self.evidence_dir = evidence_dir

    @staticmethod
    def _is_dynamic_actor(entity: Any) -> tuple[bool, Any]:
        """Return `(True, physx_dynamic_comp)` if `entity` is a non-kinematic rigid dynamic body."""
        try:
            import sapien

            for comp in getattr(entity, "components", []) or []:
                if isinstance(comp, sapien.physx.PhysxRigidDynamicComponent):
                    if not bool(getattr(comp, "kinematic", False)):
                        return (True, comp)
        except Exception:
            pass
        # Fallback for SAPIEN 2 actor API
        if hasattr(entity, "set_velocity") and not getattr(entity, "is_kinematic", False):
            return (True, entity)
        return (False, None)

    def _tabletop_actors(self, task: Any) -> list[tuple[str, Any, Any, np.ndarray, np.ndarray, bool]]:
        scene = getattr(task, "scene", None)
        if scene is None:
            return []
        entities = []
        if hasattr(scene, "entities"):
            entities = list(scene.entities)
        elif hasattr(scene, "get_all_actors"):
            entities = list(scene.get_all_actors())
        out: list[tuple[str, Any, Any, np.ndarray, np.ndarray, bool]] = []
        for idx, ent in enumerate(entities):
            name = str(getattr(ent, "name", "") or f"entity_{idx}")
            nl = name.lower()
            is_dyn, body = self._is_dynamic_actor(ent)
            if not is_dyn:
                continue
            try:
                pose = ent.get_pose()
                p = np.asarray(pose.p, dtype=np.float64).reshape(-1)[:3]
                q = np.asarray(pose.q, dtype=np.float64).reshape(-1)[:4]
            except Exception:
                continue
            # RoboTwin tabletop sits around z ~ 0.74m, x in [-0.35, 0.35], y in [-0.30, 0.30]
            if not (0.70 <= p[2] <= 1.15 and -0.38 <= p[0] <= 0.38 and -0.32 <= p[1] <= 0.32):
                continue
            is_static_name = any(tok in nl for tok in _STATIC_SUBSTRS)
            out.append((name, ent, body, p, q, (not is_static_name)))
        return out

    def _choose_collision_free_shift(
        self,
        name: str,
        pos: np.ndarray,
        all_actors: list[tuple[str, Any, Any, np.ndarray, np.ndarray, bool]],
        eef_pts: list[np.ndarray],
    ) -> tuple[float, float] | None:
        mag = self.shift_m
        cands = [
            (mag, 0.0),
            (-mag, 0.0),
            (0.0, mag),
            (0.0, -mag),
            (mag * 0.707, mag * 0.707),
            (-mag * 0.707, mag * 0.707),
            (mag * 0.707, -mag * 0.707),
            (-mag * 0.707, -mag * 0.707),
        ]
        other_pts = [p for (on, _e, _b, p, _q, _mv) in all_actors if on != name]
        best: tuple[float, float, float] | None = None
        for dx, dy in cands:
            nx, ny = float(pos[0] + dx), float(pos[1] + dy)
            if not (self.bx[0] <= nx <= self.bx[1] and self.by[0] <= ny <= self.by[1]):
                continue
            min_obj = min((math.hypot(nx - op[0], ny - op[1]) for op in other_pts), default=1.0)
            min_eef = min((math.hypot(nx - ep[0], ny - ep[1]) for ep in eef_pts), default=1.0)
            clr = min(min_obj, min_eef)
            if best is None or clr > best[0]:
                best = (clr, nx, ny)
        if best is not None and best[0] >= 0.055:
            return (best[1], best[2])
        if best is not None and best[0] >= 0.035:
            return (best[1], best[2])
        return None

    def maybe_perturb(self, sub_env: Any) -> bool:
        if self.fired or not self.cfg:
            return False
        task = getattr(sub_env, "task", None)
        if task is None or bool(getattr(task, "eval_success", False)):
            return False
        step = int(getattr(task, "take_action_cnt", 0))
        if step < self.min_step:
            return False

        robot = getattr(task, "robot", None)
        if robot is None:
            return False
        try:
            left_tcp = np.asarray(robot.get_left_tcp_pose(), dtype=np.float64)[:3]
            right_tcp = np.asarray(robot.get_right_tcp_pose(), dtype=np.float64)[:3]
            left_g = float(robot.get_left_gripper_val())
            right_g = float(robot.get_right_gripper_val())
        except Exception:
            return False
        arms = [("left", left_tcp, left_g), ("right", right_tcp, right_g)]
        eef_pts = [left_tcp, right_tcp]

        all_actors = self._tabletop_actors(task)
        movables = [(n, e, b, p, q) for (n, e, b, p, q, mv) in all_actors if mv]
        if not movables:
            return False

        # Trigger when an open-gripper arm is actively closing distance (14-32cm) toward an unheld movable object
        trigger_reason = ""
        pref_name = ""
        for arm_name, tcp, gval in arms:
            if gval < 0.45:  # closed gripper in RoboTwin (0=closed, 1=open)
                continue
            for n_obj, _e, _b, p, _q in movables:
                d = float(np.linalg.norm(tcp - p))
                prev_d = self._prev_obj_dist.get((arm_name, n_obj))
                self._prev_obj_dist[(arm_name, n_obj)] = d
                if prev_d is not None and 0.14 <= d <= 0.32 and d < prev_d - 0.005:
                    trigger_reason = f"approach_{arm_name}_{n_obj}_dist={d:.3f}m"
                    pref_name = n_obj
                    break
            if trigger_reason:
                break
        if not trigger_reason and step >= self.fallback_step:
            trigger_reason = f"fallback_step_{step}"
        if not trigger_reason:
            return False

        # Exclude any object inside a gripper (< 7.5 cm)
        free_cands: list[tuple[float, str, Any, Any, np.ndarray, np.ndarray]] = []
        for n, ent, body, p, q in movables:
            min_d = min(float(np.linalg.norm(p - ep)) for ep in eef_pts)
            if min_d < 0.075:
                continue
            free_cands.append((min_d, n, ent, body, p, q))
        if not free_cands:
            return False
        free_cands.sort(key=lambda x: (0 if (pref_name and x[1] == pref_name) else 1, x[0]))

        chosen = None
        for min_d, n, ent, body, p, q in free_cands:
            dest = self._choose_collision_free_shift(n, p, all_actors, eef_pts)
            if dest is not None:
                chosen = (min_d, n, ent, body, p, q, dest)
                break
        if chosen is None:
            return False

        min_d, name, ent, body, pos, ori, (nx, ny) = chosen
        ev_dir = self.evidence_dir
        pre_ok = False
        if ev_dir is not None:
            try:
                obs_pre = task.get_obs()["observation"]["head_camera"]["rgb"]
                pre_ok = _save_png(obs_pre, ev_dir / "perturb_pre_head.png")
            except Exception:
                pass

        import sapien

        nz = float(pos[2]) + 0.002
        new_pos = np.array([nx, ny, nz], dtype=np.float64)
        new_ori = ori.copy()
        if abs(self.tilt_deg) >= 5.0:
            rad = math.radians(self.tilt_deg) * 0.5
            q_tilt = np.array([math.cos(rad), math.sin(rad), 0.0, 0.0], dtype=np.float64)
            new_ori = _quat_mul_wxyz(q_tilt, ori)
            new_ori /= max(1e-9, float(np.linalg.norm(new_ori)))

        ent.set_pose(sapien.Pose(new_pos.tolist(), new_ori.tolist()))
        for vel_fn in ("set_linear_velocity", "set_velocity"):
            if hasattr(body, vel_fn):
                try:
                    getattr(body, vel_fn)(np.zeros(3, dtype=np.float32))
                except Exception:
                    pass
        if hasattr(body, "set_angular_velocity"):
            try:
                body.set_angular_velocity(np.zeros(3, dtype=np.float32))
            except Exception:
                pass
        scene = getattr(task, "scene", None)
        if scene is not None:
            for _ in range(3):
                try:
                    scene.step()
                except Exception:
                    break
            try:
                scene.update_render()
            except Exception:
                pass

        self.fired = True
        post_ok = False
        if ev_dir is not None:
            try:
                obs_post = task.get_obs()["observation"]["head_camera"]["rgb"]
                post_ok = _save_png(obs_post, ev_dir / "perturb_post_head.png")
            except Exception:
                pass
            ev = {
                "regime": self.regime,
                "trigger_reason": trigger_reason,
                "action_step": int(step),
                "actor_name": name,
                "min_eef_dist_m": round(min_d, 4),
                "old_pos": [round(float(v), 4) for v in pos],
                "new_pos": [round(float(v), 4) for v in new_pos],
                "actual_shift_m": round(math.hypot(nx - float(pos[0]), ny - float(pos[1])), 4),
                "tilt_deg": self.tilt_deg,
                "pre_png_saved": pre_ok,
                "post_png_saved": post_ok,
            }
            try:
                ev_dir.mkdir(parents=True, exist_ok=True)
                (ev_dir / "perturbation_event.json").write_text(
                    json.dumps(ev, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            except OSError:
                pass
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpent-root", required=True)
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", default="demo_randomized")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--perturb-json", default="")
    parser.add_argument("--evidence-dir", default="")
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()

    rpent_root = str(Path(args.rpent_root).expanduser().resolve())
    if rpent_root not in sys.path:
        sys.path.insert(0, rpent_root)

    from robots.robotwin.env_server import RoboTwinEnvFacade, make_env
    from robots.robotwin.robot_spec import env_runtime_contract

    raw_p = (args.perturb_json or os.environ.get("ROBOTWIN_PERTURB_JSON") or "").strip()
    perturb_cfg = json.loads(raw_p) if raw_p else {}
    raw_ev = (args.evidence_dir or os.environ.get("ROBOTWIN_PERTURB_EVIDENCE_DIR") or "").strip()
    ev_dir = Path(raw_ev).resolve() if raw_ev else None

    ctrl = _RoboTwinPerturbController(perturb_cfg, ev_dir)

    class PerturbedRoboTwinEnvFacade(RoboTwinEnvFacade):
        def _install_step_hook(self) -> None:
            try:
                sub_env = self._env._sub_env(0)
                task = sub_env.task
                if getattr(task, "_exp5_perturb_hooked", False):
                    return
                orig_take = task.take_action

                def _wrapped_take(*t_args, **t_kwargs):
                    out = orig_take(*t_args, **t_kwargs)
                    try:
                        ctrl.maybe_perturb(sub_env)
                    except Exception:
                        pass
                    return out

                task.take_action = _wrapped_take
                task._exp5_perturb_hooked = True
            except Exception:
                pass

        def reset(self):
            ctrl.reset()
            res = super().reset()
            self._install_step_hook()
            return res

        def step(self, action, *, action_type="qpos"):
            self._install_step_hook()
            res = super().step(action, action_type=action_type)
            try:
                sub_env = self._env._sub_env(0)
                with sub_env.lock:
                    ctrl.maybe_perturb(sub_env)
            except Exception:
                pass
            return res

        def chunk_step(self, actions, *, action_type="qpos", return_all_frames=False):
            self._install_step_hook()
            res = super().chunk_step(actions, action_type=action_type, return_all_frames=return_all_frames)
            try:
                sub_env = self._env._sub_env(0)
                with sub_env.lock:
                    ctrl.maybe_perturb(sub_env)
            except Exception:
                pass
            return res

    env = make_env(
        args.task_name,
        args.task_config,
        args.seed,
        args.assets_path,
        args.max_episode_steps,
    )
    facade = PerturbedRoboTwinEnvFacade(
        env,
        metadata=env_runtime_contract(
            task_name=args.task_name,
            task_config=args.task_config,
            seed=args.seed,
            max_episode_steps=args.max_episode_steps,
        ),
        assets_path=args.assets_path,
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
