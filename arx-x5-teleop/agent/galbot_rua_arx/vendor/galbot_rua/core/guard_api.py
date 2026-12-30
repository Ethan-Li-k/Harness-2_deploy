"""VLM-programmable Code-as-Guard runtime sandbox API (`guard.*`).

Injected into the persistent Python sandbox namespace (`guard`) across all 6 simulators
and both real Galbot platforms (84 G1, 120.163 G3) ONLY when Code-as-Guard is enabled.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2 as _cv2
    try:
        _cv2.setNumThreads(1)
    except Exception:
        pass
except Exception:  # pragma: no cover
    _cv2 = None


class GuardPruneError(RuntimeError):
    """Raised by `guard.assert_holding` / `guard.check_target` to prune blind downstream motion."""

    def __init__(self, message: str, *, layer: str = "prop", metrics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.layer = str(layer or "prop")
        self.metrics = dict(metrics or {})


def _normalize_roi(roi: Sequence[float] | None, h: int, w: int) -> tuple[int, int, int, int]:
    if roi is None or len(roi) < 4:
        r0, r1 = int(round(0.20 * h)), int(round(0.85 * h))
        c0, c1 = int(round(0.15 * w)), int(round(0.85 * w))
    else:
        vals = [float(v) for v in roi[:4]]
        if all(0.0 <= v <= 1.0 for v in vals) and (vals[1] <= 1.0 and vals[3] <= 1.0):
            r0, r1 = int(round(vals[0] * h)), int(round(vals[1] * h))
            c0, c1 = int(round(vals[2] * w)), int(round(vals[3] * w))
        else:
            r0, r1 = int(round(vals[0])), int(round(vals[1]))
            c0, c1 = int(round(vals[2])), int(round(vals[3]))
    if r1 < r0:
        r0, r1 = r1, r0
    if c1 < c0:
        c0, c1 = c1, c0
    r0 = max(0, min(h - 4, r0))
    r1 = max(r0 + 4, min(h, r1))
    c0 = max(0, min(w - 4, c0))
    c1 = max(c0 + 4, min(w, c1))
    return (r0, r1, c0, c1)


def _color_match_ratio(crop_rgb: np.ndarray, color: str) -> float:
    c = str(color or "").strip().lower()
    if crop_rgb.size == 0 or not c:
        return 0.0
    rgb = np.asarray(crop_rgb, dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    if c in ("green", "lime"):
        mask = (g > 70.0) & ((g - r) > 22.0) & ((g - b) > 18.0) & (sat > 0.18)
    elif c in ("red", "crimson"):
        mask = (r > 90.0) & ((r - g) > 35.0) & ((r - b) > 35.0) & (sat > 0.25)
    elif c in ("blue", "cyan"):
        mask = (b > 80.0) & ((b - r) > 25.0) & (sat > 0.20)
    elif c in ("yellow", "amber"):
        mask = (r > 120.0) & (g > 110.0) & ((r - b) > 45.0) & ((g - b) > 40.0) & (np.abs(r - g) < 55.0)
    elif c in ("pink", "magenta", "purple", "violet"):
        mask = (r > 95.0) & (b > 85.0) & ((r - g) > 20.0) & ((b - g) > 15.0) & (sat > 0.16)
    elif c in ("orange",):
        mask = (r > 130.0) & (g > 60.0) & (g < 180.0) & ((r - b) > 55.0) & ((r - g) > 25.0)
    else:
        return 0.0
    return float(np.mean(mask))


def _norm_gray(rgb: np.ndarray) -> np.ndarray:
    f = np.asarray(rgb, dtype=np.float32)
    g = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    mu = float(np.mean(g))
    sd = float(np.std(g))
    if sd < 1e-3:
        return np.zeros_like(g, dtype=np.float32)
    return (g - mu) / sd


def _ncc_patch_search(
    tpl_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    base_rc: tuple[float, float],
    *,
    search_pad: int = 44,
) -> dict[str, Any]:
    th, tw = tpl_rgb.shape[:2]
    h, w = cur_rgb.shape[:2]
    r0_b = int(round(base_rc[0]))
    c0_b = int(round(base_rc[1]))
    rad_r = th // 2
    rad_c = tw // 2
    sr0 = max(0, r0_b - rad_r - int(search_pad))
    sr1 = min(h, r0_b + rad_r + int(search_pad) + 1)
    sc0 = max(0, c0_b - rad_c - int(search_pad))
    sc1 = min(w, c0_b + rad_c + int(search_pad) + 1)
    win = cur_rgb[sr0:sr1, sc0:sc1]
    if win.shape[0] < th or win.shape[1] < tw:
        return {"ok": True, "skipped": "window_too_small", "shift_px": 0.0, "drc": [0.0, 0.0]}

    tpl_g = _norm_gray(tpl_rgb)
    win_g = _norm_gray(win)
    if _cv2 is not None:
        res = _cv2.matchTemplate(win_g, tpl_g, _cv2.TM_CCOEFF_NORMED)
    else:
        rh = win_g.shape[0] - th + 1
        rw = win_g.shape[1] - tw + 1
        res = np.zeros((rh, rw), dtype=np.float32)
        t_flat = tpl_g.reshape(-1)
        t_norm = float(np.linalg.norm(t_flat)) + 1e-6
        for rr in range(rh):
            for cc in range(rw):
                p = win_g[rr : rr + th, cc : cc + tw].reshape(-1)
                p = p - float(np.mean(p))
                pn = float(np.linalg.norm(p)) + 1e-6
                res[rr, cc] = float(np.dot(p, t_flat) / (pn * t_norm))

    br_idx = max(0, min(res.shape[0] - 1, (r0_b - rad_r) - sr0))
    bc_idx = max(0, min(res.shape[1] - 1, (c0_b - rad_c) - sc0))
    base_score = float(res[br_idx, bc_idx])

    flat_idx = int(np.argmax(res))
    mr, mc = divmod(flat_idx, res.shape[1])
    best_score = float(res[mr, mc])
    best_r = float(sr0 + mr + rad_r)
    best_c = float(sc0 + mc + rad_c)
    dr = best_r - float(base_rc[0])
    dc = best_c - float(base_rc[1])
    shift_px = math.hypot(dr, dc)
    return {
        "best_rc": [round(best_r, 1), round(best_c, 1)],
        "base_rc": [round(float(base_rc[0]), 1), round(float(base_rc[1]), 1)],
        "drc": [round(dr, 1), round(dc, 1)],
        "shift_px": round(shift_px, 1),
        "base_score": round(base_score, 3),
        "best_score": round(best_score, 3),
    }


class CodeAsGuardRuntimeAPI:
    """Zero-VLM `<1 ms` sandbox guard API exposed as `guard` inside persistent Python cells."""

    def __init__(
        self,
        *,
        robo: Any,
        backend: str = "",
        adapter: Any | None = None,
        guard_engine: Any | None = None,
        cancel_event: threading.Event | None = None,
        project_fn: Callable[[Sequence[float]], tuple[float, float] | None] | None = None,
    ) -> None:
        self._robo = robo
        self._backend = str(backend or getattr(adapter, "backend_name", "") or "").strip().lower()
        self._adapter = adapter
        self._guard_engine = guard_engine
        self._cancel_event = cancel_event or getattr(adapter, "cancel_event", None)
        self._project_fn = project_fn
        self._targets: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "assert_hold_calls": 0,
            "assert_hold_prunes": 0,
            "wait_event_calls": 0,
            "wait_event_hits": 0,
            "wait_event_total_s": 0.0,
            "target_check_calls": 0,
            "target_check_shifts": 0,
        }

    def _check_cancelled(self) -> None:
        ev = self._cancel_event
        if ev is not None and ev.is_set():
            raise RuntimeError("MotionCancelled: guard interrupted")
        if hasattr(self._robo, "_check_cancel"):
            self._robo._check_cancel()

    def _is_done(self) -> bool:
        try:
            if bool(getattr(self._robo, "done", False)):
                return True
            if bool(getattr(self._robo, "_terminated", False)) or bool(getattr(self._robo, "_ended", False)):
                return True
        except Exception:
            pass
        return False

    def _is_online_realtime(self) -> bool:
        if self._backend.startswith("real_"):
            return True
        if self._adapter is not None and hasattr(self._adapter, "is_online"):
            return bool(getattr(self._adapter, "is_online"))
        tm = str(getattr(self._robo, "timing_mode", "") or "").strip().lower()
        return bool(tm and tm not in ("offline", "sync"))

    def _default_camera(self, camera: str | None) -> str:
        if camera:
            return str(camera)
        if self._adapter is not None and getattr(self._adapter, "primary_camera", None):
            return str(self._adapter.primary_camera)
        if getattr(self._robo, "primary_camera", None):
            return str(self._robo.primary_camera)
        if self._backend == "robodojo":
            return "cam_head"
        return "main"

    def _get_rgb(self, camera: str | None = None, *, fresh: bool = True) -> np.ndarray | None:
        cam = self._default_camera(camera)
        if hasattr(self._robo, "image"):
            for kwargs in ({"fresh": bool(fresh)}, {"step": -1}, {}):
                try:
                    img = self._robo.image(cam, **kwargs)
                    if img is not None:
                        arr = np.asarray(img)
                        if arr.ndim == 3 and arr.shape[2] >= 3:
                            return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
                except TypeError:
                    continue
                except Exception:
                    break
        if self._adapter is not None and hasattr(self._adapter, "latest_frames"):
            try:
                frames = self._adapter.latest_frames()
                if isinstance(frames, dict):
                    arr = frames.get(cam)
                    if arr is None and frames:
                        arr = next(iter(frames.values()))
                    if arr is not None:
                        arr = np.asarray(arr)
                        if arr.ndim == 3 and arr.shape[2] >= 3:
                            return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
            except Exception:
                pass
        return None

    def _step_wait(self, dt: float) -> None:
        dt_c = max(0.02, min(0.25, float(dt)))
        if self._is_online_realtime():
            time.sleep(dt_c)
            return
        if hasattr(self._robo, "wait"):
            if self._backend == "robodojo":
                try:
                    self._robo.wait(max(1, int(round(dt_c * 25.0))))
                    return
                except Exception:
                    pass
            try:
                self._robo.wait(dt_c)
                return
            except TypeError:
                try:
                    self._robo.wait(max(1, int(round(dt_c * 20.0))))
                    return
                except Exception:
                    pass
            except Exception:
                pass
        time.sleep(dt_c)

    def _read_arm_gaps(self) -> tuple[dict[str, float | None], bool]:
        bk = self._backend
        if bk == "robotwin":
            return {}, False
        if bk in ("ruabench", "robocoliseum") and bool(getattr(self._robo, "is_dexterous", False)):
            return {}, False
        if bk == "robodojo" or (hasattr(self._robo, "state") and hasattr(self._robo, "CLOSE") and hasattr(self._robo, "OPEN")):
            try:
                st = self._robo.state()
                if hasattr(st, "arm"):
                    return {"left": float(st.arm("left").gripper), "right": float(st.arm("right").gripper)}, True
            except Exception:
                pass
        if self._adapter is not None and hasattr(self._adapter, "state_snapshot"):
            try:
                snap = self._adapter.state_snapshot()
                arms = snap.get("arms") if isinstance(snap, dict) else None
                if isinstance(arms, dict) and arms:
                    out: dict[str, float | None] = {}
                    for k, info in arms.items():
                        if isinstance(info, dict):
                            if info.get("is_dexterous"):
                                return {}, False
                            g = info.get("gripper")
                            out[str(k)] = float(g) if g is not None else None
                    if any(v is not None for v in out.values()):
                        return out, True
            except Exception:
                pass
        if hasattr(self._robo, "state"):
            try:
                st = self._robo.state()
                if isinstance(st, dict) and st.get("gripper_opening") is not None:
                    return {"right": float(st["gripper_opening"])}, True
            except Exception:
                pass
        if hasattr(self._robo, "pose"):
            try:
                if getattr(self._robo, "is_bimanual", False):
                    pl = self._robo.pose("left", fresh=False)
                    pr = self._robo.pose("right", fresh=False)
                    out = {
                        "left": float(pl["finger_gap"]) if pl.get("finger_gap") is not None else None,
                        "right": float(pr["finger_gap"]) if pr.get("finger_gap") is not None else None,
                    }
                    return out, any(v is not None for v in out.values())
                p = self._robo.pose(fresh=False)
                fg = p.get("finger_gap")
                return {str(p.get("arm_id") or "right"): float(fg) if fg is not None else None}, (fg is not None)
            except Exception:
                pass
        return {}, False

    def _notify_engine(self, kind: str, payload: dict[str, Any]) -> None:
        eng = self._guard_engine
        if eng is not None and hasattr(eng, "record_runtime_api_event"):
            try:
                eng.record_runtime_api_event(kind, payload)
            except Exception:
                pass

    def assert_holding(self, arm: str = "auto", *, min_gap: float | None = None, msg: str = "") -> dict[str, Any]:
        with self._lock:
            self._stats["assert_hold_calls"] += 1
        gaps, supported = self._read_arm_gaps()
        if not supported or not gaps:
            return {"ok": True, "skipped": "no_contact_width_sensor", "backend": self._backend}

        bk = self._backend
        if bk in ("robodojo", "synthetic-preview", "robocoliseum", "real_g1_84", "real_g3_163"):
            lo = float(min_gap) if min_gap is not None else 0.012
            hi = 0.92
        else:
            lo = float(min_gap) if min_gap is not None else 0.0028
            hi = 0.068

        arm_norm = str(arm or "auto").strip().lower()
        if arm_norm not in ("auto", "any"):
            if arm_norm not in gaps:
                if len(gaps) == 1:
                    arm_norm = next(iter(gaps))
                else:
                    return {"ok": True, "skipped": f"unknown_arm:{arm_norm}", "gaps": gaps}
            gv = gaps.get(arm_norm)
            if gv is None:
                return {"ok": True, "skipped": "no_contact_width_sensor", "arm": arm_norm}
            if lo <= gv <= hi:
                return {"ok": True, "arm": arm_norm, "gripper": round(gv, 4)}
            with self._lock:
                self._stats["assert_hold_prunes"] += 1
            reason = f"guard.assert_holding({arm_norm}) FAILED: gripper={gv:.4f} outside [{lo:.4f}, {hi:.4f}]" + (f" ({msg})" if msg else "")
            self._notify_engine("assert_hold_prune", {"arm": arm_norm, "gripper": round(gv, 4), "reason": reason})
            raise GuardPruneError(reason, layer="prop", metrics={"sublayer": "assert_holding", "arm": arm_norm, "gripper": round(gv, 4)})

        holding_arms = [k for k, v in gaps.items() if v is not None and lo <= v <= hi]
        if holding_arms:
            return {"ok": True, "holding_arms": holding_arms, "gaps": {k: round(v, 4) for k, v in gaps.items() if v is not None}}
        with self._lock:
            self._stats["assert_hold_prunes"] += 1
        gaps_fmt = {k: round(v, 4) for k, v in gaps.items() if v is not None}
        reason = f"guard.assert_holding(auto) FAILED: no arm holding (gaps={gaps_fmt}, expected in [{lo:.4f}, {hi:.4f}])" + (f" ({msg})" if msg else "")
        self._notify_engine("assert_hold_prune", {"arm": "auto", "gaps": gaps_fmt, "reason": reason})
        raise GuardPruneError(reason, layer="prop", metrics={"sublayer": "assert_holding", "gaps": gaps_fmt})

    def wait_event(
        self,
        kind: str = "roi_change",
        *,
        roi: Sequence[float] | None = None,
        camera: str | None = None,
        threshold: float | None = None,
        color: str | None = None,
        timeout_s: float = 5.0,
        poll_hz: float = 15.0,
        confirm_ticks: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        with self._lock:
            self._stats["wait_event_calls"] += 1
        kind_norm = str(kind or "roi_change").strip().lower()
        max_s = max(0.2, min(float(timeout_s), 15.0))
        dt = 1.0 / max(4.0, min(float(poll_hz), 25.0))
        base_rgb = self._get_rgb(camera, fresh=True)
        if base_rgb is None:
            return {"triggered": False, "error": "no_camera_frame", "elapsed_s": 0.0, "ticks": 0}
        h, w = base_rgb.shape[:2]
        r0, r1, c0, c1 = _normalize_roi(roi, h, w)
        base_crop = base_rgb[r0:r1, c0:c1].astype(np.float32)
        base_mean = np.mean(base_crop, axis=(0, 1))
        base_gr = float(base_mean[1] - base_mean[0])
        base_ng = _norm_gray(base_crop)
        prev_crop = base_crop
        need_ticks = (1 if kind_norm == "color_shift" else (3 if kind_norm == "motion_stop" else 2)) if confirm_ticks is None else max(1, int(confirm_ticks))
        streak = 0
        ticks = 0
        last_metric = 0.0
        while (time.monotonic() - t0) < max_s:
            self._check_cancelled()
            if self._is_done():
                return {"triggered": False, "episode_ended": True, "kind": kind_norm, "elapsed_s": round(time.monotonic() - t0, 3), "ticks": ticks}
            self._step_wait(dt)
            cur_rgb = self._get_rgb(camera, fresh=True)
            if cur_rgb is None:
                continue
            ticks += 1
            cur_crop = cur_rgb[r0:r1, c0:c1].astype(np.float32)
            hit = False
            if kind_norm == "color_shift":
                thr = float(threshold) if threshold is not None else 6.0
                if color:
                    ratio = _color_match_ratio(cur_crop, color)
                    last_metric = round(ratio, 4)
                    hit = ratio >= (float(threshold) if threshold is not None else 0.12)
                else:
                    cur_mean = np.mean(cur_crop, axis=(0, 1))
                    dist = float(np.linalg.norm(cur_mean - base_mean))
                    d_gr = abs(float(cur_mean[1] - cur_mean[0]) - base_gr)
                    last_metric = round(max(dist, d_gr), 3)
                    hit = (dist >= thr) or (d_gr >= thr)
            elif kind_norm == "motion_stop":
                thr = float(threshold) if threshold is not None else 2.5
                l1 = float(np.mean(np.abs(cur_crop - prev_crop)))
                last_metric = round(l1, 3)
                hit = (ticks >= 2) and (l1 < thr)
            else:
                thr = float(threshold) if threshold is not None else 0.06
                diff_l1 = np.mean(np.abs(cur_crop - base_crop), axis=2)
                cur_ng = _norm_gray(cur_crop)
                diff_ng = np.abs(cur_ng - base_ng)
                ratio = float(np.mean((diff_l1 > 18.0) & (diff_ng > 0.65)))
                mean_l1 = float(np.mean(diff_l1))
                last_metric = round(ratio, 4)
                hit = (ratio >= thr) or (mean_l1 >= max(16.0, thr * 220.0))
            prev_crop = cur_crop
            if hit:
                streak += 1
                if streak >= need_ticks:
                    elapsed = round(time.monotonic() - t0, 3)
                    with self._lock:
                        self._stats["wait_event_hits"] += 1
                        self._stats["wait_event_total_s"] += elapsed
                    out = {"triggered": True, "kind": kind_norm, "roi": [r0, r1, c0, c1], "metric": last_metric, "elapsed_s": elapsed, "ticks": ticks}
                    self._notify_engine("wait_event_hit", out)
                    return out
            else:
                streak = 0
        elapsed = round(time.monotonic() - t0, 3)
        with self._lock:
            self._stats["wait_event_total_s"] += elapsed
        out = {"triggered": False, "timeout": True, "kind": kind_norm, "roi": [r0, r1, c0, c1], "metric": last_metric, "elapsed_s": elapsed, "ticks": ticks}
        self._notify_engine("wait_event_timeout", out)
        return out

    def snapshot_target(self, name: str, rc_or_xyz: Sequence[float], *, camera: str | None = None, radius: int = 18) -> dict[str, Any]:
        rgb = self._get_rgb(camera, fresh=True)
        if rgb is None:
            return {"ok": False, "error": "no_camera_frame"}
        h, w = rgb.shape[:2]
        rc: tuple[float, float] | None = None
        if len(rc_or_xyz) == 3 and self._project_fn is not None:
            rc = self._project_fn(rc_or_xyz)
        elif len(rc_or_xyz) >= 2:
            rc = (float(rc_or_xyz[0]), float(rc_or_xyz[1]))
        if rc is None:
            return {"ok": False, "error": "invalid_rc_or_xyz"}
        r0, c0 = int(round(rc[0])), int(round(rc[1]))
        rad = min(max(8, int(radius)), r0, h - 1 - r0, c0, w - 1 - c0)
        if rad < 8:
            return {"ok": False, "error": "target_too_close_to_border", "rc": [r0, c0]}
        tpl = rgb[r0 - rad : r0 + rad + 1, c0 - rad : c0 + rad + 1].copy()
        with self._lock:
            self._targets[str(name)] = {"camera": self._default_camera(camera), "rc": (float(r0), float(c0)), "radius": rad, "template": tpl}
        return {"ok": True, "name": str(name), "rc": [r0, c0], "radius": rad}

    def check_target(
        self,
        name: str,
        *,
        camera: str | None = None,
        max_shift_px: float = 20.0,
        min_score: float = 0.38,
        raise_on_shift: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._stats["target_check_calls"] += 1
            rec = self._targets.get(str(name))
        if rec is None:
            return {"ok": True, "skipped": f"unknown_target:{name}"}
        cur = self._get_rgb(camera or rec["camera"], fresh=True)
        if cur is None:
            return {"ok": True, "skipped": "no_camera_frame"}
        m = _ncc_patch_search(rec["template"], cur, rec["rc"])
        if m.get("skipped"):
            return m
        shifted = bool(
            (float(m["shift_px"]) >= float(max_shift_px) and float(m["best_score"]) >= 0.45)
            or (float(m["best_score"]) < float(min_score) and float(m["base_score"]) < 0.28)
        )
        m["ok"] = not shifted
        m["shifted"] = shifted
        m["name"] = str(name)
        if shifted:
            with self._lock:
                self._stats["target_check_shifts"] += 1
            self._notify_engine("target_check_shift", m)
            if raise_on_shift:
                raise GuardPruneError(
                    f"guard.check_target({name}) FAILED: shift={m['shift_px']}px (base={m['base_score']}, best={m['best_score']})",
                    layer="ncc",
                    metrics=m,
                )
        return m

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["wait_event_total_s"] = round(float(out["wait_event_total_s"]), 3)
            return out


__all__ = ["CodeAsGuardRuntimeAPI", "GuardPruneError"]
