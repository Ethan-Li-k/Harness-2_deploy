"""Unified CLI for running feat/unified-6bench-v1 (Serial & Streaming+Guard) on real ARX-X5."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
VENDOR_DIR = HERE / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from zs import common as C
from zs import go
from zs.link import Keys, NodeLink
from zs.recorder import Trial
from zs.safety import Gate, approval_status
from zs.world import World, ZsStop

from galbot_rua.boundary import to_json_safe
from galbot_rua.config import RunConfig
from galbot_rua.core import GalbotRUAEngine, SessionController, SlowStreamResult, UnifiedVLMClient, usage_cache_stats
from galbot_rua.driver import SocketArmClient
from galbot_rua.runtime.hosts.robodojo_native import NativeBackend, NativeToolkit
from galbot_rua.runtime.submission.cells import launch_cells

from .align import load_alignment
from .arx_env import RealARXEnv, RealARXLiveAdapter
from .sam3_subproc import LocalSam3Subprocess
from .video_recorder import ThreeCamRecorder


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _port_5556_connections() -> int:
    lines = subprocess.check_output(
        ["ss", "-Htn", "state", "established", "( sport = :5556 )"], text=True
    )
    return len([x for x in lines.strip().splitlines() if x.strip()])


def _check_station_health(at_rest: bool = True) -> None:
    _require(not (int(Path("/proc/sys/kernel/tainted").read_text().strip()) & 128), "kernel oops flag set")
    _require(approval_status(C.ZS_DIR)[0], "safety.yaml is not approved")
    if at_rest:
        _require(_port_5556_connections() == 0, "another action client is connected to :5556")
        from student_rollout import eva_running
        _require(not eva_running(), "EVA teleop client is running")
    log = C.ROBODOJO / "logs/hardware.log"
    lines = [
        l for l in subprocess.check_output(["tail", "-n", "12", str(log)], text=True).splitlines()
        if "Hardware status:" in l
    ]
    _require(len(lines) >= 2 and (time.time() - log.stat().st_mtime) < 3.0, "hardware.log stale")
    for line in lines[-2:]:
        _require((not at_rest or "actions=0.0Hz" in line) and line.count("=online(") >= 5, f"node busy/offline: {line}")
        temps = re.findall(r"temp_max=([0-9.]+)C", line)
        _require(len(temps) == 2 and max(map(float, temps)) < 65.0, f"motor temp too high: {temps}")


def _resolve_vlm_endpoint(cfg: dict[str, Any], args: argparse.Namespace) -> tuple[str, str]:
    vlm_cfg = cfg["vlm"]
    base_url = (
        args.base_url
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("GALBOT_OPENAI_BASE_URL")
        or str(vlm_cfg["base_url"])
    ).strip()
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GALBOT_OPENAI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        kf = Path(HERE.parents[1] / vlm_cfg["gateway_key_file"])
        if kf.is_file():
            api_key = kf.read_text(encoding="utf-8").strip()
    return base_url, api_key


def run_check(args: argparse.Namespace) -> int:
    align, cfg = load_alignment(table_z_override=args.table_z, tcp_offset_override=args.tcp_offset)
    print("=== 1. 工位硬件与安全自检 (只读) ===", flush=True)
    _check_station_health(at_rest=True)
    link = NodeLink(go.OBS_EP, None)
    sam = None
    try:
        link.wait_ready()
        errs = go.preflight(False, C.ZS_DIR, True, link)
        _require(not errs, f"preflight failed: {errs}")
        q0, _t, fault, _ims, _ts = link.snapshot()
        _require(not fault and q0 is not None, f"invalid snapshot: {fault}")
        home_err_deg = float(np.rad2deg(np.max(np.abs((q0 - C.home_raw())[np.r_[0:6, 7:13]]))))
        print(f"  ✓ 硬件在线 | HOME 偏差 {home_err_deg:.2f}° (上限 5.0°)", flush=True)

        print("=== 2. 仿真↔真机参数对齐校验 ===", flush=True)
        vinfo = align.verify_against_station_fk(q0)
        print(f"  ✓ FK 对齐偏差: {vinfo['max_fk_err_mm']} mm | table_z={vinfo['table_z_station_m']} m | base_z_sim={vinfo['base_z_sim_m']} m", flush=True)
        print(f"  ✓ J6 限位 + 180°对称解测试 (yaw=-170°): ok={vinfo['j6_test_ok']} solved_J6={vinfo['j6_test_solved_deg']}° (限位 ±114°)", flush=True)
        _require(vinfo["j6_test_ok"], "J6 symmetry test failed")

        print("=== 3. 本地 RTX 4090 SAM3 + 相机去畸变 + 沙箱测试 ===", flush=True)
        env = RealARXEnv(link, align, instruction=args.task or cfg["default_task"], dry_run=True)
        obs = env.get_obs()
        print("  ✓ 三路相机去畸变与真机外参就绪:", list(obs["vision"].keys()), flush=True)

        sam = LocalSam3Subprocess()
        t0 = time.monotonic()
        seg = sam.segment(obs["vision"]["cam_head"]["color"], text_prompt="basket", min_score=0.2)
        dt = time.monotonic() - t0
        print(f"  ✓ SAM3 (cam_head, 'basket'): found={seg.found} score={seg.score} ({dt:.2f}s)", flush=True)

        out_dir = HERE / "runs/_check_tmp"
        sb_dir = out_dir / "sandbox"
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        sb_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(sb_dir, 0o700)
        tk = NativeToolkit(env, sam3_client=sam, out_dir=out_dir)
        rmask = tk.robot_pixels("cam_head")
        print(f"  ✓ L2 Guard 机械臂自遮挡投影掩码: shape={rmask.shape if rmask is not None else None} nonzero={int(rmask.sum()) if rmask is not None else 0}", flush=True)

        backend = NativeBackend(tk)
        stderr_f = out_dir / "worker.stderr"
        if stderr_f.exists():
            stderr_f.unlink()
        with launch_cells(sb_dir, backend, stderr=stderr_f) as cells:
            arm = SocketArmClient(cells.connection)
            code = (
                "m = robo.camera_meta('cam_head'); "
                "s = robo.state(); "
                "loc = robo.locate('basket', 'cam_head'); "
                "print('HEAD_FX', round(m['intrinsic_matrix'][0][0], 2), "
                "'R_TCP', [round(v, 3) for v in s.right.tcp_pos], "
                "'BASKET_XYZ', [round(v, 3) for v in loc.center_xyz] if loc.found else None, "
                "'VIEWS', getattr(loc, 'views', None))"
            )
            payload, _imgs = arm.call_tool("python", {"code": code})
            print("  ✓ bwrap 沙箱内实测:", (payload.get("stdout") or "").strip(), flush=True)
            _require(not payload.get("error"), f"sandbox error: {payload.get('error')}")

        _m = args.model or cfg["vlm"]["model"]; _e = args.effort or cfg["vlm"]["effort"]
        print(f"=== 4. 上层 VLM 网关连通性探测 ({_m}, effort={_e}) ===", flush=True)
        base_url, api_key = _resolve_vlm_endpoint(cfg, args)
        if not api_key:
            print(f"  ⚠ 未配置 OPENAI_API_KEY (base_url={base_url})", flush=True)
        else:
            client = UnifiedVLMClient(
                base_url=base_url,
                api_key=api_key,
                slow_model=args.model or cfg["vlm"]["model"],
                slow_effort=args.effort or cfg["vlm"]["effort"],
                timeout_s=45.0,
                max_retries=1,
            )
            res = client.stream_native_tools(
                instructions="Reply with OK.",
                history=[{"role": "user", "content": [{"type": "input_text", "text": "ping"}]}],
                tools=[],
                effort=args.effort or cfg["vlm"]["effort"],
            )
            if res.error:
                print(f"  ⚠ VLM 网关未放行 ({base_url}): {res.error[:200]}", flush=True)
            else:
                print(f"  ✓ VLM 网关就绪 ({base_url}) | model={res.model} | ttft={res.ttft_s:.2f}s | reply={res.full_text.strip()[:30]!r}", flush=True)
        print("只读自检完成，未发送任何机械臂动作。", flush=True)
        return 0
    finally:
        if sam is not None:
            sam.close()
        link.close()


def run_episode(args: argparse.Namespace) -> int:
    align, cfg = load_alignment(table_z_override=args.table_z, tcp_offset_override=args.tcp_offset)
    vlm_cfg = cfg["vlm"]
    live = bool(args.live and not args.dry_run)
    exec_mode = args.mode
    effort = args.effort or str(vlm_cfg["effort"])
    model = args.model or str(vlm_cfg["model"])
    guard_mode = args.guard if args.guard else ("off" if exec_mode == "serial" else "full_l0_l3")
    brain_mode = "l1_only" if effort == "none" else "fixed"
    instruction = args.task or str(cfg["default_task"])

    base_url, api_key = _resolve_vlm_endpoint(cfg, args)
    _require(bool(api_key), "缺少 OPENAI_API_KEY（请通过环境变量或 .gateway_key 提供）")

    if live:
        _require(sys.stdin.isatty() and sys.stdout.isatty(), "真机执行 (--live) 只能由现场人员在交互终端启动")

    lock_f = open(HERE / ".run.lock", "a")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("已有另一个 galbot_rua_arx 实例正在运行")

    _check_station_health(at_rest=True)

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{exec_mode}_{guard_mode}_{effort}{'_live' if live else '_dry'}"
    out_dir = (HERE / "runs" / run_id).resolve()
    sb_dir = out_dir / "sandbox"
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    sb_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    os.chmod(sb_dir, 0o700)

    print(f"=== Galbot-RUA ARX-X5 ({'LIVE 真机' if live else 'DRY-RUN 只读预演'}) ===", flush=True)
    print(f"  mode={exec_mode} | guard={guard_mode} | model={model} | effort={effort} | brain={brain_mode}", flush=True)
    print(f"  table_z={align.table_z_station_m} m | tcp={align.tcp_offset_m} m | base_url={base_url}", flush=True)
    print(f"  task={instruction}", flush=True)
    print(f"  out_dir={out_dir}", flush=True)

    if live:
        ans = input("确认现场急停旁有人、双臂路径清空且处于 HOME？输入 y 开始真机运行 [y/N]: ").strip().lower()
        if ans != "y":
            print("已取消，未连接动作端口。", flush=True)
            return 0

    link = NodeLink(go.OBS_EP, go.ACT_EP if live else None)
    sam = None
    world = None
    trial = None
    recorder = None
    video_summary = None
    keys = Keys() if live else None
    try:
        link.wait_ready()
        errs = go.preflight(False, C.ZS_DIR, True, link)
        _require(not errs, f"preflight failed: {errs}")
        q0 = link.snapshot()[0]
        _require(q0 is not None, "no joint snapshot")
        home_err = float(np.rad2deg(np.max(np.abs((q0 - C.home_raw())[np.r_[0:6, 7:13]]))))
        _require(home_err <= 5.0, f"双臂未在 HOME (最大偏差 {home_err:.1f}° > 5.0°)")
        align.verify_against_station_fk(q0)

        world = None
        if live:
            t_conn = time.monotonic()
            while _port_5556_connections() == 0 and time.monotonic() - t_conn < 1.0:
                time.sleep(0.05)
            n5556 = _port_5556_connections()
            _require(n5556 == 1, f"动作端口 5556 连接数异常: {n5556}")
            safety_cfg = yaml.safe_load((C.ZS_DIR / "safety.yaml").read_text(encoding="utf-8"))
            gate = Gate(safety_cfg)
            trial = Trial(C.ZS_DIR, {"id": run_id, "task": args.task_name, "mode": exec_mode, "instruction": instruction})
            world = World(link, gate, trial, keys, max_trial_s=float(safety_cfg["max_trial_s"]))
            trial.image("before", link.image_obs("cam_high")[0])

        if not args.no_video:
            recorder = ThreeCamRecorder(
                link,
                out_dir / "videos",
                fps=float(args.video_fps),
                label=f"{exec_mode}/{guard_mode}/{effort}",
            )
            recorder.start()
            print(f"  ✓ 三路视频录制已启动 ({args.video_fps:g} fps) -> {out_dir / 'videos'}", flush=True)
        print("正在加载本地 RTX 4090 SAM3...", flush=True)
        sam = LocalSam3Subprocess()
        env = RealARXEnv(
            link, align, instruction=instruction, world=world, dry_run=(not live),
            step_limit=int(args.step_limit or vlm_cfg["step_limit"]),
        )
        toolkit = NativeToolkit(env, sam3_client=sam, out_dir=out_dir / "policy_logs")
        env.bind_cancel_event(toolkit._primitives.cancelled)
        backend = NativeBackend(toolkit)

        run_cfg = RunConfig(
            execution_mode=exec_mode,
            brain_mode=brain_mode,
            kv_cache_mode="shared_append_only",
            guard_mode=guard_mode,
            model=model,
            aux_model=str(vlm_cfg["aux_model"]),
            base_url=base_url,
            fixed_effort=effort,
            max_turns=int(args.max_turns or vlm_cfg["max_turns"]),
            wall_budget_s=float(args.wall_budget_s or vlm_cfg["wall_budget_s"]),
            cell_timeout_s=float(vlm_cfg["cell_timeout_s"]),
            output_dir=str(out_dir),
            record_mp4=True,
        ).validate()

        usage_jsonl = out_dir / "usage.jsonl"

        def _on_call(_payload: bytes, res: SlowStreamResult) -> None:
            if res.usage:
                with usage_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"model": res.model, "ttft_s": res.ttft_s, "total_s": res.total_s, "cache": usage_cache_stats(res.usage)}) + "\n")

        client = UnifiedVLMClient(
            base_url=base_url,
            api_key=api_key,
            slow_model=model,
            fast_model=str(vlm_cfg["aux_model"]),
            slow_effort=effort,
            fast_effort="none",
            kv_cache_mode="shared_append_only",
            on_call_complete=_on_call,
        )
        client.stream_idle_timeout_s = 90.0

        with launch_cells(sb_dir, backend, stderr=out_dir / "python-worker-stderr.txt") as cells:
            arm = SocketArmClient(cells.connection)
            adapter = RealARXLiveAdapter(
                task=args.task_name,
                seed=0,
                bridge=env,
                backend=backend,
                toolkit=toolkit,
                cells=cells,
                arm=arm,
                step_limit=int(args.step_limit or vlm_cfg["step_limit"]),
            )
            session = SessionController(
                adapter,
                session_id=run_id,
                out_dir=out_dir,
                record_mp4=False,
                disable_recording=True,
            )
            try:
                def _on_turn(st: dict[str, Any]) -> None:
                    print(
                        f"  [Turn {st.get('turns')}] elapsed={st.get('elapsed_s', 0):.1f}s | "
                        f"phase={st.get('phase')} | stages={st.get('stages_executed')}/{st.get('stages_streamed')} | "
                        f"ttft={st.get('avg_ttft_s')}s | cache={st.get('cache_hit_pct')}%",
                        flush=True,
                    )

                engine = GalbotRUAEngine(session, client, run_cfg, on_turn_cb=_on_turn)
                ost = engine.run_blocking()
                adapter.finish()
            finally:
                session.close()

        if trial is not None:
            try:
                trial.image("after", link.image_obs("cam_high")[0])
            except Exception:
                pass
            trial.finish("ok" if not ost.get("error") else "stopped", status=to_json_safe(ost))

        if recorder is not None:
            video_summary = recorder.stop()
            recorder = None
            print(f"  ✓ 三路视频已保存: {video_summary['dir']} ({video_summary['duration_s']}s)", flush=True)

        summary = {
            "run_id": run_id,
            "live": live,
            "videos": video_summary,
            "config": run_cfg.to_dict(),
            "alignment": {
                "table_z_station_m": align.table_z_station_m,
                "tcp_offset_m": align.tcp_offset_m,
                "tip_offset_m": align.tip_offset_m,
            },
            "status": to_json_safe(ost),
        }
        (out_dir / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== 运行结束 | turns={ost.get('turns')} | error={ost.get('error')} | log={out_dir / 'result.json'} ===", flush=True)
        return 0 if not ost.get("error") else 1
    except (KeyboardInterrupt, ZsStop) as exc:
        print(f"收到停止信号 ({type(exc).__name__}: {exc})，已停止发送新指令（节点仍保持当前位姿，请现场接管）。", flush=True)
        if world is not None:
            try:
                world.hold()
            except Exception:
                pass
        if trial is not None:
            trial.finish("stopped", why=f"{type(exc).__name__}: {exc}")
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        if recorder is not None:
            try:
                vs = recorder.stop()
                print(f"  ✓ 三路视频已收尾保存: {vs['dir']} ({vs['duration_s']}s)", flush=True)
            except Exception:
                pass
        if keys is not None:
            keys.close()
        if sam is not None:
            sam.close()
        link.close()
        lock_f.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Galbot-RUA (feat/unified-6bench-v1) ARX-X5 Real Runner")
    p.add_argument("--check", action="store_true", help="只读全链路自检（硬件/FK/J6/SAM3/沙箱/网关）")
    p.add_argument("--mode", choices=("serial", "streaming"), default="serial")
    p.add_argument("--guard", choices=("", "off", "l1_only", "l1_l2", "full_l0_l3"), default="")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "max"), default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--task", default=None, help="自然语言任务指令")
    p.add_argument("--task-name", default="fill_egg_holder")
    p.add_argument("--table-z", type=float, default=None, help="覆写工位桌面高度(m), 如 -0.023 或 -0.010")
    p.add_argument("--tcp-offset", type=float, default=None, help="覆写 TCP 偏移(m), 默认 0.145")
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--wall-budget-s", type=float, default=None)
    p.add_argument("--step-limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="只读预演模式：调 VLM + SAM3 + IK + SafetyGate，不发动作")
    p.add_argument("--live", action="store_true", help="真机执行模式（需现场交互终端按 y 确认）")
    p.add_argument("--video-fps", type=float, default=20.0, help="三路视频录制帧率 (默认 20 fps)")
    p.add_argument("--no-video", action="store_true", help="关闭三路视频录制")
    args = p.parse_args()
    if args.check:
        return run_check(args)
    if not args.dry_run and not args.live:
        args.dry_run = True
    return run_episode(args)


if __name__ == "__main__":
    raise SystemExit(main())
