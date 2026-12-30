"""T2 status (no arm motion): rounds, robot-time budget, VLM usage, train / test split, T2 cards in the queue.

  python t2_status.py                 show everything
  python t2_status.py --open 1        open round 1 (creates skills/t2_work if missing)
  python t2_status.py --close         close the current round (snapshot + freeze skills/t2_r<n>)
  python t2_status.py --finish        end of training: freeze skills/t2_final (irreversible; ask the human first)
  python t2_status.py --json          machine-readable
"""
import argparse
import json
import sys
from pathlib import Path

ZS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ZS.parent))

from zs import cards as K  # noqa: E402
from zs.t2ik import core as T2  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--open", type=int)
    ap.add_argument("--close", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.open:
        T2.open_round(a.open, ZS)
        print(f"第 {a.open} 轮已开始")
    if a.close:
        st = T2.close_round(ZS)
        print("本轮已结束：", json.dumps(st["rounds"], ensure_ascii=False)[:400])
    if a.finish:
        st = T2.finish(ZS)
        print("训练期结束，最终 skill 包：", st["finished"])
    cfg, st = T2.load_cfg(ZS), T2.load_state(ZS)
    out = {"config": {k: cfg[k] for k in ("rounds", "round_minutes", "working_pack", "final_pack")},
           "current_round": st.get("current"), "finished": st.get("finished"), "rounds": {}}
    for n in range(1, int(cfg["rounds"]) + 1):
        r = st["rounds"].get(str(n))
        out["rounds"][n] = {"opened": r and r.get("opened"), "closed": r and r.get("closed"),
                            "usage": T2.round_usage(n, ZS) if r else None}
    try:
        sp = T2.load_split(ZS)
        out["split"] = {"md5": sp["md5"], **sp["counts"]}
    except RuntimeError as e:
        out["split"] = str(e)
    stq = K.load_state(ZS)
    out["queue_t2"] = []
    for p in K.card_files(ZS):
        c = K.load(p)
        if c.get("tier") == "T2":
            s = stq.get(str(c.get("id")), {})
            out["queue_t2"].append({"id": c.get("id"), "kind": c.get("kind"), "round": c["params"].get("t2_round"),
                                    "layout": c.get("layout"), "status": s.get("status", "pending"),
                                    "outcome": s.get("last_outcome"), "file": p.name})
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    print(f"T2 训练期：{cfg['rounds']} 轮 × {cfg['round_minutes']} 分钟机械臂时间；当前轮次：{out['current_round']}；"
          f"结束：{out['finished'] or '否'}")
    for n, r in out["rounds"].items():
        u = r["usage"]
        if u is None:
            print(f"  第 {n} 轮：未开始")
            continue
        print(f"  第 {n} 轮：{r['opened']} → {r['closed'] or '进行中'}；试验 {u['trials']}，机械臂 {u['robot_s']:.0f}/{u['limit_s']:.0f} s"
              f"（剩 {u['remaining_s']:.0f} s），人工干预 {u['interventions']}，闸门拒绝 {u['gate_refusals']}，结果 {u['outcomes']}，"
              f"VLM {u['vlm']}")
    print(f"  布局划分：{out['split']}")
    print("  队列里的 T2 卡：")
    for c in out["queue_t2"]:
        print(f"    {c['id']:>5} {c['status']:8} {c['kind']:10} 第{c['round']}轮 {c['layout'] or '-':8} {c['outcome'] or ''}  ({c['file']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
